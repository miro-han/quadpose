"""Measure and render QuadPose results without a graphical display."""
import csv
import tempfile
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from rig.box_motion import TrackingGap
from rig.common import load_json
from rig.live_cuboid import CuboidMotion, table_heading
from rig.take_coordinates import CHART_FIELDS, QUAT_FIELDS, camera_quaternion, pose_reference, read_table, recorded_quaternions, take_coordinates
from rig.rotation_history import recorded_rotation
from tools.export_font import apply_figure_font


FIELDS = ('time_s', 'camera1_frame', 'camera2_frame', 'delta_x_mm', 'delta_y_mm',
          'delta_z_mm', 'roll_deg', 'pitch_deg', 'yaw_deg','table_yaw_deg',
          'center_x_mm', 'center_y_mm', 'center_z_mm')


def timestamps(folder, slot):
    with (folder/f'camera_{slot}_timestamps.csv').open(encoding='utf8',newline='') as stream:
        return np.array([int(row['host_monotonic_ns']) for row in csv.DictReader(stream)],dtype=np.int64)


def measure(folder, calibration, face, *, with_quaternion=False):
    """Reproduce edge-only measurements using four supplied CAM 01 face corners."""
    if face is None:
        raise ValueError('CAM 01 앞면의 네 꼭짓점이 필요합니다.')
    session = load_json(folder/'session.json')
    cams = session['cameras']
    rig = calibration['rig']
    slots = (1,2,3) if 'third' in rig else (1,2)
    if session['status'] != 'completed' or not all(str(i) in cams for i in slots):
        raise ValueError('보정에 사용한 카메라의 녹화가 완료된 촬영을 선택하세요.')
    if any(cams[str(i)]['device']['path']!=calibration['meta']['devices'][i-1] or
           cams[str(i)]['actual']['size_px']!=rig['size'] for i in slots):
        raise ValueError('촬영에 사용한 카메라 순서와 해상도에 맞는 보정 파일이 필요합니다.')
    tracker = CuboidMotion(rig,None)
    times = {i:timestamps(folder,i) for i in slots}
    rows = []
    with ExitStack() as stack:
        caps = {i:cv2.VideoCapture(str(folder/f'camera_{i}.avi')) for i in slots}
        for cap in caps.values():
            stack.callback(cap.release)
        next_index = {i:0 for i in slots}
        initialized = False
        for j,stamp in enumerate(times[1]):
            ok,frame = caps[1].read()
            if not ok:
                raise ValueError('1번 영상 파일과 타임스탬프 길이가 다릅니다.')
            row = [np.nan]*(len(FIELDS)+int(3 in slots)+(4 if with_quaternion else 0))
            row[:2] = [(stamp-session['start_monotonic_ns'])/1e9,j]
            rows.append(row)
            indices = {1:j}
            for i in slots[1:]:
                nearest = times[i].searchsorted(stamp)
                candidates = [k for k in (nearest-1,max(nearest,next_index[i])) if next_index[i]<=k<len(times[i])]
                if candidates:
                    indices[i] = min(candidates,key=lambda k:abs(times[i][k]-stamp))
            if len(indices)!=len(slots) or np.ptp([times[i][k] for i,k in indices.items()])>40_000_000:
                continue
            frames = [frame]
            for i in slots[1:]:
                k = indices[i]
                while next_index[i]<k:
                    caps[i].grab()
                    next_index[i]+=1
                ok,other = caps[i].read()
                next_index[i]+=1
                if not ok:
                    raise ValueError(f'{i}번 영상 파일과 타임스탬프 길이가 다릅니다.')
                frames.append(other)
            row[2] = indices[2]
            if 3 in slots:
                row[len(FIELDS)] = indices[3]
            initial = None
            if not initialized:
                initial = face
                initialized = True
            try:
                _,delta,angles = tracker.measure_views(frames, initial=initial,edges_only=True)
                row[3:len(FIELDS)] = [*delta,*angles,table_heading(tracker.origin.rotation,tracker.last.rotation),
                                     *(tracker.last.translation * 1000)]
                if with_quaternion:
                    row[-4:] = camera_quaternion(tracker.last.rotation)
            except TrackingGap:
                pass
    if not rows or not np.isfinite(np.array(rows)[:,3]).any():
        raise ValueError('이 촬영에서 자세를 확인할 수 없습니다. 카메라 보정과 첫 면 지정을 확인하세요.')
    return np.array(rows)


def save(folder, data, duration=None, *, fields=None):
    """Commit the measurements first. Return a diagnostic if only the chart fails."""
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        table = Path(temp) / 'motion_pose.csv'
        columns = fields or (*FIELDS, 'camera3_frame')[:data.shape[1]]
        # Older tables express RPY about the initial object's axes and have no frame slot.
        columns = (*columns, 'rotation_frame_slot')
        measurements = np.column_stack((data,np.ones(len(data))))
        records = np.rec.fromarrays(measurements.T, names=columns)
        series = take_coordinates(records, pose_reference(folder))
        output_fields = (*columns, *CHART_FIELDS)
        formats = ['%.9f' if field in QUAT_FIELDS or field in CHART_FIELDS else '%.6f' for field in output_fields]
        np.savetxt(table,np.column_stack((measurements,*series)),delimiter=',',
                   header=','.join(output_fields),comments='',fmt=formats)
        table.replace(folder / table.name)
    try:
        # An existing chart depicts the previous CSV if this is a remeasurement.
        (folder/'motion_result.png').unlink(missing_ok=True)
        save_chart(folder, records['time_s'], series[0], *rotation_plot(records, pose_reference(folder)), duration)
    except Exception as exc:
        return str(exc) or type(exc).__name__


def rotation_plot(table, reference):
    relative = recorded_quaternions(table, reference)[0]
    history = recorded_rotation(table, relative)
    values = np.full((len(table), 3), np.nan)
    breaks = []
    for i, sample in enumerate(history):
        if sample:
            values[i] = sample.accumulated
            if sample.rotation_break:
                breaks.append(table['time_s'][i])
    return values, breaks


def save_chart(folder, time_s, position, accumulated, breaks, duration=None):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(9,8),layout='constrained')
    FigureCanvasAgg(fig)
    draw_chart(fig, folder, time_s, (position, accumulated), breaks, duration)
    apply_figure_font(fig)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        chart = Path(temp) / 'motion_result.png'
        fig.savefig(chart, dpi=145)
        chart.replace(folder / chart.name)


def chart_from_table(folder):
    rows = read_table(folder)
    names = rows.dtype.names or ()
    if not all(key in names for key in ('time_s', 'delta_x_mm', 'delta_y_mm', 'delta_z_mm')):
        raise ValueError('CSV에서 시간과 중심 변위를 찾을 수 없습니다.')
    duration = None
    if (folder/'session.json').is_file():
        session = load_json(folder/'session.json')
        duration = (session['stop_monotonic_ns']-session['start_monotonic_ns'])/1e9
    reference = pose_reference(folder)
    save_chart(folder, rows['time_s'], take_coordinates(rows, reference)[0], *rotation_plot(rows, reference), duration)


PLOT_LABELS = (
    ('시작점 대비 변위 · X 전방 / Y 오른쪽 / Z 아래 (mm)', ('ΔX','ΔY','ΔZ')),
    ('누적 축별 회전량 · CAM 01 FRD (°)', ('X','Y','Z')),
)
PLOT_COLORS = {'X':'#b94439','Y':'#177153','Z':'#306eac'}


def draw_chart(fig, folder, t, series, breaks, duration):
    axes = fig.subplots(2,1,sharex=True)
    fig.suptitle(f'물체 추적   |   {folder.name}',fontsize=14)
    for ax,values,(title,labels) in zip(axes,series,PLOT_LABELS):
        ax.set_title(title,loc='left',fontsize=10)
        for y,label in zip(values.T,labels):
            ax.plot(t,y,'.',markersize=3,label=label,color=PLOT_COLORS[label[-1]])
        ax.legend(loc='upper right',ncol=len(labels))
        ax.grid(alpha=.2)
        if not np.isfinite(values).any():
            ax.text(.5,.5,'계산 가능한 측정 또는 기준 자세가 없습니다',transform=ax.transAxes,ha='center')
    for time in breaks:
        axes[1].axvline(time, color='#617385', linestyle=':', linewidth=.8)
    axes[-1].set_xlabel('녹화 시작 이후 시간 (초)')
    if duration is not None and duration>0:
        axes[-1].set_xlim(0,duration)
