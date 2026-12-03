"""Plot the measured 6-DoF motion from the two AVI files of a QuadPose take."""
import argparse
import csv
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from rig.box_motion import TrackingGap
from rig.common import load_json
from rig.live_cuboid import CuboidMotion, table_heading
from rig.take_coordinates import CHART_FIELDS, QUAT_FIELDS, camera_quaternion, chart_inputs, pose_reference, read_table, recorded_quaternions, take_coordinates


ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('time_s', 'camera1_frame', 'camera2_frame', 'delta_x_mm', 'delta_y_mm',
          'delta_z_mm', 'roll_deg', 'pitch_deg', 'yaw_deg','table_yaw_deg',
          'center_x_mm', 'center_y_mm', 'center_z_mm')


def pick_folder():
    from tkinter import Tk, filedialog
    root = Tk()
    root.withdraw()
    try:
        name = filedialog.askopenfilename(title='촬영 결과 PNG 또는 촬영 정보 session.json 선택',
            initialdir=ROOT/'outputs/motion_takes', parent=root,
            filetypes=[('촬영 결과 및 정보','motion_result.png session.json'),('모든 파일','*.*')])
        return Path(name).parent if name else None
    finally:
        root.destroy()


def pick_face(frame):
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(11,7))
    ax.imshow(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    ax.set_title('세워 둔 100×100 mm 앞면을 왼쪽 위부터 시계 방향으로 네 번 클릭하세요')
    ax.axis('off')
    points = fig.ginput(4,timeout=0)
    plt.close(fig)
    if len(points)!=4:
        raise ValueError('네 꼭짓점 선택을 완료해야 그래프를 계산할 수 있습니다.')
    return np.asarray(points)


def timestamps(folder, slot):
    with (folder/f'camera_{slot}_timestamps.csv').open(encoding='utf8',newline='') as stream:
        return np.array([int(row['host_monotonic_ns']) for row in csv.DictReader(stream)],dtype=np.int64)


def measure(folder, calibration, face, *, with_quaternion=False):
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
                initial = face if face is not None else pick_face(frame)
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
        save_chart(folder, records['time_s'], (series[0],recorded_quaternions(records,pose_reference(folder))[0]), duration)
    except Exception as exc:
        return str(exc) or type(exc).__name__


def save_chart(folder, time_s, series, duration=None):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib import rc_context
    with rc_context({'font.family':'Malgun Gothic','axes.unicode_minus':False}):
        fig = Figure(figsize=(9,8),layout='constrained')
        FigureCanvasAgg(fig)
        draw_chart(fig, folder, time_s, series, duration)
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
    save_chart(folder, rows['time_s'], (take_coordinates(rows,reference)[0],recorded_quaternions(rows,reference)[0]), duration)


PLOT_LABELS = (
    ('시작점 대비 변위 · X 전방 / Y 오른쪽 / Z 아래 (mm)', ('ΔX','ΔY','ΔZ')),
    ('시작 자세 대비 쿼터니언 · CAM 01 FRD', ('W','X','Y','Z')),
)


def draw_chart(fig, folder, t, series, duration):
    axes = fig.subplots(2,1,sharex=True)
    fig.suptitle(f'물체 추적   |   {folder.name}',fontsize=14)
    for ax,values,(title,labels) in zip(axes,series,PLOT_LABELS):
        ax.set_title(title,loc='left',fontsize=10)
        for y,label in zip(values.T,labels):
            color = {'W':'#ab7726','X':'#b94439','Y':'#177153','Z':'#306eac'}[label[-1]]
            ax.plot(t,y,'.',markersize=3,label=label,color=color)
        ax.legend(loc='upper right',ncol=len(labels))
        ax.grid(alpha=.2)
        if not np.isfinite(values).any():
            ax.text(.5,.5,'계산 가능한 측정 또는 기준 자세가 없습니다',transform=ax.transAxes,ha='center')
    axes[-1].set_xlabel('녹화 시작 이후 시간 (초)')
    if duration is not None and duration>0:
        axes[-1].set_xlim(0,duration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',nargs='?')
    parser.add_argument('--face',nargs=8,type=float,metavar='PX')
    parser.add_argument('--calibration',type=Path)
    parser.add_argument('--open',action='store_true')
    args = parser.parse_args()
    source = args.folder or pick_folder()
    if not source:
        return
    folder = Path(source).resolve()
    chart = folder/'motion_result.png'
    table = folder/'motion_pose.csv'
    if args.open and args.face is None and (table.exists() or chart.exists()):
        if table.exists() and (not chart.exists() or any(
                p.stat().st_mtime_ns > chart.stat().st_mtime_ns for p in [table, *chart_inputs(folder)])):
            chart_from_table(folder)
    else:
        face = None if args.face is None else np.array(args.face).reshape(4,2)
        calibration = args.calibration or folder/'calibration.json'
        if not calibration.exists() and not args.calibration:
            calibration = ROOT/'outputs/pair_calibration/active.json'
        session = load_json(folder/'session.json')
        setup = load_json(calibration)
        fields = (*FIELDS, *(('camera3_frame',) if 'third' in setup['rig'] else ()), *QUAT_FIELDS)
        chart_error = save(folder,measure(folder,setup,face,with_quaternion=True),
                           (session['stop_monotonic_ns']-session['start_monotonic_ns'])/1e9, fields=fields)
        if chart_error:
            raise RuntimeError(f'CSV 저장 완료 · 그래프 생성 실패 · {chart_error}')
    if args.open:
        os.startfile(chart)


if __name__=='__main__':
    try:
        main()
    except (ValueError,OSError,RuntimeError,ImportError,KeyError,cv2.error) as exc:
        from tkinter import messagebox
        messagebox.showerror('결과 열기 실패',str(exc))
        raise SystemExit(1)
