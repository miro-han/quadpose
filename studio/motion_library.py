"""Recorded stereo takes available to the local Studio measurement workspace."""
import csv
import hashlib
import io
import json
import math
import threading
from pathlib import Path

import cv2
import numpy as np
from rig.common import load_json, write_json
from rig.rotation_angles import RotationReadout, camera1_rotation_vector, rpy_matrix
from rig.take_coordinates import CHART_FIELDS, chart_inputs, pose_reference, read_table, recorded_quaternions, take_coordinates
from studio.scene_geometry import camera_layout


def number(row, field):
    try:
        value = float(row[field])
        return value if math.isfinite(value) else None
    except (ValueError, KeyError, TypeError):
        return None


def vector(row, prefix):
    values = [number(row, f'{prefix}_{axis}_mm') for axis in 'xyz']
    return values if None not in values else None


class MotionLibrary:
    def __init__(self, root):
        self.defaults = {(root / 'outputs' / 'motion_takes').resolve(), (root / 'recordings').resolve()}
        self.roots = self.defaults.copy()
        self.root_index = root / 'outputs' / 'studio' / 'recording_roots.json'
        try:
            saved = load_json(self.root_index)
            self.roots.update(Path(p) for p in saved if isinstance(p, str) and Path(p).is_absolute())
        except (OSError, ValueError, TypeError):
            pass
        self.entries = {}
        self.jobs = {}
        self.lock = threading.RLock()
        self.export_lock = threading.Lock()

    def add_root(self, root):
        root = Path(root).resolve()
        with self.lock:
            if root in self.roots:
                return
            self.roots.add(root)
            try:
                write_json(self.root_index, sorted(str(p) for p in self.roots - self.defaults))
            except OSError:
                # Keep this session available even if the settings directory is read-only.
                pass

    def list(self):
        with self.lock:
            roots = tuple(self.roots)
        entries = {}
        for root in roots:
            for manifest in root.glob('*/session.json'):
                take = manifest.parent
                try:
                    meta = json.loads(manifest.read_text(encoding='utf-8'))
                    if meta.get('status') != 'completed':
                        continue
                    duration = (meta['stop_monotonic_ns'] - meta['start_monotonic_ns']) / 1e9
                except (OSError, ValueError, KeyError, TypeError):
                    continue
                for table in (take / 'motion_pose.csv', *take.glob('*/motion_pose.csv')):
                    if not table.is_file():
                        continue
                    folder = table.parent
                    key = hashlib.sha256(str(folder.resolve()).encode()).hexdigest()[:20]
                    entries[key] = (take, folder, dict(id=key, name=take.name,
                        variant='' if folder == take else folder.name,
                        created_at=meta.get('created_at', ''), duration=duration))
        with self.lock:
            self.entries = entries
        return sorted((v[2] for v in entries.values()),
                      key=lambda v: (v['created_at'], v['variant']=='cad', v['variant']=='vision', not v['variant']), reverse=True)

    def entry(self, key):
        with self.lock:
            entry = self.entries.get(key)
        if entry is None and not self.entries:
            self.list()
            with self.lock:
                entry = self.entries.get(key)
        if not entry:
            raise ValueError('촬영 목록을 새로고침한 뒤 다시 선택하세요.')
        return entry

    def samples(self, key, segment_start=None):
        take, folder, _ = self.entry(key)
        rows = []
        readout = RotationReadout()
        reference = None
        shape_id = None
        try:
            # Reprocessed variants can have a different zero from their parent take.
            calibration = load_json(folder / 'calibration.json')
            shape_id = calibration.get('scene_shape_id')
            scene_reference = calibration.get('pose_reference')
            scene_cameras = camera_layout(calibration.get('rig'))
        except (OSError, ValueError, AttributeError):
            scene_reference = None
            scene_cameras = []
        if segment_start is not None and (not isinstance(segment_start, (int,float)) or not math.isfinite(segment_start)):
            raise ValueError('유효한 구간 시작 시각을 선택하세요.')
        table = read_table(folder)
        shape = None
        if shape_id:
            try:
                candidate = load_json(folder/'scene_shape.json')
                if candidate.get('id') == shape_id:
                    shape = candidate
            except (ValueError, OSError, AttributeError):
                pass
        camera_reference = pose_reference(folder)
        displacement, extrinsic, intrinsic = take_coordinates(table, camera_reference)
        relative_q, optical_q = recorded_quaternions(table, camera_reference)
        rotation_frame_slot = 1 if 'rotation_frame_slot' in table.dtype.names else None
        slots = [1, 2, 3] if 'camera3_frame' in table.dtype.names else [1, 2]
        for index, row in enumerate(table):
            t = number(row, 'time_s')
            if t is None:
                continue
            rotation = [number(row, k) for k in ('roll_deg','pitch_deg','yaw_deg')]
            segment = None
            segment_id = number(row, 'segment_id')
            if rotation_frame_slot == 1 and None not in rotation:
                if segment_start is None and segment_id is not None:
                    values = [number(row, f'segment_{axis}_deg') for axis in 'xyz']
                    segment = values if None not in values else None
                else:
                    matrix = rpy_matrix(rotation)
                    if reference is None and (segment_start is None or t == segment_start):
                        reference = matrix
                    if reference is not None:
                        segment = camera1_rotation_vector(reference, matrix).tolist()
                    segment_id = 0
            mask = number(row, 'used_camera_mask')
            source = {1:'primary', 2:'assist', 3:'position_only'}.get(number(row, 'pose_source'))
            rows.append(dict(t=t, frame1=number(row, 'camera1_frame'),
                             take_delta=displacement[index].tolist() if np.isfinite(displacement[index]).all() else None,
                             quaternion=relative_q[index].tolist() if np.isfinite(relative_q[index]).all() else None,
                             optical_q=optical_q[index].tolist() if np.isfinite(optical_q[index]).all() else None,
                             extrinsic=extrinsic[index].tolist() if np.isfinite(extrinsic[index]).all() else None,
                             intrinsic=intrinsic[index].tolist() if np.isfinite(intrinsic[index]).all() else None,
                             frame2=number(row, 'camera2_frame'), delta=vector(row, 'delta'),
                             frame3=number(row, 'camera3_frame'), center=vector(row, 'center'),
                             heading=number(row, 'table_yaw_deg'),
                             used_slots=None if mask is None else [s for s in slots if int(mask) & (1 << (s-1))],
                             rotation=readout.update(rotation) if None not in rotation else None,
                             measured_rpy=rotation if rotation_frame_slot == 1 and None not in rotation else None,
                             segment=segment, segment_id=segment_id, source=source,
                             output_age_ms=number(row, 'output_age_ms')))
        if segment_start is not None and reference is None:
            raise ValueError('CAM 01 기준 회전이 측정된 시점을 선택하세요.')
        camera_times = []
        for slot in slots:
            path = take / f'camera_{slot}_timestamps.csv'
            if path.is_file():
                with path.open(encoding='utf-8-sig', newline='') as src:
                    times = [number(r, 'seconds_from_record_start') for r in csv.DictReader(src)]
                camera_times.append(times if all(t is not None for t in times) else None)
            else:
                camera_times.append(None)
        anchor = next((r for r in rows if r['center'] is not None and r['delta'] is not None), None)
        tracking_origin = [c-d for c,d in zip(anchor['center'], anchor['delta'])] if anchor else None
        return dict(rows=rows, rotation_frame_slot=rotation_frame_slot, scene_reference=scene_reference,
                    scene_shape=shape, scene_shape_id=shape_id,
                    scene_cameras=scene_cameras, tracking_origin_mm=tracking_origin, camera_times=camera_times,
                    cameras=[(take / f'camera_{i}.avi').is_file() for i in slots],
                    replay=self.replay_status(key))

    def frd_csv(self, key):
        _, folder, _ = self.entry(key)
        table = read_table(folder)
        reference = pose_reference(folder)
        series = (*take_coordinates(table, reference), recorded_quaternions(table,reference)[0])
        csv_data = io.StringIO()
        np.savetxt(csv_data, np.column_stack((table['time_s'], *series)), delimiter=',',
                   header=','.join(('time_s', *CHART_FIELDS, *(f'frd_relative_q{axis}' for axis in 'wxyz'))), comments='', fmt='%.9f')
        return csv_data.getvalue().encode('utf-8')

    def replay_status(self, key):
        take, folder, _ = self.entry(key)
        result = folder / 'motion_replay.mp4'
        with (folder / 'motion_pose.csv').open(encoding='utf-8-sig', newline='') as src:
            slots = (1, 2, 3) if 'camera3_frame' in next(csv.reader(src), []) else (1, 2)
        inputs = [Path(__file__).resolve().parents[1]/'tools/motion_replay.py', *chart_inputs(folder),
                  folder / 'motion_pose.csv', take / 'session.json',
                  *(take / f'camera_{i}{suffix}' for i in slots for suffix in ('.avi', '_timestamps.csv'))]
        with self.lock:
            state = self.jobs.get(key)
            if state:
                return state
        if not all(p.is_file() for p in inputs):
            return {'phase': 'ready' if result.is_file() else 'unavailable'}
        fresh = result.is_file() and result.stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in inputs)
        return {'phase': 'ready' if fresh else 'missing'}

    def build_replay(self, key):
        _, folder, _ = self.entry(key)
        with self.lock:
            state = self.replay_status(key)
            if state['phase'] in ('ready', 'building', 'unavailable'):
                return state
            self.jobs[key] = {'phase': 'building'}

        def run():
            try:
                from tools.motion_replay import export
                with self.export_lock:
                    export(folder)
                with self.lock:
                    self.jobs.pop(key, None)
            except Exception as exc:
                with self.lock:
                    self.jobs[key] = {'phase': 'error', 'message': str(exc)}

        threading.Thread(target=run, name='studio-motion-replay', daemon=True).start()
        return {'phase': 'building'}

    def frame(self, key, slot, index):
        take, _, _ = self.entry(key)
        if slot not in (1, 2, 3) or index < 0:
            return None
        cap = cv2.VideoCapture(str(take / f'camera_{slot}.avi'))
        try:
            if index >= cap.get(cv2.CAP_PROP_FRAME_COUNT):
                return None
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            return frame if ok else None
        finally:
            cap.release()
