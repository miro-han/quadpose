"""Recorded stereo takes available to the local Studio measurement workspace."""
import csv
import hashlib
import io
import json
import math
import threading
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from rig.common import load_json, write_json
from rig.rotation_angles import RotationReadout, camera1_rotation_vector, rpy_matrix
from rig.rotation_history import recorded_rotation
from rig.take_coordinates import CHART_FIELDS, chart_inputs, pose_reference, read_table, recorded_quaternions, take_coordinates
from studio.algorithm_variants import VARIANT_IDS, can_compute_variants, generate_variant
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


def camera_slots(row, field, slots):
    mask = number(row, field)
    return None if mask is None else [s for s in slots if int(mask) & (1 << (s-1))]


class MotionLibrary:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.defaults = {(self.root / 'outputs' / 'motion_takes').resolve(), (self.root / 'recordings').resolve()}
        self.roots = self.defaults.copy()
        self.variants_root = (self.root / 'outputs' / 'studio' / 'variants').resolve()
        self.root_index = self.root / 'outputs' / 'studio' / 'recording_roots.json'
        try:
            saved = load_json(self.root_index)
            self.roots.update(Path(p) for p in saved if isinstance(p, str) and Path(p).is_absolute())
        except (OSError, ValueError, TypeError):
            pass
        self.entries = {}
        self.jobs = {}
        self.variant_jobs = {}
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
                computable = can_compute_variants(take)
                seen_variants = set()
                candidates = [take / 'motion_pose.csv', *sorted(take.glob('*/motion_pose.csv'))]
                variant_dir = self.variants_root / take.name
                if variant_dir.is_dir():
                    candidates.extend(sorted(variant_dir.glob('*/motion_pose.csv')))
                for table in candidates:
                    folder = table.parent
                    has_table = table.is_file()
                    if not has_table and not (folder == take and computable):
                        continue
                    variant = '' if folder == take else folder.name
                    if variant in seen_variants:
                        continue
                    seen_variants.add(variant)
                    key = hashlib.sha256(str(folder.resolve()).encode()).hexdigest()[:20]
                    entries[key] = (take, folder, dict(id=key, name=take.name,
                        variant=variant, created_at=meta.get('created_at', ''),
                        duration=duration, has_measurements=has_table, can_compute_variants=computable))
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

    def _is_external_variant(self, folder):
        try:
            folder.resolve().relative_to(self.variants_root)
            return True
        except ValueError:
            return False

    def _calibration_path(self, take, folder):
        local = folder / 'calibration.json'
        if local.is_file() or not self._is_external_variant(folder):
            return local
        return take / 'calibration.json'

    def _shape_path(self, take, folder):
        local = folder / 'scene_shape.json'
        if local.is_file() or not self._is_external_variant(folder):
            return local
        return take / 'scene_shape.json'

    def _pose_reference(self, take, folder):
        ref = pose_reference(folder)
        if ref is not None or not self._is_external_variant(folder):
            return ref
        return pose_reference(take)

    def _existing_variant_folder(self, take, variant):
        in_take = take / variant
        if (in_take / 'motion_pose.csv').is_file():
            return in_take
        computed = self.variants_root / take.name / variant
        if (computed / 'motion_pose.csv').is_file():
            return computed
        return None

    def variant_status(self, key, variant):
        if variant not in VARIANT_IDS:
            raise ValueError(f'지원하지 않는 알고리즘입니다: {variant}')
        take, _, _ = self.entry(key)
        job_key = (take.name, variant)
        with self.lock:
            job = self.variant_jobs.get(job_key)
            if job and job['status'] == 'running':
                now = monotonic()
                done, total = job['completed'], job['total']
                eta = (now - job['stage_started']) * (total - done) / done if 0 < done < total else None
                return dict(status='running', id=None, message=job['message'], completed=done, total=total,
                            elapsed_s=now - job['started'], eta_s=eta)
        existing = self._existing_variant_folder(take, variant)
        if existing is not None:
            v_key = hashlib.sha256(str(existing.resolve()).encode()).hexdigest()[:20]
            with self.lock:
                known = v_key in self.entries
            if not known:
                self.list()
            return {'status': 'ready', 'id': v_key, 'message': '완료'}
        if job and job['status'] == 'error':
            return dict(job)
        return {'status': 'idle', 'id': None, 'message': ''}

    def generate_variant(self, key, variant):
        if variant not in VARIANT_IDS:
            raise ValueError(f'지원하지 않는 알고리즘입니다: {variant}')
        take, _, _ = self.entry(key)
        job_key = (take.name, variant)
        with self.lock:
            status = self.variant_status(key, variant)
            if status['status'] in ('running', 'ready'):
                return status
            if not can_compute_variants(take):
                raise ValueError('3카메라 보정 및 녹화가 완료된 촬영에서만 알고리즘을 실행할 수 있습니다.')
            started = monotonic()
            job = dict(status='running', message='분석 준비', completed=0, total=0,
                       started=started, stage_started=started)
            self.variant_jobs[job_key] = job
            initial = self.variant_status(key, variant)

        out_folder = self.variants_root / take.name / variant

        def progress(stage, completed, total):
            with self.lock:
                if stage != job['message']:
                    job['stage_started'] = monotonic()
                job.update(message=stage, completed=completed, total=total)

        def run():
            try:
                generate_variant(take, out_folder, variant, on_progress=progress)
                self.list()
                with self.lock:
                    del self.variant_jobs[job_key]
            except Exception as exc:
                with self.lock:
                    self.variant_jobs[job_key] = {
                        'status': 'error',
                        'id': None,
                        'message': str(exc) or type(exc).__name__,
                    }

        threading.Thread(target=run, name=f'studio-variant-{variant}', daemon=True).start()
        return initial

    def samples(self, key, segment_start=None):
        take, folder, info = self.entry(key)
        rows = []
        readout = RotationReadout()
        reference = None
        shape_id = None
        recovery = None
        try:
            # Reprocessed variants can have a different zero from their parent take.
            calibration = load_json(self._calibration_path(take, folder))
            shape_id = calibration.get('scene_shape_id')
            scene_reference = calibration.get('pose_reference')
            scene_cameras = camera_layout(calibration.get('rig'))
            recovery = calibration.get('keypoint_recovery')
        except (OSError, ValueError, AttributeError):
            scene_reference = None
            scene_cameras = []
        if segment_start is not None and (not isinstance(segment_start, (int,float)) or not math.isfinite(segment_start)):
            raise ValueError('유효한 구간 시작 시각을 선택하세요.')
        # Calibrated video-only takes can be replayed and analyzed before their first pose CSV exists.
        table = read_table(folder) if info['has_measurements'] else np.empty(0, dtype=[('time_s', float)])
        shape = None
        if shape_id:
            try:
                candidate = load_json(self._shape_path(take, folder))
                if candidate.get('id') == shape_id:
                    shape = candidate
            except (ValueError, OSError, AttributeError):
                pass
        camera_reference = self._pose_reference(take, folder)
        displacement, extrinsic, intrinsic = take_coordinates(table, camera_reference)
        relative_q, optical_q = recorded_quaternions(table, camera_reference)
        history = recorded_rotation(table, relative_q)
        rotation_frame_slot = 1 if 'rotation_frame_slot' in table.dtype.names else None
        slots = [1, 2, 3] if not info['has_measurements'] or 'camera3_frame' in table.dtype.names else [1, 2]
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
            source = {1:'primary', 2:'assist', 3:'position_only'}.get(number(row, 'pose_source'))
            analysis = history[index].fields() if history[index] else {}
            rows.append(dict(t=t, frame1=number(row, 'camera1_frame'),
                             take_delta=displacement[index].tolist() if np.isfinite(displacement[index]).all() else None,
                             quaternion=relative_q[index].tolist() if np.isfinite(relative_q[index]).all() else None,
                             optical_q=optical_q[index].tolist() if np.isfinite(optical_q[index]).all() else None,
                             extrinsic=extrinsic[index].tolist() if np.isfinite(extrinsic[index]).all() else None,
                             intrinsic=intrinsic[index].tolist() if np.isfinite(intrinsic[index]).all() else None,
                             frame2=number(row, 'camera2_frame'), delta=vector(row, 'delta'),
                             frame3=number(row, 'camera3_frame'), center=vector(row, 'center'),
                             heading=number(row, 'table_yaw_deg'),
                             used_slots=camera_slots(row, 'used_camera_mask', slots),
                             supplied_slots=camera_slots(row, 'supplied_camera_mask', slots),
                             verified_slots=camera_slots(row, 'verified_camera_mask', slots),
                             keypoint_slots=camera_slots(row, 'keypoint_camera_mask', slots),
                             partial_slots=camera_slots(row, 'partial_camera_mask', slots) or [],
                             partial_samples=number(row, 'partial_samples'),
                             rotation=readout.update(rotation) if None not in rotation else None,
                             measured_rpy=rotation if rotation_frame_slot == 1 and None not in rotation else None,
                             segment=segment, segment_id=segment_id, source=source,
                             output_age_ms=number(row, 'output_age_ms'), **analysis))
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
                    scene_shape=shape, scene_shape_id=shape_id, keypoint_recovery=recovery,
                    scene_cameras=scene_cameras, tracking_origin_mm=tracking_origin, camera_times=camera_times,
                    cameras=[(take / f'camera_{i}.avi').is_file() for i in slots],
                    replay=self.replay_status(key))

    def frd_csv(self, key):
        take, folder, _ = self.entry(key)
        table = read_table(folder)
        reference = self._pose_reference(take, folder)
        relative_q = recorded_quaternions(table, reference)[0]
        series = (*take_coordinates(table, reference), relative_q)
        analysis = recorded_rotation(table, relative_q)
        fields = (*(f'frd_accumulated_{axis}_deg' for axis in 'xyz'),
                  *(f'frd_continuous_{axis}_deg' for axis in ('roll', 'pitch', 'yaw')),
                  'frd_geodesic_deg', 'rotation_travel_deg', 'rotation_segment',
                  'euler_singular', 'rotation_break_code')
        reasons = {None: 0, 'missing': 1, 'time': 2, 'step': 3}
        rotation = np.full((len(table), len(fields)), np.nan)
        for index, sample in enumerate(analysis):
            if sample:
                rotation[index] = (*sample.accumulated, *sample.euler, *sample.geodesic,
                                   sample.travel_deg, sample.rotation_segment, sample.euler_singular,
                                   reasons[sample.rotation_break])
        csv_data = io.StringIO()
        np.savetxt(csv_data, np.column_stack((table['time_s'], *series, rotation)), delimiter=',',
                   header=','.join(('time_s', *CHART_FIELDS, *(f'frd_relative_q{axis}' for axis in 'wxyz'), *fields)),
                   comments='', fmt='%.9f')
        return csv_data.getvalue().encode('utf-8')

    def replay_status(self, key):
        take, folder, info = self.entry(key)
        if not info['has_measurements']:
            return {'phase': 'unavailable'}
        result = folder / 'motion_replay.mp4'
        with (folder / 'motion_pose.csv').open(encoding='utf-8-sig', newline='') as src:
            slots = (1, 2, 3) if 'camera3_frame' in next(csv.reader(src), []) else (1, 2)
        cal_inputs = chart_inputs(folder)
        if (folder != take and (take / 'calibration.json').is_file()
                and (self._is_external_variant(folder) or not (folder / 'calibration.json').is_file())):
            cal_inputs.append(take / 'calibration.json')
        inputs = [Path(__file__).resolve().parents[1]/'tools/motion_replay.py', *cal_inputs,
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
        take, folder, _ = self.entry(key)
        with self.lock:
            state = self.replay_status(key)
            if state['phase'] in ('ready', 'building', 'unavailable'):
                return state
            self.jobs[key] = {'phase': 'building'}

        def run():
            try:
                from tools.motion_replay import export
                with self.export_lock:
                    export(folder, take=take)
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
