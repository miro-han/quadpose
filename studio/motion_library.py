"""Recorded stereo takes available to the local Studio measurement workspace."""
import csv
import hashlib
import json
import math
import threading
from pathlib import Path

import cv2
from rig.common import load_json, write_json
from rig.rotation_angles import RotationReadout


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
                      key=lambda v: (v['created_at'], not v['variant']), reverse=True)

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

    def samples(self, key):
        take, folder, _ = self.entry(key)
        rows = []
        readout = RotationReadout()
        with (folder / 'motion_pose.csv').open(encoding='utf-8-sig', newline='') as src:
            reader = csv.DictReader(src)
            rotation_frame_slot = 1 if 'rotation_frame_slot' in (reader.fieldnames or []) else None
            slots = [1, 2, 3] if 'camera3_frame' in (reader.fieldnames or []) else [1, 2]
            for row in reader:
                t = number(row, 'time_s')
                if t is None:
                    continue
                rotation = [number(row, k) for k in ('roll_deg','pitch_deg','yaw_deg')]
                mask = number(row, 'used_camera_mask')
                rows.append(dict(t=t, frame1=number(row, 'camera1_frame'),
                                 frame2=number(row, 'camera2_frame'), delta=vector(row, 'delta'),
                                 frame3=number(row, 'camera3_frame'), center=vector(row, 'center'),
                                 heading=number(row, 'table_yaw_deg'),
                                 used_slots=None if mask is None else [s for s in slots if int(mask) & (1 << (s-1))],
                                 rotation=readout.update(rotation) if None not in rotation else None))
        camera_times = []
        for slot in slots:
            path = take / f'camera_{slot}_timestamps.csv'
            if path.is_file():
                with path.open(encoding='utf-8-sig', newline='') as src:
                    times = [number(r, 'seconds_from_record_start') for r in csv.DictReader(src)]
                camera_times.append(times if all(t is not None for t in times) else None)
            else:
                camera_times.append(None)
        return dict(rows=rows, rotation_frame_slot=rotation_frame_slot, camera_times=camera_times,
                    cameras=[(take / f'camera_{i}.avi').is_file() for i in slots],
                    replay=self.replay_status(key))

    def replay_status(self, key):
        take, folder, _ = self.entry(key)
        result = folder / 'motion_replay.mp4'
        with (folder / 'motion_pose.csv').open(encoding='utf-8-sig', newline='') as src:
            slots = (1, 2, 3) if 'camera3_frame' in next(csv.reader(src), []) else (1, 2)
        project = Path(__file__).resolve().parents[1]
        inputs = [project / 'tools' / 'motion_replay.py', project / 'rig' / 'rotation_angles.py',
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
