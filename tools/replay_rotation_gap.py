"""Replay a recorded rotation loss through Studio at the original camera arrival rate."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from rig.box_motion import TrackingGap
from rig.common import load_json, write_json
from rig.frame_motion import FrameMotion
from rig.rotation_angles import rpy_matrix
from studio.stereo import StereoSession
from tools.motion_results import timestamps
from tools.rehearse_pose_handover import ReplayCamera


class ReplaySession(StereoSession):
    worker_error = None

    def run(self):
        try:
            super().run()
        except Exception as exc:
            self.worker_error = exc


def replay(folder, start, end):
    metadata = load_json(folder/'session.json')
    calibration = load_json(folder/'calibration.json')
    origin = metadata['start_monotonic_ns']
    start_ns = origin + round(start*1e9)
    end_ns = min(metadata['stop_monotonic_ns'], origin + round(end*1e9))
    workers = {int(s): ReplayCamera(metadata['cameras'][s]) for s in sorted(metadata['cameras'], key=int)}
    times = {s: timestamps(folder, s) for s in workers}
    indices = dict.fromkeys(workers, 0)
    samples = []

    def collect(stamp, stamps, delta, angles, heading, center, segment, segment_id, source, age, brackets, quaternion=None):
        if stamp+age*1e6 <= end_ns:
            samples.append((stamp, angles, age))

    with ExitStack() as stack:
        streams = {s: cv2.VideoCapture(str(folder/f'camera_{s}.avi')) for s in workers}
        for cap in streams.values():
            stack.callback(cap.release)

        def read(slot):
            index = indices[slot]
            ok, frame = streams[slot].read()
            if not ok:
                raise ValueError(f'Cannot read CAM {slot}, frame {index}')
            indices[slot] += 1
            return int(times[slot][index]), index, 0, frame

        # Only frame indices from published primary measurements are used for
        # conditioning. Neither the logged rotation nor a future image seeds the tracker.
        tracker = FrameMotion(calibration['rig'], camera_pool=stack.enter_context(ThreadPoolExecutor(3)))
        consumed = {}
        with (folder/'motion_pose.csv').open(encoding='utf-8', newline='') as file:
            for row in csv.DictReader(file):
                if float(row['time_s']) > start:
                    break
                if float(row['pose_source']) not in (1, 3):
                    continue
                frames, stamps = [], {}
                for s, worker in workers.items():
                    index = float(row[f'camera{s}_frame'])
                    if not np.isfinite(index):
                        frames.append(None)
                        continue
                    while indices[s] <= index:
                        worker.frames.append(read(s))
                    stamp, _, _, frame = next(f for f in worker.frames if f[1] == index)
                    stamps[s] = stamp
                    frames.append(frame)
                consumed.update(stamps)
                try:
                    tracker.measure(frames, stamps, history={s:w.recent_frames() for s,w in workers.items()})
                except TrackingGap:
                    pass
        if tracker.last_label is None:
            raise ValueError('Choose a start time after a verified rotation')
        rotation, verified_stamp = tracker.last_label
        previous = rotation @ tracker.rotation_origin.rotation.T
        start_ns = max(start_ns, max(consumed.values()))
        if end_ns <= start_ns:
            raise ValueError('No recorded interval after warm-up')
        for s, worker in workers.items():
            while indices[s] < len(times[s]) and times[s][indices[s]] <= start_ns:
                worker.frames.append(read(s))
        arrivals = sorted((int(t), s) for s in workers for t in times[s][indices[s]:] if t <= end_ns)
        with tempfile.TemporaryDirectory() as tmp:
            write_json(Path(tmp)/'active.json', calibration)
            wall_start = None
            def now():
                return start_ns if wall_start is None else start_ns + time.perf_counter_ns()-wall_start

            with patch('studio.stereo.time', SimpleNamespace(perf_counter_ns=now)):
                session = ReplaySession(workers, Path(tmp))
                try:
                    deadline = time.monotonic()+5
                    while session.status()['phase'] == 'waiting' and time.monotonic() < deadline:
                        time.sleep(.005)
                    with session.lock:
                        session.start_automatic(assist=False)
                        flow = getattr(session.tracker, 'camera_flow', None)
                        if flow is not None:
                            tracker.camera_flow = flow
                            for i, track in tracker.anchors.items():
                                flow[i].seed(track)
                        tracker.camera_pool = session.camera_pool
                        session.tracker = tracker
                        session.first_stamp = origin
                        session.consumed = consumed
                        session.last_primary_stamp = session.last_measurement_stamp = verified_stamp
                        session.take = SimpleNamespace(add_sample=collect)
                        wall_start = time.perf_counter_ns()
                    for t, s in arrivals:
                        if not session.thread.is_alive():
                            break
                        packet = read(s)
                        time.sleep(max(0, (t-now())/1e9))
                        with workers[s].lock:
                            workers[s].frames.append(packet)
                    else:
                        time.sleep(max(0, (end_ns-now())/1e9))
                finally:
                    session.closed.set()
                    session.thread.join()
                    if session.worker_error is not None:
                        raise RuntimeError('Studio tracking failed during replay') from session.worker_error

    gaps = []
    steps = []
    last = verified_stamp
    position_start = None
    position_only_ns = 0
    for stamp, angles, _ in samples:
        if angles is None:
            if position_start is None:
                position_start = stamp
            continue
        if position_start is not None:
            position_only_ns += stamp-position_start
            position_start = None
        current = rpy_matrix(angles)
        step = np.rad2deg(np.arccos(np.clip((np.trace(current @ previous.T)-1)/2, -1, 1)))
        gaps.append((last, stamp))
        steps.append((step, stamp))
        previous, last = current, stamp
    if position_start is not None:
        position_only_ns += end_ns-position_start
    gaps.append((last, end_ns))
    a, b = max(gaps, key=lambda pair: pair[1]-pair[0])
    rotation_count = len(steps)
    return dict(take=folder.name, interval_s=[(start_ns-origin)/1e9, (end_ns-origin)/1e9],
                primed_s=(verified_stamp-origin)/1e9, rotations=rotation_count,
                position_only=len(samples)-rotation_count, position_only_until_rotation_s=round(position_only_ns/1e9, 3),
                longest_gap_s=round((b-a)/1e9, 3),
                gap_interval_s=[round((t-origin)/1e9, 3) for t in (a,b)], open_at_end=b==end_ns,
                age_p95_ms=round(float(np.percentile([age for _,_,age in samples], 95)), 1) if samples else None,
                max_measured_step_deg=round(max((s for s,_ in steps), default=0), 2) if steps else None,
                steps_over_45_deg=[round((t-origin)/1e9, 3) for s,t in steps if s > 45])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--start', type=float, required=True, help='Prime from recording start to this time (s)')
    parser.add_argument('--end', type=float, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    print(json.dumps(replay(args.folder, args.start, args.end), ensure_ascii=False, indent=2))
