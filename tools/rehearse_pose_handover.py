"""Measure Studio on recorded camera arrivals, optionally inserting a controlled primary gap."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import cv2
import numpy as np

from capture.camera_core import Recording
from capture.live_board import tracking_view_sets
from rig.common import load_json, write_json
from rig.native import backend
from rig.tracking_core import measure_candidates
from studio.motion_library import MotionLibrary
from studio.stereo import StereoSession
from tools.inspect_assisted_take import summarize
from capture.replay import ReplayCamera, timestamps


def rehearse(folder, start, end, *, natural=False, drain_s=0., predecode=False):
    meta = load_json(folder/'session.json')
    calibration = load_json(folder/'calibration.json')
    cams = {int(s):cam for s,cam in meta['cameras'].items()}
    workers = {s:ReplayCamera(cam) for s,cam in cams.items()}
    beginning = meta['start_monotonic_ns'] + round(start*1e9)
    arrivals = sorted((int(stamp)-beginning,s,i) for s in cams for i,stamp in enumerate(timestamps(folder,s))
                      if beginning <= stamp < beginning+(end-start)*1e9)
    if not arrivals or set(s for _,s,_ in arrivals) != set(cams):
        raise ValueError('Select a recorded interval containing frames from each camera')
    gap_start = 0
    selected = set()
    completed = []

    def measure(tracker, workers, choices, **kwargs):
        started = time.perf_counter_ns()
        selected.update((s, v.data[1]) for s, v in choices[0].items())
        try:
            result = measure_candidates(tracker, workers, choices, **kwargs)
            selected.update((s, v.data[1]) for s, v in result.candidate.items())
            return result
        finally:
            stopped = time.perf_counter_ns()
            completed.append((started, stopped))

    def select(workers, consumed, now, last_stamp):
        if gap_start <= now < gap_start+250_000_000:
            return []
        return tracking_view_sets(workers, consumed, now, last_stamp)
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        root = Path(tmp)
        write_json(root/'active.json', calibration)
        streams = {}
        for s in cams:
            cap = cv2.VideoCapture(str(folder/f'camera_{s}.avi'))
            stack.callback(cap.release)
            cap.set(cv2.CAP_PROP_POS_FRAMES, next(i for _,slot,i in arrivals if slot==s))
            streams[s] = cap

        def frames():
            for offset, s, i in arrivals:
                ok, frame = streams[s].read()
                if not ok:
                    raise ValueError(f'CAM {s} frame {i} unavailable')
                yield offset, s, i, frame

        source = list(frames()) if predecode else frames()
        if not natural:
            stack.enter_context(patch('studio.stereo.tracking_view_sets', select))
        stack.enter_context(patch('studio.stereo.measure_candidates', measure))
        session = StereoSession(workers, root)
        rec = Recording(root/'recordings', cams, 30)
        rec.begin()
        origin = time.perf_counter_ns()
        arrival_lag_ms = []
        try:
            for offset,s,i,frame in source:
                stamp = origin+offset
                time.sleep(max(0, (stamp-time.perf_counter_ns())/1e9))
                wall = time.time_ns()
                last_input_ns = time.perf_counter_ns()
                arrival_lag_ms.append((last_input_ns-stamp)/1e6)
                workers[s].append(stamp, i, wall, frame)
                rec.push(s,i,stamp,wall,frame)
                if session.phase == 'ready':
                    session.start_automatic()
                    session.attach_take(rec)
                if not natural and not gap_start and session.assist and session.assist.status()['agreements'] >= 2:
                    gap_start = time.perf_counter_ns()
            if drain_s:
                time.sleep(drain_s)
        finally:
            session.closed.set()
            session.thread.join(5)
            rec.finish()
            session.detach_take()
        deadline = time.monotonic()+15
        while '완료' not in rec.motion_status:
            if '실패' in rec.motion_status or time.monotonic() >= deadline:
                raise RuntimeError(rec.motion_status or 'No recording attached')
            time.sleep(.05)
        lib = MotionLibrary(root)
        rows = lib.samples(lib.list()[0]['id'])['rows']
        report = summarize(rec.folder)
        assist_status = session.assist.status() if session.assist else None
        if assist_status is None or assist_status['error']:
            raise RuntimeError(f'Pose assistance unavailable during replay: {assist_status}')
        gap_s = (gap_start-rec.start_ns)/1e9
        latencies = [(stop-start)/1e6 for start, stop in completed]
        compute_percentiles = np.percentile(latencies, [50,95,99]).round(2).tolist() if latencies else []
        report.update(input=folder.name, interval=[start,end],
                      backend=backend, opencv_threads=cv2.getNumThreads(),
                      input_frames={s:sum(slot == s for _,slot,_ in arrivals) for s in cams},
                      processed_bundles=len(completed), selected_frames=len(selected),
                      unselected_frames=len(arrivals)-len(selected),
                      completed_after_last_input=sum(stop > last_input_ns for _,stop in completed),
                      drain_s=drain_s, predecoded=predecode,
                      arrival_lag_p50_p95_ms=np.percentile(arrival_lag_ms, [50,95]).round(2).tolist(),
                      compute_p50_p95_ms=compute_percentiles[:2],
                      compute_p99_ms=compute_percentiles[2] if compute_percentiles else None,
                      full_pose_hz=round((report['primary']+report['assist'])/report['duration_s'], 2),
                      forced_gap_ms=250 if gap_start else 0,
                      assist_during_gap=sum(r['source']=='assist' and gap_s <= r['t'] < gap_s+.25 for r in rows),
                      primary_after_gap=bool(gap_start and any(r['source']=='primary' and r['t'] >= gap_s+.25 for r in rows)))
        return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--start', required=True, type=float)
    parser.add_argument('--end', required=True, type=float)
    parser.add_argument('--natural', action='store_true', help='Use original arrivals without injecting a primary gap')
    parser.add_argument('--drain-seconds', type=float, default=0., help='Keep processing after the last arrival')
    parser.add_argument('--predecode', action='store_true', help='Buffer a short interval in RAM before pacing')
    parser.add_argument('--opencv-threads', type=int, default=2, help='OpenCV thread budget in the main process')
    args = parser.parse_args()
    cv2.setNumThreads(args.opencv_threads)
    print(json.dumps(rehearse(args.folder, args.start, args.end, natural=args.natural,
                              drain_s=args.drain_seconds, predecode=args.predecode), ensure_ascii=False, indent=2))
