"""Measure Studio on recorded camera arrivals, optionally inserting a controlled primary gap."""
import argparse
from collections import deque
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import threading
import time
from unittest.mock import patch

import cv2

from capture.camera_core import Recording
from capture.live_board import tracking_view_sets
from rig.common import load_json, write_json
from studio.motion_library import MotionLibrary
from studio.stereo import StereoSession
from tools.inspect_assisted_take import summarize
from tools.motion_results import timestamps


class ReplayCamera:
    def __init__(self, camera):
        self.device, self.actual = camera['device'], camera['actual']
        self.frames = deque(maxlen=6)
        self.lock = threading.Lock()

    def recent_frames(self):
        with self.lock:
            return tuple(self.frames)

    def snapshot(self):
        with self.lock:
            if not self.frames:
                return None, 0, 0, 0., '대기', ''
            stamp, seq, _, image = self.frames[-1]
            return image, seq, stamp, 0., '연결됨', ''


def rehearse(folder, start, end, *, natural=False):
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
        if not natural:
            stack.enter_context(patch('studio.stereo.tracking_view_sets', select))
        session = StereoSession(workers, root)
        rec = Recording(root/'recordings', cams, 30)
        rec.begin()
        origin = time.perf_counter_ns()
        try:
            for offset,s,i in arrivals:
                ok, frame = streams[s].read()
                if not ok:
                    raise ValueError(f'CAM {s} frame {i} unavailable')
                stamp = origin+offset
                time.sleep(max(0, (stamp-time.perf_counter_ns())/1e9))
                wall = time.time_ns()
                with workers[s].lock:
                    workers[s].frames.append((stamp,i,wall,frame))
                rec.push(s,i,stamp,wall,frame)
                if session.phase == 'ready':
                    session.start_automatic()
                    session.attach_take(rec)
                if not natural and not gap_start and session.assist and session.assist.status()['agreements'] >= 2:
                    gap_start = time.perf_counter_ns()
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
        report.update(input=folder.name, interval=[start,end],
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
    args = parser.parse_args()
    cv2.setNumThreads(2)
    print(json.dumps(rehearse(args.folder, args.start, args.end, natural=args.natural), ensure_ascii=False, indent=2))
