"""Measure current-frame tracking on synchronized original AVI frames, without editing a take."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from rig.box_motion import TrackingGap
from rig.common import load_json
from rig.frame_motion import FrameMotion
from rig.live_cuboid import table_heading
from tools.motion_results import timestamps


def replay(folder, start_s, end_s, every):
    rig = load_json(folder/'calibration.json')['rig']
    origin = load_json(folder/'session.json')['start_monotonic_ns']
    count = positions = rotations = matched = 0
    latency = []
    heading = None
    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=3))
        tracker = FrameMotion(rig, camera_pool=pool)
        slots = range(1, len(tracker.detector.cameras)+1)
        times = [timestamps(folder,s) for s in slots]
        indices = [int(t.searchsorted(origin+start_s*1e9)) for t in times]
        read = indices.copy()
        history = {s:deque(maxlen=5) for s in slots}
        cameras = []
        for slot, index in zip(slots, indices):
            cam = cv2.VideoCapture(str(folder/f'camera_{slot}.avi'))
            stack.callback(cam.release)
            if not cam.isOpened():
                raise OSError(f'Cannot open camera {slot} AVI')
            cam.set(cv2.CAP_PROP_POS_FRAMES, index)
            cameras.append(cam)
        while all(i < len(t) for i,t in zip(indices,times)):
            stamps = [t[i] for i,t in zip(indices,times)]
            if (stamps[0]-origin)/1e9 > end_s:
                break
            if max(stamps)-min(stamps) > 40_000_000:
                indices[np.argmin(stamps)] += 1
                continue
            if matched % every == 0:
                frames = []
                for i,cam in enumerate(cameras):
                    while read[i] <= indices[i]:
                        ok, frame = cam.read()
                        if not ok:
                            raise OSError(f'Cannot read camera {i+1}, frame {read[i]}')
                        history[i+1].append((times[i][read[i]],read[i],0,frame))
                        read[i] += 1
                    frames.append(history[i+1][-1][3])
                count += 1
                begin = perf_counter()
                try:
                    _, _, angles = tracker.measure(frames, dict(zip(slots,stamps)), history=history)
                    positions += 1
                    if angles is not None:
                        rotations += 1
                        heading = table_heading(tracker.rotation_origin.rotation, tracker.last.rotation)
                except TrackingGap:
                    pass
                latency.append((perf_counter()-begin)*1000)
            matched += 1
            indices = [i+1 for i in indices]
    if not count:
        raise ValueError('No synchronized frames in this interval')
    median, p95 = np.percentile(latency, [50,95])
    print(f'Synchronized {matched}, processed {count}, position {positions}, rotation {rotations}')
    print(f'Processing median {median:.1f} ms, p95 {p95:.1f} ms')
    if heading is not None:
        print(f'Last measured table heading {heading:.1f} deg')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--start', type=float, default=0.)
    parser.add_argument('--end', type=float, default=float('inf'))
    parser.add_argument('--every', type=int, default=1, help='Process every Nth synchronized set')
    args = parser.parse_args()
    if args.every < 1 or args.start < 0 or args.end < args.start:
        parser.error('Require every >= 1 and 0 <= start <= end')
    cv2.setNumThreads(2)
    replay(args.folder, args.start, args.end, args.every)
