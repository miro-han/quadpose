"""Recorded camera arrivals and the live worker snapshot interface."""
from collections import deque
from contextlib import ExitStack
import csv
from threading import Lock

import cv2
import numpy as np


class ReplayCamera:
    def __init__(self, camera):
        self.device, self.actual = camera['device'], camera['actual']
        self.frames = deque(maxlen=6)
        self.lock = Lock()

    def append(self, stamp, seq, wall, image):
        with self.lock:
            self.frames.append((stamp, seq, wall, image))

    def recent_frames(self):
        with self.lock:
            return tuple(self.frames)

    def snapshot(self):
        with self.lock:
            if not self.frames:
                return None, 0, 0, 0., '대기', ''
            stamp, seq, _, image = self.frames[-1]
            return image, seq, stamp, 0., '연결됨', ''


def timestamps(folder, slot):
    with (folder/f'camera_{slot}_timestamps.csv').open(encoding='utf8',newline='') as stream:
        return np.array([int(row['host_monotonic_ns']) for row in csv.DictReader(stream)],dtype=np.int64)


def with_progress(items, on_progress, stage):
    """Report completed work after the consumer finishes each item, including skipped observations."""
    if on_progress is None:
        yield from items
        return
    total = len(items)
    on_progress(stage, 0, total)
    for completed, item in enumerate(items, 1):
        yield item
        on_progress(stage, completed, total)


def replay_arrivals(folder, workers, times, stop_ns, *, on_progress=None):
    """Advance one recorded worker at a time, using the host reception clock."""
    arrivals = sorted((int(stamp), slot, idx) for slot, clock in times.items()
                      for idx, stamp in enumerate(clock) if stamp <= stop_ns)
    with ExitStack() as stack:
        caps = {}
        for slot in workers:
            caps[slot] = cv2.VideoCapture(str(folder / f'camera_{slot}.avi'))
            stack.callback(caps[slot].release)
        for stamp, slot, idx in with_progress(arrivals, on_progress, "영상 분석"):
            ok, image = caps[slot].read()
            if not ok:
                raise OSError(f'Cannot read camera {slot} frame {idx}')
            workers[slot].append(stamp, idx, 0, image)
            yield stamp, slot, idx, image
