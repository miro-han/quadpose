"""Recorded camera arrivals and the live worker snapshot interface."""
from collections import deque
import csv
from threading import Lock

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
