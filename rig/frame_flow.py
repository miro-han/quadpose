"""Track labelled cuboid pixels on each camera's own receive clock."""
from collections import deque
from dataclasses import dataclass
import threading

import cv2
import numpy as np

from rig.frame_detector import SCALE


MAX_FLOW_GAP_NS = 650_000_000
MAX_UNVERIFIED_FLOW_NS = 1_200_000_000
# Older tracks can propose a face for multi-view material-point verification.
MAX_RECOVERY_FLOW_NS = 3_000_000_000


def tracking_gray(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)


@dataclass
class CornerTracks:
    local: np.ndarray
    points: np.ndarray
    surface: np.ndarray
    image: np.ndarray
    stamp: int
    measured: int

    def advance(self, image, stamp, *, max_age=MAX_UNVERIFIED_FLOW_NS):
        if stamp == self.stamp:
            return self
        if (not 0 < stamp-self.stamp <= MAX_FLOW_GAP_NS or stamp-self.measured > max_age or
                image.shape != self.image.shape):
            return None
        points, ok, _ = cv2.calcOpticalFlowPyrLK(self.image, image, self.points, None)
        if points is None or ok is None:
            return None
        back, returned, _ = cv2.calcOpticalFlowPyrLK(image, self.image, points, None)
        if back is None or returned is None:
            return None
        good = ok.ravel().astype(bool) & returned.ravel().astype(bool)
        good &= np.linalg.norm(back-self.points, axis=1) < 1.5
        good &= np.all((points >= 0) & (points < image.shape[::-1]), axis=1)
        if good.sum() < 3 or cv2.contourArea(cv2.convexHull(points[good])) < 35:
            return None
        return CornerTracks(self.local[good], points[good], self.surface[good], image, stamp, self.measured)

    def advance_through(self, image, stamp, history):
        if stamp < self.stamp:
            return self
        track = self
        for received, _, _, frame in history:
            if track.stamp < received < stamp:
                advanced = track.advance(tracking_gray(frame), received)
                if advanced is not None:
                    track = advanced
        return track.advance(image, stamp)


class CameraFlow:
    """Exact-time snapshots. A late 3D seed invalidates its descendants only."""
    def __init__(self):
        self.lock = threading.Lock()
        # At HD/30 Hz this holds about one second of small grayscale images.
        self.frames = deque(maxlen=32)
        self.tracks = deque(maxlen=32)
        self.current = None
        self.processed = 0
        self.seed_stamp = 0

    def reset(self):
        with self.lock:
            self.frames.clear()
            self.tracks.clear()
            self.current = None
            self.processed = self.seed_stamp = 0

    def seed(self, track):
        with self.lock:
            if track.stamp < self.seed_stamp:
                return
            if (self.current is not None and self.current.stamp > track.stamp and self.frames
                    and self.frames[0][0]-track.stamp > MAX_FLOW_GAP_NS):
                # The first retained image cannot connect this old seed. Keep the live chain.
                return
            self.seed_stamp = self.processed = track.stamp
            self.current = track
            while self.tracks and self.tracks[-1].stamp >= track.stamp:
                self.tracks.pop()
            self.tracks.append(track)

    def _advance(self, stamp):
        if self.current is None:
            self.processed = stamp
            return
        for received, image in self.frames:
            if self.processed < received <= stamp:
                self.processed = received
                if (received-self.current.stamp > MAX_FLOW_GAP_NS or
                        received-self.current.measured > MAX_RECOVERY_FLOW_NS):
                    self.current = None
                    break
                track = self.current.advance(image, received, max_age=MAX_RECOVERY_FLOW_NS)
                if track is not None:
                    self.current = track
                    self.tracks.append(track)
        self.processed = stamp

    def observe(self, stamp, frame):
        with self.lock:
            if self.frames and stamp <= self.frames[-1][0]:
                return
            self.frames.append((stamp, tracking_gray(frame)))
            if stamp > self.processed:
                self._advance(stamp)

    def at(self, stamp, gray, history):
        # A bundle can reach the backend just before its camera worker wakes.
        with self.lock:
            last = self.frames[-1][0] if self.frames else 0
            if stamp > last:
                for received, _, _, frame in history:
                    if last < received < stamp:
                        self.frames.append((received, tracking_gray(frame)))
                self.frames.append((stamp, gray))
            if stamp > self.processed:
                self._advance(stamp)
            return next((t for t in reversed(self.tracks) if t.stamp == stamp), None)


class CameraFlowStream:
    """Owns per-camera consumers. Capture and recording never wait for LK or a pose."""
    def __init__(self, workers):
        self.cameras = {slot-1: CameraFlow() for slot in workers}
        self.stopped = threading.Event()
        self.threads = [threading.Thread(target=self._run, args=(self.cameras[slot-1], worker),
                                         name=f'camera-{slot}-flow', daemon=True)
                        for slot, worker in workers.items()]
        for thread in self.threads:
            thread.start()

    def _run(self, flow, worker):
        last = 0
        while not self.stopped.is_set():
            for stamp, _, _, frame in worker.recent_frames():
                if stamp > last:
                    flow.observe(stamp, frame)
                    last = stamp
            self.stopped.wait(.005)

    def close(self):
        self.stopped.set()
        for thread in self.threads:
            thread.join()
