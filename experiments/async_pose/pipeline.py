"""Single-camera event ingress. Only initialization may use a stationary camera pair."""
from itertools import combinations

import cv2
import numpy as np

from pose.fusion import Pose
from rig.box_motion import TrackingGap
from rig.frame_motion import FrameMotion

from .fusion import Fusion
from .tracker import CameraTracker


class AsyncPose:
    def __init__(self, rig, window_ms=80, anchors=None):
        self.reference = FrameMotion(rig)
        self.cameras = {s: CameraTracker(rig, s, self.reference)
                        for s in range(1, len(self.reference.detector.cameras)+1)}
        self.fusion = Fusion({s:c.camera.center for s,c in self.cameras.items()}, window_ms)
        self.pending = {}
        self.initialized = set()
        self.seed = None
        self.seed_slots = ()
        self.anchors = anchors
        if anchors is not None and (len(anchors) < 2 or not set(anchors) <= self.cameras.keys()):
            raise ValueError('provide independent image anchors for at least two calibrated slots')

    def labeled_pose(self, slot, anchor):
        camera = self.cameras[slot]
        cam = camera.camera
        vertices = np.asarray(anchor['vertices'])
        pixels = np.asarray(anchor['pixels'], dtype=float)
        if (vertices.ndim != 1 or vertices.dtype.kind not in 'iu' or len(vertices) < 6
                or len(np.unique(vertices)) != len(vertices) or min(vertices) < 0 or max(vertices) >= 8
                or pixels.shape != (len(vertices), 2) or not np.isfinite(pixels).all()):
            raise ValueError(f'invalid labelled corners for CAM {slot}')
        xyz = camera.detector.vertices[vertices]
        if np.linalg.matrix_rank(xyz - xyz.mean(axis=0)) < 3:
            raise ValueError('labelled corners must span three dimensions')
        dist = camera.detector.geometry.dist[0]
        ok, rotation, translation = cv2.solvePnP(xyz, pixels, cam.intrinsic, dist, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            raise ValueError(f'labelled PnP failed on CAM {slot}')
        r = cv2.Rodrigues(rotation)[0]
        projected = cv2.projectPoints(xyz, rotation, translation, cam.intrinsic, dist)[0].reshape(-1, 2)
        if np.min((xyz @ r.T + translation.ravel())[:,2]) <= 0 or np.max(np.linalg.norm(projected-pixels, axis=1)) > 5:
            raise ValueError(f'labelled corners fail reprojection on CAM {slot}')
        return Pose(cam.rotation.T @ r, cam.center + cam.rotation.T @ translation.ravel())

    def initialize(self, slot, index, frame, stamp):
        if self.anchors is not None:
            anchor = self.anchors.get(slot)
            if anchor is not None and index == anchor['frame']:
                pose = self.labeled_pose(slot, anchor)
                if not self.cameras[slot].initialize(pose, frame, stamp, verify=True):
                    raise ValueError(f'labelled reference fails current-image verification on CAM {slot}')
                self.initialized.add(slot)
            return
        if self.seed is not None:
            pose, reference_stamp = self.seed
            if 0 <= stamp-reference_stamp <= 60_000_000:
                if self.cameras[slot].initialize(pose, frame, stamp, verify=True):
                    self.initialized.add(slot)
            return
        self.pending[slot] = (stamp, frame)
        for a,b in combinations(sorted(self.pending), 2):
            if slot not in (a,b) or abs(self.pending[a][0]-self.pending[b][0]) > 60_000_000:
                continue
            frames = [self.pending[s][1] if s in (a,b) else None for s in self.cameras]
            stamps = {s:self.pending[s][0] for s in (a,b)}
            try:
                self.reference.measure(frames, stamps)
            except TrackingGap:
                continue
            pose = self.reference.last
            self.seed = (pose, stamp)
            self.seed_slots = (a,b)
            for s,(t,image) in self.pending.items():
                if stamp-t <= 60_000_000 and self.cameras[s].initialize(pose, image, t, verify=s not in (a,b)):
                    self.initialized.add(s)
            self.pending.clear()
            return

    def observe(self, slot, index, frame, stamp):
        if slot not in self.initialized:
            self.initialize(slot, index, frame, stamp)
            return None
        estimate = self.cameras[slot].update(frame, stamp)
        self.fusion.observe(slot, stamp, estimate)
        return estimate
