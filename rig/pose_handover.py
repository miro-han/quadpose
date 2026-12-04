"""Authorize a short handover between two independently labelled CAM 01 poses."""
from collections import deque

import numpy as np

from rig.async_pose.fusion import Result, angle
from pose.fusion import Pose
from rig.frame_motion import SYMMETRIES


class PoseHandover:
    def __init__(self, max_age_ns=80_000_000, align_symmetry=False, compare_window_ns=None):
        self.max_age_ns = max_age_ns
        self.align_symmetry = align_symmetry
        self.compare_window_ns = (42_000_000 if align_symmetry else 25_000_000) if compare_window_ns is None else compare_window_ns
        self.symmetry = None
        self.last_pair = -1
        self.last_agreement = None
        self.agreements = self.disagreements = 0
        self.primary = deque(maxlen=24)
        self.fusion = deque(maxlen=24)

    def _aligned_fusion(self, fusion):
        if self.symmetry is None:
            return fusion
        return Result(fusion.stamp, Pose(fusion.pose.rotation @ self.symmetry, fusion.pose.translation), fusion.slots)

    def compare(self, primary, fusion):
        stamp = min(primary.stamp, fusion.stamp)
        dt_ns = abs(primary.stamp - fusion.stamp)
        if dt_ns > self.compare_window_ns or stamp < self.last_pair:
            return
        pos_tol = .008 if (self.align_symmetry and dt_ns > 25_000_000) else .005
        ang_tol = 7.0 if (self.align_symmetry and dt_ns > 25_000_000) else 5.0
        pos_ok = np.linalg.norm(primary.pose.translation - fusion.pose.translation) <= pos_tol
        if self.align_symmetry and pos_ok and self.symmetry is None:
            for sym, _ in SYMMETRIES:
                if angle(primary.pose.rotation, fusion.pose.rotation @ sym) <= ang_tol:
                    self.symmetry = sym
                    break
        aligned_rot = fusion.pose.rotation if self.symmetry is None else fusion.pose.rotation @ self.symmetry
        agreed = pos_ok and angle(primary.pose.rotation, aligned_rot) <= ang_tol
        if stamp == self.last_pair:
            # A new contradictory sample can share the same older endpoint as the
            # previous match. Re-arm only when both clocks have moved forward.
            if not agreed and self.last_agreement is not None:
                self.last_agreement = None
                self.disagreements += 1
            return
        self.last_pair = stamp
        if agreed:
            self.last_agreement = stamp
            self.agreements += 1
        else:
            self.last_agreement = None
            self.disagreements += 1

    def observe(self, sample, *, primary):
        own, other = (self.primary, self.fusion) if primary else (self.fusion, self.primary)
        own.append(sample)
        if other:
            near = min(other, key=lambda item: abs(item.stamp-sample.stamp))
            pair = (sample, near) if primary else (near, sample)
            self.compare(*pair)

    def allows(self, sample, now, last_published):
        return (len(set(sample.slots)) >= 2 and sample.stamp > last_published and
                0 <= now-sample.stamp <= self.max_age_ns and self.last_agreement is not None and
                0 <= sample.stamp-self.last_agreement <= 500_000_000)

    def candidate(self, sample, now, last_published):
        if sample is not None and self.allows(sample, now, last_published):
            return self._aligned_fusion(sample)
        return None
