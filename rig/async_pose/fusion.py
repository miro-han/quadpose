"""Causal fixed-lag fusion of independent, physically labelled cuboid poses."""
from collections import deque
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from pose.fusion import Pose


@dataclass
class Estimate:
    stamp: int
    pose: Pose
    weight: float
    method: str


@dataclass
class Result:
    stamp: int
    pose: Pose
    slots: tuple


def angle(a, b):
    return np.degrees(np.arccos(np.clip((np.trace(a.T @ b)-1)/2, -1, 1)))


class Fusion:
    def __init__(self, centers, window_ms=80):
        if not np.isfinite(window_ms) or window_ms <= 0:
            raise ValueError('window_ms must be positive')
        self.centers = centers
        self.window = int(window_ms*1e6)
        self.history = {s:deque() for s in centers}
        self.last_seen = {}
        self.last_output = -1

    def observe(self, slot, stamp, estimate):
        if stamp <= self.last_seen.get(slot, -1):
            return
        if estimate is not None and (estimate.stamp != stamp or not 0 < estimate.weight <= 1):
            raise ValueError('invalid camera estimate')
        self.last_seen[slot] = stamp
        history = self.history[slot]
        if estimate is None:
            history.clear()
            return
        history.append(estimate)
        while history and stamp-history[0].stamp > 2*self.window:
            history.popleft()

    def at(self, slot, target):
        before = None
        for sample in self.history[slot]:
            if sample.stamp == target:
                return sample
            if sample.stamp > target:
                if before is None or sample.stamp-before.stamp > self.window:
                    return None
                a, b = before.pose, sample.pose
                if angle(a.rotation,b.rotation) > 45:
                    return None
                fraction = (target-before.stamp)/(sample.stamp-before.stamp)
                step = cv2.Rodrigues(a.rotation.T @ b.rotation)[0]*fraction
                pose = Pose(a.rotation @ cv2.Rodrigues(step)[0],
                            (1-fraction)*a.translation + fraction*b.translation)
                return Estimate(target, pose, min(before.weight,sample.weight), 'interpolated')
            before = sample
        return None

    def compatible(self, a, b, estimates):
        left, right = estimates[a].pose, estimates[b].pose
        if np.linalg.norm(left.translation-right.translation) > .030 or angle(left.rotation,right.rotation) > 20:
            return False
        center = (left.translation+right.translation)/2
        rays = np.array([center-self.centers[s] for s in (a,b)])
        rays /= np.maximum(1e-9,np.linalg.norm(rays,axis=1,keepdims=True))
        return np.linalg.norm(np.cross(*rays)) >= np.sin(np.deg2rad(5))

    def combine(self, target, slots, estimates):
        normal, rhs, rotations = np.zeros((3,3)), np.zeros(3), np.zeros((3,3))
        for s in slots:
            m = estimates[s]
            ray = m.pose.translation-self.centers[s]
            ray = ray / np.linalg.norm(ray)
            # A monocular estimate constrains transverse position more strongly than range.
            info = m.weight*(np.eye(3)-.9*np.outer(ray,ray))
            normal += info
            rhs += info @ m.pose.translation
            rotations += m.weight*m.pose.rotation
        u, _, vt = np.linalg.svd(rotations)
        u[:,-1] *= np.linalg.det(u @ vt)
        return Result(target, Pose(u @ vt,np.linalg.solve(normal,rhs)), slots)

    def poll(self, now):
        if any(t > now for t in self.last_seen.values()):
            raise ValueError('poll must use the current reception clock')
        targets = sorted({m.stamp for h in self.history.values() for m in h
                          if m.stamp > self.last_output and 0 <= now-m.stamp <= self.window}, reverse=True)
        for t in targets:
            estimates = {s:v for s in self.history if (v := self.at(s,t)) is not None}
            edges = {p for p in combinations(sorted(estimates),2) if self.compatible(*p,estimates)}
            if not edges:
                continue
            slots = tuple(sorted(estimates))
            if not all(p in edges for p in combinations(slots,2)):
                # Two inconsistent pairs sharing a camera cannot identify the outlier.
                if len(edges) != 1:
                    continue
                slots = next(iter(edges))
            self.last_output = t
            return self.combine(t,slots,estimates)
        return None

    def brackets(self, result):
        """Source observations for the just-polled fixed-lag estimate."""
        return {s: (max(e.stamp for e in self.history[s] if e.stamp <= result.stamp),
                    min(e.stamp for e in self.history[s] if e.stamp >= result.stamp))
                for s in result.slots}
