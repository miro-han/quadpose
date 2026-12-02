"""Authorize a short handover between two independently labelled CAM 01 poses."""
from collections import deque

import numpy as np

from experiments.async_pose.fusion import angle


class PoseHandover:
    def __init__(self):
        self.last_pair = -1
        self.last_agreement = None
        self.agreements = self.disagreements = 0
        self.primary = deque(maxlen=24)
        self.fusion = deque(maxlen=24)

    def compare(self, primary, fusion):
        stamp = min(primary.stamp, fusion.stamp)
        if abs(primary.stamp - fusion.stamp) > 25_000_000 or stamp < self.last_pair:
            return
        agreed = (np.linalg.norm(primary.pose.translation - fusion.pose.translation) <= .005 and
                  angle(primary.pose.rotation, fusion.pose.rotation) <= 5)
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
                0 <= now-sample.stamp <= 80_000_000 and self.last_agreement is not None and
                0 <= sample.stamp-self.last_agreement <= 500_000_000)
