"""Exact ZYX Euler coordinates and the Studio readout near vertical pitch."""
from collections import deque

import cv2
import numpy as np


def wrap(angles):
    return (np.asarray(angles)+180) % 360 - 180


def nearest_rpy(angles, previous):
    first = np.asarray(angles)
    if previous is None:
        return tuple(wrap(first))
    second = [first[0]+180, 180-first[1], first[2]+180]
    best = min((first, second), key=lambda a: np.linalg.norm(wrap(np.subtract(a,previous))))
    return tuple(wrap(best))


def camera1_motion_rpy(reference, current, previous=None):
    """Rotation from the reference attitude to the current one, expressed in fixed CAM 01 axes."""
    return relative_rpy(current @ reference.T, previous)


def relative_rpy(rotation, previous):
    horizontal = np.hypot(rotation[0,0], rotation[1,0])
    pitch = np.arctan2(-rotation[2,0], horizontal)
    if horizontal < 1e-8:
        # At +90 only roll-yaw is observable. At -90 only roll+yaw is.
        yaw = 0. if previous is None else np.deg2rad(previous[2])
        roll = np.arctan2(-rotation[1,2], rotation[1,1]) + np.sign(pitch)*yaw
    else:
        yaw = np.arctan2(rotation[1,0], rotation[0,0])
        roll = np.arctan2(rotation[2,1], rotation[2,2])
    return nearest_rpy(np.rad2deg([roll,pitch,yaw]), previous)


class RotationReadout:
    def __init__(self):
        self.previous = None
        self.reference_yaw = None
        self.reliable_yaws = deque(maxlen=7)

    def update(self, angles):
        if angles is None or not np.isfinite(angles).all():
            return None
        exact = nearest_rpy(angles, self.previous)
        from_pole = abs(90-abs(exact[1]))
        if self.reference_yaw is None:
            self.reference_yaw = exact[2]
        if from_pole >= 12:
            self.reliable_yaws.append(exact[2])
            offsets = wrap(np.asarray(self.reliable_yaws)-self.reference_yaw)
            self.reference_yaw = wrap(self.reference_yaw+np.median(offsets))
        if self.previous is not None and from_pole < 8:
            # Reference the last well-conditioned yaw so pole jitter cannot
            # accumulate. Taper the 2-degree SO(3) tolerance to zero at 8°.
            if abs(wrap(exact[2]-self.reference_yaw)) > 90:
                exact = wrap([exact[0]+180,180-exact[1],exact[2]+180])
            roll, pitch, yaw = np.deg2rad(exact)
            tolerance = np.deg2rad(2 * min(1., (8-from_pole)/3))
            horizontal = max(abs(np.cos(pitch)), 1e-12)
            limit = np.arcsin(min(1., np.sin(tolerance)/horizontal))
            change = np.deg2rad(wrap(self.reference_yaw-exact[2]))
            shift = np.clip(change, -limit, limit)
            # Remove the selected yaw, then fit pitch to the first column and
            # roll to the remaining two columns of the measured rotation.
            rx = cv2.Rodrigues(np.array([roll,0.,0.]))[0]
            ry = cv2.Rodrigues(np.array([0.,pitch,0.]))[0]
            rz = cv2.Rodrigues(np.array([0.,0.,-shift]))[0]
            residual = rz @ ry @ rx
            fitted_pitch = np.arctan2(-residual[2,0], residual[0,0])
            residual = cv2.Rodrigues(np.array([0.,-fitted_pitch,0.]))[0] @ residual
            fitted_roll = np.arctan2(residual[2,1]-residual[1,2], residual[1,1]+residual[2,2])
            exact = tuple(wrap(np.rad2deg([fitted_roll,fitted_pitch,yaw+shift])))
        self.previous = exact
        return list(exact)

    def series(self, angles):
        result = np.full(np.shape(angles), np.nan)
        for i, sample in enumerate(angles):
            value = self.update(sample)
            if value is not None:
                result[i] = value
        return result
