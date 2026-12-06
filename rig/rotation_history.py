"""Display analysis of measured Hamilton quaternions in fixed CAM 01 FRD."""
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from rig.rotation_angles import relative_rpy, wrap
from rig.take_coordinates import CONJUGATE, columns, multiply
from rig.turn_counter import MAX_STEP_DEG, MAX_STEP_NS


POLE_TOLERANCE = 1e-12


def shortest_vector(q):
    """Principal SO(3) log in radians, insensitive to the sign of q."""
    if q[0] < 0:
        q = -q
    vector = q[1:]
    norm = np.linalg.norm(vector)
    return (2 * np.arctan2(norm, q[0]) / norm) * vector if norm else vector.copy()


@dataclass
class RotationSample:
    accumulated: list[float]
    euler: list[float]
    geodesic: list[float]
    travel_deg: float
    rotation_segment: int
    euler_singular: bool
    rotation_break: str | None

    def fields(self):
        return asdict(self)


class RotationHistory:
    """Integrate verified links; independently keep the first pose as the net reference."""

    def __init__(self):
        self.origin = None
        self.segment = 0
        self.interrupt()

    def interrupt(self):
        self.previous = self.stamp = self.euler = None
        self.accumulated = np.zeros(3)
        self.travel_deg = 0.

    def update(self, q, stamp):
        if q is None or not np.isfinite(q).all() or np.linalg.norm(q) <= 1e-12:
            self.interrupt()
            return None
        q = np.asarray(q) / np.linalg.norm(q)
        if self.origin is None:
            self.origin = q
        reason = None
        hint = None
        if self.previous is not None:
            step = shortest_vector(multiply(q, self.previous * CONJUGATE))
            length = float(np.rad2deg(np.linalg.norm(step)))
            if not 0 < stamp - self.stamp <= MAX_STEP_NS:
                reason = 'time'
            elif length > MAX_STEP_DEG + 1e-9:
                reason = 'step'
            if reason:
                self.interrupt()
            else:
                increment = np.rad2deg(step)
                self.accumulated += increment
                self.travel_deg += length
                # A fixed-axis increment is only a branch hint. Both candidate
                # Euler branches must still reconstruct the measured matrix.
                hint = self.euler + increment
        if self.previous is None:
            if self.segment and reason is None:
                reason = 'missing'
            self.segment += 1
        self.previous, self.stamp = q, stamp
        vector = shortest_vector(multiply(q, self.origin * CONJUGATE))
        matrix = cv2.Rodrigues(vector)[0]
        singular = bool(np.hypot(matrix[0, 0], matrix[1, 0]) < POLE_TOLERANCE)
        branch = np.asarray(relative_rpy(matrix, self.euler, pole_tolerance=POLE_TOLERANCE,
                                        branch_hint=None if singular else hint))
        self.euler = branch if self.euler is None else self.euler + wrap(branch - self.euler)
        return RotationSample(self.accumulated.tolist(), self.euler.tolist(),
                              [float(np.rad2deg(np.linalg.norm(vector)))], self.travel_deg,
                              self.segment, singular, reason)


def recorded_rotation(table, relative):
    """Analyze measured poses while retaining the original capture timeline."""
    history = RotationHistory()
    names = table.dtype.names
    measured = np.ones(len(table), dtype=bool)
    if 'pose_source' in names:
        measured &= table['pose_source'] != 3
    raw_tick = np.zeros(len(table), dtype=bool)
    if 'used_camera_mask' in names:
        measured &= table['used_camera_mask'] != 0
        # Recordings include CAM 01 clock ticks with no published observation.
        # A pose or declared source with an empty mask is an unsupported result
        # (for example Offline Mocap interpolation) and interrupts the history.
        raw_tick = ((table['used_camera_mask'] == 0)
                    & ~np.isfinite(relative).any(axis=1)
                    & ~np.isfinite(columns(table, ('delta_x_mm', 'pose_source'))).any(axis=1))
        if 'measurement_gap' in names:
            raw_tick &= table['measurement_gap'] != 1
    return [None if tick else history.update(q if supported else None, round(float(t) * 1e9))
            for t, q, supported, tick in zip(table['time_s'], relative, measured, raw_tick)]
