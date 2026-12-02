import unittest

import cv2
import numpy as np

from rig.rotation_angles import RotationReadout, camera1_motion_rpy, camera1_rotation_vector, relative_rpy


def matrix(angles):
    x,y,z = [cv2.Rodrigues(axis*a)[0] for axis,a in zip(np.eye(3), np.deg2rad(angles))]
    return z @ y @ x


class RotationAngleTests(unittest.TestCase):
    def test_external_x_after_vertical_pitch_uses_fixed_camera_axes(self):
        for pitch in (-90, -89.99, 90):
            start = matrix([0., pitch, 0.]) @ matrix([23., -37., 16.])
            for angle in (-40, 0, 24.7, 130):
                current = matrix([angle, 0., 0.]) @ start
                np.testing.assert_allclose(camera1_rotation_vector(start, current),
                                           [angle, 0., 0.], atol=1e-7)

    def test_near_pole_crossing_old_yaw_threshold_keeps_display_continuous(self):
        display = RotationReadout()
        display.update([0., 0., 0.])
        shown = np.array([display.update([a, -86., -a]) for a in range(106)])
        self.assertLess(np.abs(np.diff(shown[:, 0])).max(), 1.01)

    def test_tilted_start_keeps_all_three_motion_axes_in_cam01(self):
        initial = matrix([28., -35., 44.])
        for delta in ([36,0,0], [0,-31,0], [0,0,52], [14,-26,18]):
            current = matrix(delta) @ initial
            np.testing.assert_allclose(camera1_motion_rpy(initial, current), delta, atol=1e-9)
            np.testing.assert_allclose(camera1_motion_rpy(current, current), 0., atol=1e-9)

    def test_pitch_crosses_and_returns_through_both_poles(self):
        for sign in (-1, 1):
            previous = None
            display = RotationReadout()
            for p in (0,72,85,89.999,90,90.001,93,102,91,90,89,75,0):
                truth = [12, sign*p, -17]
                previous = relative_rpy(matrix(truth), previous)
                np.testing.assert_allclose(previous, truth, atol=1e-6)
                np.testing.assert_allclose(display.update(previous), truth, atol=1e-6)

    def test_display_limits_orientation_error_and_preserves_missing_values(self):
        display = RotationReadout()
        for sign in (-1,1):
            for p in (0,70,84,87,89.9,90,91,94,110):
                for roll,yaw in [(4,-3),(42,sign*39),(-28,sign*-32)]:
                    true = matrix([roll,sign*p,yaw])
                    raw = cv2.RQDecomp3x3(true)[0] if p != 90 else [roll,sign*p,yaw]
                    shown = display.update(raw)
                    relative = matrix(shown).T @ true
                    error = np.rad2deg(np.arccos(np.clip((np.trace(relative)-1)/2,-1,1)))
                    self.assertLessEqual(error, 2.00001)
        self.assertIsNone(display.update(None))
        self.assertTrue(np.isnan(display.series([[np.nan, 0, 0]])).all())
