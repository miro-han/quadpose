import unittest

import cv2
import numpy as np

from rig.rotation_angles import RotationReadout, camera1_motion_rpy, camera1_rotation_vector, relative_rpy
from rig.take_coordinates import QUAT_FIELDS, RPY_FIELDS, camera_quaternion, relative_angles, take_coordinates


def matrix(angles):
    x,y,z = [cv2.Rodrigues(axis*a)[0] for axis,a in zip(np.eye(3), np.deg2rad(angles))]
    return z @ y @ x


class RotationAngleTests(unittest.TestCase):
    def test_quaternions_reconstruct_both_frames_with_a_tilted_start(self):
        start = matrix([28,-35,44])
        q0 = camera_quaternion(start)
        for pitch in (-90,-89.999,16,89.999,90):
            for offset in (matrix([37,pitch,-55]), matrix([180,0,0])):
                for current in (offset @ start, start @ offset):
                    # The sign of the quaternion is arbitrary, including at half turns.
                    fixed, body = relative_angles(q0, -camera_quaternion(current))
                    np.testing.assert_allclose(matrix(fixed) @ start, current, atol=1e-9)
                    np.testing.assert_allclose(start @ matrix(body[::-1]), current, atol=1e-9)
        fixed, _ = relative_angles(q0, camera_quaternion(matrix([25,0,0]) @ start))
        _, body = relative_angles(q0, camera_quaternion(start @ matrix([15,-22,40])))
        np.testing.assert_allclose(fixed, [25,0,0], atol=1e-9)
        np.testing.assert_allclose(body, [40,-22,15], atol=1e-9)

    def test_recording_origins_gaps_and_legacy_basis(self):
        start = matrix([18,27,-35])
        current = start @ matrix([10,-20,35])
        q = np.array([[np.nan]*4, camera_quaternion(start), [np.nan]*4, -camera_quaternion(current)])
        location = np.array([[50,12,8],[72,15,7],[np.nan]*3,[70,10,9]])
        table = np.rec.fromarrays([*location.T,*q.T], names=('delta_x_mm','delta_y_mm','delta_z_mm',*QUAT_FIELDS))
        delta, fixed, body = take_coordinates(table)
        np.testing.assert_allclose(delta[[0,1,3]], [[0,0,0],[-1,22,3],[1,20,-2]])
        self.assertTrue(np.isnan(delta[2]).all())
        for series in (fixed,body):
            self.assertTrue(np.isnan(series[[0,2]]).all())
            np.testing.assert_allclose(series[1], 0, atol=1e-10)
        optical_to_frd = np.array([[0,0,1],[1,0,0],[0,1,0]])
        np.testing.assert_allclose(matrix(body[3,::-1]), optical_to_frd @ start.T @ current @ optical_to_frd.T, atol=1e-10)
        # Historical files recorded rotations relative to a separate tracking reference.
        reference = matrix([5,-12,33])
        for camera_axes in (False,True):
            measured = [r @ reference.T if camera_axes else reference.T @ r for r in (start,current)]
            rpy = np.array([relative_rpy(r,None) for r in measured])
            legacy = np.rec.fromarrays([*rpy.T,*([np.ones(2)] if camera_axes else [])],
                                       names=(*RPY_FIELDS,*(['rotation_frame_slot'] if camera_axes else [])))
            _, archived_fixed, archived_body = take_coordinates(legacy, reference)
            np.testing.assert_allclose(archived_fixed[1], fixed[3], atol=1e-9)
            np.testing.assert_allclose(archived_body[1], body[3], atol=1e-9)
            _, limited_fixed, limited_body = take_coordinates(legacy)
            self.assertTrue(np.isnan(limited_body if camera_axes else limited_fixed).all())
            np.testing.assert_allclose((limited_fixed if camera_axes else limited_body)[1],
                                       (fixed if camera_axes else body)[3], atol=1e-9)

    def test_optical_directions_and_compound_rotation_in_aircraft_axes(self):
        # Columns of C are optical right, down and forward expressed in FRD.
        C = np.array([[0,0,1],[1,0,0],[0,1,0]])
        start = matrix([-32,15,57])
        for fixed_rpy in ([30,0,0],[0,-25,0],[0,0,40],[27,32,-48],[73,90,14]):
            current = C.T @ matrix(fixed_rpy) @ C @ start
            quats = np.array([camera_quaternion(start), -camera_quaternion(current)])
            for step, expected in [([0,0,60],[60,0,0]), ([19,0,0],[0,19,0]), ([0,24,0],[0,0,24])]:
                positions = np.array([[0,0,0],step])
                table = np.rec.fromarrays([*positions.T,*quats.T],
                                          names=('delta_x_mm','delta_y_mm','delta_z_mm',*QUAT_FIELDS))
                delta, fixed, body = take_coordinates(table)
                np.testing.assert_allclose(delta[1], expected)
                np.testing.assert_allclose(matrix(fixed[1]), matrix(fixed_rpy), atol=1e-9)
                np.testing.assert_allclose(matrix(body[1,::-1]), C @ start.T @ current @ C.T, atol=1e-9)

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
