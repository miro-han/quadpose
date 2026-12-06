import unittest

import cv2
import numpy as np

from rig.rotation_angles import rpy_matrix
from rig.rotation_history import RotationHistory, recorded_rotation, shortest_vector
from rig.take_coordinates import QUAT_FIELDS, camera_quaternion, frd_attitude, recorded_quaternions


class RotationHistoryTests(unittest.TestCase):
    def analyze(self, matrices, *, alternate_sign=False):
        history = RotationHistory()
        return [history.update(camera_quaternion(matrix) * (-1 if alternate_sign and i % 2 else 1), i * 30_000_000)
                for i, matrix in enumerate(matrices)]

    def assert_reconstructs(self, rows, matrices):
        for row, current in zip(rows, matrices):
            relative = current @ matrices[0].T
            error = shortest_vector(camera_quaternion(rpy_matrix(row.euler) @ relative.T))
            self.assertLess(np.rad2deg(np.linalg.norm(error)), 1e-8)

    def test_stationary_tilted_reference(self):
        rows = self.analyze([rpy_matrix([35, -70, 22])] * 4)
        for row in rows:
            np.testing.assert_allclose([*row.accumulated, *row.euler, *row.geodesic, row.travel_deg], 0, atol=1e-10)
            self.assertEqual(row.rotation_segment, 1)

    def test_signed_axis_turns_cross_poles_half_turns_and_three_revolutions(self):
        for direction in (1, -1):
            for axis in np.eye(3):
                for end in (360, 720, 1080):
                    with self.subTest(axis=axis, direction=direction, end=end):
                        angles = np.arange(0, end + 1, 10) * direction
                        matrices = [rpy_matrix(axis * angle) for angle in angles]
                        rows = self.analyze(matrices, alternate_sign=True)
                        for key in ('accumulated', 'euler'):
                            np.testing.assert_allclose([getattr(row, key) for row in rows],
                                                       angles[:, None] * axis, atol=1e-9)
                        self.assertAlmostEqual(rows[-1].travel_deg, end)
                        self.assertAlmostEqual(rows[18].geodesic[0], 180)
                        self.assertEqual(rows[9].euler_singular, bool(axis[1]))
                        self.assert_reconstructs(rows, matrices)

    def test_reversal_has_path_length_but_zero_net_motion(self):
        rows = self.analyze([rpy_matrix([angle, 0, 0]) for angle in (0, -20, -40, -20, 0, 20, 0)])
        np.testing.assert_allclose(rows[-1].accumulated, [0, 0, 0], atol=1e-9)
        self.assertAlmostEqual(rows[-1].travel_deg, 120)
        self.assertAlmostEqual(rows[-1].geodesic[0], 0)

    def test_spatial_rotation_order_and_exact_euler_reconstruction(self):
        start = rpy_matrix([32, -28, 44])
        x, y = rpy_matrix([30, 0, 0]), rpy_matrix([0, 30, 0])
        first = [start, x @ start, y @ x @ start]
        second = [start, y @ start, x @ y @ start]
        a, b = self.analyze(first), self.analyze(second)
        np.testing.assert_allclose(a[-1].accumulated, [30, 30, 0], atol=1e-9)
        np.testing.assert_allclose(a[-1].accumulated, b[-1].accumulated, atol=1e-9)
        self.assertFalse(np.allclose(a[-1].euler, b[-1].euler))
        self.assert_reconstructs(a, first)
        self.assert_reconstructs(b, second)
        pitches = [0, 30, 60, 89.9999, 90, 90.0001, 120]
        compound = [start, *(rpy_matrix([12, pitch, -18]) @ start for pitch in pitches)]
        self.assert_reconstructs(self.analyze(compound), compound)

    def test_missing_samples_jump_and_half_turn_split_history(self):
        history = RotationHistory()
        q = lambda x: camera_quaternion(rpy_matrix([x, 0, 0]))
        history.update(q(0), 0)
        self.assertAlmostEqual(history.update(q(40), 650_000_000).accumulated[0], 40)
        self.assertIsNone(history.update(None, 660_000_000))
        for value, stamp, reason, segment in [(55, 670_000_000, 'missing', 2),
                                               (65, 1_321_000_000, 'time', 3),
                                               (245, 1_350_000_000, 'step', 4),
                                               (250, 1_350_000_000, 'time', 5)]:
            row = history.update(q(value), stamp)
            self.assertEqual((row.rotation_break, row.rotation_segment), (reason, segment))
            self.assertEqual(row.accumulated, [0, 0, 0])
            self.assertEqual(row.travel_deg, 0)
            self.assertAlmostEqual(row.geodesic[0], min(value, 360 - value))
        self.assertIsNone(history.update([np.nan, 0, 0, 0], 1_400_000_000))

    def test_frd_axes_rotate_optical_right_down_forward_to_y_z_x(self):
        for optical_axis, frd_axis in zip(np.eye(3), np.eye(3)[[1, 2, 0]]):
            history = RotationHistory()
            history.update([1, 0, 0, 0], 0)
            q = frd_attitude(camera_quaternion(cv2.Rodrigues(optical_axis * np.deg2rad(20))[0]))
            np.testing.assert_allclose(history.update(q, 50_000_000).accumulated, frd_axis * 20, atol=1e-9)

    def test_recording_legacy_frames_and_position_only(self):
        fields = ('time_s', 'roll_deg', 'pitch_deg', 'yaw_deg')
        values = [(0, 0, 0, 0), (.1, 0, 0, 20)]
        legacy = np.rec.fromrecords(values, names=fields)
        q, _ = recorded_quaternions(legacy)
        self.assertEqual(recorded_rotation(legacy, q), [None, None])
        q, _ = recorded_quaternions(legacy, rpy_matrix([0, 90, 0]))
        np.testing.assert_allclose(recorded_rotation(legacy, q)[-1].accumulated, [0, 20, 0], atol=1e-9)
        fixed = np.rec.fromrecords([(*row, 1) for row in values], names=(*fields, 'rotation_frame_slot'))
        self.assertAlmostEqual(recorded_rotation(fixed, recorded_quaternions(fixed)[0])[-1].accumulated[0], 20)
        absolute = np.rec.fromrecords([(i / 10, source, *camera_quaternion(rpy_matrix([0, 0, i * 20])))
                                       for i, source in enumerate([1, 3, 1, 1])],
                                      names=('time_s', 'pose_source', *QUAT_FIELDS))
        q, _ = recorded_quaternions(absolute)
        saved = q.copy()
        rows = recorded_rotation(absolute, q)
        self.assertIsNone(rows[1])
        self.assertEqual(rows[2].rotation_break, 'missing')
        self.assertAlmostEqual(rows[3].accumulated[0], 20)
        self.assertEqual(rows, recorded_rotation(absolute, q))
        np.testing.assert_array_equal(q, saved)

    def test_offline_interpolation_is_stored_but_never_integrated(self):
        table = np.rec.fromrecords([(i / 10, 2, mask, *camera_quaternion(rpy_matrix([0, 0, i * 20])))
                                    for i, mask in enumerate([3, 0, 3])],
                                   names=('time_s', 'pose_source', 'used_camera_mask', *QUAT_FIELDS))
        q, optical = recorded_quaternions(table)
        self.assertTrue(np.isfinite(optical[1]).all())
        first, interpolated, next_measured = recorded_rotation(table, q)
        self.assertIsNone(interpolated)
        self.assertEqual(next_measured.rotation_segment, first.rotation_segment + 1)
        self.assertEqual(next_measured.accumulated, [0, 0, 0])

    def test_unmatched_camera_clock_ticks_observe_the_same_gap_limit(self):
        records = [
            (0, 3, *camera_quaternion(rpy_matrix([0, 0, 0]))),
            (.033, 0, *[np.nan] * 4),
            (.067, 3, *camera_quaternion(rpy_matrix([0, 0, 15]))),
            (.1, 0, *[np.nan] * 4),
            (.8, 3, *camera_quaternion(rpy_matrix([0, 0, 30]))),
        ]
        table = np.rec.fromrecords(records, names=('time_s', 'used_camera_mask', *QUAT_FIELDS))
        rows = recorded_rotation(table, recorded_quaternions(table)[0])
        self.assertIsNone(rows[1])
        self.assertAlmostEqual(rows[2].accumulated[0], 15)
        self.assertEqual(rows[4].rotation_break, 'time')
        self.assertEqual(rows[4].accumulated, [0, 0, 0])
        explicit = np.rec.fromrecords([(*record, int(i == 1)) for i, record in enumerate(records)],
                                      names=(*table.dtype.names, 'measurement_gap'))
        self.assertEqual(recorded_rotation(explicit, recorded_quaternions(explicit)[0])[2].rotation_break, 'missing')
