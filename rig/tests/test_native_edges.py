import unittest
from importlib.util import find_spec
from unittest.mock import patch

import cv2
import numpy as np

from pose.fusion import Pose
from rig import native, silhouette_pose
from rig.frame_detector import FrameDetector, SCALE
from tools.evaluate_partial_observation import gradient, render, rig_config


@unittest.skipUnless(find_spec("rig.native._edge_kernels"), "Native extension is not built")
class NativeEdgeTests(unittest.TestCase):
    def setUp(self):
        # Exercise the compiled module even when the process selects Python.
        from rig.native._edge_kernels import edge_scan, fit_edge_pose

        self.scan = edge_scan
        self.fit = fit_edge_pose

    def compare(self, uv, normals, gx, gy, canny, scale):
        for subpixel in (False, True):
            with self.subTest(subpixel=subpixel), np.errstate(invalid="ignore", over="ignore"):
                args = uv, normals, gx, gy, canny, scale, subpixel
                expected, keep, support = silhouette_pose._edge_scan_python(*args)
                actual, actual_keep, actual_support = self.scan(*args)
                np.testing.assert_array_equal(actual_keep, keep)
                np.testing.assert_array_equal(actual_support, support)
                np.testing.assert_allclose(actual[keep], expected[keep], atol=1e-12, rtol=0)

    def test_tie_subpixel_and_clipped_neighbors(self):
        gx = np.zeros((16, 24), np.float32)
        gy = np.zeros_like(gx)
        canny = np.zeros(gx.shape, np.uint8)
        gx[:, [0, 5, 6, 7, 10, 17, 23]] = [8, 4, 10, 7, 11, 9, 8]
        canny[:, [0, 6, 10, 17, 23]] = 255
        uv = np.broadcast_to([[8., 4.], [-.5, 4.], [23.5, 4.], [np.nan, 4.], [8., -20.],
                              [8., 2.5], [8., 3.5], [8., 4.]], (11, 8, 2)).transpose(1, 0, 2).copy()
        uv[0, 0, 0] = 17
        uv[7, 5:, 1] = -20  # Fewer than six observations cannot support an edge.
        normals = np.tile([1., 0.], (len(uv), 1))
        self.compare(uv, normals, gx, gy, canny, .5)
        residual, matched, _ = self.scan(uv, normals, gx, gy, canny, .5, False)
        self.assertTrue(matched[0, 1])
        self.assertFalse(matched[0, 0])
        self.assertFalse(matched[7].any())
        self.assertEqual(residual[0, 1], -4.)

    def test_gradient_gate_and_strided_views(self):
        rng = np.random.default_rng(93)
        gx = rng.integers(-255, 256, (40, 44)).astype(np.float32)[::2, ::-2]
        gy = rng.integers(-255, 256, (40, 44)).astype(np.float32)[::2, ::-2]
        canny = rng.choice(np.array([0, 255], np.uint8), (40, 44))[::2, ::-2]
        angles = rng.uniform(0, 2 * np.pi, 64)
        normals = np.array([np.cos(angles), np.sin(angles)]).T
        uv = rng.uniform(-6, 27, (64, 11, 4))[::-1, :, ::2]
        self.compare(uv, normals, gx, gy, canny, 1.0)
        self.compare(uv[:0], normals[:0], gx, gy, canny, 1.0)
        self.compare(uv, normals, gx, gy, np.zeros_like(canny), 1.0)

    def test_reject_invalid_buffers_and_scale(self):
        uv = np.zeros((1, 11, 2))
        normals = np.zeros((1, 2))
        gx = np.zeros((3, 4), np.float32)
        gy = np.zeros_like(gx)
        canny = np.zeros(gx.shape, np.uint8)
        unaligned = np.ndarray(gx.shape, np.float32, buffer=bytearray(gx.nbytes + 1), offset=1)
        for args in (
            (uv.astype(np.float32), normals, gx, gy, canny, 1.),
            (uv[:, :-1], normals, gx, gy, canny, 1.),
            (uv, normals[:0], gx, gy, canny, 1.),
            (uv, normals, gx[:, :-1], gy, canny, 1.),
            (uv, normals, unaligned, gy, canny, 1.),
            (uv, normals, gx, gy, canny, 0.),
        ):
            with self.subTest(shapes=[a.shape for a in args[:-1]], scale=args[-1]):
                with self.assertRaises(ValueError):
                    self.scan(*args, True)

    def test_production_dispatch(self):
        if native.backend == "native":
            self.assertIs(silhouette_pose.edge_scan, self.scan)
            self.assertIs(silhouette_pose.fit_edge_pose, self.fit)
        else:
            self.assertIsNone(silhouette_pose.edge_scan)
            self.assertIsNone(silhouette_pose.fit_edge_pose)

    def test_observation_jacobian_and_fit(self):
        detector = FrameDetector(rig_config())
        truth = Pose(cv2.Rodrigues(np.array([.30, .34, .07]))[0], np.array([-.025, -.017, .62]))
        seed = silhouette_pose.pose_step(truth, np.array([.003, -.001, -.009, -.001, 0., .002]))
        gradients = [gradient(detector.prepare(render(detector, truth, i)[0])) for i in range(3)]

        def evaluate(scan, fit_pose):
            matches = []
            with patch.multiple(silhouette_pose, edge_scan=scan, fit_edge_pose=fit_pose):
                error, jacobian, (segments, supported), verified = silhouette_pose.observed_edges(
                    detector, seed, 0, gradients[0], SCALE, matches=matches
                )
                fit = silhouette_pose.fit_edges(detector, seed, gradients, SCALE)
                empty = [(gx, gy, np.zeros_like(canny)) for gx, gy, canny in gradients]
                self.assertIsNone(silhouette_pose.fit_edges(detector, seed, empty, SCALE))
            self.assertTrue(verified)
            self.assertEqual(len(matches), 1)
            self.assertIsNotNone(fit)
            step = silhouette_pose.solve_step(jacobian, error)
            return error, jacobian, segments, supported, matches[0], step, fit[0]

        expected = evaluate(None, None)
        actual = evaluate(self.scan, self.fit)
        for reference, result in zip(expected[:3], actual[:3]):
            np.testing.assert_allclose(result, reference, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(actual[3], expected[3])
        np.testing.assert_array_equal(actual[4].ids, expected[4].ids)
        np.testing.assert_allclose(actual[4].targets, expected[4].targets, atol=1e-12, rtol=0)
        np.testing.assert_allclose(actual[5], expected[5], atol=1e-12, rtol=0)
        np.testing.assert_allclose(actual[6].rotation, expected[6].rotation, atol=1e-12, rtol=0)
        np.testing.assert_allclose(actual[6].translation, expected[6].translation, atol=1e-12, rtol=0)

    def test_fused_fit_with_cached_views_skew_and_degeneracy(self):
        config = rig_config()
        config["D"] = [np.array([.02, -.004, .0005, -.0002, 0.])] * 3
        detector = FrameDetector(config)
        truth = Pose(cv2.Rodrigues(np.array([.30, .34, .07]))[0], np.array([-.025, -.017, .62]))
        seed = silhouette_pose.pose_step(truth, np.array([.003, -.001, -.009, -.001, 0., .002]))
        offsets = (0., .012, .029)
        linear = np.array([.02, .03, -.005])
        angular = np.array([.02, 0., .12])
        frames = [render(detector, silhouette_pose.shift_pose(truth, dt, linear, angular), i)[0]
                  for i, dt in enumerate(offsets)]
        gradients = [gradient(detector.prepare(frame)) for frame in frames]
        cached = [silhouette_pose.observed_edges(detector, seed, i, g, SCALE) for i, g in enumerate(gradients)]
        degenerate = [(np.zeros(20), np.zeros((20, 6)), cached[i][2], True) for i in range(3)]
        scenarios = (
            (gradients, {"view_dt": offsets, "lin_vel": linear, "ang_vel": angular}),
            (gradients, {"first_views": cached}),
            (gradients[:1], {"subpixel": False}),
            (gradients, {"first_views": degenerate}),
        )
        for i, (views, kwargs) in enumerate(scenarios):
            with self.subTest(scenario=i):
                with patch.multiple(silhouette_pose, edge_scan=None, fit_edge_pose=None):
                    expected = silhouette_pose.fit_edges(detector, seed, views, SCALE, **kwargs)
                with patch.multiple(silhouette_pose, edge_scan=self.scan, fit_edge_pose=self.fit):
                    actual = silhouette_pose.fit_edges(detector, seed, views, SCALE, **kwargs)
                if i == 3:
                    self.assertIsNone(expected)
                    self.assertIsNone(actual)
                    continue
                self.assertIsNotNone(expected)
                self.assertIsNotNone(actual)
                np.testing.assert_allclose(actual[0].rotation, expected[0].rotation, atol=1e-12, rtol=0)
                np.testing.assert_allclose(actual[0].translation, expected[0].translation, atol=1e-12, rtol=0)
                for (segments, keep), (expected_segments, expected_keep) in zip(actual[1], expected[1], strict=True):
                    np.testing.assert_array_equal(keep, expected_keep)
                    np.testing.assert_allclose(segments, expected_segments, atol=1e-9, rtol=0)
