import unittest
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np

from pose.fusion import Pose
from rig.frame_motion import FrameMotion
from rig.partial_observation import (
    PartialFusionConfig, _reference_jacobian, _trust_step, extract_partial_third_view,
    marginal_translation, refine_with_partial_third_view, seed_partial_face_tracks,
)
from rig.silhouette_pose import pose_step, shift_pose
from tools.evaluate_partial_observation import gradient, occlude, render, rig_config


class PartialObservationTests(unittest.TestCase):
    def setUp(self):
        self.tracker = FrameMotion(rig_config())
        self.detector = self.tracker.detector
        self.pair = self.tracker.pairs[0, 1]
        self.truth = Pose(cv2.Rodrigues(np.array([.30, .34, .07]))[0], np.array([-.025, -.017, .62]))
        self.seed = pose_step(self.truth, np.array([.00380532, -.00106645, -.00914645, -.00124843, .00016383, .00172745]))
        self.frames = [render(self.detector, self.truth, i)[0] for i in range(2)]
        image, pixels, edges = render(self.detector, self.truth, 2)
        self.frames.append(occlude(image, pixels, edges)[0])
        self.prepared = {i: self.detector.prepare(f) for i, f in enumerate(self.frames)}
        self.stamps = {i: 1_000_000_000 for i in range(3)}

    def fuse(self, config=PartialFusionConfig()):
        return refine_with_partial_third_view(self.detector, self.pair, (0, 1), self.seed,
                                              self.prepared, self.stamps, config=config,
                                              frames_bgr=self.frames)

    def test_disabled_mode_preserves_baseline(self):
        result, _, diag = self.fuse(PartialFusionConfig(mode="none"))
        self.assertIs(result, self.seed)
        self.assertEqual(diag.reason, "disabled")
        tr = FrameMotion(rig_config(), partial_fusion="none")
        baseline = FrameMotion(rig_config())
        for t in (1_000_000_000, 1_050_000_000):
            _, dx, angles = tr.measure(self.frames, t)
            _, expected_dx, expected_angles = baseline.measure(self.frames, t)
            np.testing.assert_array_equal(dx, expected_dx)
            np.testing.assert_array_equal(angles, expected_angles)
            np.testing.assert_array_equal(tr.last.rotation, baseline.last.rotation)
            self.assertIsNone(tr.last_partial_diagnostics)

    def test_valid_occlusion_refines_and_preserves_fixed_support(self):
        self.assertFalse(self.tracker.closed_outline_matches(self.truth, 2, self.prepared[2][3]))
        result, _, diag = self.fuse()
        self.assertTrue(diag.applied, diag)
        self.assertGreater(diag.retained_samples, 4)
        self.assertLess(np.linalg.norm(result.translation-self.truth.translation),
                        np.linalg.norm(self.seed.translation-self.truth.translation))
        self.assertLess(diag.median_abs_res_3rd_after_px, diag.median_abs_res_3rd_before_px)
        self.assertGreaterEqual(diag.depth_info_gain_ratio, 1.)

    def test_ambiguous_parallel_edges_are_screened(self):
        # Make two separated Canny peaks around the middle of a silhouette edge.
        image, _, _ = render(self.detector, self.truth, 2)
        _, _, canny, _ = self.detector.prepare(image)
        empty = np.zeros_like(canny)
        matches = []
        extract_partial_third_view(self.detector, self.truth, 2, gradient(self.detector.prepare(image)),
                                   config=PartialFusionConfig(mode="proximity"), matches=matches)
        match = matches[0]
        cam = self.detector.cameras[2]
        xyz = (match.points @ self.truth.rotation.T + self.truth.translation-cam.center) @ cam.rotation.T
        uv = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), cam.intrinsic, self.detector.geometry.dist[2])[0]
        from rig.frame_detector import SCALE
        uv = (uv.reshape(-1, 2)+.5)*SCALE-.5
        gx, gy = empty.astype(np.float32), empty.astype(np.float32)
        for sign in (-2., 2.):
            for xy, n in zip(np.int32(np.rint(uv+sign*match.normals)), match.normals):
                x, y = xy
                canny[y, x] = 255
                gx[y, x], gy[y, x] = n
        result = (gx, gy, canny)
        prox = extract_partial_third_view(self.detector, self.truth, 2, result,
                                         config=PartialFusionConfig(mode="proximity"))
        geom = extract_partial_third_view(self.detector, self.truth, 2, result)
        self.assertGreater(len(prox[0]), 6)
        self.assertLess(len(geom[0]), len(prox[0]))

    def test_missing_features_and_timestamp_fall_back(self):
        self.stamps[2] += 60_000_000
        result, _, diag = self.fuse()
        self.assertIs(result, self.seed)
        self.assertEqual(diag.reason, "skew")
        self.stamps[2] = self.stamps[0]
        self.prepared[2] = self.detector.prepare(np.full_like(self.frames[2], 225))
        result, _, diag = self.fuse()
        self.assertIs(result, self.seed)
        self.assertEqual(diag.reason, "insufficient_third")

    def test_translation_and_rotation_trust_limits(self):
        for vector, bound, axes in (([0,0,0,.01,0,0], .003, slice(3, 6)),
                                    ([.2,0,0,0,0,0], np.deg2rad(2.), slice(0, 3))):
            result, clipped = _trust_step(np.array(vector), PartialFusionConfig())
            self.assertTrue(clipped)
            self.assertAlmostEqual(np.linalg.norm(result[axes]), bound)
        result, _, diag = self.fuse(PartialFusionConfig(trust_trans_m=.0001, trust_rot_deg=.1))
        self.assertIsNotNone(result)
        self.assertTrue(diag.trust_clipped)
        self.assertLessEqual(diag.step_trans_mm, .1000001)
        self.assertLessEqual(diag.step_rot_deg, .1000001)

    def test_pair_and_third_revalidation_fall_back(self):
        with patch("rig.partial_observation.protrudes_into_background", return_value=True):
            result, _, diag = self.fuse()
        self.assertIs(result, self.seed)
        self.assertEqual(diag.reason, "pair_revalidation")
        fresh = extract_partial_third_view

        def lose_after_initial(*args, **kwargs):
            if lose_after_initial.called:
                return np.empty(0), np.empty((0, 6)), 0, 0, 0
            lose_after_initial.called = True
            return fresh(*args, **kwargs)

        lose_after_initial.called = False
        with patch("rig.partial_observation.extract_partial_third_view", side_effect=lose_after_initial):
            result, _, diag = self.fuse()
        self.assertIs(result, self.seed)
        self.assertEqual(diag.reason, "third_revalidation")

    def test_jacobian_matches_finite_difference_under_skew_and_distortion(self):
        config = rig_config()
        config["D"][2] = np.array([.045, -.012, .001, -.002, .001])
        from rig.frame_detector import FrameDetector
        det = FrameDetector(config)
        dt = -.022
        vel = np.array([.045, -.08, .01])
        ang = np.array([.5, -.4, -.2])
        at_view = shift_pose(self.truth, dt, vel, ang)
        frame = render(det, at_view, 2)[0]
        matches = []
        _, jac, *_ = extract_partial_third_view(det, at_view, 2, gradient(det.prepare(frame)), matches=matches)
        self.assertGreater(len(jac), 5)
        analytical = _reference_jacobian(jac, dt, ang)
        samples = matches[0]

        def residual(step):
            return samples.residuals(det, shift_pose(pose_step(self.truth, step), dt, vel, ang), 2)

        epsilon = 1e-6
        numerical = np.column_stack([(residual(-e)-residual(e))/(2*epsilon) for e in epsilon*np.eye(6)])
        np.testing.assert_allclose(analytical, numerical, rtol=1e-6, atol=2e-6)

    def test_schur_with_rank_deficient_rotations_and_invalid_system(self):
        rng = np.random.default_rng(281)
        j = rng.normal(size=(20, 6))
        j[:, 1] = j[:, 0]
        h = j.T @ j
        expected = h[3:, 3:]-h[3:, :3] @ np.linalg.pinv(h[:3, :3]) @ h[:3, 3:]
        np.testing.assert_allclose(marginal_translation(j), expected, atol=1e-12)
        from rig.partial_observation import observed_edges
        for value, reason in ((0., "degenerate_pair"), (np.inf, "nonfinite")):
            def invalid(*args, **kwargs):
                r, jac, ov, ok = observed_edges(*args, **kwargs)
                return r, np.full_like(jac, value), ov, ok
            with patch("rig.partial_observation.observed_edges", side_effect=invalid):
                result, _, diag = self.fuse()
            self.assertIs(result, self.seed)
            self.assertEqual(diag.reason, reason)

    def test_dark_appearance_gate_without_dark_target(self):
        for appearance in ("bright", "saturated"):
            frame, pixels, edges = render(self.detector, self.truth, 2, appearance)
            frame = occlude(frame, pixels, edges)[0]
            prep = self.detector.prepare(frame)
            args = dict(gray_full=prep[0], bgr_full=frame)
            geometric = extract_partial_third_view(self.detector, self.truth, 2, gradient(prep), **args)
            photometric = extract_partial_third_view(
                self.detector, self.truth, 2, gradient(prep), **args, config=PartialFusionConfig(mode="photometric"),
            )
            self.assertGreater(len(geometric[0]), len(photometric[0]))

    def test_klt_reseed_and_expiry(self):
        frame = render(self.detector, self.truth, 2, textured=True)[0]
        _, small, _, _ = self.detector.prepare(frame)
        start = self.stamps[2]
        track = seed_partial_face_tracks(self.tracker, self.truth, 2, small, start, bgr_full=frame)
        self.assertIsNotNone(track)
        self.assertGreaterEqual(len(track.points), 4)
        later = track.advance(small, start+20_000_000)
        self.assertEqual(later.measured, start)
        self.assertIsNone(later.advance(small, start+700_000_000))
        self.assertIsNone(seed_partial_face_tracks(self.tracker, self.truth, 2, np.full_like(small, 225), start))

    def test_partial_output_does_not_seed_baseline_prior(self):
        tr = FrameMotion(rig_config(), partial_fusion="geometric")
        frames = self.frames[:2] + [render(self.detector, self.truth, 2, textured=True)[0]]
        prepared = tr.prepare_views(frames)
        fit = ((0, 1), (self.seed, [], [prepared[i][1] for i in (0, 1)], "surface"))
        shifted = Pose(self.seed.rotation, self.seed.translation + [.001, 0, 0])
        _, _, diagnostic = self.fuse()
        diagnostic = replace(diagnostic, applied=True, third_cam_idx=2)
        with patch.object(tr, "detect_views", return_value=fit), \
                patch("rig.frame_motion.fuse_partial_third_view", return_value=(shifted, diagnostic)):
            tr.measure(frames, 1_000_000_000)
        np.testing.assert_array_equal(tr.last.translation, self.seed.translation)
        np.testing.assert_array_equal(tr.output_pose.translation, shifted.translation)
        self.assertIn(2, tr.partial_tracks)
        self.assertNotIn(2, tr.anchors)


if __name__ == "__main__":
    unittest.main()
