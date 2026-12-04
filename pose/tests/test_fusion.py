import unittest

import numpy as np

from pose.fusion import (
    BoxModel, Detections, Pose, advance, analyze_frame, associate_view,
    build_problem, choose_result, view_match, visible,
)
from evaluation.layout_pose.benchmark import camera_rig, errors


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.box = BoxModel((0.19, 0.12, 0.085))
        self.cameras = camera_rig("cube_vertex", (1, -1, 1))
        self.truth = Pose(np.eye(3), np.array([0.02, -0.01, 0.025]))
        self.prior = advance(self.truth, np.array([0.012, -0.009, 0.005, 0.001, 0.002, -0.002]))
        self.detections = tuple(Detections(points, edges) for _, points, _, edges in
                                (visible(self.box, self.truth, camera) for camera in self.cameras))
        self.empty = Detections(np.empty((0, 2)), np.empty((0, 2, 2)))

    def test_noiseless_joint_fit(self):
        evidence = analyze_frame(self.prior, self.cameras, self.detections, self.box)
        np.testing.assert_array_equal(evidence.support, np.ones((4, 4), dtype=bool))
        self.assertEqual(evidence.residuals.shape, (4, 4))
        self.assertTrue(np.allclose(evidence.residuals, 0, atol=1e-4))
        for method in ("all", "best", "average", "reliable"):
            estimate = choose_result(evidence, method)
            self.assertTrue(estimate.valid)
            np.testing.assert_allclose(errors(estimate.pose, self.truth), 0, atol=1e-3)
            self.assertEqual(estimate.support.sum(), 3 if method == "best" else 4)

    def test_one_missing_view_keeps_only_the_real_triple(self):
        detections = (*self.detections[:3], self.empty)
        evidence = analyze_frame(self.prior, self.cameras, detections, self.box)
        self.assertEqual([fit.valid for fit in evidence.hypotheses], [False, False, False, True])
        self.assertTrue(np.isinf(evidence.residuals[3, 3]))
        np.testing.assert_array_equal(evidence.support[3], [True, True, True, False])
        for method in ("best", "average", "reliable"):
            estimate = choose_result(evidence, method)
            self.assertTrue(estimate.valid)
            self.assertEqual(estimate.excluded, (3,))

    def test_two_missing_views_invalidate_triple_fusion(self):
        detections = (*self.detections[:2], self.empty, self.empty)
        evidence = analyze_frame(self.prior, self.cameras, detections, self.box)
        self.assertFalse(any(fit.valid for fit in evidence.hypotheses))
        for method in ("best", "average", "reliable"):
            estimate = choose_result(evidence, method)
            self.assertFalse(estimate.valid)
            self.assertIs(estimate.pose, self.prior)

    def test_places_single_coherently_shifted_view_outside_support(self):
        displaced = Detections(self.detections[0].points + [14, 3], self.detections[0].segments + [14, 3])
        evidence = analyze_frame(self.prior, self.cameras, (displaced, *self.detections[1:]), self.box)
        estimate = choose_result(evidence)
        self.assertTrue(estimate.valid)
        self.assertEqual(estimate.excluded, (0,))
        self.assertGreater(evidence.residuals[0, 0], 5.5)
        np.testing.assert_allclose(errors(estimate.pose, self.truth), 0, atol=1e-3)

    def test_pixel_jacobian_agrees_with_pose_updates(self):
        camera, detections = self.cameras[0], self.detections[0]
        matches = view_match(camera, detections, *associate_view(self.prior, camera, detections, self.box))
        problem = build_problem(self.box, [matches])
        _, jacobian = problem.evaluate(self.prior, jacobian=True)
        for axis, delta in enumerate(1e-6 * np.eye(6)):
            finite = (problem.evaluate(advance(self.prior, delta)) - problem.evaluate(advance(self.prior, -delta))) / 2e-6
            np.testing.assert_allclose(jacobian[:, axis], finite, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
