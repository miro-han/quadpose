from types import SimpleNamespace
import unittest
from itertools import product

from evaluation.layout_pose import benchmark as bench

import numpy as np


class LayoutBenchmarkTests(unittest.TestCase):
    def test_camera_center_distances_and_fixed_axis_calibration(self):
        all_centers = []
        for signs in product((-1, 1), repeat=3):
            equal = bench.camera_rig("equal_radius", signs)
            cube = bench.camera_rig("cube_vertex", signs)
            np.testing.assert_allclose(equal[-1].center * np.sqrt(3), cube[-1].center)
            self.assertAlmostEqual(np.linalg.norm(equal[-1].center), 0.65)
            self.assertAlmostEqual(np.linalg.norm(cube[-1].center), 0.65 * np.sqrt(3))
            for first, second in zip(equal[:3], cube[:3], strict=True):
                np.testing.assert_array_equal(first.center, second.center)
                np.testing.assert_array_equal(first.rotation, second.rotation)
            for camera in (*equal, *cube):
                pixel, depth = bench.project(np.zeros((1, 3)), bench.Pose(np.eye(3), np.zeros(3)), camera)
                np.testing.assert_allclose(pixel[0], [480, 360], atol=1e-12)
                self.assertGreater(depth[0], 0)
            all_centers.append(tuple(cube[-1].center))
        self.assertEqual(len(set(all_centers)), 8)

    def test_sphere_ray_tests_finite_segment_not_infinite_line(self):
        camera = np.array([0., 0., 0.])
        endpoints = np.array([[3., 0., 0.], [0., 3., 0.], [0.4, 0., 0.]])
        blocked = bench.sphere_blocks(camera, endpoints, np.array([1., 0., 0.]), 0.2)
        np.testing.assert_array_equal(blocked, [True, False, False])
        np.testing.assert_array_equal(bench.sphere_blocks(camera, endpoints, np.array([-1., 0., 0.]), 0.2), False)

    def test_noise_pairing_keeps_physical_edge_draws_consistent(self):
        first = bench.noise_for(13, 3, 0)
        second = bench.noise_for(13, 3, 0)
        changed_camera = bench.noise_for(13, 3, 1)
        np.testing.assert_array_equal(first.edge_pixels, second.edge_pixels)
        self.assertFalse(np.array_equal(first.edge_pixels, changed_camera.edge_pixels))


if __name__ == "__main__":
    unittest.main()
