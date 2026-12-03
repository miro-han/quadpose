import unittest
import cv2
import numpy as np

from experiments.async_pose.fusion import Result, angle
from experiments.async_pose.pipeline import AsyncPose
from pose.fusion import EDGES, SIGNS, Pose, visible
from rig.box_motion import TrackingGap
from rig.frame_detector import SCALE
from rig.frame_motion import FrameMotion
from rig.offline_mocap import _se3_interp
from rig.pose_handover import PoseHandover
from rig.silhouette_pose import fit_edges, shift_pose


class HardwareAwareTrackingTests(unittest.TestCase):
    def setUp(self):
        k = np.float64([[760, 0, 400], [0, 760, 300], [0, 0, 1]])
        self.rig = dict(
            size=[800, 600],
            K=[k, k, k],
            D=[np.zeros(5)] * 3,
            R=np.eye(3),
            t=[-.12, 0., 0.],
            third=dict(R=np.eye(3), t=[.10, -.035, 0.]),
        )
        self.motion = FrameMotion(self.rig, hardware_aware=True)
        self.center = np.float64([-.02, -.015, .62])
        self.rotation = cv2.Rodrigues(np.float64([.20, .24, .06]))[0]

    def render_solid_box(self, center, rotation, camera_velocities=None):
        geo = self.motion.detector.geometry
        half = self.motion.detector.sizes / 2
        frames = []
        for i, cam in enumerate(geo.views):
            c_i, r_i = center, rotation
            if camera_velocities is not None:
                dt_i, lin_v, ang_v = camera_velocities[i]
                shifted = shift_pose(Pose(rotation, center), dt_i, lin_v, ang_v)
                c_i, r_i = shifted.translation, shifted.rotation
            pose = Pose(r_i, c_i)
            frame = np.full((600, 800, 3), 225, np.uint8)
            uv = geo.pixels(pose, i)
            eye = r_i.T @ (cam.center - c_i)
            for axis in range(3):
                side = np.sign(eye[axis])
                if abs(eye[axis]) <= half[axis]:
                    continue
                corners = uv[SIGNS[:, axis] == side]
                cv2.fillConvexPoly(frame, cv2.convexHull(np.int32(np.rint(corners))), (18 + axis * 18,) * 3)
            frames.append(frame)
        return frames

    def test_async_velocity_compensated_fit_edges_recovers_reference_time_pose(self):
        lin_vel = np.array([.35, -.15, .10])
        ang_vel = np.array([0., 0., 1.8])
        view_dt = [0.0, 0.018, 0.034]
        frames = self.render_solid_box(
            self.center, self.rotation,
            camera_velocities=[(dt, lin_vel, ang_vel) for dt in view_dt],
        )
        preps = [self.motion.detector.prepare(f) for f in frames]
        grads = [(cv2.Sobel(p[1], cv2.CV_32F, 1, 0), cv2.Sobel(p[1], cv2.CV_32F, 0, 1), p[2]) for p in preps]
        seed = Pose(self.rotation, self.center + np.array([.004, -.003, .004]))

        uncomp = fit_edges(self.motion.detector, seed, grads, SCALE)
        comp = fit_edges(self.motion.detector, seed, grads, SCALE,
                         view_dt=view_dt, lin_vel=lin_vel, ang_vel=ang_vel)
        self.assertIsNotNone(comp)
        comp_pos_err = np.linalg.norm(comp[0].translation - self.center) * 1000
        self.assertLess(comp_pos_err, 3.5)
        self.assertLess(angle(comp[0].rotation, self.rotation), 1.5)
        if uncomp is not None:
            uncomp_pos_err = np.linalg.norm(uncomp[0].translation - self.center) * 1000
            self.assertGreater(uncomp_pos_err, comp_pos_err + 3.0)

    def test_passive_third_camera_vetoes_false_two_view_pose_protruding_into_background(self):
        frames = self.render_solid_box(self.center, self.rotation)
        stamps0 = {1: 1_000_000_000, 2: 1_010_000_000, 3: 1_020_000_000}
        self.motion.measure(frames, stamps0)

        wrong_pose = Pose(
            cv2.Rodrigues(np.array([0., 0., np.deg2rad(-55)]))[0] @ self.rotation,
            self.center + np.array([.035, -.020, 0.]),
        )
        pair_det = self.motion.pairs[0, 1]
        def fake_corrupted_pair(f_pair, p_pair, **kw):
            overlays = [(np.zeros((4, 2, 2)), np.ones(4, bool))] * 2
            return wrong_pose, overlays, [v[1] for v in p_pair], 'silhouette'

        hist = {3: [(1_055_000_000, 1, 0, frames[2])]}
        # Also blank frames[1] edges so _prior_edge_fit cannot bypass the corrupted pair fit
        corrupted_f1 = np.full_like(frames[1], 225)
        cv2.rectangle(corrupted_f1, (300, 200), (450, 350), (25, 25, 25), -1)
        with unittest.mock.patch.object(pair_det, 'detect', side_effect=fake_corrupted_pair):
            with self.assertRaises(TrackingGap):
                self.motion.measure([frames[0], corrupted_f1, None], {1: 1_070_000_000, 2: 1_082_000_000}, history=hist)

    def test_wireframe_async_pose_and_symmetry_aligned_handover(self):
        engine = AsyncPose(self.rig, window_ms=115)
        frames0 = self.render_solid_box(self.center, self.rotation)
        engine.observe(1, 0, frames0[0], 1_000_000_000)
        engine.observe(2, 0, frames0[1], 1_015_000_000)
        self.assertEqual(engine.initialized, {1, 2})

        turned = cv2.Rodrigues(np.array([0., .03, 0.]))[0] @ self.rotation
        frames1 = self.render_solid_box(self.center + [.002, 0., 0.], turned)
        est1 = engine.observe(1, 1, frames1[0], 1_070_000_000)
        est2 = engine.observe(2, 1, frames1[1], 1_085_000_000)
        self.assertIsNotNone(est1)
        self.assertIsNotNone(est2)

        # Verify symmetry-aligned handover reconciles an initial 180-deg symmetry flip
        gate = PoseHandover(max_age_ns=120_000_000, align_symmetry=True)
        flip_180 = np.diag([-1., -1., 1.])
        p_res = Result(1_070_000_000, Pose(turned, self.center), (1, 2, 3))
        f_res = Result(1_080_000_000, Pose(turned @ flip_180, self.center + [.001, 0., 0.]), (1, 2))
        gate.observe(p_res, primary=True)
        gate.observe(f_res, primary=False)
        self.assertEqual(gate.agreements, 1)
        aligned = gate._aligned_fusion(f_res)
        self.assertLess(angle(aligned.pose.rotation, turned), 1e-5)

    def test_se3_geodesic_interpolation_endpoints_and_midpoint(self):
        p0 = Pose(self.rotation, self.center)
        step_r = cv2.Rodrigues(np.array([0., 0., np.deg2rad(40.0)]))[0]
        p1 = Pose(step_r @ self.rotation, self.center + np.array([.04, -.02, .01]))
        mid = _se3_interp(p0, p1, 0.5)
        np.testing.assert_allclose(mid.translation, self.center + np.array([.02, -.01, .005]))
        self.assertAlmostEqual(angle(p0.rotation, mid.rotation), 20.0, places=4)
        self.assertAlmostEqual(angle(mid.rotation, p1.rotation), 20.0, places=4)


if __name__ == '__main__':
    unittest.main()
