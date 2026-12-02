import unittest
from unittest.mock import patch

import cv2
import numpy as np

from pose.fusion import EDGES, Pose, visible
from rig.box_motion import TrackingGap
from rig.frame_motion import FrameMotion


class FrameMotionTests(unittest.TestCase):
    def setUp(self):
        k = np.float64([[760,0,400], [0,760,300], [0,0,1]])
        self.motion = FrameMotion(dict(size=[800,600], K=[k]*3, D=[np.zeros(5)]*3,
                                       R=np.eye(3), t=[-.12,0,0],
                                       third=dict(R=np.eye(3), t=[.10,-.035,0])))
        self.rotation = cv2.Rodrigues(np.float64([.2,.24,.06]))[0]
        self.center = np.float64([-.02,-.015,.62])

    def render(self, center, rotation):
        geometry = self.motion.detector.geometry
        frames = []
        pose = Pose(rotation, center)
        for i, camera in enumerate(geometry.views):
            frame = np.full((600,800,3), 225, np.uint8)
            pixels = geometry.pixels(pose, i)
            for a,b in EDGES[visible(geometry.box,pose,camera)[2]]:
                p,q = np.int32(np.round(pixels[[a,b]]*16))
                cv2.line(frame,p,q,(45,45,45),2,cv2.LINE_AA,shift=4)
            frames.append(frame)
        return frames

    def test_current_images_recover_position_after_occlusion_and_large_displacement(self):
        frames = self.render(self.center, self.rotation)
        _, delta, angles = self.motion.measure(frames, 1_000_000_000)
        np.testing.assert_allclose(delta, 0)
        np.testing.assert_allclose(angles, 0, atol=.001)
        movement = np.float64([.095,.025,0])
        frames = self.render(self.center+movement, self.rotation)
        with self.assertRaises(TrackingGap):
            self.motion.measure([frames[0], None, np.zeros_like(frames[2])], 2_000_000_000)
        # With unidentifiable surface texture a long gap can recover location only.
        with patch.object(self.motion, 'appearance_orientation', return_value=None):
            _, delta, angles = self.motion.measure(frames, 4_000_000_000)
        np.testing.assert_allclose(delta, movement*1000, atol=5)
        self.assertIsNone(angles)
        self.assertTrue(self.motion.needs_rotation_reference)
        self.motion.reset_rotation()
        _, new_delta, angles = self.motion.measure(frames, 4_150_000_000)
        np.testing.assert_allclose(new_delta, delta, atol=2)
        np.testing.assert_allclose(angles, 0, atol=.001)

    def test_relative_rotation_uses_corresponding_image_corners(self):
        self.motion.measure(self.render(self.center, self.rotation), 1_000_000_000)
        turned = self.rotation @ cv2.Rodrigues(np.array([0.,.055,0.]))[0]
        _, _, angles = self.motion.measure(self.render(self.center, turned), 1_120_000_000)
        self.assertIsNotNone(angles)
        self.assertGreater(np.linalg.norm(angles), 1)
        self.assertLess(np.linalg.norm(angles), 8)

    def test_solid_rotating_box_with_broken_internal_edges(self):
        def frames(r):
            images = []
            geometry = self.motion.detector.geometry
            for i in range(3):
                frame = np.full((600,800,3), 225, np.uint8)
                points = geometry.pixels(Pose(r, self.center), i)
                hull = cv2.convexHull(np.int32(points.round()))
                cv2.fillConvexPoly(frame, hull, (18,18,18))
                images.append(frame)
            return images

        for i in range(6):
            r = cv2.Rodrigues(np.array([0., np.deg2rad(4*i), 0.]))[0] @ self.rotation
            views = frames(r)
            _, delta, angles = self.motion.measure(views, 1_000_000_000+i*90_000_000)
            self.assertEqual(self.motion.source, 'silhouette')
            np.testing.assert_allclose(delta, 0, atol=4)
        self.assertIsNotNone(angles)
        self.assertAlmostEqual(np.linalg.norm(angles), 20, delta=4)
        # A stream with background edges but no box must be excluded from the fit.
        views[2].fill(225)
        cv2.line(views[2], (20,50), (780,500), (0,0,0), 3)
        self.motion.measure(views, 1_550_000_000)
        self.assertEqual(self.motion.used_slots, (1,2))

    def test_each_pair_preserves_the_world_origin_and_returns_to_three(self):
        frames = self.render(self.center, self.rotation)
        self.motion.measure(frames, 1_000_000_000)
        movement = np.array([.012, .003, -.005])
        moved = self.render(self.center+movement, self.rotation)
        for step, absent in enumerate((0,2,1,None),1):
            with self.subTest(absent=absent):
                views = [None if i==absent else f for i,f in enumerate(moved)]
                _, delta, _ = self.motion.measure(views, 1_000_000_000+step*100_000_000)
                self.assertEqual(self.motion.used_slots, tuple(i+1 for i in range(3) if i!=absent))
                np.testing.assert_allclose(delta, movement*1000, atol=4)

    def test_only_one_closed_outline_can_seed_three_view_detection(self):
        from rig.silhouette_pose import silhouettes
        frames = self.render(self.center, self.rotation)
        face = self.motion.detector.geometry.pixels(Pose(self.rotation,self.center), 0)
        cv2.fillConvexPoly(frames[0], cv2.convexHull(np.int32(face.round())), (18,18,18))
        contour = silhouettes(cv2.cvtColor(frames[0],cv2.COLOR_BGR2GRAY))
        with patch('rig.silhouette_pose.silhouettes', side_effect=[contour, [], []]):
            self.motion.measure(frames, 1_000_000_000)
        self.assertEqual(self.motion.source, 'silhouette')
        np.testing.assert_allclose(self.motion.last.translation, self.center, atol=.005)
