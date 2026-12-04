import unittest

import cv2
import numpy as np

from pose.fusion import EDGES, Pose, visible

from rig.async_pose.fusion import Estimate, Fusion, angle
from rig.async_pose.pipeline import AsyncPose


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.fusion = Fusion({1:np.array([-.20,0,0]), 2:np.array([.20,0,0]), 3:np.array([0,.15,0])})

    def observe(self, slot, ms, degrees=None):
        theta = ms*.1 if degrees is None else degrees
        pose = Pose(cv2.Rodrigues(np.radians([0.,0.,theta]))[0], np.array([ms*.0001,0,1]))
        self.fusion.observe(slot, ms*10**6, Estimate(ms*10**6,pose,.9,'synthetic'))
        return pose

    def test_skewed_streams_recover_true_pose_at_common_time(self):
        self.observe(1,0)
        truth = self.observe(2,40)
        self.assertIsNone(self.fusion.poll(40_000_000))
        self.observe(1,70)
        result = self.fusion.poll(70_000_000)
        self.assertEqual((result.stamp,result.slots),(40_000_000,(1,2)))
        np.testing.assert_allclose(result.pose.translation,truth.translation,atol=1e-9)
        self.assertLess(angle(result.pose.rotation,truth.rotation),1e-5)
        self.assertIsNone(self.fusion.poll(70_000_000))

    def test_no_interpolation_through_failed_or_expired_view(self):
        self.observe(1,0)
        self.observe(2,20)
        self.fusion.observe(1,30_000_000,None)
        self.observe(1,60)
        self.assertIsNone(self.fusion.poll(60_000_000))
        self.observe(2,160)
        self.assertIsNone(self.fusion.poll(160_000_000))
        self.observe(1,165)
        self.assertIsNone(self.fusion.poll(165_000_000))
        self.observe(2,175)
        self.assertEqual(self.fusion.poll(175_000_000).slots,(1,2))

    def test_symmetric_quarter_turn_outlier_does_not_vote(self):
        for slot, degrees in ((1,0),(2,0),(3,90)):
            self.observe(slot,45,degrees)
        result = self.fusion.poll(45_000_000)
        self.assertEqual(result.slots,(1,2))
        self.assertLess(angle(result.pose.rotation,np.eye(3)),1e-5)

    def test_conflicting_pairs_and_parallel_rays_are_rejected(self):
        for s, degrees in ((1,-16),(2,0),(3,16)):
            self.observe(s,0,degrees)
        self.assertIsNone(self.fusion.poll(0))
        self.fusion = Fusion({1:np.zeros(3),2:np.zeros(3)})
        self.observe(1,0)
        self.observe(2,0)
        self.assertIsNone(self.fusion.poll(0))

    def test_rotation_discontinuity_and_stale_output_are_rejected(self):
        self.observe(1,0,0)
        self.observe(2,30,45)
        self.observe(1,60,90)
        self.assertIsNone(self.fusion.poll(60_000_000))
        self.observe(2,60,90)
        self.assertIsNone(self.fusion.poll(141_000_000))

    def test_independent_labelled_starts_share_object_and_world_axes(self):
        k = np.float64([[760,0,400],[0,760,300],[0,0,1]])
        engine = AsyncPose(dict(size=[800,600], K=[k]*3, D=[np.zeros(5)]*3,
                                R=cv2.Rodrigues(np.array([.04,.13,-.03]))[0], t=[-.12,0,0],
                                third=dict(R=cv2.Rodrigues(np.array([-.06,-.15,.05]))[0],t=[.1,-.035,0])),
                           anchors={2:{},3:{}})
        for s, turn, x in ((2,.1,.04),(3,.8,-.07)):
            pose = Pose(cv2.Rodrigues(np.array([turn,.2,-.03]))[0],np.array([x,0,.68]))
            geo = engine.cameras[s].detector.geometry
            pixels = geo.pixels(pose,0)
            vertices = [0,1,2,3,4,6]
            anchor = dict(vertices=vertices,pixels=pixels[vertices])
            recovered = engine.labeled_pose(s,anchor)
            np.testing.assert_allclose(pose.translation,recovered.translation,atol=1e-7)
            self.assertLess(angle(pose.rotation,recovered.rotation),1e-4)
            frame = np.full((600,800,3),220,np.uint8)
            for a,b in EDGES[visible(geo.box,pose,geo.views[0])[2]]:
                p,q = np.int32(np.round(pixels[[a,b]]*16))
                cv2.line(frame,p,q,(35,35,35),2,cv2.LINE_AA,shift=4)
            engine.anchors[s] = dict(anchor,frame=s*10)
            self.assertIsNone(engine.observe(s,s*10,frame,s*1_000_000_000))
            self.assertIn(s,engine.initialized)
            anchor['pixels'] = np.array(anchor['pixels'])
            anchor['pixels'][0,0] += 150
            with self.assertRaises(ValueError):
                engine.labeled_pose(s,anchor)
        self.assertIsNone(engine.seed)
        self.assertIsNone(engine.fusion.poll(3_000_000_000))
