import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from pose.fusion import Pose
from rig.box_motion import TrackingGap
from rig.cad_keypoint_assist import KeypointCadMotion, create_cad_tracker
from rig.cad_motion import CadMotion, model
from rig.live_cuboid import calibrated_views


class CadMotionTests(unittest.TestCase):
    def setUp(self):
        k = [[700.,0.,400.],[0.,700.,300.],[0.,0.,1.]]
        self.rig = dict(calibration_id='different-rig', K=[k]*3, D=[[0.]*5]*3, size=[800,600],
                        R=np.eye(3), t=[-.14,0.,0.], third=dict(R=np.eye(3), t=[0.,-.14,0.]))
        self.shape,_ = model()
        self.vertices = np.array(self.shape['vertices_mm'])*.001
        self.faces = np.array(self.shape['faces'])

    def frames(self,pose,box=False):
        result = []
        for cam in calibrated_views(self.rig):
            xyz = (self.vertices @ pose.rotation.T + pose.translation-cam.center) @ cam.rotation.T
            uv = cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),cam.intrinsic,None)[0][:,0]
            frame = np.full((600,800,3),205,np.uint8)
            pixels = np.int32(np.rint(uv))
            if box:
                cv2.fillConvexPoly(frame,cv2.convexHull(pixels),(35,35,35))
            else:
                for triangle in pixels[self.faces]:
                    cv2.fillConvexPoly(frame,triangle,(35,35,35))
            result.append(frame)
        return result

    def test_cad_volume_units_and_orientation(self):
        np.testing.assert_allclose(np.ptp(self.vertices*1000,axis=0), [100,100,50],atol=.001)
        a,b,c = (1000*self.vertices[self.faces]).transpose(1,0,2)
        volume = np.einsum('ij,ij->i',a,np.cross(b,c)).sum()/6
        self.assertLess(abs(volume/self.shape['volume_mm3']-1),.001)
        self.assertAlmostEqual(self.shape['volume_mm3'],354646.018,places=2)

    def test_register_track_and_relocate_in_cad_axes(self):
        initial = Pose(cv2.Rodrigues(np.array([.39,-.53,1.1]))[0], np.array([.04,.045,.62]))
        frames = self.frames(initial)
        tracker = CadMotion(self.rig,frames)
        for stamp,offset,turn,slots in [(1,[0,0,0],[0,0,0],(1,2,3)),
                                       (80_000_000,[.004,-.002,.001],[.04,.055,-.02],(1,3)),
                                       (1_900_000_000,[.105,.06,-.01],[-.24,.11,.37],(1,2,3))]:
            pose = Pose(cv2.Rodrigues(np.float64(turn))[0] @ initial.rotation,initial.translation+offset)
            images = self.frames(pose)
            if len(slots)==2:
                images[1] = None
            tracker.measure(images,{s:stamp for s in slots})
            error = np.linalg.norm(cv2.Rodrigues(tracker.last.rotation@pose.rotation.T)[0])
            self.assertLess(np.rad2deg(error),4)
            np.testing.assert_allclose(tracker.last.translation,pose.translation,atol=.003)
        np.testing.assert_allclose(tracker.origin.translation,initial.translation,atol=.003)

    def test_rejects_an_object_with_the_same_convex_outline(self):
        pose = Pose(cv2.Rodrigues(np.array([.39,-.53,1.1]))[0],np.array([.04,.045,.62]))
        with self.assertRaises(TrackingGap):
            CadMotion(self.rig,self.frames(pose,box=True))

    def test_keypoint_recovery_requires_two_verified_views_and_keeps_solver_slots(self):
        tracker = KeypointCadMotion.__new__(KeypointCadMotion)
        pose = Pose(np.eye(3), np.array([0., 0., .7]))
        tracker.origin = tracker.rotation_origin = tracker.last = pose
        tracker.keypoint_rescues = tracker.last_stamp = 0
        solver = dict(pose=pose, used_cams=(1,))
        mask = np.ones((4, 4), np.uint8)
        obs = SimpleNamespace(pixel_size=1, offset=np.zeros(2))
        scores = {1: .69, 2: .90, 3: .69}
        def render(pose, slot, observation):
            return scores[slot], mask, None
        with patch.object(tracker, 'observe', return_value=obs), patch.object(tracker, 'render', render), \
             patch.object(tracker, 'refine_pose', return_value=None):
            with self.assertRaises(TrackingGap):
                tracker._accept_recovery(solver, [mask]*3, 1)
            self.assertEqual((tracker.keypoint_rescues, tracker.last_stamp), (0, 0))
            scores[3] = .70
            tracker._accept_recovery(solver, [mask]*3, 2)
        self.assertEqual(tracker.verified_slots, (2, 3))
        self.assertEqual(tracker.used_slots, (1,))
        self.assertEqual(tracker.keypoint_slots, (1,))
        self.assertEqual((tracker.keypoint_rescues, tracker.last_stamp), (1, 2))

    def test_checkpoint_and_dependency_fallback_are_explicit(self):
        with patch('rig.cad_keypoint_assist.CadMotion') as stock, \
             self.assertLogs('rig.cad_keypoint_assist', level='WARNING'):
            missing = create_cad_tracker({}, [], checkpoint=__file__ + '.missing')
            self.assertEqual(missing.keypoint_recovery_info['status'], 'fallback_missing_checkpoint')
            with patch('rig.cad_keypoint_assist._load_model_cached', side_effect=ImportError('torch')):
                broken = create_cad_tracker({}, [], checkpoint=__file__)
            self.assertIs(broken, stock.return_value)
            self.assertFalse(broken.keypoint_recovery_info['active'])
            self.assertEqual(broken.keypoint_recovery_info['status'], 'fallback_load_error')
            self.assertIn('torch', broken.keypoint_recovery_info['error'])
