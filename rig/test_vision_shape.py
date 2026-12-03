import unittest

import cv2
import numpy as np

from rig.box_motion import TrackingGap
from rig.live_cuboid import calibrated_views
from rig.take_coordinates import QUAT_FIELDS, recorded_quaternions
from rig.vision_motion import VisionMotion


class VisionShapeTests(unittest.TestCase):
    def setUp(self):
        k = [[600.,0,320.],[0,600.,240.],[0,0,1.]]
        self.rig = dict(calibration_id='synthetic',size=[640,480],K=[k]*3,D=[[0.]*5]*3,
                        R=np.eye(3),t=[-.17,0,0],third=dict(R=np.eye(3),t=[0,-.12,0]))
        for target, center in ((self.rig,[.45,.04,.12]),(self.rig['third'],[-.28,.36,.12])):
            z = np.array([.035,.035,.85])-center
            z /= np.linalg.norm(z)
            x = np.cross([0.,1.,0.],z)
            x /= np.linalg.norm(x)
            target['R'] = np.array([x,np.cross(z,x),z])
            target['t'] = -target['R']@center
        self.points = np.array([[-.07,-.04,-.03],[.06,-.04,-.03],[.045,.055,-.03],
                                [-.07,.035,-.03],[-.025,-.015,.08],[.045,.02,.05]])

    def render(self,shift,angle):
        images = []
        world = self.points@cv2.Rodrigues(np.array(angle,float))[0].T + [.035,.035,.85] + shift
        for cam in calibrated_views(self.rig):
            uv = cv2.projectPoints((world-cam.center)@cam.rotation.T,np.zeros(3),np.zeros(3),cam.intrinsic,None)[0]
            image = np.full((480,640,3),[36,29,25],np.uint8)
            cv2.fillConvexPoly(image,cv2.convexHull(np.int32(np.rint(uv))),[80,198,235])
            images.append(image)
        return images

    def test_unknown_bright_asymmetric_object_and_translation(self):
        images = self.render(np.zeros(3),[0,0,0])
        tracker = VisionMotion(self.rig,images)
        self.assertTrue(tracker.shape['id'].startswith('vision-'))
        self.assertGreater(len(tracker.shape['faces']),10)
        tracker.measure(images,{1:1,2:1,3:1})
        shift = np.array([.007,-.004,0.])
        _,delta,_ = tracker.measure(self.render(shift,[.02,-.03,.025]),{1:50_000_001,2:50_000_001,3:50_000_001})
        np.testing.assert_allclose(delta,shift*1000,atol=5)
        with self.assertRaises(TrackingGap):
            VisionMotion(self.rig,[np.zeros_like(im) for im in images])

    def test_quaternion_sign_flip_half_turn_and_missing_sample(self):
        angles = np.deg2rad([40,170,180,190,220])/2
        q = np.column_stack((np.cos(angles),np.zeros((5,2)),np.sin(angles)))
        q[2] *= -1
        q = np.insert(q,3,np.nan,axis=0)
        table = np.rec.fromarrays(q.T,names=QUAT_FIELDS)
        relative,_ = recorded_quaternions(table)
        self.assertTrue(np.isnan(relative[3]).all())
        good = relative[np.isfinite(relative).all(1)]
        np.testing.assert_allclose(good[0],[1,0,0,0],atol=1e-12)
        np.testing.assert_allclose(good[-1],[0,1,0,0],atol=1e-12)
        self.assertTrue(np.all((good[:-1]*good[1:]).sum(1)>0))
