import unittest

import cv2
import numpy as np

from rig.box_motion import BoxMotion, FACE, TrackingGap, project


class Mask:
    def segment(self, frame, box):
        return frame[:,:,1]>80


class BoxMotionTests(unittest.TestCase):
    def setUp(self):
        self.k = np.float64([[740,0,320],[0,742,240],[0,0,1]])
        self.d = np.zeros(5)
        self.baseline = np.float64([-.11,0,0])
        self.rig = dict(K=[self.k]*2,D=[self.d]*2,R=np.eye(3),t=self.baseline)
        self.r = cv2.Rodrigues(np.float64([.27,-.23,.12]))[0]

    def render(self, t):
        p = project(FACE,self.r,np.float64(t),self.k,self.d)
        frame = np.full((480,640,3),30,np.uint8)
        cv2.fillConvexPoly(frame,np.int32(np.round(p)),(65,180,80),cv2.LINE_AA)
        return frame, p

    def test_metric_motion_and_stereo_fallback(self):
        tracker = BoxMotion(self.rig, Mask())
        t = np.float64([.01,.015,.64])
        first, corners = self.render(t)
        second,_ = self.render(t+self.baseline)
        _,matched,delta = tracker.measure(first,second,corners)
        self.assertIsNotNone(matched)
        np.testing.assert_allclose(delta,0)
        for i in range(1,6):
            shift = np.float64([.004,-.002,.002])*i
            moved,_ = self.render(t+shift)
            _,matched,delta = tracker.measure(moved,np.zeros_like(second))
            self.assertIsNone(matched)
        np.testing.assert_allclose(delta,shift*1000,atol=4)
        with self.assertRaises(ValueError):
            tracker.measure(np.zeros_like(first))

    def test_partial_mask_rejected_before_setting_origin(self):
        tracker = BoxMotion(self.rig, Mask())
        frame,corners = self.render([0,0,.65])
        with self.assertRaises(ValueError):
            tracker.measure(np.zeros_like(frame), initial=corners)
        self.assertIsNone(tracker.origin)

    def test_small_motion_with_one_hidden_corner_and_recovery(self):
        tracker = BoxMotion(self.rig,Mask())
        t = np.float64([.01,.015,.64])
        first,points = self.render(t)
        tracker.measure(first,initial=points)
        origin = tracker.origin.copy()
        shift = np.float64([.008,-.003,0])
        moved,expected = self.render(t+shift)
        occluded = moved.copy()
        x,y = np.rint(expected[0]).astype(int)
        cv2.rectangle(occluded,(x-15,y-15),(x+15,y+15),(110,110,110),-1)
        pixels,_,delta = tracker.measure(occluded)
        np.testing.assert_allclose(pixels,expected,atol=2)
        np.testing.assert_allclose(delta,shift*1000,atol=3)
        with self.assertRaises(TrackingGap):
            tracker.measure(np.zeros_like(first))
        _,_,delta = tracker.measure(moved)
        np.testing.assert_array_equal(tracker.origin,origin)
        np.testing.assert_allclose(delta,shift*1000,atol=4)
