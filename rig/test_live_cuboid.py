import unittest

import cv2
import numpy as np

from pose.fusion import Pose, SIGNS
from rig.box_motion import TrackingGap
from rig.face_recognition import front_faces
from rig.live_cuboid import CuboidMotion, table_heading
from rig.turn_counter import TurnCounter


class Mask:
    def segment(self, roi, prompt):
        return roi[:,:,0]<150


class CuboidTests(unittest.TestCase):
    def test_dark_front_face_with_an_incomplete_edge_outline(self):
        frame = np.full((360, 640, 3), 145, np.uint8)
        cv2.rectangle(frame, (330, 140), (440, 250), (24, 24, 24), -1)
        frame = cv2.GaussianBlur(frame, (0, 0), 4.5)
        expected = [[330, 140], [440, 140], [440, 250], [330, 250]]
        candidates = front_faces(frame)
        self.assertEqual(len(candidates), 1)
        np.testing.assert_allclose(candidates[0], expected, atol=6)

    def test_table_heading_is_about_initial_vertical_in_a_tilted_camera(self):
        initial = cv2.Rodrigues(np.array([.37,-.25,.16]))[0]
        for angle in (-135,-90,0,65,90,135):
            turn = cv2.Rodrigues(np.array([0.,-np.deg2rad(angle),0.]))[0]
            self.assertAlmostEqual(table_heading(initial,initial@turn),angle)
        tilt = cv2.Rodrigues(np.array([0.,0.,np.pi/2]))[0]
        self.assertTrue(np.isnan(table_heading(initial,initial@tilt)))

    def test_turn_in_place_then_translate_and_lose_second_view(self):
        cam = np.float64([[760,0,320],[0,760,240],[0,0,1]])
        r = cv2.Rodrigues(np.float64([.01,.26,0]))[0]
        tracker = CuboidMotion(dict(R=r,t=[-.17,0,0],K=[cam,cam],D=[np.zeros(5)]*2,size=(640,480)),Mask())
        center = np.float64([.01,-.02,.65])
        def render(pose, i):
            pix = tracker.pixels(pose,i)
            xyz = tracker.box.vertices@pose.rotation.T+pose.translation
            order = []
            for axis in (0,1,2):
                for side in (-1,1):
                    ids = np.flatnonzero(SIGNS[:,axis]==side)
                    order.append((np.mean((xyz[ids]-tracker.views[i].center)@tracker.views[i].rotation[2]),axis,ids))
            frame = np.full((480,640,3),230,np.uint8)
            for _,axis,ids in sorted(order,key=lambda a:-a[0]):
                poly = cv2.convexHull(np.int32(np.round(pix[ids])))
                cv2.fillConvexPoly(frame,poly,(40+25*axis,)*3)
            return frame
        for j in range(10):
            rot = cv2.Rodrigues(np.float64([.12,.18+j*.04,.04]))[0]
            pose = Pose(rot,center+([.012,0,0] if j==9 else np.zeros(3)))
            frames = [render(pose,i) for i in range(2)]
            initial = tracker.pixels(pose,0)[[0,4,6,2]] if j==0 else None
            overlays,delta,angles = tracker.measure(*frames,initial=initial)
            self.assertTrue(all(m.sum()>=3 for _,m in overlays))
            np.testing.assert_allclose(delta,[12 if j==9 else 0,0,0],atol=4)
        self.assertGreater(abs(angles[1]),12)
        saved = tracker.last
        with self.assertRaises(TrackingGap):
            tracker.measure(frames[0],np.full_like(frames[1],230))
        self.assertIs(tracker.last,saved)
        counter = TurnCounter()
        for j in range(31):
            yaw = cv2.Rodrigues(np.float64([0,np.deg2rad(12*j),0]))[0]
            pose = Pose(yaw@cv2.Rodrigues(np.float64([.12,.18,.04]))[0],center)
            frames = [render(pose,i) for i in range(2)]
            pts = tracker.pixels(pose,0)[[0,4,6,2]] if j==0 else None
            tracker.measure(*frames,initial=pts)
            counter.update(tracker.last.rotation,1+j*150_000_000)
        self.assertEqual(counter.completed,1)
        self.assertAlmostEqual(counter.degrees,360,delta=5)

    def test_reverse_and_gap_do_not_complete_partial_turns(self):
        counter = TurnCounter()
        for j,angle in enumerate([*range(0,181,10),*range(170,-1,-10),*range(10,241,10)]):
            counter.update(cv2.Rodrigues(np.float64([0,0,np.deg2rad(angle)]))[0],j*100_000_000)
        counter.interrupt()
        self.assertAlmostEqual(counter.last_segment,240)
        for j,angle in enumerate(range(240,361,10)):
            counter.update(cv2.Rodrigues(np.float64([0,0,np.deg2rad(angle)]))[0],10_000_000_000+j*100_000_000)
        self.assertEqual(counter.completed,0)
