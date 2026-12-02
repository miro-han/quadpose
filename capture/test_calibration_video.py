import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from capture.calibration_video import VideoSampler, solve_recorded
from capture.live_board import BoardFrame
from rig.box_pair import PLAIN_BOARD


class VideoTests(unittest.TestCase):
    def test_two_recorded_views_to_metric_rig(self):
        k = np.float64([[720,0,400],[0,710,300],[0,0,1]])
        baseline = np.array([-.11,.004,.003])
        rotation = cv2.Rodrigues(np.array([.01,.13,.012]))[0]
        tile = np.kron(np.indices((7,9)).sum(0)%2,np.ones((50,50))).astype(np.uint8)*255
        pixels = np.float32([[0,0],[450,0],[450,350],[0,350]])
        obj = np.float32([[-1,-1,0],[8,-1,0],[8,6,0],[-1,6,0]])*.025
        rng = np.random.default_rng(53)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            samples = []
            for slot in (1,2):
                rng = np.random.default_rng(53)
                writer = cv2.VideoWriter(str(directory/f'camera_{slot}.avi'),cv2.VideoWriter_fourcc(*'MJPG'),
                                         15,(800,600))
                self.assertTrue(writer.isOpened())
                with (directory/f'camera_{slot}_timestamps.csv').open('w',newline='') as stream:
                    rows = csv.writer(stream)
                    rows.writerow(['host_monotonic_ns','video_frame_index'])
                    for i in range(18):
                        r = cv2.Rodrigues(rng.uniform(-.55,.55,3))[0]
                        t = rng.uniform([-.19,-.15,.62],[.09,.09,.93])
                        if slot==2:
                            r,t = rotation@r, rotation@t+baseline
                        dest = cv2.projectPoints(obj,cv2.Rodrigues(r)[0],t,k,None)[0].reshape(4,2)
                        h = cv2.getPerspectiveTransform(pixels,dest)
                        gray = cv2.warpPerspective(tile,h,(800,600),borderValue=255)
                        writer.write(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR))
                        stamp = 100000*i+slot
                        rows.writerow([stamp,i])
                        if slot==1:
                            samples.append(dict(video_session='.',host_monotonic_ns=[stamp,stamp+1],
                                                ids=list(range(48)),auto_order=True))
                writer.release()
            rig = solve_recorded(samples,dict(devices=['a','b'],size=[800,600],board=PLAIN_BOARD),directory)
            self.assertEqual(rig['calibration_sources']['video_frames'],36)
            np.testing.assert_allclose(rig['t'],baseline,atol=.004)

    def test_sequential_hold_and_duplicate(self):
        rng = np.random.default_rng(9)
        image = rng.integers(0,255,(120,160,3),dtype=np.uint8)
        pts = np.indices((6,8)).transpose(1,2,0).reshape(-1,2).astype(np.float32)*8+20
        sampler = VideoSampler()
        def take(slot, seconds, shift=0, samples=()):
            view = BoardFrame({}, {}, 0,(image,1,int(seconds*1e9)))
            return sampler.select({slot:(view,pts+shift)}, samples)[0]
        self.assertEqual(take(1,1),'wait')
        self.assertEqual(take(1,1.4),'switch2')
        self.assertEqual(take(2,2),'wait')
        self.assertEqual(take(2,2.4),'switch1')
        self.assertEqual(take(1,3,12),'wait')
        self.assertEqual(take(1,3.4,12),'wait')
        self.assertIsNone(sampler.first)
        self.assertEqual(take(1,4),'wait')
        self.assertEqual(take(1,4.5,samples=[dict(xy=[pts,pts])]),'wait')
