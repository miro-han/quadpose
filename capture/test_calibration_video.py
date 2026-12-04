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
    def board_observation(self, time_ms, delays=(0, 25, 60), cam3_dx=0):
        pattern = (np.indices((110, 140)).sum(0)%2*255).astype(np.uint8)
        image = cv2.cvtColor(pattern, cv2.COLOR_GRAY2BGR)
        points = np.indices((6,8)).transpose(1,2,0).reshape(-1,2).astype(np.float32)*8+20
        validated = {}
        for slot, delay in enumerate(delays, 1):
            view = BoardFrame({}, {}, 0, (image, 1, (time_ms+delay)*1_000_000))
            offset = [cam3_dx if slot == 3 else 0, 0]
            validated[slot] = view, np.float32(points+offset)
        return validated

    def test_all_cameras_must_have_an_overlapping_stationary_interval(self):
        sampler = VideoSampler()
        for time_ms in (1000, 1150, 1350):
            action, _ = sampler.select(self.board_observation(time_ms), [], require_stable=True)
            self.assertEqual(action, 'wait')
        action, views = sampler.select(self.board_observation(1420), [], require_stable=True)
        self.assertEqual(action, 'accept')
        self.assertEqual(set(views), {1, 2, 3})
        self.assertFalse(sampler.anchor)
        self.assertEqual(sampler.last_accept_ns, 1_420_000_000)

    def test_motion_in_one_camera_and_interrupted_observations_restart_hold(self):
        sampler = VideoSampler()
        for time_ms, shift in ((1000, 0), (1200, 0), (1380, 8), (1600, 8),
                               (3500, 8), (3500, 8), (3700, 8)):
            self.assertEqual(sampler.select(self.board_observation(time_ms, cam3_dx=shift),
                                            [], require_stable=True)[0], 'wait')
        self.assertEqual(sampler.select(self.board_observation(3910, cam3_dx=8),
                                        [], require_stable=True)[0], 'accept')

    def test_native_sync_limit_and_three_camera_board_loss(self):
        sampler = VideoSampler()
        views = self.board_observation(1000, (0, 10, 35))
        self.assertEqual(sampler.select(self.board_observation(1000), [])[0], 'wait')
        self.assertEqual(sampler.select(views, [])[0], 'accept')
        for time_ms in (2000, 2250):
            self.assertEqual(sampler.select(self.board_observation(time_ms), [], True)[0], 'wait')
        self.assertEqual(sampler.select(self.board_observation(2450, (0, 40, 121)), [], True)[0], 'wait')
        self.assertFalse(sampler.anchor)
        self.assertEqual(sampler.select(self.board_observation(2600), [], True)[0], 'wait')
        self.assertEqual(sampler.select({}, [], True)[0], 'wait')
        self.assertFalse(sampler.anchor)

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
