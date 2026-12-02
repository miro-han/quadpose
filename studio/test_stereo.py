import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from capture.camera_core import Recording
from capture.live_board import BoardFrame
from pose.fusion import EDGES, Pose, visible
from rig.box_pair import PLAIN_BOARD
from rig.common import write_json
from rig.live_cuboid import CuboidMotion
from studio.stereo import StereoSession
from studio.motion_library import MotionLibrary


class FrameSource:
    def __init__(self, path):
        self.device = {'path': path}
        self.actual = {'size_px': [800, 600]}
        self.frame = np.full((600, 800, 3), 225, np.uint8)
        self.stamp = 0

    def snapshot(self):
        return self.frame, 1, self.stamp, 30., '연결됨', ''

    def recent_frames(self):
        return [(self.stamp, 1, self.stamp, self.frame)]


class StudioStereoTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.meta = dict(devices=['a', 'b'], size=[800, 600], board=PLAIN_BOARD)
        k = [[760., 0., 400.], [0., 760., 300.], [0., 0., 1.]]
        self.rig = dict(**self.meta, K=[k, k], D=[[0.]*5]*2, R=np.eye(3).tolist(),
                        t=[-.12, 0., 0.], calibration_id='fixture')
        write_json(self.folder / 'active.json', dict(meta=self.meta, rig=self.rig))
        self.workers = {i: FrameSource(path) for i, path in enumerate(self.meta['devices'], 1)}

    def connect(self):
        session = StereoSession(self.workers, self.folder)
        self.addCleanup(session.thread.join, 3)
        self.addCleanup(session.closed.set)
        self.wait_for(lambda: session.status()['phase'] != 'waiting')
        return session

    def wait_for(self, condition):
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            if condition():
                return
            time.sleep(.02)
        self.fail('Timed out waiting for stereo state')

    def test_new_device_requires_its_own_calibration(self):
        self.workers[2].device['path'] = 'different-device'
        session = self.connect()
        self.assertEqual(session.status()['phase'], 'needs_calibration')
        with self.assertRaises(ValueError):
            session.freeze()

    def test_frozen_pair_pose_and_missing_view(self):
        session = self.connect()
        geometry = CuboidMotion(self.rig, None)
        truth = Pose(cv2.Rodrigues(np.float64([.2, .24, .06]))[0], np.float64([-.02, -.015, .62]))
        for i, worker in self.workers.items():
            camera = geometry.views[i-1]
            pixels = geometry.pixels(truth, i-1)
            for a, b in EDGES[visible(geometry.box, truth, camera)[2]]:
                p, q = np.int32(np.round(pixels[[a, b]] * 16))
                cv2.line(worker.frame, p, q, (45, 45, 45), 2, cv2.LINE_AA, shift=4)
        stamp = time.perf_counter_ns()
        self.workers[1].stamp = stamp - 2_000_000
        self.workers[2].stamp = stamp
        shot = session.freeze()
        points = geometry.pixels(truth, 0)[[0,4,6,2]] / [799, 599]
        with self.assertRaises(ValueError):
            session.start('expired', points)
        session.start(shot['token'], points)
        status = session.status()
        self.assertEqual(status['phase'], 'tracking')
        np.testing.assert_allclose(status['pose']['delta_mm'], [0., 0., 0.])
        np.testing.assert_allclose(status['pose']['center_mm'], session.tracker.last.translation * 1000)
        self.assertEqual(status['history'][0]['t'], 0)
        self.assertEqual(status['pose']['skew_ms'], 2.)
        preview = session.preview()
        self.assertEqual(preview.shape, (270, 720, 3))
        self.assertTrue(np.any(preview[:, :, 1] > preview[:, :, 0]))

        cameras = {i: dict(device=w.device, actual=w.actual) for i, w in self.workers.items()}
        rec = Recording(self.folder / 'takes', cameras, 30)
        rec.begin()
        try:
            session.attach_take(rec)
            stamp = time.perf_counter_ns()
            for i, worker in self.workers.items():
                worker.stamp = stamp
                rec.push(i, 2, stamp, time.time_ns(), worker.frame)
            self.wait_for(lambda: stamp in session.take.samples)
        finally:
            rec.finish()
            session.detach_take()
        self.wait_for(lambda: '완료' in rec.motion_status)
        self.assertTrue((rec.folder / 'calibration.json').exists())
        self.assertTrue((rec.folder / 'motion_result.png').exists())
        row = np.genfromtxt(rec.folder / 'motion_pose.csv', delimiter=',', names=True)
        self.assertTrue(np.isfinite(row['delta_x_mm']))
        library = MotionLibrary(self.folder)
        library.add_root(rec.folder.parent)
        key = MotionLibrary(self.folder).list()[0]['id']
        sample = library.samples(key)['rows'][0]
        np.testing.assert_allclose(sample['center'], session.tracker.last.translation * 1000, atol=.001)
        self.assertEqual(sample['frame1'], 0)
        self.assertIsNotNone(library.frame(key, 2, 0))
        self.wait_for(lambda: session.status()['pose'] is None)
        self.assertIn('측정 보류', session.status()['message'])
        self.assertIsNone(session.status()['history'][-1]['delta'])

    def test_archived_displacement_and_missing_pair(self):
        take = self.folder / 'recordings' / 'legacy'
        write_json(take / 'session.json', dict(status='completed', start_monotonic_ns=0,
                                               stop_monotonic_ns=1_000_000_000))
        (take / 'motion_pose.csv').write_text(
            'time_s,camera1_frame,camera2_frame,delta_x_mm,delta_y_mm,delta_z_mm\n'
            '0.1,0,1,0,2,-3\n0.2,1,nan,nan,nan,nan\n', encoding='utf8')
        library = MotionLibrary(self.folder)
        key = library.list()[0]['id']
        result = library.samples(key)
        self.assertEqual(result['rows'][0]['delta'], [0., 2., -3.])
        self.assertIsNone(result['rows'][0]['center'])
        self.assertIsNone(result['rows'][1]['delta'])
        self.assertIsNone(result['rows'][1]['frame2'])
        self.assertEqual(result['replay']['phase'], 'unavailable')

    def test_calibrate_from_two_checkerboard_images(self):
        session = self.connect()
        session.calibrate()
        k = np.float64(self.rig['K'][0])
        tile = np.kron(np.indices((7, 9)).sum(0) % 2, np.ones((50, 50))).astype(np.uint8) * 255
        pixels = np.float32([[0, 0], [450, 0], [450, 350], [0, 350]])
        board = np.float32([[-1,-1,0], [8,-1,0], [8,6,0], [-1,6,0]]) * .025
        rng = np.random.default_rng(53)
        for j in range(35):
            rotation = rng.uniform(-.5, .5, 3)
            translation = rng.uniform([-.12, -.13, .65], [.11, .09, .91])
            views = {}
            for i, worker in self.workers.items():
                offset = np.array(self.rig['t']) * (i-1)
                dest = cv2.projectPoints(board, rotation, translation + offset, k, None)[0]
                matrix = cv2.getPerspectiveTransform(pixels, dest.reshape(4, 2))
                gray = cv2.warpPerspective(tile, matrix, (800, 600), borderValue=255)
                frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                data = (frame, j, (j+1)*1_000_000_000, 30., '연결됨', '')
                views[i] = BoardFrame(worker.device, worker.actual, 0, data)
            session.calibration_step(views, session.epoch)
            if session.phase == 'ready':
                break
        self.assertEqual(session.phase, 'ready')
        self.assertNotEqual(session.rig['calibration_id'], 'fixture')
        np.testing.assert_allclose(session.rig['t'], self.rig['t'], atol=.005)
        reopened = self.connect()
        self.assertEqual(reopened.status()['calibration_id'], session.rig['calibration_id'])
