from importlib.util import find_spec
import io
import tempfile
import time
import threading
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from capture.camera_core import Recording
from capture.live_board import BoardFrame
from pose.fusion import EDGES, Pose, visible
from rig.box_pair import PLAIN_BOARD
from rig.common import load_json, write_json
from rig.live_cuboid import CuboidMotion
from studio.stereo import StereoSession
from studio.motion_library import MotionLibrary


class StudioListenerTests(unittest.TestCase):
    def test_mjpeg_subscribers_share_encodes_and_can_skip_obsolete_frames(self):
        from studio.server import MonitorPreview
        seq = 1
        frame = np.zeros((12, 16, 3), np.uint8)
        preview = MonitorPreview(lambda _: (frame, seq), 640)
        with patch('studio.server.time.monotonic', side_effect=[1., 1.01, 1.02, 2., 2.01]), \
             patch('studio.server._encode_jpeg', side_effect=[b'one', b'three']) as encode:
            self.assertEqual(preview.read(None), (1, b'one'))
            seq = 2
            self.assertEqual(preview.read(None), (1, b'one'))
            self.assertEqual(preview.read(1), (1, None))
            seq = 3
            self.assertEqual(preview.read(1), (3, b'three'))
            self.assertEqual(preview.read(None), (3, b'three'))
            self.assertEqual(encode.call_count, 2)

    def test_second_server_cannot_share_the_active_port(self):
        from studio.server import StudioHTTPServer
        with StudioHTTPServer(('127.0.0.1', 0), BaseHTTPRequestHandler) as first:
            with self.assertRaises(OSError):
                with StudioHTTPServer(first.server_address, BaseHTTPRequestHandler):
                    pass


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
        self.assertEqual(session.scene()['cameras'], [])
        with self.assertRaises(ValueError):
            session.freeze()

    def test_raw_take_snapshots_ready_calibration_without_attaching_pose_writer(self):
        from types import SimpleNamespace
        session = self.connect()
        recording = SimpleNamespace(folder=self.folder/'raw')
        session.attach_take(recording)
        self.assertEqual(load_json(recording.folder/'calibration.json')['rig'], self.rig)
        self.assertIsNone(session.take)

    def test_vision_preview_requires_an_acquired_shape(self):
        session = self.connect()
        self.assertIsNone(session.scene(preview_model='vision')['shape_id'])
        with self.assertRaises(ValueError):
            session.start_automatic(model='vision')
        self.assertIsNone(session.tracker)
        self.assertEqual(session.phase,'ready')

    def test_slow_detection_is_rechecked_on_a_new_bundle_before_publication(self):
        from rig.frame_motion import FrameMotion
        session = self.connect()
        entered, release = threading.Event(), threading.Event()
        pose = Pose(np.eye(3), np.array([0., 0., .7]))
        def measure(tracker, frames, stamps, history):
            if not entered.is_set():
                entered.set()
                release.wait(2)
            tracker.origin = tracker.rotation_origin = tracker.last = pose
            tracker.used_slots, tracker.source = (1,2), 'face'
            return [None,None], np.zeros(3), [0.,0.,0.]

        def deliver():
            stamp = time.perf_counter_ns()
            for worker in self.workers.values():
                worker.stamp = stamp
            return stamp

        with patch.object(FrameMotion, 'measure', measure), patch.object(session, 'measured', wraps=session.measured) as publish:
            session.start_automatic(assist=False)
            self.assertTrue(session.status()['independent_camera_flow'])
            deliver()
            try:
                self.assertTrue(entered.wait(2))
                time.sleep(.38)
                fresh = deliver()
            finally:
                release.set()
            self.wait_for(lambda: session.last_measurement_stamp == fresh)
            self.assertEqual([call.args[0][1].data[2] for call in publish.call_args_list], [fresh])

    def test_automatic_tracking_records_cam02_03_without_a_cam01_clock(self):
        self.workers[3] = FrameSource('c')
        meta = dict(self.meta, devices=['a','b','c'])
        rig = dict(self.rig, **meta, K=self.rig['K'][:1]*3, D=self.rig['D'][:1]*3,
                   R=cv2.Rodrigues(np.array([.01,.12,-.03]))[0].tolist(),
                   third=dict(R=cv2.Rodrigues(np.array([-.05,-.1,.04]))[0].tolist(), t=[.10,-.035,0.]))
        write_json(self.folder/'active.json', dict(meta=meta, rig=rig))
        session = self.connect()
        layout = session.scene()
        self.assertIsNone(layout['tracking_origin_mm'])
        self.assertIsNone(layout['pose'])
        self.assertNotIn('cameras', session.scene(known_calibration=layout['calibration_id']))
        self.assertEqual([c['slot'] for c in layout['cameras']], [1,2,3])
        extrinsics = [(np.eye(3), np.zeros(3)), (rig['R'], rig['t']), (rig['third']['R'],rig['third']['t'])]
        for camera, (rot, offset), k in zip(layout['cameras'], extrinsics, rig['K']):
            rot = np.array(rot)
            np.testing.assert_allclose(rot @ np.array(camera['center_mm'])/1000 + offset, 0, atol=1e-12)
            np.testing.assert_allclose(rot @ camera['forward'], [0,0,1], atol=1e-12)
            local = np.array(camera['image_plane_mm'])/1000 @ rot.T + offset
            np.testing.assert_allclose(local[:,2], .1)
            uv = local @ np.transpose(k)
            np.testing.assert_allclose(uv[:,:2]/uv[:,2:], [[0,0],[799,0],[799,599],[0,599]], atol=1e-8)
        geometry = CuboidMotion(rig,None)
        truth = Pose(cv2.Rodrigues(np.array([.2,.24,.06]))[0],np.array([-.02,-.015,.62]))
        for i, worker in self.workers.items():
            uv = np.int32(np.round(16*geometry.pixels(truth,i-1)))
            for a,b in EDGES[visible(geometry.box,truth,geometry.views[i-1])[2]]:
                cv2.line(worker.frame,uv[a],uv[b],(45,45,45),2,cv2.LINE_AA,shift=4)
        session.start_automatic()
        cameras = {s:dict(device=w.device,actual=w.actual) for s,w in self.workers.items()}
        rec = Recording(self.folder/'recordings',cameras,30)
        rec.begin()
        try:
            session.attach_take(rec)
            stamp = time.perf_counter_ns()
            self.workers[1].stamp = stamp-500_000_000
            for s in (2,3):
                self.workers[s].stamp = stamp
                rec.push(s,2,stamp,time.time_ns(),self.workers[s].frame)
            self.wait_for(lambda: stamp in session.take.samples)
            self.assertEqual(session.status()['pose']['used_slots'], [2,3])
            self.assertEqual(session.status()['pose_frame_slot'], 1)
            with patch('studio.stereo.time.perf_counter_ns', return_value=stamp+100_000_000):
                scene = session.scene()
                self.assertAlmostEqual(scene['scene_time_s'] - scene['pose']['t'], .1)
                np.testing.assert_allclose(scene['pose']['rotation'], scene['reference']['rotation'])
                np.testing.assert_allclose(scene['reference']['rotation'], truth.rotation, atol=.08)
                np.testing.assert_allclose(scene['pose']['delta'], [0.,0.,0.])
                self.assertEqual(scene['pose']['used_slots'], [2,3])
                np.testing.assert_allclose(np.array(scene['tracking_origin_mm']) + scene['pose']['delta'], scene['pose']['center_mm'])
                self.assertEqual(scene['trail'], [dict(t=0., delta=scene['pose']['delta'])])
                self.assertEqual(session.scene(scene['trail_id'], 1)['trail'], [])
                self.assertEqual(session.scene('old-session', 1)['trail'], scene['trail'])
            with patch('studio.stereo.time.perf_counter_ns', return_value=stamp+351_000_000):
                self.assertIsNone(session.scene()['pose'])
            np.testing.assert_allclose(session.status()['pose']['segment_deg'], 0, atol=1e-7)
            with session.lock, patch('studio.stereo.time.perf_counter_ns', return_value=stamp+100_000_000):
                session.start_rotation_segment()
                self.assertEqual(session.status()['phase'], 'tracking')
                self.assertEqual(session.segment_id, 1)
            with session.lock, patch('studio.stereo.time.perf_counter_ns', return_value=stamp+400_000_000):
                with self.assertRaises(ValueError):
                    session.start_rotation_segment()
            np.testing.assert_allclose(session.status()['pose']['object_to_cam1_rotation'], truth.rotation, atol=.08)
            self.assertEqual(session.preview().shape[1],1080)
        finally:
            rec.finish()
            session.detach_take()
        self.wait_for(lambda: '완료' in rec.motion_status)
        library = MotionLibrary(self.folder)
        payload = library.samples(library.list()[0]['id'])
        self.assertEqual(payload['camera_times'][0], [])
        self.assertEqual(payload['scene_cameras'], layout['cameras'])
        np.testing.assert_allclose(payload['tracking_origin_mm'], scene['tracking_origin_mm'], atol=1e-6)
        self.assertEqual(payload['rotation_frame_slot'], 1)
        np.testing.assert_allclose(payload['scene_reference']['rotation'], truth.rotation, atol=.08)
        row, = payload['rows']
        self.assertEqual(row['segment_id'], 0)
        np.testing.assert_allclose(row['segment'], 0, atol=1e-7)
        self.assertEqual((row['frame1'],row['frame2'],row['frame3']), (None,0,0))
        self.assertEqual(row['used_slots'], [2,3])
        np.testing.assert_allclose(row['center'],truth.translation*1000,atol=4)
        stamp = time.perf_counter_ns()
        for worker in self.workers.values():
            worker.stamp = stamp
        self.wait_for(lambda: (session.status()['pose'] or {}).get('used_slots') == [1,2,3])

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
        self.assertEqual((rec.folder / 'motion_result.png').exists(), find_spec('matplotlib') is not None)
        row = np.genfromtxt(rec.folder / 'motion_pose.csv', delimiter=',', names=True)
        self.assertTrue(np.isfinite(row['delta_x_mm']))
        library = MotionLibrary(self.folder)
        library.add_root(rec.folder.parent)
        key = MotionLibrary(self.folder).list()[0]['id']
        payload = library.samples(key)
        sample = payload['rows'][0]
        quaternion = [row['object_to_cam1_q'+axis] for axis in 'wxyz']
        self.assertAlmostEqual(np.linalg.norm(quaternion), 1., places=8)
        for name in ('take_delta', 'extrinsic', 'intrinsic'):
            np.testing.assert_allclose(sample[name], 0., atol=1e-7)
        self.assertAlmostEqual(row['frd_intrinsic_yaw_deg'], 0., places=7)
        np.testing.assert_allclose(payload['scene_reference']['rotation'], truth.rotation, atol=.08)
        np.testing.assert_allclose(sample['center'], session.tracker.last.translation * 1000, atol=.001)
        self.assertEqual(sample['frame1'], 0)
        self.assertIsNotNone(library.frame(key, 2, 0))
        self.wait_for(lambda: session.status()['pose'] is None)
        self.assertIn('측정 보류', session.status()['message'])
        self.assertIsNone(session.status()['history'][-1]['delta'])
        scene = session.scene()
        self.assertIsNone(scene['pose'])
        self.assertIsNone(scene['trail'][-1]['delta'])

    def test_assist_records_interpolation_frames_and_keeps_the_primary_reference(self):
        from rig.async_pose.fusion import Result
        from rig.rotation_angles import rpy_matrix
        from studio.pose_assist import AssistSample
        session = self.connect()
        session.closed.set()
        session.thread.join(3)
        session.start_automatic()
        tracker = session.tracker
        tracker.last = tracker.origin = tracker.rotation_origin = Pose(np.eye(3), np.array([.01, .02, .7]))
        cameras = {s:dict(device=w.device, actual=w.actual) for s,w in self.workers.items()}
        rec = Recording(self.folder/'recordings', cameras, 30)
        rec.begin()
        try:
            session.attach_take(rec)
            stamp = time.perf_counter_ns()
            times = {1:(stamp, stamp+20_000_000), 2:(stamp+10_000_000,)}
            views = {}
            for slot, stamps in times.items():
                w = self.workers[slot]
                for i,t in enumerate(stamps):
                    rec.push(slot, i+1, t, time.time_ns(), w.frame)
                w.stamp = stamps[0]
                views[slot] = BoardFrame(w.device, w.actual, 0, w.snapshot())
            base = Result(stamp, tracker.last, (1,2))
            candidate = Result(stamp+10_000_000, Pose(rpy_matrix([12,0,0]), tracker.last.translation+.001), (1,2))
            packet = AssistSample(candidate, views, {1:times[1], 2:(times[2][0],)*2})
            session.assist.primary(base)
            session.assist.gate.observe(base, primary=False)
            session.assist.latest = packet
            with patch('studio.stereo.time.perf_counter_ns', return_value=stamp+30_000_000):
                self.assertTrue(session.publish_assist(stamp+30_000_000))
                self.assertFalse(session.publish_assist(stamp+30_000_000))
            np.testing.assert_allclose(tracker.last.rotation, np.eye(3))
            np.testing.assert_allclose(session.pose['rotation_deg'], [12.,0.,0.], atol=1e-6)
            self.assertEqual(session.pose['source'], 'assist')
        finally:
            rec.finish()
            with patch.dict('sys.modules', {'matplotlib.figure': None}):
                session.detach_take()
                self.wait_for(lambda: '완료' in rec.motion_status)
        self.assertIn('CSV 저장 완료 · 그래프 생성 실패', rec.motion_status)
        self.assertFalse((rec.folder/'motion_result.png').exists())
        library = MotionLibrary(self.folder)
        row, = [r for r in library.samples(library.list()[0]['id'])['rows'] if r['source']]
        self.assertEqual(row['source'], 'assist')
        self.assertEqual(row['output_age_ms'], 20.)
        self.assertEqual(row['t'], (candidate.stamp-rec.start_ns)/1e9)
        data = np.atleast_1d(np.genfromtxt(rec.folder/'motion_pose.csv', names=True, delimiter=','))
        event, = data[data['pose_source']==2]
        self.assertEqual((event['camera1_before_frame'], event['camera1_after_frame']), (0,1))
        from tools.inspect_assisted_take import summarize
        report = summarize(rec.folder)
        self.assertTrue(report['assist_enabled'])
        self.assertEqual((report['primary'], report['assist']), (0,1))

    def test_tracking_loop_hands_over_on_primary_failure_and_returns_to_primary(self):
        from rig.async_pose.fusion import Result
        from rig.box_motion import TrackingGap
        from rig.frame_motion import FrameMotion
        from studio.pose_assist import AssistSample, LivePoseAssist
        session = self.connect()
        mode = 'primary'
        pose = Pose(np.eye(3), np.array([0., 0., .7]))
        def measure(tracker, frames, stamps, history):
            if mode == 'gap':
                raise TrackingGap('test occlusion')
            tracker.origin = tracker.rotation_origin = tracker.last = pose
            tracker.used_slots, tracker.source = (1,2), 'face'
            return [None, None], np.zeros(3), None if mode == 'position_only' else [0., 0., 0.]
        def deliver():
            stamp = time.perf_counter_ns()
            for w in self.workers.values():
                w.stamp = stamp
            return stamp
        def observed(source):
            return (session.status()['pose'] or {}).get('source') == source
        with patch.object(LivePoseAssist, 'run', lambda self, rig: None), patch.object(FrameMotion, 'measure', measure):
            session.start_automatic()
            first = deliver()
            self.wait_for(lambda: observed('primary'))
            with session.lock:
                session.assist.gate.observe(Result(first,pose,(1,2)), primary=False)
                mode = 'gap'
                stamp = deliver()
                views = {s: BoardFrame(w.device, w.actual, 0, w.snapshot()) for s,w in self.workers.items()}
                session.assist.latest = AssistSample(Result(stamp,pose,(1,2)), views,
                                                     {s:(stamp,stamp) for s in views})
            self.wait_for(lambda: observed('assist'))
            mode = 'position_only'
            deliver()
            self.wait_for(lambda: observed('position_only'))
            self.assertIsNone(session.scene()['pose']['rotation'])
            with session.lock:
                position_stamp = session.last_measurement_stamp
                with patch('studio.stereo.time.perf_counter_ns', return_value=position_stamp):
                    readings = session.status()['readings']
                    self.assertFalse(readings['held_position'])
                    self.assertTrue(readings['held_rotation'])
                    self.assertEqual(readings['rotation_deg'], [0., 0., 0.])
                    session.mark_gap(position_stamp + 1)
                    self.assertIsNone(session.status()['pose'])
                    self.assertTrue(session.status()['readings']['held_position'])
                with patch('studio.stereo.time.perf_counter_ns', return_value=stamp+350_000_000):
                    self.assertIsNone(session.status()['readings']['rotation_deg'])
                with patch('studio.stereo.time.perf_counter_ns', return_value=position_stamp+350_000_000):
                    self.assertIsNone(session.status()['readings'])
            mode = 'primary'
            deliver()
            self.wait_for(lambda: observed('primary'))
            self.assertEqual(session.status()['assist_count'], 1)
            self.assertEqual(session.status()['primary_count'], 2)

    def test_archived_displacement_and_missing_pair(self):
        take = self.folder / 'recordings' / 'legacy'
        write_json(take / 'session.json', dict(status='completed', start_monotonic_ns=0,
                                               stop_monotonic_ns=1_000_000_000))
        (take / 'motion_pose.csv').write_text(
            'time_s,camera1_frame,camera2_frame,delta_x_mm,delta_y_mm,delta_z_mm\n'
            '0.1,0,1,0,2,-3\n0.2,1,nan,nan,nan,nan\n0.3,2,3,4,9,17\n', encoding='utf8')
        library = MotionLibrary(self.folder)
        key = library.list()[0]['id']
        (take / 'camera_2_timestamps.csv').write_text(
            'seconds_from_record_start\n0.080\n0.148\n0.211\n', encoding='utf8')
        result = library.samples(key)
        self.assertEqual(result['scene_cameras'], [])
        self.assertIsNone(result['tracking_origin_mm'])
        self.assertIsNone(result['rotation_frame_slot'])
        self.assertIsNone(result['scene_reference'])
        self.assertIsNone(result['rows'][0]['measured_rpy'])
        self.assertIsNone(result['rows'][0]['segment'])
        with self.assertRaises(ValueError):
            library.samples(key, segment_start=.1)
        self.assertEqual(result['rows'][0]['delta'], [0., 2., -3.])
        downloaded = np.genfromtxt(io.BytesIO(library.frd_csv(key)), delimiter=',', names=True)
        for axis, expected in zip('xyz', [20, 4, 7]):
            values = downloaded[f'frd_delta_{axis}_mm']
            np.testing.assert_allclose(values, [0., np.nan, expected])
        self.assertEqual(result['rows'][2]['take_delta'], [20., 4., 7.])
        self.assertTrue(np.isnan(downloaded['frd_intrinsic_yaw_deg']).all())
        self.assertIsNone(result['rows'][0]['center'])
        self.assertIsNone(result['rows'][1]['delta'])
        self.assertIsNone(result['rows'][1]['frame2'])
        self.assertEqual(result['camera_times'], [None, [.08, .148, .211]])
        self.assertEqual(result['replay']['phase'], 'unavailable')

    def test_replay_uses_the_recorded_rig_and_measured_displacement_origin(self):
        take = self.folder / 'recordings' / 'old-take'
        write_json(take / 'session.json', dict(status='completed', start_monotonic_ns=0, stop_monotonic_ns=1_000_000_000))
        table = ('time_s,delta_x_mm,delta_y_mm,delta_z_mm,center_x_mm,center_y_mm,center_z_mm\n'
                 '0,nan,nan,nan,nan,nan,nan\n0.5,20,-30,40,120,70,640\n')
        (take / 'motion_pose.csv').write_text(table, encoding='utf8')
        write_json(take / 'calibration.json', dict(rig=dict(self.rig, t=[0,-.25,0])))
        variant = take / 'reprocessed'
        variant.mkdir()
        (variant / 'motion_pose.csv').write_text(table, encoding='utf8')
        library = MotionLibrary(self.folder)
        original, reprocessed = library.list()
        sample = library.samples(original['id'])
        self.assertIsNone(sample['scene_reference'])
        self.assertEqual(sample['tracking_origin_mm'], [100,100,600])
        self.assertEqual([c['center_mm'] for c in sample['scene_cameras']], [[0,0,0],[0,250,0]])
        self.assertEqual(library.samples(reprocessed['id'])['scene_cameras'], [])
        write_json(variant / 'calibration.json', dict(rig={'R':[]}))
        self.assertEqual(library.samples(reprocessed['id'])['scene_cameras'], [])
        write_json(variant / 'calibration.json', dict(rig=self.rig, scene_shape_id='test-shape'))
        missing = library.samples(reprocessed['id'])
        self.assertEqual(missing['scene_shape_id'], 'test-shape')
        self.assertIsNone(missing['scene_shape'])
        snapshot = dict(id='test-shape', label='test', vertices_mm=[[0,0,0],[0,1,0],[1,0,0]], faces=[[0,1,2]])
        write_json(variant / 'scene_shape.json', snapshot)
        self.assertEqual(library.samples(reprocessed['id'])['scene_shape'], snapshot)
        self.assertIsNone(library.samples(original['id'])['scene_shape_id'])

    def test_rebase_recorded_rotation_across_vertical_pitch_and_a_gap(self):
        take = self.folder / 'recordings' / 'rotation'
        write_json(take / 'session.json', dict(status='completed', start_monotonic_ns=0,
                                               stop_monotonic_ns=2_000_000_000))
        from rig.rotation_angles import relative_rpy, rpy_matrix
        pivot = rpy_matrix([0, -90, 0])
        moved = relative_rpy(rpy_matrix([25, 0, 0]) @ pivot, None)
        table = take / 'motion_pose.csv'
        table.write_text('time_s,roll_deg,pitch_deg,yaw_deg,rotation_frame_slot,'
                         'segment_x_deg,segment_y_deg,segment_z_deg,segment_id\n'
                         '0,0,0,0,1,0,0,0,0\n0.5,0,-90,0,1,0,-90,0,0\n'
                         '0.6,nan,nan,nan,1,nan,nan,nan,nan\n'
                         f'1,{moved[0]},{moved[1]},{moved[2]},1,25,0,0,1\n', encoding='utf8')
        library = MotionLibrary(self.folder)
        key = library.list()[0]['id']
        rows = library.samples(key, segment_start=.5)['rows']
        self.assertIsNone(rows[0]['segment'])
        np.testing.assert_allclose(rows[1]['segment'], 0, atol=1e-7)
        self.assertIsNone(rows[2]['segment'])
        self.assertIsNone(rows[2]['measured_rpy'])
        np.testing.assert_allclose(rpy_matrix(rows[3]['measured_rpy']), rpy_matrix([25,0,0]) @ pivot, atol=1e-7)
        np.testing.assert_allclose(rows[3]['segment'], [25, 0, 0], atol=1e-7)
        with self.assertRaises(ValueError):
            library.samples(key, segment_start=.6)
        saved = library.samples(key)['rows']
        self.assertEqual([row['segment_id'] for row in saved], [0, 0, None, 1])
        self.assertEqual(saved[1]['segment'], [0, -90, 0])

    def test_calibrate_from_two_checkerboard_images(self):
        self.check_board_fit(2)

    def test_three_camera_calibration_uses_shared_reference(self):
        self.workers[3] = FrameSource('c')
        self.check_board_fit(3)

    def test_last_failed_validation_survives_next_frame(self):
        self.workers[3] = FrameSource('c')
        session = self.connect()
        session.calibrate()
        views = {i: BoardFrame(w.device, w.actual, 0, w.snapshot()) for i,w in self.workers.items()}
        points = np.zeros((48, 2), dtype=np.float32)
        detected = {i: points for i in views}
        def reject(*args, **kwargs):
            self.assertEqual(session.status()['calibration_progress']['stage'], 'solving')
            raise ValueError('독립 검증 오차 13.2 px')
        with session.lock:
            session.samples = [dict(ids=list(range(48)), xy=[points.tolist()] * 3)] * 11
            with patch('studio.stereo.inspect_views', return_value=detected), \
                    patch.object(session.sampler, 'select', return_value=('accept', None)), \
                    patch('studio.stereo.solve_pair', side_effect=reject):
                session.calibration_step(views, session.epoch)
            with patch('studio.stereo.inspect_views', return_value=detected | {3: None}):
                session.calibration_step(views, session.epoch)
            status = session.status()
        self.assertEqual(status['phase'], 'calibrating')
        self.assertIsNone(status['calibration_id'])
        self.assertEqual(status['samples'], 12)
        self.assertIn('CAM 03', status['message'])
        progress = status['calibration_progress']
        self.assertEqual(progress['cameras'][-1], dict(slot=3, corners=0))
        self.assertEqual(progress['last_validation'], dict(message='CAM 01·02 · 독립 검증 오차 13.2 px',
                                                           samples=12, attempt=1))
        session.reset()
        self.assertIsNone(session.status()['calibration_progress'])

    def check_board_fit(self, count):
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
                offset = np.array([.08, -.04, .01]) if i==3 else np.array(self.rig['t']) * (i-1)
                dest = cv2.projectPoints(board, rotation, translation + offset, k, None)[0]
                matrix = cv2.getPerspectiveTransform(pixels, dest.reshape(4, 2))
                gray = cv2.warpPerspective(tile, matrix, (800, 600), borderValue=255)
                frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                data = (frame, j, (j+1)*1_000_000_000, 30., '연결됨', '')
                views[i] = BoardFrame(worker.device, worker.actual, 0, data)
            for _ in range(3):
                session.calibration_step(views, session.epoch)
                for view in views.values():
                    frame, seq, stamp, *rest = view.data
                    view.data = (frame, seq+1, stamp+200_000_000, *rest)
            if session.phase == 'ready':
                break
        self.assertEqual(session.phase, 'ready')
        self.assertNotEqual(session.rig['calibration_id'], 'fixture')
        np.testing.assert_allclose(session.rig['t'], self.rig['t'], atol=.005)
        if count == 3:
            self.assertEqual(len(session.rig['K']), 3)
            np.testing.assert_allclose(session.rig['third']['t'], [.08, -.04, .01], atol=.006)
        reopened = self.connect()
        self.assertEqual(reopened.status()['calibration_id'], session.rig['calibration_id'])
        self.assertEqual(len(reopened.scene()['cameras']), count)
        self.assertEqual(reopened.scene()['cameras'], session.scene(known_calibration='old-calibration')['cameras'])

    def test_recognize_track_record_three_views_and_reject_missing_evidence(self):
        self.workers[3] = FrameSource('c')
        meta = dict(self.meta, devices=['a','b','c'])
        rig = dict(self.rig, **meta, third=dict(R=np.eye(3).tolist(), t=[.10,-.035,0.]))
        rig['K'] = [rig['K'][0]] * 3
        rig['D'] = [rig['D'][0]] * 3
        write_json(self.folder/'active.json', dict(meta=meta, rig=rig))
        session = self.connect()
        geometry = CuboidMotion(rig, None)

        def draw(pose):
            for i, worker in self.workers.items():
                worker.frame = np.full((600,800,3), 225, np.uint8)
                pixels = geometry.pixels(pose,i-1)
                for a,b in EDGES[visible(geometry.box,pose,geometry.views[i-1])[2]]:
                    p,q = np.int32(np.round(pixels[[a,b]] * 16))
                    cv2.line(worker.frame,p,q,(45,45,45),2,cv2.LINE_AA,shift=4)
            stamp = time.perf_counter_ns()
            for worker in self.workers.values():
                worker.stamp = stamp
            return stamp

        rotation = cv2.Rodrigues(np.float64([.2,.24,.06]))[0]
        pose = Pose(rotation, np.float64([-.02,-.015,.62]))
        from studio.server import StudioState
        from types import SimpleNamespace
        import threading
        api = StudioState.__new__(StudioState)
        api.stereo, api.lock, api.group = session, threading.RLock(), SimpleNamespace(recording=None)
        draw(pose)
        recognition = api.dispatch('stereo.recognize', {})
        self.assertTrue(recognition['verified'])
        source = next(v for v in recognition['sources'] if v['slot'] == recognition['source_slot'])
        self.assertEqual([v['slot'] for v in recognition['sources']], [1,2,3])
        session.start(recognition['token'], source['candidates'][0], source_slot=source['slot'])
        self.assertEqual(session.status()['slots'], [1,2,3])
        self.assertEqual(session.preview().shape[1], 1080)
        cameras = {i:dict(device=w.device, actual=w.actual) for i,w in self.workers.items()}
        rec = Recording(self.folder/'recordings', cameras, 30)
        rec.begin()
        try:
            session.attach_take(rec)
            moved = Pose(rotation @ cv2.Rodrigues(np.float64([0,.045,0]))[0], pose.translation + [.003,0,0])
            stamp = draw(moved)
            for i,w in self.workers.items():
                rec.push(i,2,stamp,time.time_ns(),w.frame)
            self.wait_for(lambda: stamp in session.take.samples)
            self.assertGreater(np.linalg.norm(session.status()['pose']['rotation_deg']), .5)
            self.assertEqual(len(session.status()['history'][-1]['rotation']), 3)
        finally:
            rec.finish()
            session.detach_take()
        self.wait_for(lambda:'완료' in rec.motion_status)
        library = MotionLibrary(self.folder)
        result = library.samples(library.list()[0]['id'])
        self.assertEqual(result['cameras'], [True,True,True])
        self.assertEqual(result['rows'][0]['frame3'], 0)
        self.assertTrue(all(np.isfinite(result['rows'][0]['rotation'])))
        self.workers[3].frame = np.full((600,800,3), 220, np.uint8)
        stamp = time.perf_counter_ns()
        for worker in self.workers.values():
            worker.stamp = stamp
        self.wait_for(lambda: session.status()['pose'] is None)
        self.assertIsNone(session.status()['history'][-1]['rotation'])
        with session.lock:
            stamp = time.perf_counter_ns()
            for i, worker in self.workers.items():
                worker.frame = np.full((600, 800, 3), 40 * i, np.uint8)
                worker.stamp = stamp
            frame, revision = session.preview_update(None)
            self.assertEqual(frame.shape, (270, 1080, 3))
            np.testing.assert_array_equal(frame[20, [180, 540, 900], 1], [40, 80, 120])
            self.assertTrue(np.array_equal(frame[:, :, 0], frame[:, :, 1]))
            self.assertIsNone(session.preview_update(revision)[0])

            self.workers[1].stamp -= 3_000_000_000
            self.workers[3].frame[:] = 175
            self.workers[3].stamp += 1
            frame, _ = session.preview_update(revision)
            np.testing.assert_array_equal(frame[20, [180, 540, 900], 1], [0, 80, 175])
            self.assertIsNone(session.status()['pose'])
        draw(moved)
        self.wait_for(lambda: session.status()['pose'] is not None)
        frame = session.preview()
        self.assertTrue(np.any(frame[:, :, 1] > frame[:, :, 0]))


class MotionVariantTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        k = [[760., 0., 400.], [0., 760., 300.], [0., 0., 1.]]
        self.meta = dict(devices=['a', 'b', 'c'], size=[800, 600], board=PLAIN_BOARD)
        self.rig = dict(
            **self.meta,
            K=[k, k, k],
            D=[[0.] * 5] * 3,
            R=cv2.Rodrigues(np.array([.01, .12, -.03]))[0].tolist(),
            t=[-.12, 0., 0.],
            third=dict(R=cv2.Rodrigues(np.array([-.05, -.1, .04]))[0].tolist(), t=[.10, -.035, 0.]),
            calibration_id='variant-fixture',
        )

    def _write_take(self, name='take-one', *, frames_by_slot=None):
        take = self.root / 'recordings' / name
        take.mkdir(parents=True, exist_ok=True)
        cams = {
            str(s): dict(device=dict(path=self.meta['devices'][s - 1]), actual=dict(size_px=[800, 600]))
            for s in (1, 2, 3)
        }
        start_ns = 1_000_000_000
        stop_ns = 1_500_000_000
        write_json(take / 'session.json', dict(
            status='completed',
            created_at='2026-12-04T12:00:00',
            start_monotonic_ns=start_ns,
            stop_monotonic_ns=stop_ns,
            cameras=cams,
        ))
        rot_ref = np.eye(3).tolist()
        write_json(take / 'calibration.json', dict(
            meta=self.meta,
            rig=self.rig,
            pose_reference=dict(rotation=rot_ref, delta=[0., 0., 0.]),
        ))
        (take / 'motion_pose.csv').write_text(
            'time_s,camera1_frame,camera2_frame,delta_x_mm,delta_y_mm,delta_z_mm,'
            'roll_deg,pitch_deg,yaw_deg,table_yaw_deg,center_x_mm,center_y_mm,center_z_mm,'
            'camera3_frame,object_to_cam1_qw,object_to_cam1_qx,object_to_cam1_qy,object_to_cam1_qz,'
            'used_camera_mask,pose_source,rotation_frame_slot\n'
            '0.0,0,0,0,0,0,0,0,0,0,0,0,620,0,1,0,0,0,7,1,1\n',
            encoding='utf8',
        )
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        for s in (1, 2, 3):
            slot_frames = (frames_by_slot or {}).get(s) or [np.full((600, 800, 3), 225, np.uint8)]
            writer = cv2.VideoWriter(str(take / f'camera_{s}.avi'), fourcc, 30.0, (800, 600))
            try:
                for img in slot_frames:
                    writer.write(img)
            finally:
                writer.release()
            lines = ['host_monotonic_ns,seconds_from_record_start']
            for idx in range(len(slot_frames)):
                ns = start_ns + idx * 33_333_333
                lines.append(f'{ns},{(ns - start_ns) / 1e9:.6f}')
            (take / f'camera_{s}_timestamps.csv').write_text('\n'.join(lines) + '\n', encoding='utf8')
        return take

    def test_cad_replay_uses_solver_clock_and_separate_verification_views(self):
        from rig.box_motion import TrackingGap
        from studio.algorithm_variants import generate_variant

        frame = np.full((600, 800, 3), 220, np.uint8)
        take = self._write_take(frames_by_slot={1: [frame], 2: [frame]*3, 3: [frame]*3})
        clocks = {1: [0], 2: [2, 110, 210], 3: [4, 115, 215]}
        for s, offsets in clocks.items():
            lines = ['host_monotonic_ns,seconds_from_record_start']
            lines.extend(f'{1_000_000_000+ms*1_000_000},{ms/1000}' for ms in offsets)
            (take / f'camera_{s}_timestamps.csv').write_text('\n'.join(lines), encoding='utf8')
        library = MotionLibrary(self.root)
        folder = library.variants_root / take.name / 'cad'
        with patch('rig.cad_keypoint_assist.create_cad_tracker') as factory:
            tracker = factory.return_value
            tracker.shape = dict(id='step-test', source='STEP')
            tracker.origin = tracker.last = tracker.rotation_origin = Pose(np.eye(3), np.array([0., 0., .62]))
            tracker.keypoint_recovery_info = dict(active=True, status='active', error=None)
            def measure(frames, stamps):
                if min(stamps.values()) >= 1_200_000_000:
                    raise TrackingGap('no match')
                tracker.verified_slots = (2, 3)
                tracker.keypoint_slots = tracker.used_slots = (2,)
                return [None], np.zeros(3), np.zeros(3)
            tracker.measure.side_effect = measure
            progress = []
            generate_variant(take, folder, 'cad', on_progress=lambda *args: progress.append(args))
            self.assertEqual(progress[:-1], [('영상 분석', i, 7) for i in range(8)])
            self.assertEqual(progress[-1], ('결과 저장', 0, 0))
            factory.assert_called_once()
            self.assertTrue(all(f is not None for f in factory.call_args.args[1]))
            self.assertIsNone(tracker.measure.call_args_list[1].args[0][0])
        item = next(i for i in library.list() if i['variant'] == 'cad')
        payload = library.samples(item['id'])
        self.assertTrue(payload['keypoint_recovery']['active'])
        first, pair, gap = payload['rows']
        self.assertEqual([r['t'] for r in (first, pair, gap)], [.002, .110, .210])
        self.assertEqual((first['supplied_slots'], pair['supplied_slots']), ([1,2,3], [2,3]))
        self.assertEqual((pair['used_slots'], pair['keypoint_slots'], pair['verified_slots']), ([2], [2], [2,3]))
        self.assertEqual((gap['center'], gap['quaternion'], gap['used_slots']), (None, None, []))
        with self.assertRaises(FileExistsError):
            generate_variant(take, folder, 'cad')

    def test_progress_and_saved_result_survive_reopening_video_only_take(self):
        take = self._write_take()
        csv_path = take / 'motion_pose.csv'
        result = csv_path.read_bytes()
        csv_path.unlink()
        library = MotionLibrary(self.root)
        original, = library.list()
        key = original['id']
        self.assertFalse(original['has_measurements'])
        self.assertEqual(library.samples(key)['rows'], [])
        self.assertEqual(library.samples(key)['camera_times'], [[0.0]] * 3)
        reported, release = threading.Event(), threading.Event()

        def compute(take, dest, variant, *, on_progress):
            on_progress('영상 분석', 0, 8)
            on_progress('영상 분석', 2, 8)
            reported.set()
            if not release.wait(5):
                raise TimeoutError()
            dest.mkdir(parents=True)
            (dest / 'motion_pose.csv').write_bytes(result)

        with (patch('studio.motion_library.generate_variant', side_effect=compute) as solver,
              patch('studio.motion_library.monotonic', return_value=10.) as clock):
            initial = library.generate_variant(key, 'vision')
            try:
                self.assertIsNone(initial['eta_s'])
                self.assertTrue(reported.wait(3))
                clock.return_value = 14.
                running = library.variant_status(key, 'vision')
                self.assertEqual((running['completed'], running['total'], running['elapsed_s'], running['eta_s']),
                                 (2, 8, 4., 12.))
                self.assertEqual(library.generate_variant(key, 'vision'), running)
            finally:
                release.set()
            deadline = time.monotonic() + 3
            while library.variant_status(key, 'vision')['status'] == 'running' and time.monotonic() < deadline:
                time.sleep(.01)
            saved = library.variant_status(key, 'vision')
            self.assertEqual(saved['status'], 'ready')
            solver.assert_called_once()

        # The CSV remains usable even when the original videos are no longer all present.
        (take / 'camera_3.avi').unlink()
        reopened = MotionLibrary(self.root)
        with patch('studio.motion_library.generate_variant') as solver:
            self.assertEqual(reopened.generate_variant(saved['id'], 'vision'), saved)
            self.assertEqual(len(reopened.samples(saved['id'])['rows']), 1)
            solver.assert_not_called()

    def test_external_variants_deduplicated_and_fallback_to_parent_take(self):
        take = self._write_take('take-alpha')
        in_take_cad = take / 'cad'
        in_take_cad.mkdir()
        (in_take_cad / 'motion_pose.csv').write_text(
            'time_s,delta_x_mm,delta_y_mm,delta_z_mm,center_x_mm,center_y_mm,center_z_mm\n'
            '0.0,0,0,0,0,0,600\n',
            encoding='utf8',
        )
        library = MotionLibrary(self.root)
        ext_cad = library.variants_root / take.name / 'cad'
        ext_cad.mkdir(parents=True)
        (ext_cad / 'motion_pose.csv').write_text(
            'time_s,delta_x_mm,delta_y_mm,delta_z_mm,center_x_mm,center_y_mm,center_z_mm\n'
            '0.0,99,99,99,99,99,600\n',
            encoding='utf8',
        )
        ext_offline = library.variants_root / take.name / 'offline_mocap'
        ext_offline.mkdir(parents=True)
        (ext_offline / 'motion_pose.csv').write_text(
            'time_s,camera1_frame,camera2_frame,delta_x_mm,delta_y_mm,delta_z_mm,'
            'roll_deg,pitch_deg,yaw_deg,table_yaw_deg,center_x_mm,center_y_mm,center_z_mm,'
            'camera3_frame,object_to_cam1_qw,object_to_cam1_qx,object_to_cam1_qy,object_to_cam1_qz,'
            'used_camera_mask,pose_source,rotation_frame_slot\n'
            '0.0,0,0,0,0,0,0,0,0,0,10,20,620,0,1,0,0,0,7,1,1\n'
            '0.1,1,1,10,0,0,0,0,0,0,20,20,620,1,1,0,0,0,7,2,1\n',
            encoding='utf8',
        )

        items = library.list()
        variants = [item['variant'] for item in items]
        self.assertEqual(variants.count('cad'), 1)
        self.assertIn('offline_mocap', variants)
        self.assertTrue(all(item['can_compute_variants'] for item in items))

        cad_item = next(item for item in items if item['variant'] == 'cad')
        self.assertEqual(library.entry(cad_item['id'])[1], in_take_cad)

        offline_item = next(item for item in items if item['variant'] == 'offline_mocap')
        payload = library.samples(offline_item['id'])
        self.assertEqual(len(payload['scene_cameras']), 3)
        self.assertIsNotNone(payload['scene_reference'])
        self.assertEqual(payload['tracking_origin_mm'], [10.0, 20.0, 620.0])
        self.assertEqual(payload['rows'][1]['take_delta'], [0.0, 10.0, 0.0])
        self.assertTrue((library.variants_root / take.name / 'offline_mocap').is_dir())
        self.assertFalse((take / 'offline_mocap').exists())
        self.assertIn(b'frd_delta_x_mm', library.frd_csv(offline_item['id']))

        def export_replay(folder, *, take):
            (folder / 'motion_replay.mp4').touch()

        with patch('studio.motion_library.threading.Thread') as thread, \
             patch('tools.motion_replay.export', side_effect=export_replay) as export:
            self.assertEqual(library.build_replay(offline_item['id']), {'phase': 'building'})
            thread.call_args.kwargs['target']()
            export.assert_called_once_with(ext_offline, take=take)
        self.assertEqual(library.replay_status(offline_item['id']), {'phase': 'ready'})

    def test_generate_variant_offline_and_online_via_rpc_without_touching_recordings(self):
        from rig.offline_mocap import OfflineSample
        from studio.server import StudioState

        geometry = CuboidMotion(self.rig, None)
        p0 = Pose(cv2.Rodrigues(np.float64([.2, .24, .06]))[0], np.float64([-.02, -.015, .62]))
        p1 = Pose(p0.rotation @ cv2.Rodrigues(np.float64([0., .04, 0.]))[0], p0.translation + [.004, -.002, 0.])
        frames_by_slot = {1: [], 2: [], 3: []}
        for pose in (p0, p1):
            for s in (1, 2, 3):
                img = np.full((600, 800, 3), 225, np.uint8)
                uv = geometry.pixels(pose, s - 1)
                for a, b in EDGES[visible(geometry.box, pose, geometry.views[s - 1])[2]]:
                    pa, pb = np.int32(np.round(uv[[a, b]] * 16))
                    cv2.line(img, pa, pb, (45, 45, 45), 2, cv2.LINE_AA, shift=4)
                frames_by_slot[s].append(img)

        take = self._write_take('take-synth', frames_by_slot=frames_by_slot)
        before_entries = sorted(p.name for p in take.iterdir())

        api = StudioState.__new__(StudioState)
        api.motion = MotionLibrary(self.root)
        items = api.dispatch('motion.list', {})
        orig_id = items[0]['id']

        fake_timeline = [
            OfflineSample(1_000_000_000, 0.0, p0, 'measured_3cam', (1, 2, 3), {1: 1_000_000_000, 2: 1_000_000_000, 3: 1_000_000_000}),
            OfflineSample(1_033_333_333, 0.033333, p1, 'interpolated_gap', (), {}),
        ]
        with patch('rig.offline_mocap.reconstruct_take', return_value=(fake_timeline, {})):
            started = api.dispatch('motion.generate_variant', {'id': orig_id, 'variant': 'offline_mocap'})
            self.assertEqual(started['status'], 'running')
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                st = api.dispatch('motion.variant_status', {'id': orig_id, 'variant': 'offline_mocap'})
                if st['status'] in ('ready', 'error'):
                    break
                time.sleep(0.02)
            self.assertEqual(st['status'], 'ready', st)

        # Also exercise real online_hw cuboid pipeline on the synthetic 3-camera take.
        started_hw = api.dispatch('motion.generate_variant', {'id': orig_id, 'variant': 'online_hw'})
        self.assertEqual(started_hw['status'], 'running')
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            st_hw = api.dispatch('motion.variant_status', {'id': orig_id, 'variant': 'online_hw'})
            if st_hw['status'] in ('ready', 'error'):
                break
            time.sleep(0.05)
        self.assertEqual(st_hw['status'], 'ready', st_hw)

        from studio.algorithm_variants import PARTIAL_VARIANTS
        for mode in PARTIAL_VARIANTS:
            status = api.dispatch('motion.variant_status', {'id': orig_id, 'variant': mode})
            self.assertEqual(status['status'], 'idle')
            started = api.dispatch('motion.generate_variant', {'id': orig_id, 'variant': mode})
            self.assertEqual(started['status'], 'running')
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                status = api.dispatch('motion.variant_status', {'id': orig_id, 'variant': mode})
                if status['status'] in ('ready', 'error'):
                    break
                time.sleep(0.02)
            self.assertEqual(status['status'], 'ready', status)
            folder = api.motion.variants_root / take.name / mode
            self.assertTrue((folder / 'partial_observations.jsonl').is_file())
            rows = api.dispatch('motion.samples', {'id': status['id']})['rows']
            self.assertTrue(any(row['quaternion'] is not None for row in rows))

        # recordings/ must never be mutated when generating variants.
        self.assertEqual(sorted(p.name for p in take.iterdir()), before_entries)

        updated = api.dispatch('motion.list', {})
        by_variant = {item['variant']: item for item in updated}
        self.assertIn('offline_mocap', by_variant)
        self.assertIn('online_hw', by_variant)

        for vname in ('offline_mocap', 'online_hw'):
            payload = api.dispatch('motion.samples', {'id': by_variant[vname]['id']})
            self.assertEqual(len(payload['scene_cameras']), 3)
            self.assertIsNotNone(payload['scene_reference'])
            valid_rows = [r for r in payload['rows'] if r['center'] is not None]
            self.assertGreaterEqual(len(valid_rows), 1)
            row = valid_rows[0]
            self.assertIsNotNone(row['take_delta'])
            self.assertIsNotNone(row['optical_q'])
            self.assertIsNotNone(row['quaternion'])
            self.assertAlmostEqual(float(np.linalg.norm(row['quaternion'])), 1.0, places=5)
            self.assertAlmostEqual(float(np.linalg.norm(row['optical_q'])), 1.0, places=5)

