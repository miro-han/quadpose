import unittest
from unittest.mock import Mock

import numpy as np

from capture.live_board import BoardFrame, LiveBoardPair, black_frame, calibration_views, tracking_view_sets
from capture.box_studio import synchronized_views


class CaptureTests(unittest.TestCase):
    def workers_with_history(self, *histories):
        image = np.full((32, 32, 3), 100, np.uint8)
        workers = {}
        for slot, times_ms in enumerate(histories, 1):
            worker = Mock(device={'id': slot}, actual={})
            worker.recent_frames.return_value = [
                (stamp*1_000_000, seq, 0, image) for seq, stamp in enumerate(times_ms)]
            worker.snapshot.return_value = (image, 1, max(times_ms, default=0)*1_000_000, 30, '연결됨', '')
            workers[slot] = worker
        return workers

    def test_tracking_pair_grace_and_camera_one_stall(self):
        workers = self.workers_with_history([20], [175,204], [183,208])
        pairs = tracking_view_sets(workers, {}, 212_000_000)
        self.assertEqual(list(pairs[0]), [2,3])
        self.assertEqual(pairs[0][2].data[2], 204_000_000)
        self.assertFalse(tracking_view_sets(workers, {}, 212_000_000, last_stamp=208_000_000))
        workers = self.workers_with_history([177], [201], [245])
        self.assertFalse(tracking_view_sets(workers, {}, 205_000_000))
        self.assertEqual(list(tracking_view_sets(workers, {}, 250_000_000)[0]), [1,2])
        workers = self.workers_with_history([210], [201], [218])
        self.assertEqual(list(tracking_view_sets(workers, {}, 225_000_000)[0]), [1,2,3])

    def test_calibration_prefers_tight_tuple_then_closest_relaxed_tuple(self):
        workers = self.workers_with_history([100, 200], [108, 225], [116, 255])
        views, skew = calibration_views(workers, {}, 265_000_000)
        self.assertEqual([v.data[2]//1_000_000 for v in views.values()], [100, 108, 116])
        self.assertEqual(skew, 16)
        consumed = {i: v.data[2] for i,v in views.items()}
        views, skew = calibration_views(workers, consumed, 265_000_000)
        self.assertEqual(skew, 55)
        self.assertEqual(set(views), {1, 2, 3})
        self.assertFalse(synchronized_views(workers, consumed, 265_000_000))

        workers = self.workers_with_history([100, 205], [133, 228], [150, 275])
        _, skew = calibration_views(workers, {}, 280_000_000)
        self.assertEqual(skew, 50)

    def test_calibration_reports_only_usable_camera_timestamps(self):
        workers = self.workers_with_history([100], [190], [245])
        self.assertEqual(calibration_views(workers, {}, 250_000_000), ({}, 145))
        self.assertEqual(calibration_views(workers, {1: 100_000_000}, 250_000_000), ({}, None))
        self.assertEqual(calibration_views(workers, {}, 460_000_000), ({}, None))
        workers[3].recent_frames.return_value = [
            (245_000_000, 1, 0, np.zeros((32, 32, 3), np.uint8))]
        self.assertEqual(calibration_views(workers, {}, 250_000_000), ({}, None))

    def test_select_recent_pair_without_reusing_frames(self):
        img = np.full((32,32,3),100,np.uint8)
        workers = {i:Mock(device={'id':i},actual={}) for i in (1,2)}
        for i,stamps in enumerate(((100,195),(104,240)),1):
            workers[i].recent_frames.return_value = [(t*1_000_000,n,0,img) for n,t in enumerate(stamps)]
        pair = synchronized_views(workers,{},250_000_000)
        self.assertEqual([pair[i].data[2] for i in (1,2)],[100_000_000,104_000_000])
        self.assertFalse(synchronized_views(workers,{i:v.data[2] for i,v in pair.items()},250_000_000))

    def test_black_usb_frames(self):
        image = np.zeros((64, 64, 3), np.uint8)
        self.assertTrue(black_frame(image))
        image[16:48, 16:48] = 255
        self.assertFalse(black_frame(image))

    def test_sequential_capture_preserves_displayed_pair(self):
        app = LiveBoardPair.__new__(LiveBoardPair)
        app.closing = False
        app.next_slots = None
        app.fixed, app.points = {}, {}
        app.labels = {1:Mock(), 2:Mock()}
        app.hint, app.switch, app.close = Mock(), Mock(), Mock()
        corners = np.arange(96).reshape(48, 2)
        from time import perf_counter_ns
        for slot in (1,2):
            data = (np.full((64,64,3), slot, np.uint8), 10, perf_counter_ns(), 30, '', '')
            frame = BoardFrame({'path':str(slot)}, {}, 0, data)
            app.displayed = {slot:frame}
            app.validated = {slot:(frame, corners+slot)}
            app.capture()
            if slot == 1:
                app.switch.assert_called_once_with((2,))
        app.close.assert_called_once()
        frames, sample = app.result
        for slot, frame in frames.items():
            self.assertEqual(frame.snapshot()[0][0,0,0], slot)
            np.testing.assert_equal(sample['xy'][slot-1], corners+slot)
