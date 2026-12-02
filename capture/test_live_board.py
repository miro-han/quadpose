import unittest
from unittest.mock import Mock

import numpy as np

from capture.live_board import BoardFrame, LiveBoardPair, black_frame
from capture.box_studio import synchronized_views


class CaptureTests(unittest.TestCase):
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
