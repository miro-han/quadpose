import json
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, call, patch

import cv2
import numpy as np

from capture.camera_core import Recording, open_camera
from capture.verify_recorder import verify_session


class CaptureBackendTests(unittest.TestCase):
    def test_msmf_opens_host_memory_capture_and_can_retry_backend_defaults(self):
        device = dict(index=2, backend=cv2.CAP_MSMF)
        options = [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE]
        with patch('capture.camera_core.cv2.VideoCapture') as open_capture:
            open_capture.return_value.isOpened.return_value = True
            self.assertIs(open_camera(device), open_capture.return_value)
            open_capture.assert_called_once_with(2, cv2.CAP_MSMF, options)
        unsupported, fallback = MagicMock(), MagicMock()
        unsupported.isOpened.return_value = False
        with patch('capture.camera_core.cv2.VideoCapture', side_effect=[unsupported, fallback]) as open_capture:
            self.assertIs(open_camera(device), fallback)
            self.assertEqual(open_capture.call_args_list, [call(2, cv2.CAP_MSMF, options), call(2, cv2.CAP_MSMF)])
            unsupported.release.assert_called_once()
        with patch('capture.camera_core.cv2.VideoCapture') as open_capture:
            open_camera(dict(index=1, backend=cv2.CAP_DSHOW))
            open_capture.assert_called_once_with(1, cv2.CAP_DSHOW)


class RecordingTests(unittest.TestCase):
    def test_writer_error_closes_all_slots_and_marks_session(self):
        with tempfile.TemporaryDirectory() as folder:
            cameras = {s: dict(actual=dict(size_px=[160, 120])) for s in (1, 2)}
            rec = Recording(folder, cameras, 30)
            rec.begin()
            rec.push(1, 1, time.perf_counter_ns(), time.time_ns(), np.zeros((60, 80, 3), np.uint8))
            self.assertTrue(rec.done.wait(5))
            session = json.loads((rec.folder / 'session.json').read_text(encoding='utf-8'))
            self.assertEqual(session['status'], 'error')
            self.assertIn('카메라 1', session['error'])
            self.assertTrue(all(file.closed for _, file, _ in rec.resources.values()))

    def test_slow_camera_does_not_block_other_avi_or_lose_queued_frames_on_stop(self):
        with tempfile.TemporaryDirectory() as folder:
            cameras = {s: dict(actual=dict(size_px=[160, 120])) for s in (1, 2)}
            rec = Recording(folder, cameras, 30, queue_size=4)
            frame = np.zeros((120, 160, 3), np.uint8)
            release = threading.Event()
            write = rec._write_camera

            def write_camera(slot):
                if slot == 1:
                    release.wait(5)
                write(slot)

            with patch.object(rec, '_write_camera', write_camera):
                rec.begin()
                try:
                    for i in range(3):
                        rec.push(1, i, time.perf_counter_ns(), time.time_ns(), frame)
                    rec.push(2, 0, time.perf_counter_ns(), time.time_ns(), frame)
                    deadline = time.monotonic() + 2
                    while not rec.counts[2] and time.monotonic() < deadline:
                        time.sleep(.01)
                    self.assertEqual(rec.counts, {1: 0, 2: 1})
                finally:
                    rec.finish()
                    release.set()
                    self.assertTrue(rec.done.wait(5))
            report = verify_session(rec.folder)
            self.assertEqual([report[s]['decoded_frames'] for s in ('1', '2')], [2, 1])
            self.assertEqual(rec.dropped, {1: 1, 2: 0})
