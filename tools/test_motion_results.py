import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools import motion_results


class MotionResultTests(unittest.TestCase):
    def test_open_rebuilds_only_the_chart_from_the_recorded_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            table = folder/'motion_pose.csv'
            for frame_field in ('', ',rotation_frame_slot'):
                with self.subTest(frame_field=frame_field):
                    table.write_text('time_s,delta_x_mm,delta_y_mm,delta_z_mm' + frame_field + '\n'
                                     + '0.5,12,13,14' + (',1' if frame_field else '') + '\n', encoding='utf8')
                    original = table.read_bytes()
                    with patch('sys.argv', ['motion_results', '--open', tmp]), \
                         patch.object(motion_results, 'measure', side_effect=AssertionError('remeasured')), \
                         patch.object(motion_results, 'save_chart') as render, \
                         patch.object(motion_results.os, 'startfile', create=True) as opened:
                        motion_results.main()
                    render.assert_called_once()
                    times, (position, quaternion) = render.call_args.args[1:3]
                    np.testing.assert_allclose(times, [.5])
                    np.testing.assert_allclose(position, [[0,0,0]])
                    self.assertEqual(quaternion.shape,(1,4))
                    self.assertTrue(np.isnan(quaternion).all())
                    opened.assert_called_once_with(folder/'motion_result.png')
                    self.assertEqual(table.read_bytes(), original)

    def test_csv_write_failure_preserves_the_previous_table_and_skips_plotting(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            table = folder/'motion_pose.csv'
            table.write_text('previous table', encoding='utf8')
            with patch.object(np, 'savetxt', side_effect=OSError('full')), \
                 patch.object(motion_results, 'save_chart') as render:
                with self.assertRaises(OSError):
                    motion_results.save(folder, np.zeros((1, len(motion_results.FIELDS))))
            render.assert_not_called()
            self.assertEqual(table.read_text(encoding='utf8'), 'previous table')

    def test_chart_failure_replaces_measurements_and_retires_the_previous_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            chart = folder/'motion_result.png'
            chart.write_bytes(b'old preview')
            data = np.arange(len(motion_results.FIELDS), dtype=float)[None, :]
            with patch.object(motion_results, 'save_chart', side_effect=OSError('render failed')):
                self.assertEqual(motion_results.save(folder, data), 'render failed')
            self.assertFalse(chart.exists())
            row = np.genfromtxt(folder/'motion_pose.csv', names=True, delimiter=',')
            self.assertEqual(row['rotation_frame_slot'], 1)
            self.assertEqual(row['center_z_mm'], data[0, -1])
