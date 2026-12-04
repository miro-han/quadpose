import csv
import tempfile
import unittest
from pathlib import Path

from tools.evaluate_fusion_fallback import evaluate


class FallbackEvaluationTests(unittest.TestCase):
    def test_handover_is_causal_and_returns_in_timestamp_order(self):
        # The first lone fusion output precedes any shared observation. The primary
        # later returns with an older timestamp, then contradicts the fusion axes.
        observations = [
            (.05, None, (.04, 0)),
            (.10, (.08, 0), (.09, 0)),
            (.15, None, (.14, 0)),
            (.17, (.13, 0), None),
            (.20, (.19, 0), (.19, 90)),
            (.25, None, (.24, 90)),
            (.30, (.29, 0), (.29, 0)),
            (.90, None, (.89, 0)),
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'paired.csv'
            keys = ('time_s', 'x_mm', 'y_mm', 'z_mm', 'rx_deg', 'ry_deg', 'rz_deg')
            columns = ['tick_s', 'pose_frame_slot'] + [f'{src}_{k}' for src in ('studio','fusion') for k in keys]
            with path.open('w', newline='', encoding='utf8') as stream:
                writer = csv.DictWriter(stream, columns)
                writer.writeheader()
                for t, s, f in observations:
                    row = dict(tick_s=t, pose_frame_slot=1)
                    for name, pose in [('studio', s), ('fusion', f)]:
                        if pose is not None:
                            row.update(zip([f'{name}_{k}' for k in keys], [pose[0],0,0,800,pose[1],0,0]))
                    writer.writerow(row)
            counts, _, extra = evaluate(path)
        self.assertEqual([item['gated'] for item in extra], [False, True, False, False])
        self.assertEqual(counts['skipped_return'], 1)
        self.assertEqual(counts['gated_additions'], 1)
        self.assertIsNone(extra[-1]['error'])
        self.assertEqual(extra[1]['error'], (0., 0.))
