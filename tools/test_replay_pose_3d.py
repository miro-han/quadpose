"""Sequence-level regression from per-camera observation files to metric world edges."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from evaluation.pose_benchmark.bench_recovery import BOX, CAMERAS, motion, observe
from tools.compare_camera_views import compare
from tools.replay_pose_3d import add_geometry, sequence_inputs, track_session


class ReplayTests(unittest.TestCase):
    def test_four_three_two_and_reappearance(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            def save(name, data):
                (base / name).write_text(json.dumps(data), encoding="utf-8")

            ids = [c.name for c in CAMERAS]
            cameras, streams, devices = {}, {}, {}
            for slot, c in enumerate(CAMERAS, 1):
                extrinsic = np.eye(4)
                extrinsic[:3, :3], extrinsic[:3, 3] = c.rotation, -c.rotation @ c.center
                streams[c.name] = dict(slot=slot, device_path=c.name, image_size_px=list(c.image_size))
                devices[str(slot)] = dict(device=dict(path=c.name))
                cameras[c.name] = dict(**streams[c.name], K=c.intrinsic.tolist(),
                                       T_camera_world=extrinsic.tolist())
            save("session.json", dict(cameras=devices))
            save("rig.json", dict(calibration_id="fixture", cameras=cameras))
            initial = np.eye(4)
            initial[:3, :3], initial[:3, 3] = motion(0).rotation, motion(0).translation
            save("prior.json", dict(size_m=BOX.size_m, T_world_object=initial.tolist()))
            groups = []
            for index, count in enumerate((4, 3, 2, 4)):
                groups.append(dict(group_id=index, valid=True, aligned_time_ns=index * 50_000_000,
                                   frames={c: dict(source_frame=index) for c in ids}))
                for slot, (camera, detected) in enumerate(zip(ids, observe(motion(index))), 1):
                    if slot > count:
                        continue
                    save(f"{camera}-{index}.json",
                         dict(camera_id=camera, calibration_id="fixture", source_frame=index,
                              video_path=str(base / f"camera_{slot}.avi"), pixel_space="undistorted_K_pixels",
                              corners=[dict(xy=v.tolist(), reason=None) for v in detected.points],
                              segments=[dict(xy=v.tolist(), reason=None) for v in detected.segments]))
            save("align.json", dict(status="passed", unverified_timing=False, session_key="synthetic-fixture",
                                    recording_dir=tmp, streams=streams, groups=groups))
            save("sequence.json", dict(camera_order=ids, rig="rig.json", alignment="align.json",
                                       prior="prior.json", observation_pattern="{camera}-{frame}.json"))
            box, frames, metadata = track_session(base / "sequence.json")
            add_geometry(box, frames)
            json.dumps(frames, allow_nan=False)
            self.assertEqual(metadata["session_key"], "synthetic-fixture")
            self.assertEqual([r["status"] for r in frames], ["measured", "measured", "predicted", "measured"])
            self.assertEqual(len(frames[1]["support"]), 3)
            self.assertIsNone(frames[1]["held_out_residual_px"])
            self.assertIsNone(frames[2]["T_world_object"])
            self.assertNotIn("vertices_world_m", frames[2])
            self.assertTrue(frames[3]["reacquired"])
            report = compare(sequence_inputs(base / "sequence.json"), {"0": initial.tolist()})
            json.dumps(report, allow_nan=False)
            self.assertEqual(len(report["frames"]), 4 * 7)
            self.assertEqual(report["summary"]["cross_verify"]["reference_groups"], 1)
            self.assertEqual(report["summary"]["cross_verify"]["correct"], 1)
            for row in report["frames"]:
                if row["method"].startswith("fixed_three_omit_"):
                    omitted = int(row["method"].split("_")[-1]) - 1
                    self.assertNotIn(ids[omitted], row["support"])
                if row["group_id"] == 2 and row["method"] != "fixed_single":
                    self.assertNotEqual(row["status"], "measured")
            for i in (0, 1, 3):
                expected = box.vertices @ motion(i).rotation.T + motion(i).translation
                np.testing.assert_allclose(frames[i]["vertices_world_m"], expected, atol=1e-5)
                for edge_ids in frames[i]["matched_edge_ids_by_camera"].values():
                    self.assertTrue(all(0 <= edge < 12 for edge in edge_ids))
