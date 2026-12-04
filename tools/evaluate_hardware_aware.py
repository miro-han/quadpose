"""Reproducible A/B evaluation of stock vs hardware-aware online tracking and offline reconstruction."""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch
import cv2
import numpy as np

import rig.silhouette_pose as sp
import rig.surface_pose as sfp
from capture.live_board import tracking_view_sets
from rig.async_pose.fusion import Result, angle
from rig.async_pose.pipeline import AsyncPose
from rig.box_motion import TrackingGap
from rig.common import load_json
from rig.frame_flow import CameraFlow
from rig.frame_motion import FrameMotion
from rig.native import backend
from rig.offline_mocap import reconstruct_take
from rig.pose_handover import PoseHandover
from rig.take_coordinates import camera_quaternion, frd_attitude, frd_vector, relative_angles
from capture.replay import ReplayCamera, timestamps


def evaluate_online_stream(take_path: Path, *, hardware_aware: bool, use_assist: bool = True,
                           max_seconds: float | None = None, start_seconds: float = 0,
                           samples: list | None = None):
    cal = load_json(take_path / "calibration.json")
    sess = load_json(take_path / "session.json")
    rig = cal["rig"]
    origin_ns = sess["start_monotonic_ns"] + round(start_seconds * 1e9)
    end_ns = sess["stop_monotonic_ns"] if max_seconds is None else min(
        sess["stop_monotonic_ns"], origin_ns + int(max_seconds * 1e9))

    slots = (1, 2, 3)
    workers = {s: ReplayCamera(sess["cameras"][str(s)]) for s in slots}
    ts = {s: timestamps(take_path, s) for s in slots}
    arrivals = sorted((int(ts[s][i]), s, i) for s in slots for i in range(len(ts[s]))
                      if origin_ns <= int(ts[s][i]) <= end_ns)
    if not arrivals:
        raise ValueError("The selected interval contains no frames")
    caps = {s: cv2.VideoCapture(str(take_path / f"camera_{s}.avi")) for s in slots}

    flows = {s - 1: CameraFlow() for s in slots}
    pool = ThreadPoolExecutor(max_workers=3)
    tracker = FrameMotion(rig, camera_pool=pool, camera_flow=flows, hardware_aware=hardware_aware)

    assist_engine = AsyncPose(rig, window_ms=115 if hardware_aware else 80) if use_assist else None
    assist_gate = PoseHandover(
        max_age_ns=120_000_000 if hardware_aware else 80_000_000,
        align_symmetry=hardware_aware,
    ) if use_assist else None
    latest_assist = None
    assist_published = 0

    consumed = {}
    last_primary_stamp = 0
    last_published_stamp = 0
    plot_center = None
    plot_attitude = None

    records = []
    total_bundles = 0
    decoded = Counter()
    decode_s = feed_s = output_s = 0.
    wall_start, cpu_start = perf_counter(), process_time()

    try:
        for s, cap in caps.items():
            first_index = int(np.searchsorted(ts[s], origin_ns))
            if first_index and first_index < len(ts[s]) and not cap.set(cv2.CAP_PROP_POS_FRAMES, first_index):
                raise ValueError(f"Cannot seek CAM {s} to frame {first_index}")
        for now_ns, slot, idx in arrivals:
            stage_start = perf_counter()
            ok, frame_im = caps[slot].read()
            decode_s += perf_counter() - stage_start
            if not ok:
                continue
            decoded[slot] += 1
            stage_start = perf_counter()
            workers[slot].append(now_ns, idx, 0, frame_im)
            flows[slot - 1].observe(now_ns, frame_im)
            if not all(workers[s].frames for s in slots):
                feed_s += perf_counter() - stage_start
                continue

            if use_assist:
                with patch.object(assist_engine.cameras[slot], "recover", return_value=None):
                    assist_engine.observe(slot, idx, frame_im, now_ns)
                f_res = assist_engine.fusion.poll(now_ns)
                if f_res is not None:
                    latest_assist = f_res
                    assist_gate.observe(f_res, primary=False)

            choices = tracking_view_sets(workers, consumed, now_ns, last_primary_stamp)
            feed_s += perf_counter() - stage_start
            if not choices:
                continue
            total_bundles += 1
            consumed.update({i: v.data[2] for i, v in choices[0].items()})
            t0_cpu = perf_counter()
            cold_start = tracker.last is None
            published = None
            for candidate in choices:
                c_frames = [candidate[s].data[0] if s in candidate else None for s in slots]
                c_stamps = {s: v.data[2] for s, v in candidate.items()}
                hist = {s: workers[s].recent_frames() for s in slots} if hardware_aware else {
                    s: workers[s].recent_frames() for s in candidate}
                try:
                    _, _, angles = tracker.measure(c_frames, c_stamps, history=hist)
                    consumed.update(c_stamps)
                    used_views = {s: candidate[s] for s in tracker.used_slots}
                    stamp = used_views[min(used_views)].data[2]
                    last_primary_stamp = stamp
                    if angles is not None and use_assist:
                        assist_gate.observe(Result(stamp, tracker.last, tuple(sorted(used_views))), primary=True)
                    elif (angles is None and use_assist and latest_assist is not None
                          and assist_gate.allows(latest_assist, now_ns, last_published_stamp)):
                        aligned_f = assist_gate._aligned_fusion(latest_assist)
                        published = (aligned_f.stamp, aligned_f.pose, True, "assist", len(aligned_f.slots), aligned_f.slots)
                        assist_published += 1
                        break
                    published = (
                        stamp, tracker.last, angles is not None,
                        tracker.source if angles is not None else "pos_only",
                        len(tracker.used_slots), tracker.used_slots,
                    )
                    break
                except TrackingGap:
                    continue
            if (published is None and use_assist and latest_assist is not None
                    and assist_gate.allows(latest_assist, now_ns, last_published_stamp)):
                aligned_f = assist_gate._aligned_fusion(latest_assist)
                published = (aligned_f.stamp, aligned_f.pose, True, "assist", len(aligned_f.slots), aligned_f.slots)
                assist_published += 1

            stage_start = perf_counter()
            lat_ms = (stage_start - t0_cpu) * 1000.0
            if published is not None and published[0] > last_published_stamp:
                stamp, pose, has_rot, src, n_cams, used_slots = published
                last_published_stamp = stamp
                t_s = (stamp - origin_ns) / 1e9
                center_mm = pose.translation * 1000.0
                if plot_center is None and n_cams == 3:
                    plot_center = center_mm.copy()
                frd_d = frd_vector(center_mm - (plot_center if plot_center is not None else center_mm))
                frd_ext = np.full(3, np.nan)
                if has_rot:
                    att = frd_attitude(camera_quaternion(pose.rotation))
                    if plot_attitude is None and n_cams == 3:
                        plot_attitude = att.copy()
                    frd_ext = relative_angles(plot_attitude, att)[0] if plot_attitude is not None else np.zeros(3)
                records.append(dict(t=t_s, pose=pose, has_rot=has_rot, src=src, n_cams=n_cams,
                                    slots=tuple(sorted(used_slots)), lat_ms=lat_ms, cold_start=cold_start,
                                    frd_d=frd_d, frd_ext=frd_ext))
            else:
                records.append(dict(t=(now_ns - origin_ns) / 1e9, pose=None, has_rot=False, src="gap",
                                    n_cams=0, slots=(), lat_ms=lat_ms, cold_start=cold_start,
                                    frd_d=None, frd_ext=None))
            output_s += perf_counter() - stage_start
    finally:
        for cap in caps.values():
            cap.release()
        pool.shutdown(wait=True)

    dur_s = (end_ns - origin_ns) / 1e9
    rot_times = [r["t"] for r in records if r["has_rot"]]
    max_rot_gap = float(np.diff([0.0, *rot_times, dur_s]).max()) if rot_times else dur_s
    full_6dof = sum(1 for r in records if r["has_rot"])
    pos_only = sum(1 for r in records if r["pose"] is not None and not r["has_rot"])
    three_cam = sum(1 for r in records if r["pose"] is not None and r["n_cams"] == 3)
    rot_recs = [r for r in records if r["has_rot"]]
    jumps_25 = sum(1 for a, b in zip(rot_recs, rot_recs[1:])
                   if b["t"] - a["t"] < 0.15 and angle(a["pose"].rotation, b["pose"].rotation) > 25.0)
    if samples is not None:
        samples.extend(records)
    latencies = [r["lat_ms"] for r in records]
    if not latencies:
        raise ValueError("The selected interval contains no tracking bundles")
    wall_s = perf_counter() - wall_start
    cpu_s = process_time() - cpu_start
    return dict(
        backend=backend,
        dur_s=round(dur_s, 2),
        bundles=total_bundles,
        full_6dof=full_6dof,
        full_pct=round(100.0 * full_6dof / max(1, total_bundles), 2),
        pos_only=pos_only,
        three_cam_pct=round(100.0 * three_cam / max(1, full_6dof + pos_only), 2),
        max_rot_gap_s=round(max_rot_gap, 3),
        jumps_gt25_deg=jumps_25,
        assist_published=assist_published,
        assist_agree=assist_gate.agreements if assist_gate else 0,
        lat_p50_ms=round(float(np.median(latencies)), 2),
        lat_p95_ms=round(float(np.percentile(latencies, 95)), 2),
        lat_p99_ms=round(float(np.percentile(latencies, 99)), 2),
        lat_max_ms=round(max(latencies), 2),
        estimate_hz=total_bundles * 1000 / sum(latencies),
        replay_hz=total_bundles / wall_s,
        decoded=dict(decoded),
        stage_s=dict(decode=decode_s, feed=feed_s, estimate=sum(latencies) / 1000, output=output_s),
        wall_s=wall_s,
        cpu_s=cpu_s,
        sources=dict(Counter(r["src"] for r in records)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path, help="Recording directory path")
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional cap on duration (s)")
    parser.add_argument("--start-seconds", type=float, default=0, help="Start of the selected interval (s)")
    parser.add_argument("--skip-offline", action="store_true", help="Skip offline trajectory reconstruction")
    args = parser.parse_args()

    orig_obs = sp.observed_edges
    orig_sup = sfp.supported
    with patch("rig.silhouette_pose.observed_edges",
               lambda det, pose, i, g, s, **kw: orig_obs(det, pose, i, g, s, subpixel=False)), \
         patch("rig.async_pose.tracker.supported",
               lambda tr, res, rad, **kw: orig_sup(tr, res, rad, allow_wireframe=False)):
        stock = evaluate_online_stream(args.take, hardware_aware=False, use_assist=True,
                                       max_seconds=args.max_seconds, start_seconds=args.start_seconds)

    improved = evaluate_online_stream(args.take, hardware_aware=True, use_assist=True,
                                      max_seconds=args.max_seconds, start_seconds=args.start_seconds)
    offline = None
    if not args.skip_offline and args.max_seconds is None and not args.start_seconds:
        _, offline = reconstruct_take(args.take, interpolate_gaps=True)

    print(json.dumps(dict(take=args.take.name, stock=stock, improved=improved, offline=offline),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
