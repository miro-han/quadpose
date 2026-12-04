"""Compare camera subsets on the same aligned 2D observations and starting pose."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from perception.observations.adapter import read_json
from pose.fusion import Detections
from pose.recovery import RecoveryConfig, RecoveryTracker
from tools.replay_pose_3d import sequence_inputs


def demo_inputs():
    from evaluation.pose_benchmark.bench_recovery import BOX, CAMERAS, motion, observe

    def groups():
        for i in range(24):
            keep = range(1, 4) if 6 <= i < 12 else range(4)
            fault = 0 if 15 <= i < 20 else None
            raw = observe(motion(i), keep=keep, fault=fault, noise=.35, seed=701 + i)
            yield dict(group_id=i, aligned_time_ns=i * 50_000_000), CAMERAS, raw

    truth = {}
    for i in range(24):
        pose = motion(i)
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = pose.rotation, pose.translation
        truth[str(i)] = transform.tolist()
    return (BOX, motion(0), dict(source="synthetic", camera_order=[c.name for c in CAMERAS]), groups()), truth


def checked_pose(value):
    t = np.asarray(value, dtype=float)
    if (t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(t[:3, :3]) < 0):
        raise ValueError("Expected a rigid 4x4 object-to-world reference pose in metres")
    return t


def compare(inputs, truth):
    box, initial, meta, groups = inputs
    ids = meta["camera_order"]
    # Slots are positional. The session manifest fixes their identities before evaluation.
    configs = [("fixed_single", [0], "all", 1)]
    configs += [(f"fixed_three_omit_{k+1}", [i for i in range(4) if i != k], "all", 3) for k in range(4)]
    configs += [("all_available", range(4), "all", 3), ("cross_verify", range(4), "cross_verify", 3)]
    trackers = {name: RecoveryTracker(box, initial, mode="velocity", policy=policy,
                                      config=RecoveryConfig(min_supporting_views=minimum))
                for name, slots, policy, minimum in configs}
    ref = {str(k): checked_pose(v) for k, v in truth.items()}
    empty = Detections(np.empty((0, 2)), np.empty((0, 2, 2)))
    rows = []
    start = None
    seen = set()
    for group, cameras, detections in groups:
        key = str(group["group_id"])
        if key in seen:
            raise ValueError(f"Duplicate group {key}")
        seen.add(key)
        stamp = group["aligned_time_ns"]
        if start is None:
            start = stamp
        for name, slots, policy, minimum in configs:
            visible = [data if i in slots else empty for i, data in enumerate(detections)]
            choice = trackers[name].step((stamp - start) / 1e9, cameras, visible)
            row = dict(group_id=group["group_id"], aligned_time_ns=stamp, method=name,
                       status=choice.status, support=[ids[i] for i in np.flatnonzero(choice.support)])
            if key in ref and choice.valid:
                target = ref[key]
                row["translation_mm"] = float(1000 * np.linalg.norm(choice.pose.translation - target[:3, 3]))
                cos = (np.trace(choice.pose.rotation.T @ target[:3, :3]) - 1) / 2
                row["rotation_deg"] = float(np.degrees(np.arccos(np.clip(cos, -1, 1))))
            rows.append(row)
    if not seen or ref.keys() - seen:
        raise ValueError("Empty sequence or reference group IDs outside this alignment")
    summary = {}
    for name, slots, policy, minimum in configs:
        subset = [r for r in rows if r["method"] == name]
        scored = [r for r in subset if "translation_mm" in r]
        correct = sum(r["translation_mm"] <= 20 and r["rotation_deg"] <= 8 for r in scored)
        states = Counter(r["status"] for r in subset)
        summary[name] = dict(cameras=[ids[i] for i in slots], groups=len(subset),
                             measured=states["measured"], predicted=states["predicted"], lost=states["lost"],
                             reference_groups=len(ref), scored_measurements=len(scored),
                             correct=correct if ref else None, wrong=len(scored)-correct if ref else None,
                             median_position_mm=float(np.median([r["translation_mm"] for r in scored])) if scored else None,
                             median_rotation_deg=float(np.median([r["rotation_deg"] for r in scored])) if scored else None)
    return dict(**meta, success_limits=dict(mm=20, degrees=8), summary=summary, frames=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--session", type=Path)
    parser.add_argument("--reference", type=Path, help="Jig reference JSON for the recorded session")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.demo:
        if args.reference:
            parser.error("The demo already provides its synthetic references")
        inputs, truth = demo_inputs()
    else:
        inputs, truth = sequence_inputs(args.session), {}
        if args.reference:
            reference = read_json(args.reference)
            for key in ("session_key", "calibration_id"):
                if reference[key] != inputs[2][key]:
                    parser.error(f"Reference {key} differs from the sequence")
            truth = reference["poses"]
    result = compare(inputs, truth)
    payload = json.dumps(result, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(payload)
    for method, row in result["summary"].items():
        print(method, row["measured"], "/", row["groups"], "measured;", row["wrong"], "wrong on reference groups")


if __name__ == "__main__":
    main()
