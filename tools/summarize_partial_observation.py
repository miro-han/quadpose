"""Summarize paired GT and full recording replays without modifying the inputs."""
from argparse import ArgumentParser
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from pose.fusion import EDGES, Pose, visible
from rig.common import load_json
from rig.frame_detector import FrameDetector
from rig.take_coordinates import QUAT_FIELDS
from studio.algorithm_variants import PARTIAL_VARIANTS, generate_variant
from tools.evaluate_partial_observation import CONDITIONS, dump_csv

TAKES = {
    "20261203_153653_de0375": {"stationary": (1, 4), "compound": (45, 50)},
    "20261203_135713_0445bb": {"stationary": (1, 4)},
    "20261203_025302_2c9651": {"stationary": (12, 25), "planar_proxy": (33, 37), "historical_gap": (43.617, 53.606)},
}
VARIANTS = ("online_hw", *PARTIAL_VARIANTS)


def quantile(x, p):
    return float(np.percentile(x, p)) if len(x) else None


def mean(x):
    return float(np.mean(x)) if len(x) else None


def finite(rows, key):
    values = np.array([float(row[key]) for row in rows if row.get(key) not in ("", None)], dtype=float)
    return values[np.isfinite(values)]


def summarize_synthetic(folder):
    with (folder / "synthetic.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    baseline = {(r["case"], r["seed"], r["trial"]): r for r in rows if r["method"] == "none"}
    rng = np.random.default_rng(9421)
    summary = []
    for case in CONDITIONS:
        for mode in ("none", *PARTIAL_VARIANTS.values(), "three_clean"):
            group = [r for r in rows if r["case"] == case and r["method"] == mode]
            applied = [r for r in group if r["applied"] == "True"]
            attempted = [r for r in group if r["attempt"] == "True"]
            correct, wrong = [sum(int(r[k]) for r in applied) for k in ("correct", "incorrect")]
            valid = sum(r["valid"] == "True" for r in group)
            result = dict(case=case, method=mode, n=len(group), valid=valid,
                          false_valid=sum(r["false_valid"] == "True" for r in group),
                          applied=len(applied), attempted=len(attempted),
                          full_view_failed=sum(r["full_view_failed"] == "True" for r in group),
                          incorrect=wrong, correspondences=correct+wrong,
                          clipped=sum(r["trust_clipped"] == "True" for r in attempted),
                          rejection_reasons=json.dumps(Counter(r["reason"] for r in attempted if r["applied"] != "True")))
            for field in ("translation_mm", "rotation_deg", "depth_mm"):
                x = finite(group, field)
                result[f"{field}_rmse"] = float(np.sqrt(np.mean(x**2))) if len(x) else None
                result[f"{field}_p50"] = quantile(x, 50)
                result[f"{field}_p95"] = quantile(x, 95)
                if field == "depth_mm":
                    result["depth_mm_variance"] = float(np.var(x, ddof=1)) if len(x) > 1 else None
            for field in ("elapsed_ms", "subset_jump_mm", "subset_jump_deg", "calibration_px"):
                x = finite(group, field)
                result[f"{field}_p50"] = quantile(x, 50)
                result[f"{field}_p95"] = quantile(x, 95)
            for field in ("hessian_condition", "depth_info_gain_ratio", "axes_observed",
                          "translation_cos", "rotation_cos"):
                result[f"{field}_p50"] = quantile(finite(applied, field), 50)
            result["pair_rms_change_px"] = mean([float(r["rms_2cam_after_px"])-float(r["rms_2cam_before_px"])
                                                for r in applied])
            for field in ("paired_translation_mm", "paired_rotation_deg"):
                values = finite(group, field)
                result[f"{field}_mean"] = mean(values)
                result[f"{field}_worse_despite_gain"] = sum(
                    float(r[field]) < 0. and float(r["depth_info_gain_ratio"]) > 1. for r in applied)
                if len(values):
                    draws = rng.choice(values, (3000, len(values)), replace=True).mean(axis=1)
                    result[f"{field}_ci_lo"], result[f"{field}_ci_hi"] = np.percentile(draws, [2.5, 97.5])
            if attempted:
                paired = [(baseline[case, r["seed"], r["trial"]], r) for r in attempted]
                increment = [float(b["elapsed_ms"])-float(a["elapsed_ms"]) for a, b in paired]
                result["fusion_increment_ms_p50"] = quantile(increment, 50)
                result["fusion_increment_ms_p95"] = quantile(increment, 95)
                result["less_jump_worse_translation"] = sum(
                    float(b["paired_translation_mm"]) < 0. and
                    float(b["subset_jump_mm"]) < float(a["subset_jump_mm"])
                    for a, b in paired if a["subset_jump_mm"] and b["subset_jump_mm"]
                )
            summary.append(result)
    dump_csv(folder / "synthetic_summary.csv", summary)
    return summary


def posedata(table):
    q = np.column_stack([table[key] for key in QUAT_FIELDS])
    position = np.column_stack([table[f"center_{axis}_mm"] for axis in "xyz"])
    valid = np.isfinite(q).all(axis=1) & np.isfinite(position).all(axis=1)
    q[valid] /= np.linalg.norm(q[valid], axis=1, keepdims=True)
    return position, q, valid


def quaternion_matrix(q):
    # q is a normalized active rotation in wxyz order.
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)],
    ])


def angle(a, b):
    return np.rad2deg(2*np.arccos(np.clip(np.abs(np.sum(a*b, axis=-1)), 0., 1.)))


def audit_files(take, variants):
    files = [take / f"camera_{s}{suffix}" for s in (1, 2, 3) for suffix in (".avi", "_timestamps.csv")]
    files += [take / name for name in ("calibration.json", "session.json", "motion_pose.csv")]
    for path in variants:
        files.extend(path / name for name in ("motion_pose.csv", "partial_observations.jsonl")
                     if (path / name).is_file())
    result = {}
    for path in files:
        with path.open("rb") as stream:
            result[path.as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def summarize_real(take, paths, windows):
    session = load_json(take / "session.json")
    duration = (session["stop_monotonic_ns"] - session["start_monotonic_ns"]) / 1e9
    baseline = np.genfromtxt(paths["online_hw"] / "motion_pose.csv", names=True, delimiter=",")
    baseline = np.atleast_1d(baseline)
    base_position, base_q, base_valid = posedata(baseline)
    by_time = {float(t): i for i, t in enumerate(baseline["time_s"])}
    rows = []
    for mode, folder in paths.items():
        table = np.atleast_1d(np.genfromtxt(folder / "motion_pose.csv", names=True, delimiter=","))
        time = table["time_s"]
        position, q, valid = posedata(table)
        mask = table["used_camera_mask"]
        full = (mask == 7) & valid
        pair = np.isin(mask, [3, 5, 6]) & valid
        changes = np.flatnonzero((full[1:] & pair[:-1]) | (pair[1:] & full[:-1])) + 1
        changes = changes[time[changes]-time[changes-1] <= .15]
        jumps_m = np.linalg.norm(position[changes]-position[changes-1], axis=1)
        jumps_r = angle(q[changes], q[changes-1])
        updates = table["compute_ms"]
        updates = updates[np.isfinite(updates)]
        diagnostics = folder / "partial_observations.jsonl"
        attempts = [json.loads(line) for line in diagnostics.read_text(encoding="utf-8").splitlines()] \
            if diagnostics.is_file() else []
        applied = [a for a in attempts if a["applied"]]
        idx = np.array([by_time.get(t, -1) for t in time])
        paired = (idx >= 0) & valid & base_valid[idx]
        matched = np.flatnonzero(paired)
        mp, mq = base_position[idx[matched]], base_q[idx[matched]]
        stationary = windows.get("stationary")
        sx, sy = (np.empty((0, 3)), np.empty((0, 4)))
        static_reference = None
        if stationary:
            inside = (time >= stationary[0]) & (time <= stationary[1]) & valid
            sx, sy = position[inside], q[inside]
            if len(sy):
                static_reference = sy[0]
        window_stats = {}
        for name, (start, stop) in windows.items():
            within = (time >= start) & (time < stop)
            num = int(np.sum(within & valid))
            window_stats[f"{name}_valid"] = num
            window_stats[f"{name}_rows"] = int(within.sum())
            if name == "planar_proxy":
                # Studio FRD Z is camera-optical Y (down).
                z = position[within & valid, 1]
                window_stats["planar_proxy_z_std_mm"] = float(z.std(ddof=1)) if len(z) > 1 else None
        for pair_mask in (3, 5, 6):
            sel = changes[(mask[changes] == pair_mask) | (mask[changes-1] == pair_mask)]
            to_pair = mask[sel] == pair_mask
            from_row, to_row = np.where(to_pair, sel-1, sel), np.where(to_pair, sel, sel-1)
            dz = position[to_row, 2] - position[from_row, 2]
            window_stats[f"pair_{pair_mask}_n"] = len(sel)
            window_stats[f"pair_{pair_mask}_signed_z_median_mm"] = quantile(dz, 50)
            window_stats[f"pair_{pair_mask}_rotation_median_deg"] = quantile(angle(q[to_row], q[from_row]), 50)
        rows.append(dict(
            take=take.name, method=mode, valid=int(valid.sum()), rows=len(table),
            valid_rate=float(valid.mean()), max_gap_s=float(np.max(np.diff(np.r_[0., time[valid], duration]))),
            published_per_s=float(valid.sum()/duration), transitions=len(changes),
            jump_mm_p50=quantile(jumps_m, 50), jump_mm_p95=quantile(jumps_m, 95),
            jump_deg_p50=quantile(jumps_r, 50), jump_deg_p95=quantile(jumps_r, 95),
            compute_ms_p50=quantile(updates, 50), compute_ms_p95=quantile(updates, 95),
            partial_attempts=len(attempts), partial_applied=len(applied),
            partial_published=int(np.count_nonzero(table["partial_camera_mask"] > 0)),
            partial_clipped=sum(a["trust_clipped"] for a in attempts),
            partial_klt=sum(a["klt_tracks"] > 0 for a in applied),
            partial_rms_delta_px_mean=mean([a["rms_2cam_after_px"]-a["rms_2cam_before_px"] for a in applied]),
            third_med_before_px=quantile(finite(applied, "median_abs_res_3rd_before_px"), 50),
            third_med_after_px=quantile(finite(applied, "median_abs_res_3rd_after_px"), 50),
            static_pos_rms_mm=float(np.sqrt(np.mean(np.sum((sx-sx.mean(axis=0))**2, axis=1)))) if len(sx) else None,
            static_rot_rms_deg=float(np.sqrt(np.mean(angle(sy, static_reference)**2))) if len(sy) else None,
            synchronized=len(matched), paired_pos_mm_p95=quantile(np.linalg.norm(position[matched]-mp, axis=1), 95),
            paired_rot_deg_p95=quantile(angle(q[matched], mq), 95),
            reasons=json.dumps(Counter(a["reason"] for a in attempts)),
            **window_stats,
        ))
    return rows


def plot_synthetic(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modes = ("proximity", "geometric", "photometric")
    cases = [case for case in CONDITIONS if case != "D_dark"]
    x = np.arange(len(cases))
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), layout="constrained", sharex=True)
    for j, mode in enumerate(modes):
        data = {r["case"]: r for r in summary if r["method"] == mode}
        for ax, unit, label in zip(axes, ("mm", "deg"), ("Translation (mm)", "Rotation (deg)")):
            kind = "translation" if unit == "mm" else "rotation"
            field = f"paired_{kind}_{unit}"
            p = np.array([data[c][f"{field}_mean"] for c in cases])
            interval = np.array([[data[c][f"{field}_ci_lo"], data[c][f"{field}_ci_hi"]] for c in cases])
            ax.errorbar(x+(j-1)*.22, p, yerr=np.maximum(0., np.array([p-interval[:, 0], interval[:, 1]-p])),
                        fmt="o", capsize=3, label=mode)
            ax.set_ylabel(label)
    for ax in axes:
        ax.axhline(0., color=".4", linewidth=.8)
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(ncol=3)
    axes[1].set_xticks(x, [name.replace("_", " ") for name in cases], rotation=23, ha="right")
    fig.suptitle("Paired GT error improvement (baseline minus fusion) with 95% bootstrap intervals")
    fig.savefig(out, dpi=170)
    plt.close(fig)


def save_overlay(take, paths, out):
    """Plot the first fully labelled geometric publication on the same excluded image."""
    baseline = np.atleast_1d(np.genfromtxt(paths["online_hw"] / "motion_pose.csv", names=True, delimiter=","))
    fused = np.atleast_1d(np.genfromtxt(paths["partial_geometric"] / "motion_pose.csv", names=True, delimiter=","))
    a, aq, av = posedata(baseline)
    b, bq, bv = posedata(fused)
    base_times = {t: i for i, t in enumerate(baseline["time_s"]) if av[i]}
    for j, row in enumerate(fused):
        if not bv[j] or not row["partial_camera_mask"] > 0 or row["time_s"] not in base_times:
            continue
        i = base_times[row["time_s"]]
        slot = int(row["partial_camera_mask"]).bit_length()
        cap = cv2.VideoCapture(str(take / f"camera_{slot}.avi"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, row[f"camera{slot}_frame"])
        ok, frame = cap.read()
        cap.release()
        if not ok:
            return None
        det = FrameDetector(load_json(take / "calibration.json")["rig"])
        poses = (Pose(quaternion_matrix(aq[i]), a[i]/1000.),
                 Pose(quaternion_matrix(bq[j]), b[j]/1000.))
        pixels = [det.geometry.pixels(p, slot-1) for p in poses]
        lo = np.maximum(0, np.floor(np.min(pixels, axis=(0, 1))).astype(int)-25)
        hi = np.minimum(frame.shape[1::-1], np.ceil(np.max(pixels, axis=(0, 1))).astype(int)+25)
        if min(hi-lo) <= 0:
            return None
        panels = []
        for label, uv, color in zip(("2-camera baseline", "Geometric fusion"), pixels, ((70, 190, 255), (64, 225, 105))):
            panel = frame.copy()
            pose = poses[len(panels)]
            for x, y in np.rint(uv[EDGES[visible(det.geometry.box, pose, det.cameras[slot-1])[2]]]).astype(int):
                cv2.line(panel, x, y, color, 1, cv2.LINE_AA)
            crop = panel[lo[1]:hi[1], lo[0]:hi[0]]
            title = cv2.copyMakeBorder(crop, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
            cv2.putText(title, label, (5, 19), cv2.FONT_HERSHEY_SIMPLEX, .45, (245,)*3, 1, cv2.LINE_AA)
            panels.append(title)
        cv2.imwrite(str(out), np.hstack(panels))
        return dict(time_s=float(row["time_s"]), camera=slot, frame=int(row[f"camera{slot}_frame"]),
                    note="Reference-time poses projected without velocity on the same raw camera frame.")
    return None


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("docs/data/partial_observation"))
    parser.add_argument("--replays", type=Path, default=Path("outputs/studio/variants"))
    parser.add_argument("--recordings", type=Path, default=Path("recordings"))
    parser.add_argument("--take", choices=TAKES, action="append")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--variant", choices=VARIANTS, action="append", help="Limit --run to these variants.")
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if not args.run:
        plot_synthetic(summarize_synthetic(args.results), args.results / "paired_gt.png")
    if args.synthetic_only:
        return
    hashes, rows, overlays, available, pending = {}, [], {}, [], []
    for name in args.take or TAKES:
        take = args.recordings / name
        paths = {mode: args.replays / name / mode for mode in VARIANTS}
        if args.run:
            from studio.algorithm_variants import can_compute_variants
            if not can_compute_variants(take):
                print(f"{name}: recording unavailable", flush=True)
                continue
            for mode in args.variant or VARIANTS:
                path = paths[mode]
                if not (path / "motion_pose.csv").is_file():
                    started = perf_counter()
                    print(f"{name} {mode}", flush=True)
                    generate_variant(take, path, mode)
                    print(f"{perf_counter()-started:.1f} s", flush=True)
            continue
        if not all((path / "motion_pose.csv").is_file() for path in paths.values()):
            pending.append(name)
            continue
        available.append(name)
        rows.extend(summarize_real(take, paths, TAKES[name]))
        hashes.update(audit_files(take, paths.values()))
        if name == next(iter(TAKES)):
            overlays[name] = save_overlay(take, paths, args.results / "recording_overlay.png")
    if rows:
        dump_csv(args.results / "recordings_summary.csv", rows)
        (args.results / "recording_provenance.json").write_text(
            json.dumps(dict(available=available, unavailable_or_pending=pending, windows=TAKES,
                            sha256=hashes, overlays=overlays), indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
