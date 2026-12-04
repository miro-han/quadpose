"""Paired, locally initialized GT evaluation of excluded-view edge fusion."""
from argparse import ArgumentParser
import csv
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from pose.fusion import EDGES, EDGE_AXES, SIGNS, Pose
from rig.frame_detector import SCALE, FrameDetector
from rig.frame_motion import FrameMotion
from rig.partial_observation import (
    PartialFusionConfig, extract_partial_third_view, marginal_translation, refine_with_partial_third_view,
)
from rig.silhouette_pose import fit_edges, observed_edges, pose_step, shift_pose

MODES = ("none", "proximity", "geometric", "photometric")
CONDITIONS = {
    "A_occlusion": {},
    "A_ambiguity": {"ambiguity": True},
    "B_direction": {"direction": True},
    "B_blur_noise": {"blur": 2.2, "noise": 8.},
    "C_bias": {"bias_px": 1.85},
    "C_time_20ms": {"dt": .020},
    "C_time_20ms_uncompensated": {"dt": .020, "compensate": False},
    "C_time_60ms": {"dt": .060},
    "D_dark": {},
    "D_bright": {"appearance": "bright"},
    "D_saturated": {"appearance": "saturated"},
}
SEEDS = (46031, 46032, 46033)
PAIR = (0, 1)


def rig_config():
    k = np.float64([[760, 0, 400], [0, 760, 300], [0, 0, 1]])
    return dict(size=[800, 600], K=[k]*3, D=[np.zeros(5)]*3, R=np.eye(3), t=[-.12, 0, 0],
                third=dict(R=cv2.Rodrigues(np.array([.025, -.09, .018]))[0], t=[.23, -.035, 0]))


def gradient(prepared):
    _, image, canny, _ = prepared
    return cv2.Sobel(image, cv2.CV_32F, 1, 0), cv2.Sobel(image, cv2.CV_32F, 0, 1), canny


def render(detector, pose, slot, appearance="dark", textured=False):
    frame = np.full((600, 800, 3), 225, np.uint8)
    pixels = detector.geometry.pixels(pose, slot)
    cam = detector.cameras[slot]
    eye = pose.rotation.T @ (cam.center - pose.translation)
    front = SIGNS * eye > detector.sizes / 2
    palette = {
        "dark": [(15,)*3, (48,)*3, (82,)*3],
        "bright": [(92,)*3, (143,)*3, (192,)*3],
        "saturated": [(18, 33, 200), (19, 113, 234), (22, 174, 248)],
    }[appearance]
    for axis, color in enumerate(palette):
        side = np.sign(eye[axis])
        if abs(eye[axis]) <= detector.sizes[axis]/2:
            continue
        face = SIGNS[:, axis] == side
        cv2.fillConvexPoly(frame, cv2.convexHull(np.int32(np.rint(pixels[face] * 16))),
                           color, cv2.LINE_AA, shift=4)
        if textured:
            for u in (-.65, -.05, .58):
                for v in (-.58, .04, .63):
                    point = np.roll([side, u, v], axis) * detector.sizes / 2
                    xyz = pose.rotation @ point + pose.translation
                    xyz = cam.rotation @ (xyz - cam.center)
                    uv = cv2.projectPoints(xyz[None], np.zeros(3), np.zeros(3), cam.intrinsic,
                                           detector.geometry.dist[slot])[0].ravel()
                    cv2.rectangle(frame, np.int32(np.rint(uv))-3, np.int32(np.rint(uv))+3, (5,)*3, -1)
    face_counts = front[EDGES[:, 0]].copy()
    face_counts[np.arange(len(EDGES)), EDGE_AXES] = False
    return frame, pixels, np.flatnonzero(face_counts.sum(axis=1))


def occlude(frame, pixels, visible, *, ambiguity=False, direction=False):
    """Return the rendered view and a mask of pixels replaced by the occluder."""
    mask = np.zeros(frame.shape[:2], np.uint8)
    lo = np.floor(pixels.min(axis=0)).astype(int)
    hi = np.ceil(pixels.max(axis=0)).astype(int)
    cut = int(lo[0] + .41 * (hi[0] - lo[0]))
    cv2.rectangle(mask, (lo[0]-32, lo[1]-28), (cut, hi[1]+24), 255, -1)
    if direction:
        axis = EDGE_AXES[visible[np.argmax(np.linalg.norm(np.diff(pixels[EDGES[visible]], axis=1)[:, 0], axis=1))]]
        keep = np.zeros_like(mask)
        for a, b in EDGES[visible[EDGE_AXES[visible] == axis]]:
            cv2.line(keep, np.int32(np.rint(pixels[a])), np.int32(np.rint(pixels[b])), 255, 13)
        hull = np.zeros_like(mask)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.int32(np.rint(pixels))), 255)
        mask |= (hull & ~keep)
    result = frame.copy()
    result[mask > 0] = (165, 110, 138)
    if ambiguity:
        segments = pixels[EDGES[visible]]
        right = segments.mean(axis=1)[:, 0] > cut + 12
        candidates = segments[right]
        if len(candidates):
            a, b = max(candidates, key=lambda edge: np.linalg.norm(edge[1] - edge[0]))
            d = b-a
            n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
            p, q = np.int32(np.rint([a + 4*n, b + 4*n]))
            cv2.line(result, p, q, (235, 235, 235), 2, cv2.LINE_AA)
            cv2.line(mask, p, q, 255, 2)
    return result, mask


def rotation_rad(p1, p2):
    return float(np.arccos(np.clip((np.trace(p1.rotation @ p2.rotation.T) - 1.) / 2., -1., 1.)))


def cosine(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm > 1e-12 else None


def correspondence_labels(detector, pose, match, truth_pixels, visible, mask):
    # Recover measured pixels (normal displacement from the projected model sample).
    cam = detector.cameras[2]
    xyz = (match.points @ pose.rotation.T + pose.translation - cam.center) @ cam.rotation.T
    projected = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), cam.intrinsic, detector.geometry.dist[2])[0].reshape(-1, 2)
    targets = projected + match.residuals(detector, pose, 2)[:, None] * match.normals
    edges = match.ids[:, 0]
    starts, ends = truth_pixels[EDGES[edges]].transpose(1, 0, 2)
    directions = ends - starts
    fractions = np.sum((targets - starts) * directions, axis=1) / np.sum(directions**2, axis=1)
    nearest = starts + np.clip(fractions, 0, 1)[:, None] * directions
    xy = np.int32(np.rint(nearest))
    good = (np.isin(edges, visible) & (np.linalg.norm(targets-nearest, axis=1) <= 2.)
            & (mask[xy[:, 1], xy[:, 0]] == 0))
    return good


def experiment(name, settings, seed, repeats):
    tracker = FrameMotion(rig_config())
    detector, pair = tracker.detector, tracker.pairs[PAIR]
    biased_rig = rig_config()
    biased_rig["third"]["t"][0] += settings.get("bias_px", 0.) * .62 / 760.
    model = FrameDetector(biased_rig)
    rng = np.random.default_rng(seed)
    dt = settings.get("dt", 0.)
    velocity = np.array([.085, -.028, .015])
    angular = np.array([.25, -.45, .18])
    compensated = settings.get("compensate", True)
    stamps = {0: 1_000_000_000, 1: 1_000_000_000, 2: 1_000_000_000 + round(dt * 1e9)}
    rows = []
    for trial in range(repeats):
        truth = Pose(cv2.Rodrigues(np.array([.30, .34, .07]) + rng.normal(0, .055, 3))[0],
                     np.array([-.025, -.017, .62]) + rng.normal(0, .012, 3))
        visible_pose = shift_pose(truth, dt, velocity, angular)
        # Independent modest image pose perturbations in each primary view.
        frames = [render(detector, pose_step(truth, rng.normal(size=6)*[.003, .003, .003, .00035, .00035, .0005]),
                         slot, settings.get("appearance", "dark"))[0] for slot in PAIR]
        third_full, pixels, visible = render(detector, visible_pose, 2, settings.get("appearance", "dark"))
        third, mask = occlude(third_full, pixels, visible, ambiguity=settings.get("ambiguity", False),
                              direction=settings.get("direction", False))
        if settings.get("blur"):
            third = cv2.GaussianBlur(third, (0, 0), settings["blur"])
            third = np.uint8(np.clip(third + rng.normal(0, settings["noise"], third.shape[:2])[..., None], 0, 255))
        frames.append(third)
        prepared = {i: detector.prepare(f) for i, f in enumerate(frames)}
        initial = pose_step(truth, rng.normal(size=6)*[.010, .010, .010, .001, .001, .0015])
        grads = [gradient(prepared[i]) for i in PAIR]
        baseline_start = perf_counter()
        fit = fit_edges(pair, initial, grads, SCALE)
        baseline_ms = (perf_counter() - baseline_start) * 1000.
        baseline = fit[0] if fit is not None else None
        weak = None
        if baseline is not None:
            primary = [observed_edges(pair, baseline, i, g, SCALE) for i, g in enumerate(grads)]
            jac = np.concatenate([v[1] for v in primary])
            r = np.abs(np.concatenate([v[0] for v in primary]))
            w = np.sqrt(np.minimum(1., 2.5 / np.maximum(r, 1e-8)))
            _, axes = np.linalg.eigh(marginal_translation(jac * w[:, None]))
            weak = axes[:, 0]
            weak *= np.sign(weak[np.argmax(np.abs(weak))])
        full_prepared = detector.prepare(third_full)
        three = fit_edges(model, initial, [*grads, gradient(full_prepared)], SCALE, view_dt=(0., 0., dt),
                          lin_vel=velocity, ang_vel=angular)
        projected_bias = np.linalg.norm(model.geometry.pixels(visible_pose, 2) - pixels, axis=1)
        full_view_failed = not tracker.closed_outline_matches(visible_pose, 2, prepared[2][3])
        for mode in (*MODES, "three_clean"):
            config = PartialFusionConfig(mode=mode)
            diag = None
            result = baseline
            elapsed = baseline_ms
            correct = incorrect = 0
            axes_observed = None
            if mode == "three_clean":
                result = three[0] if three else None
                elapsed = None
            elif baseline is not None and mode != "none":
                started = perf_counter()
                result, _, diag = refine_with_partial_third_view(
                    model, pair, PAIR, baseline, prepared, stamps, frames_bgr=frames,
                    lin_vel=velocity if compensated else None, ang_vel=angular if compensated else None,
                    config=config,
                )
                elapsed += (perf_counter()-started)*1000.
                if diag.applied:
                    fixed = []
                    at_view = shift_pose(baseline, dt, velocity, angular) if compensated else baseline
                    extract_partial_third_view(model, at_view, 2, gradient(prepared[2]), gray_full=prepared[2][0],
                                               bgr_full=third, config=config, matches=fixed)
                    axes_observed = len(np.unique(EDGE_AXES[fixed[0].ids[:, 0]]))
                    labels = correspondence_labels(model, at_view, fixed[0], pixels, visible, mask)
                    correct, incorrect = int(labels.sum()), int((~labels).sum())
            row = dict(case=name, seed=seed, trial=trial, method=mode, valid=result is not None,
                       elapsed_ms=elapsed, applied=bool(diag and diag.applied), attempt=diag is not None,
                       reason=diag.reason if diag else "", correct=correct, incorrect=incorrect, axes_observed=axes_observed,
                       full_view_failed=full_view_failed, calibration_px=float(np.median(projected_bias)),
                       calibration_min_px=float(projected_bias.min()), calibration_max_px=float(projected_bias.max()),
                       skew_ms=dt*1000.)
            if diag:
                row.update({k: v for k, v in asdict(diag).items() if not isinstance(v, tuple)})
            if result is not None:
                terr = (result.translation-truth.translation)*1000.
                rerr = np.rad2deg(rotation_rad(result, truth))
                row.update(translation_mm=np.linalg.norm(terr), rotation_deg=rerr,
                           false_valid=bool(np.linalg.norm(terr) > 5. or rerr > 5.),
                           depth_mm=terr @ weak if weak is not None else None)
                if baseline is not None:
                    row.update(paired_translation_mm=np.linalg.norm(baseline.translation-truth.translation)*1000.-np.linalg.norm(terr),
                               paired_rotation_deg=np.rad2deg(rotation_rad(baseline, truth))-rerr)
                    row["translation_cos"] = cosine(result.translation-baseline.translation, truth.translation-baseline.translation)
                    rot_step = cv2.Rodrigues(result.rotation @ baseline.rotation.T)[0].ravel()
                    rot_truth = cv2.Rodrigues(truth.rotation @ baseline.rotation.T)[0].ravel()
                    row["rotation_cos"] = cosine(rot_step, rot_truth)
                if three:
                    row.update(subset_jump_mm=np.linalg.norm(result.translation-three[0].translation)*1000.,
                               subset_jump_deg=np.rad2deg(rotation_rad(result, three[0])))
            rows.append(row)
    return rows


def dump_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=dict.fromkeys(k for row in rows for k in row))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/partial_observation"))
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    seeds = (30281,) if args.pilot else SEEDS
    rows = []
    for name, settings in CONDITIONS.items():
        print(name, flush=True)
        for seed in seeds:
            rows.extend(experiment(name, settings, seed, args.repeats))
    dump_csv(args.output / "synthetic.csv", rows)
    config = dict(seeds=seeds, repeats=args.repeats, conditions=CONDITIONS,
                  fusion=asdict(PartialFusionConfig()), opencv=cv2.__version__, numpy=np.__version__)
    (args.output / "synthetic_config.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
