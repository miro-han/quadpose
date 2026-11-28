"""Track a synchronized observation sequence and replay its world-space box edges."""
import argparse
import json
from itertools import chain
from pathlib import Path

import numpy as np

from perception.observations.adapter import read_json
from perception.observations.fuse_group import load_group_views
from pose.fusion import BoxModel, EDGES, Pose
from pose.recovery import RecoveryConfig, RecoveryTracker


def new_tracker(box, initial_pose):
    return RecoveryTracker(box, initial_pose, policy="cross_verify", mode="pnp",
                           config=RecoveryConfig(min_supporting_views=3))


def estimate(tracker, seconds, cameras, detections):
    choice = tracker.step(seconds, cameras, detections)
    row = dict(status=choice.status, reason=choice.reason, T_world_object=None)
    if choice.pose is None:
        return row
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = choice.pose.rotation, choice.pose.translation
    if not choice.valid:
        row["predicted_T_world_object"] = transform.tolist()
        return row
    ids = [c.name for c in cameras]
    diag = choice.diagnostics
    omitted = diag.get("omitted")
    residual = diag.get("held_out_residual_px")
    row.update(T_world_object=transform.tolist(), support=[c for c, keep in zip(ids, choice.support) if keep],
               fit_cameras=[ids[i] for i in diag.get("fit_views", ())],
               held_out_camera=None if omitted is None else ids[omitted],
               held_out_residual_px=residual if residual is not None and np.isfinite(residual) else None,
               reacquired=choice.reacquired,
               matched_edge_ids_by_camera={c: sorted(set(int(e) for e, _ in pairs))
                                           for c, pairs in zip(ids, choice.segment_pairs)})
    return row


def sequence_inputs(config_path):
    base = config_path.resolve().parent
    config = read_json(config_path)
    rig = read_json(base / config["rig"])
    alignment = read_json(base / config["alignment"])
    prior = read_json(base / config["prior"])
    ids = config["camera_order"]
    if len(ids) != 4 or set(ids) != set(rig["cameras"]):
        raise ValueError("Use the four calibrated camera IDs in camera_order")
    if alignment["status"] != "passed" or alignment["unverified_timing"]:
        raise ValueError("A flash-verified alignment is required")
    box = BoxModel(tuple(prior["size_m"]))
    if len(box.size_m) != 3 or not np.all(np.isfinite(box.size_m)) or min(box.size_m) <= 0:
        raise ValueError("size_m requires three positive lengths in metres")
    initial = np.array(prior["T_world_object"], dtype=float)
    if (initial.shape != (4, 4) or not np.isfinite(initial).all()
            or not np.allclose(initial[3], [0, 0, 0, 1])
            or not np.allclose(initial[:3, :3].T @ initial[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(initial[:3, :3]) < 0):
        raise ValueError("T_world_object must be a rigid object-to-world transform")
    meta = dict(source="recording", session_key=alignment["session_key"],
                calibration_id=rig["calibration_id"], camera_order=ids)
    return box, Pose(initial[:3, :3], initial[:3, 3]), meta, aligned_views(base, config, rig, alignment)


def aligned_views(base, config, rig, alignment):
    ids = config["camera_order"]
    previous = None
    for group in alignment["groups"]:
        timestamp = group["aligned_time_ns"]
        if previous is not None and timestamp <= previous:
            raise ValueError("Group timestamps must increase strictly")
        previous = timestamp
        row = dict(group_id=group["group_id"], aligned_time_ns=timestamp,
                   source_frames={c: v["source_frame"] for c, v in group["frames"].items()},
                   missing=dict(group.get("missing", {})))
        paths = {}
        usable_frames = row["source_frames"] if group["valid"] else {}
        for camera, frame in usable_frames.items():
            path = config["observation_pattern"].format(camera=camera, frame=frame)
            if (base / path).is_file():
                paths[camera] = path
            else:
                row["missing"][camera] = "no_observation_file"
        available = {c: group["frames"][c] for c in paths}
        cameras, detections = load_group_views(dict(camera_order=ids, observations=paths),
                                               base, rig, alignment, available)
        if not group["valid"]:
            row["reason"] = group["reason"]
        elif len(paths) < 3:
            row["reason"] = "fewer_than_three_observation_files"
        yield row, cameras, detections


def track_session(config_path):
    box, initial, meta, groups = sequence_inputs(config_path)
    tracker = new_tracker(box, initial)
    frames = []
    for row, cameras, detections in groups:
        frames.append(row)
        seconds = (row["aligned_time_ns"] - frames[0]["aligned_time_ns"]) / 1e9
        result = estimate(tracker, seconds, cameras, detections)
        frames[-1] = {**result, **row}
    return box, frames, meta


def synthetic_demo():
    from evaluation.pose_benchmark.bench_recovery import BOX, CAMERAS, motion, observe

    tracker = new_tracker(BOX, motion(0))  # Simulates a known initial pose on a jig.
    ids = [camera.name for camera in CAMERAS]
    frames = []
    view_counts = [4] * 6 + [3] * 8 + [2] * 3 + [4] * 7
    for i, views in enumerate(view_counts):
        detections = observe(motion(i), keep=range(views), noise=.35, seed=701 + i)
        row = dict(group_id=i, aligned_time_ns=50_000_000 * i, input_views=views)
        row.update(estimate(tracker, .05 * i, CAMERAS, detections))
        frames.append(row)
    return BOX, frames, dict(source="synthetic", camera_order=ids, noise_px=.35, initial_pose="known")


def add_geometry(box, frames):
    first = None
    for row in frames:
        if row["status"] != "measured":
            continue
        transform = np.asarray(row["T_world_object"])
        r, t = transform[:3, :3], transform[:3, 3]
        if first is None:
            first = transform
        horizontal = np.hypot(r[0, 0], r[1, 0])
        pitch = float(np.degrees(np.arctan2(-r[2, 0], horizontal)))
        roll = float(np.degrees(np.arctan2(r[2, 1], r[2, 2]))) if horizontal > 1e-8 else None
        yaw = float(np.degrees(np.arctan2(r[1, 0], r[0, 0]))) if horizontal > 1e-8 else None
        cosine = (np.trace(first[:3, :3].T @ r) - 1) / 2
        row.update(vertices_world_m=(box.vertices @ r.T + t).tolist(),
                   displacement_world_mm=(1000 * (t - first[:3, 3])).tolist(),
                   rpy_zyx_deg=[roll, pitch, yaw],
                   rotation_from_start_deg=float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))))


def save_preview(path, box, frames, synthetic):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(8.2, 5.8))
    fig.subplots_adjust(top=.85, bottom=.20)
    axis = fig.add_subplot(projection="3d")
    measured = [np.array(row["vertices_world_m"]) for row in frames if row["status"] == "measured"]
    points = np.vstack(measured) if measured else box.vertices
    middle = (points.min(axis=0) + points.max(axis=0)) / 2
    radius = max(.015, .59 * np.ptp(points, axis=0).max())
    for j, configure in enumerate((axis.set_xlim, axis.set_ylim, axis.set_zlim)):
        configure(middle[j] - radius, middle[j] + radius)
    axis.set(xlabel="World X (m)", ylabel="World Y (m)", zlabel="World Z (m)")
    axis.set_box_aspect((1, 1, 1))
    axis.view_init(elev=23, azim=-57)
    fig.suptitle("Synthetic observations  |  3D pose replay" if synthetic else "Recorded observations  |  3D pose replay")
    colors = ("#176989", "#a9b5ba", "#ad571c")
    fig.legend([Line2D([], [], color=c, linestyle=style) for c, style in zip(colors, ["-", "--", "-"])],
               ["Matched edge", "Model-only edge", "Center trajectory"], loc="lower center", ncol=3, frameon=False)
    lines = [axis.plot([], [], [], lw=2)[0] for _ in EDGES]
    trail, = axis.plot([], [], [], lw=2, color=colors[2])
    centers = np.array([np.array(row["T_world_object"])[:3, 3] if row["status"] == "measured"
                        else [np.nan] * 3 for row in frames])
    display = np.unique(np.linspace(0, len(frames)-1, min(80, len(frames)), dtype=int))

    def draw(index):
        row = frames[index]
        seconds = (row["aligned_time_ns"] - frames[0]["aligned_time_ns"]) / 1e9
        count = len(row.get("support", []))
        axis.set_title(f"{seconds:.2f} s    |    {row['status']}    |    {count} supporting views", fontsize=11)
        trail.set_data_3d(*centers[:index + 1].T)
        matched = set(chain.from_iterable(row.get("matched_edge_ids_by_camera", {}).values()))
        for edge, line in enumerate(lines):
            if row["status"] != "measured":
                line.set_data_3d([], [], [])
                continue
            vertices = np.asarray(row["vertices_world_m"])
            line.set_data_3d(*vertices[EDGES[edge]].T)
            line.set_color(colors[0 if edge in matched else 1])
            line.set_linestyle("-" if edge in matched else "--")

    animation = FuncAnimation(fig, draw, frames=display, repeat=False)
    animation.save(path, writer=PillowWriter(fps=6), dpi=90)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--session", type=Path, help="Sequence config with rig, alignment, prior and observation_pattern")
    source.add_argument("--demo", action="store_true", help="Use synthetic 2D corner and line observations")
    p.add_argument("--output", required=True, type=Path, help="New output folder")
    args = p.parse_args()
    box, frames, meta = synthetic_demo() if args.demo else track_session(args.session)
    if not frames:
        p.error("No aligned groups to replay")
    add_geometry(box, frames)
    payload = json.dumps({**meta, "size_m": box.size_m, "edge_vertex_indices": EDGES.tolist(),
                          "frames": frames}, indent=2, allow_nan=False)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "trajectory.json").write_text(payload, encoding="utf-8")
    save_preview(args.output / "replay.gif", box, frames, args.demo)
    print(f"{sum(f['status'] == 'measured' for f in frames)}/{len(frames)} measured groups. Output: {args.output}")


if __name__ == "__main__":
    main()
