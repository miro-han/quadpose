"""Compute and store pose-estimation algorithm variants for Studio playback."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
import json
from time import perf_counter
from pathlib import Path
import threading

import cv2
import numpy as np

from capture.live_board import tracking_view_sets
from experiments.async_pose.fusion import Result
from experiments.async_pose.pipeline import AsyncPose
from rig.box_motion import TrackingGap
from rig.common import load_json, write_json
from rig.frame_flow import CameraFlow
from rig.frame_motion import FrameMotion
from rig.live_cuboid import table_heading
from rig.pose_handover import PoseHandover
from rig.rotation_angles import camera1_motion_rpy
from rig.take_coordinates import QUAT_FIELDS, camera_quaternion
from tools.motion_results import FIELDS, save, timestamps


PARTIAL_VARIANTS = {f"partial_{mode}": mode for mode in ("proximity", "geometric", "photometric")}

ALGORITHMS = [
    {"variant": "online_hw", "label": "하드웨어 인지 온라인"},
    *({"variant": key, "label": f"Partial Fusion — {mode.title()}"} for key, mode in PARTIAL_VARIANTS.items()),
    {"variant": "online_stock", "label": "기존 온라인 직육면체"},
    {"variant": "offline_mocap", "label": "오프라인 SE(3) 복원"},
    {"variant": "cad", "label": "계단형 STEP 모델"},
    {"variant": "vision", "label": "영상 자동 복원"},
]
VARIANT_IDS = {item["variant"] for item in ALGORITHMS}
VARIANT_LABELS = {item["variant"]: item["label"] for item in ALGORITHMS}

BASE_OUTPUT_FIELDS = (*FIELDS, "camera3_frame", *QUAT_FIELDS, "used_camera_mask", "pose_source")
OUTPUT_FIELDS = (*BASE_OUTPUT_FIELDS, "partial_camera_mask", "partial_samples", "compute_ms")


class _ReplayCamera:
    """In-memory frame buffer matching the worker interface expected by tracking_view_sets."""

    def __init__(self, camera: dict) -> None:
        self.device = camera["device"]
        self.actual = camera["actual"]
        self.frames = deque(maxlen=6)
        self.lock = threading.Lock()

    def recent_frames(self) -> tuple:
        with self.lock:
            return tuple(self.frames)

    def snapshot(self):
        with self.lock:
            if not self.frames:
                return None, 0, 0, 0.0, "대기", ""
            stamp, seq, _, image = self.frames[-1]
            return image, seq, stamp, 0.0, "연결됨", ""


def can_compute_variants(take: Path) -> bool:
    """Return True when a take has 3 calibrated camera videos and timestamps."""
    cal_path = take / "calibration.json"
    sess_path = take / "session.json"
    if not cal_path.is_file() or not sess_path.is_file():
        return False
    try:
        cal = load_json(cal_path)
        sess = load_json(sess_path)
    except (OSError, ValueError, TypeError):
        return False
    if sess.get("status") != "completed":
        return False
    rig = cal.get("rig")
    if not isinstance(rig, dict) or "third" not in rig:
        return False
    cameras = sess.get("cameras")
    if not isinstance(cameras, dict):
        return False
    for slot in (1, 2, 3):
        if str(slot) not in cameras:
            return False
        if not (take / f"camera_{slot}.avi").is_file():
            return False
        if not (take / f"camera_{slot}_timestamps.csv").is_file():
            return False
    return True


def _nearest_frame(ts_array: np.ndarray, stamp_ns: int, max_diff_ns: int = 45_000_000) -> float:
    if not len(ts_array):
        return np.nan
    after = int(ts_array.searchsorted(stamp_ns))
    candidates = [k for k in (after - 1, after) if 0 <= k < len(ts_array)]
    if not candidates:
        return np.nan
    best = min(candidates, key=lambda k: abs(int(ts_array[k]) - stamp_ns))
    if abs(int(ts_array[best]) - stamp_ns) > max_diff_ns:
        return np.nan
    return float(best)


def _build_pose_row(
    time_s: float,
    frame_indices: dict[int, float],
    pose,
    origin_pos: np.ndarray,
    rot_origin: np.ndarray,
    last_angles,
    *,
    has_rot: bool,
    used_slots: tuple[int, ...],
    pose_source: float,
):
    row = np.full(len(OUTPUT_FIELDS), np.nan)
    row[0] = time_s
    for slot, col_name in ((1, "camera1_frame"), (2, "camera2_frame"), (3, "camera3_frame")):
        val = frame_indices.get(slot, np.nan)
        if val is not None:
            row[OUTPUT_FIELDS.index(col_name)] = val
    if pose is not None:
        delta = (pose.translation - origin_pos) * 1000.0
        center = pose.translation * 1000.0
        if has_rot:
            angles = camera1_motion_rpy(rot_origin, pose.rotation, last_angles)
            last_angles = angles
            heading = table_heading(rot_origin, pose.rotation)
            quat = camera_quaternion(pose.rotation)
        else:
            angles = (np.nan, np.nan, np.nan)
            heading = np.nan
            quat = (np.nan, np.nan, np.nan, np.nan)
        row[3:len(FIELDS)] = [*delta, *angles, heading, *center]
        quat_start = OUTPUT_FIELDS.index(QUAT_FIELDS[0])
        row[quat_start:quat_start + 4] = quat
    row[OUTPUT_FIELDS.index("used_camera_mask")] = float(sum(1 << (s - 1) for s in used_slots))
    row[OUTPUT_FIELDS.index("pose_source")] = pose_source
    return row, last_angles


def _save_variant_outputs(
    out_folder: Path,
    cal: dict,
    rows: np.ndarray,
    duration: float,
    rot_origin: np.ndarray,
    *,
    shape: dict | None = None,
    calibration_extra: dict | None = None,
) -> None:
    out_folder.mkdir(parents=True, exist_ok=True)
    if shape is not None:
        write_json(out_folder / "scene_shape.json", shape)
    cal_out = dict(cal)
    cal_out["pose_reference"] = dict(rotation=rot_origin.tolist(), delta=[0.0, 0.0, 0.0])
    if shape is not None:
        cal_out["scene_shape_id"] = shape["id"]
    if calibration_extra:
        cal_out.update(calibration_extra)
    write_json(out_folder / "calibration.json", cal_out)
    # save() commits motion_pose.csv first and returns a diagnostic only if matplotlib chart rendering fails.
    save(out_folder, rows, duration, fields=OUTPUT_FIELDS)
    if not (out_folder / "motion_pose.csv").is_file():
        raise RuntimeError("알고리즘 결과 CSV 저장에 실패했습니다.")


def _generate_online(take: Path, out_folder: Path, *, hardware_aware: bool, partial_mode=None) -> None:
    cal = load_json(take / "calibration.json")
    sess = load_json(take / "session.json")
    rig = cal["rig"]
    origin_ns = int(sess["start_monotonic_ns"])
    stop_ns = int(sess["stop_monotonic_ns"])
    duration = (stop_ns - origin_ns) / 1e9

    slots = (1, 2, 3)
    workers = {s: _ReplayCamera(sess["cameras"][str(s)]) for s in slots}
    ts = {s: timestamps(take, s) for s in slots}
    arrivals = sorted(
        (int(ts[s][i]), s, i)
        for s in slots
        for i in range(len(ts[s]))
        if int(ts[s][i]) <= stop_ns
    )

    flows = {s - 1: CameraFlow() for s in slots}
    pool = ThreadPoolExecutor(max_workers=3)
    tracker = FrameMotion(rig, camera_pool=pool, camera_flow=flows, hardware_aware=hardware_aware,
                          partial_fusion=partial_mode)
    assist_engine = AsyncPose(rig, window_ms=115 if hardware_aware else 80)
    # Disable per-camera SIFT appearance recovery during offline stream replay, matching evaluate_hardware_aware.
    for cam_tracker in assist_engine.cameras.values():
        cam_tracker.recover = lambda *args, **kwargs: None
    assist_gate = PoseHandover(
        max_age_ns=120_000_000 if hardware_aware else 80_000_000,
        align_symmetry=hardware_aware,
    )
    latest_assist = None
    consumed: dict[int, int] = {}
    last_primary_stamp = 0
    last_published_stamp = 0

    events: list[tuple[int, dict]] = []
    partial_attempts = []
    caps = {s: cv2.VideoCapture(str(take / f"camera_{s}.avi")) for s in slots}
    try:
        for now_ns, slot, idx in arrivals:
            ok, frame_im = caps[slot].read()
            if not ok:
                continue
            workers[slot].frames.append((now_ns, idx, 0, frame_im))
            flows[slot - 1].observe(now_ns, frame_im)
            if not all(workers[s].frames for s in slots):
                continue

            assist_engine.observe(slot, idx, frame_im, now_ns)
            f_res = assist_engine.fusion.poll(now_ns)
            if f_res is not None:
                latest_assist = f_res
                assist_gate.observe(f_res, primary=False)

            choices = tracking_view_sets(workers, consumed, now_ns, last_primary_stamp)
            if not choices:
                continue
            consumed.update({i: v.data[2] for i, v in choices[0].items()})
            published = None
            published_diag = None
            cycle_started = perf_counter()
            for candidate in choices:
                c_frames = [candidate[s].data[0] if s in candidate else None for s in slots]
                c_stamps = {s: v.data[2] for s, v in candidate.items()}
                hist = (
                    {s: workers[s].recent_frames() for s in slots}
                    if hardware_aware
                    else {s: workers[s].recent_frames() for s in candidate}
                )
                try:
                    _, _, angles = tracker.measure(c_frames, c_stamps, history=hist)
                    consumed.update(c_stamps)
                    used_views = {s: candidate[s] for s in tracker.used_slots}
                    stamp = int(used_views[min(used_views)].data[2])
                    last_primary_stamp = stamp
                    diag = tracker.last_partial_diagnostics
                    if diag is not None:
                        partial_attempts.append(dict(time_s=(stamp-origin_ns)/1e9, **asdict(diag)))
                    if angles is not None:
                        assist_gate.observe(Result(stamp, tracker.last, tuple(sorted(used_views))), primary=True)
                    elif (
                        latest_assist is not None
                        and assist_gate.allows(latest_assist, now_ns, last_published_stamp)
                    ):
                        aligned_f = assist_gate._aligned_fusion(latest_assist)
                        frame_map = {s: _nearest_frame(ts[s], int(aligned_f.stamp)) for s in aligned_f.slots}
                        published = (int(aligned_f.stamp), aligned_f.pose, True, 2.0, tuple(aligned_f.slots), frame_map)
                        break
                    frame_map = {s: float(used_views[s].data[1]) for s in tracker.used_slots}
                    if diag is not None and diag.applied:
                        slot3 = diag.third_cam_idx + 1
                        frame_map[slot3] = float(candidate[slot3].data[1])
                        published_diag = diag
                    published = (
                        stamp,
                        tracker.output_pose,
                        angles is not None,
                        1.0 if angles is not None else 3.0,
                        tuple(tracker.used_slots),
                        frame_map,
                    )
                    break
                except TrackingGap:
                    continue

            if (
                published is None
                and latest_assist is not None
                and assist_gate.allows(latest_assist, now_ns, last_published_stamp)
            ):
                aligned_f = assist_gate._aligned_fusion(latest_assist)
                frame_map = {s: _nearest_frame(ts[s], int(aligned_f.stamp)) for s in aligned_f.slots}
                published = (int(aligned_f.stamp), aligned_f.pose, True, 2.0, tuple(aligned_f.slots), frame_map)

            if published is not None and published[0] > last_published_stamp:
                stamp, pose, has_rot, pose_source, used_slots, frame_map = published
                last_published_stamp = stamp
                events.append((
                    stamp,
                    dict(
                        pose=pose,
                        has_rot=has_rot,
                        pose_source=pose_source,
                        used_slots=used_slots,
                        frame_map=frame_map,
                        partial=published_diag,
                        compute_ms=(perf_counter()-cycle_started)*1000.,
                    ),
                ))
            else:
                events.append((
                    now_ns,
                    dict(
                        pose=None,
                        has_rot=False,
                        pose_source=np.nan,
                        used_slots=(),
                        frame_map={1: _nearest_frame(ts[1], now_ns)},
                        compute_ms=(perf_counter()-cycle_started)*1000.,
                    ),
                ))
    finally:
        for cap in caps.values():
            cap.release()
        pool.shutdown(wait=True)

    measured_events = [item for item in events if item[1]["pose"] is not None]
    if not measured_events or tracker.origin is None:
        raise ValueError("이 촬영에서 유효한 6-DoF 자세를 추정하지 못했습니다.")

    origin_pos = tracker.origin.translation
    rot_origin = tracker.rotation_origin.rotation if tracker.rotation_origin is not None else measured_events[0][1]["pose"].rotation

    # Deduplicate by timestamp (preferring measured over gap) and sort chronologically for binary search.
    by_stamp: dict[int, dict] = {}
    for stamp, payload in events:
        existing = by_stamp.get(stamp)
        if existing is None or (existing["pose"] is None and payload["pose"] is not None):
            by_stamp[stamp] = payload

    rows = []
    last_angles = None
    for stamp in sorted(by_stamp):
        payload = by_stamp[stamp]
        row, last_angles = _build_pose_row(
            (stamp - origin_ns) / 1e9,
            payload["frame_map"],
            payload["pose"],
            origin_pos,
            rot_origin,
            last_angles,
            has_rot=payload["has_rot"],
            used_slots=payload["used_slots"],
            pose_source=payload["pose_source"],
        )
        diag = payload.get("partial")
        row[OUTPUT_FIELDS.index("partial_camera_mask")] = 1 << diag.third_cam_idx if diag else 0
        if diag is not None:
            row[OUTPUT_FIELDS.index("partial_samples")] = diag.retained_samples
        row[OUTPUT_FIELDS.index("compute_ms")] = payload["compute_ms"]
        rows.append(row)

    if partial_mode is not None:
        out_folder.mkdir(parents=True, exist_ok=True)
        with (out_folder / "partial_observations.jsonl").open("w", encoding="utf-8") as dest:
            for attempt in partial_attempts:
                clean = {k: None if isinstance(v, float) and not np.isfinite(v) else v for k, v in attempt.items()}
                dest.write(json.dumps(clean, allow_nan=False) + "\n")

    _save_variant_outputs(
        out_folder,
        cal,
        np.asarray(rows, dtype=float).reshape(-1, len(OUTPUT_FIELDS)),
        duration,
        rot_origin,
    )


def _generate_offline(take: Path, out_folder: Path) -> None:
    from rig.offline_mocap import reconstruct_take

    cal = load_json(take / "calibration.json")
    sess = load_json(take / "session.json")
    origin_ns = int(sess["start_monotonic_ns"])
    stop_ns = int(sess["stop_monotonic_ns"])
    duration = (stop_ns - origin_ns) / 1e9

    timeline, _ = reconstruct_take(take, interpolate_gaps=True)
    first_valid = next((s for s in timeline if s.pose is not None), None)
    if first_valid is None or first_valid.pose is None:
        raise ValueError("이 촬영에서 오프라인 SE(3) 궤적을 복원하지 못했습니다.")

    origin_pos = first_valid.pose.translation
    rot_origin = first_valid.pose.rotation

    ts = {s: timestamps(take, s) for s in (1, 2, 3)}
    lookup = {s: {int(t): i for i, t in enumerate(ts[s])} for s in (1, 2, 3)}

    rows = []
    last_angles = None
    for sample in timeline:
        if sample.pose is not None:
            frame_map: dict[int, float] = {}
            for slot in (1, 2, 3):
                if slot in sample.stamps_by_slot:
                    st = int(sample.stamps_by_slot[slot])
                    frame_map[slot] = float(lookup[slot][st]) if st in lookup[slot] else _nearest_frame(ts[slot], st)
                elif sample.provenance == "interpolated_gap":
                    frame_map[slot] = _nearest_frame(ts[slot], int(sample.stamp_ns))
            pose_source = 1.0 if sample.provenance in ("measured_3cam", "measured_2cam") else 2.0
            row, last_angles = _build_pose_row(
                sample.time_s,
                frame_map,
                sample.pose,
                origin_pos,
                rot_origin,
                last_angles,
                has_rot=True,
                used_slots=tuple(sample.used_slots),
                pose_source=pose_source,
            )
        else:
            row, last_angles = _build_pose_row(
                sample.time_s,
                {1: _nearest_frame(ts[1], int(sample.stamp_ns))},
                None,
                origin_pos,
                rot_origin,
                last_angles,
                has_rot=False,
                used_slots=(),
                pose_source=np.nan,
            )
        rows.append(row)

    data = np.asarray(rows, dtype=float).reshape(-1, len(OUTPUT_FIELDS))
    data = data[np.argsort(data[:, 0], kind="mergesort")]
    _save_variant_outputs(out_folder, cal, data, duration, rot_origin)


def _generate_vision_or_cad(take: Path, out_folder: Path, variant: str) -> None:
    if variant == "cad":
        from rig.cad_motion import CadMotion as Initializer
    else:
        from rig.vision_motion import VisionMotion as Initializer

    setup = load_json(take / "calibration.json")
    session = load_json(take / "session.json")
    rig = setup["rig"]
    if session["status"] != "completed" or any(
        session["cameras"][str(s)]["device"]["path"] != rig["devices"][s - 1]
        or session["cameras"][str(s)]["actual"]["size_px"] != rig["size"]
        for s in (1, 2, 3)
    ):
        raise ValueError("보정된 세 카메라의 완료된 촬영이 필요합니다.")

    tracker = None
    reference_frames: dict[str, int] = {}
    times = [timestamps(take, s) for s in (1, 2, 3)]
    rows = np.full((len(times[0]), len(OUTPUT_FIELDS)), np.nan)
    rows[:, 0] = (times[0] - session["start_monotonic_ns"]) * 1e-9
    last_used = [-1] * 3
    with ExitStack() as stack:
        caps = [cv2.VideoCapture(str(take / f"camera_{s}.avi")) for s in (1, 2, 3)]
        for cap in caps:
            stack.callback(cap.release)
        for i, stamp in enumerate(times[0]):
            indices = [i]
            for ts in times[1:]:
                after = int(ts.searchsorted(stamp))
                indices.append(
                    min((k for k in (after - 1, after) if 0 <= k < len(ts)), key=lambda k: abs(ts[k] - stamp))
                )
            candidates = [
                (s, idx)
                for s, idx in enumerate(indices)
                if idx > last_used[s] and abs(times[s][idx] - stamp) <= 40_000_000
            ]
            if candidates and np.ptp([times[s][idx] for s, idx in candidates]) > 40_000_000:
                candidates.remove(max(candidates, key=lambda item: abs(times[item[0]][item[1]] - stamp)))
            rows[i, 1] = i
            if len(candidates) < 2:
                continue
            frames = [None] * 3
            stamps = {}
            for s, idx in candidates:
                if int(caps[s].get(cv2.CAP_PROP_POS_FRAMES)) != idx:
                    caps[s].set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frames[s] = caps[s].read()
                if not ok:
                    raise OSError(f"Cannot read camera {s + 1} frame {idx}")
                stamps[s + 1] = times[s][idx]
                rows[i, OUTPUT_FIELDS.index(f"camera{s + 1}_frame")] = idx
                last_used[s] = idx
            if tracker is None:
                if len(stamps) != 3:
                    continue
                try:
                    tracker = Initializer(rig, frames)
                except TrackingGap:
                    continue
                reference_frames = {str(s + 1): idx for s, idx in candidates}
            try:
                _, delta, angles = tracker.measure(frames, stamps)
            except TrackingGap:
                continue
            pose = tracker.last
            rows[i, 3:len(FIELDS)] = [
                *delta,
                *angles,
                table_heading(tracker.origin.rotation, pose.rotation),
                *(pose.translation * 1000),
            ]
            rows[i, OUTPUT_FIELDS.index(QUAT_FIELDS[0]):len(BASE_OUTPUT_FIELDS)] = [*camera_quaternion(pose.rotation), sum(1 << (s - 1) for s in tracker.used_slots), 1]

    if tracker is None or tracker.origin is None:
        raise ValueError("촬영 영상에서 유효한 물체 자세를 확인하지 못했습니다.")

    duration = (session["stop_monotonic_ns"] - session["start_monotonic_ns"]) / 1e9
    frame_key = "registration_frames" if tracker.shape.get("source") == "STEP" else "reconstruction_frames"
    _save_variant_outputs(
        out_folder,
        dict(meta=setup["meta"], rig=rig),
        rows,
        duration,
        tracker.origin.rotation,
        shape=tracker.shape,
        calibration_extra={frame_key: reference_frames},
    )


def generate_variant(take: Path, out_folder: Path, variant: str) -> None:
    """Compute a pose-estimation variant for `take` and save Studio-compatible outputs to `out_folder`."""
    if variant not in VARIANT_IDS:
        raise ValueError(f"지원하지 않는 알고리즘입니다: {variant}")
    if not can_compute_variants(take):
        raise ValueError("3카메라 보정 및 녹화가 완료된 촬영에서만 알고리즘을 실행할 수 있습니다.")

    if variant == "online_hw" or variant in PARTIAL_VARIANTS:
        _generate_online(take, out_folder, hardware_aware=True, partial_mode=PARTIAL_VARIANTS.get(variant))
    elif variant == "online_stock":
        _generate_online(take, out_folder, hardware_aware=False)
    elif variant == "offline_mocap":
        _generate_offline(take, out_folder)
    else:
        _generate_vision_or_cad(take, out_folder, variant)
