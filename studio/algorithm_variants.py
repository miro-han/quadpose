"""Compute and store pose-estimation algorithm variants for Studio playback."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
import json
from time import perf_counter
from pathlib import Path

import numpy as np

from capture.live_board import synchronized_views, tracking_view_sets
from rig.async_pose.fusion import Result
from rig.async_pose.pipeline import AsyncPose
from rig.box_motion import TrackingGap
from rig.common import load_json, write_json
from rig.frame_flow import CameraFlow
from rig.frame_motion import FrameMotion
from rig.tracking_core import measure_candidates, view_stamps
from rig.live_cuboid import table_heading
from rig.pose_handover import PoseHandover
from rig.rotation_angles import camera1_motion_rpy
from rig.take_coordinates import OBSERVATION_FIELDS, QUAT_FIELDS, camera_mask, camera_quaternion
from capture.replay import ReplayCamera, replay_arrivals, timestamps
from tools.motion_results import FIELDS, save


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
BRACKET_FIELDS = tuple(f"camera{s}_{side}_frame" for s in (1, 2, 3) for side in ("before", "after"))
OUTPUT_FIELDS = (*BASE_OUTPUT_FIELDS, "partial_camera_mask", "partial_samples", "compute_ms",
                 *OBSERVATION_FIELDS, *BRACKET_FIELDS)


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
    row[OUTPUT_FIELDS.index("used_camera_mask")] = camera_mask(used_slots)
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
    on_progress=None,
) -> None:
    if on_progress is not None:
        on_progress("결과 저장", 0, 0)
    out_folder.mkdir(parents=True, exist_ok=True)
    if shape is not None:
        write_json(out_folder / "scene_shape.json", shape)
    cal_out = dict(cal)
    for field in ("scene_shape_id", "keypoint_recovery", "registration_frames", "reconstruction_frames"):
        cal_out.pop(field, None)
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


def _generate_online(take: Path, out_folder: Path, *, hardware_aware: bool, partial_mode=None, on_progress=None) -> None:
    cal = load_json(take / "calibration.json")
    sess = load_json(take / "session.json")
    rig = cal["rig"]
    origin_ns = int(sess["start_monotonic_ns"])
    stop_ns = int(sess["stop_monotonic_ns"])
    duration = (stop_ns - origin_ns) / 1e9

    slots = (1, 2, 3)
    workers = {s: ReplayCamera(sess["cameras"][str(s)]) for s in slots}
    ts = {s: timestamps(take, s) for s in slots}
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
    latest_brackets = {}
    consumed: dict[int, int] = {}
    last_primary_stamp = 0
    last_published_stamp = 0

    events: list[tuple[int, dict]] = []
    partial_attempts = []
    arrivals = replay_arrivals(take, workers, ts, stop_ns, on_progress=on_progress)
    try:
        for now_ns, slot, idx, frame_im in arrivals:
            flows[slot - 1].observe(now_ns, frame_im)
            if not all(workers[s].frames for s in slots):
                continue

            assist_engine.observe(slot, idx, frame_im, now_ns)
            f_res = assist_engine.fusion.poll(now_ns)
            if f_res is not None:
                latest_assist = f_res
                latest_brackets = assist_engine.fusion.brackets(f_res)
                assist_gate.observe(f_res, primary=False)

            choices = tracking_view_sets(workers, consumed, now_ns, last_primary_stamp)
            if not choices:
                continue
            consumed.update(view_stamps(choices[0]))
            published = None
            published_diag = None
            cycle_started = perf_counter()
            try:
                primary = measure_candidates(tracker, workers, choices,
                                             history_slots=slots if hardware_aware else None)
            except TrackingGap:
                primary = None
            if primary is not None:
                consumed.update(primary.consumed)
                last_primary_stamp = primary.stamp
                diag = tracker.last_partial_diagnostics
                if diag is not None:
                    partial_attempts.append(dict(time_s=(primary.stamp-origin_ns)/1e9, **asdict(diag)))
                if primary.has_rotation:
                    assist_gate.observe(Result(primary.stamp, tracker.last, tuple(sorted(primary.views))), primary=True)

            aligned = None
            if primary is None or not primary.has_rotation:
                aligned = assist_gate.candidate(latest_assist, now_ns, last_published_stamp)
            if aligned is not None:
                frame_map = {s: int(ts[s].searchsorted(min(pair, key=lambda t: abs(t-aligned.stamp))))
                             for s, pair in latest_brackets.items()}
                published = (int(aligned.stamp), aligned.pose, True, 2.0, tuple(aligned.slots), frame_map)
            elif primary is not None:
                frame_map = {s: float(v.data[1]) for s, v in primary.candidate.items()}
                if diag is not None and diag.applied:
                    # The third view can contribute partial observations without entering used_slots.
                    published_diag = diag
                published = (
                    primary.stamp, tracker.output_pose, primary.has_rotation,
                    1.0 if primary.has_rotation else 3.0, tuple(tracker.used_slots), frame_map,
                )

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
                        brackets=latest_brackets if aligned is not None else {},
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
                        frame_map={s: v.data[1] for s, v in choices[0].items()},
                        compute_ms=(perf_counter()-cycle_started)*1000.,
                    ),
                ))
    finally:
        arrivals.close()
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
        if payload["pose"] is None:
            row[OUTPUT_FIELDS.index("measurement_gap")] = 1
        if payload["pose_source"] != 2:
            row[OUTPUT_FIELDS.index("supplied_camera_mask")] = camera_mask(payload["frame_map"])
        for s, (before, after) in payload.get("brackets", {}).items():
            col = OUTPUT_FIELDS.index(f"camera{s}_before_frame")
            row[col:col+2] = ts[s].searchsorted([before, after])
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
        on_progress=on_progress,
    )


def _generate_offline(take: Path, out_folder: Path, on_progress=None) -> None:
    from rig.offline_mocap import reconstruct_take

    cal = load_json(take / "calibration.json")
    sess = load_json(take / "session.json")
    origin_ns = int(sess["start_monotonic_ns"])
    stop_ns = int(sess["stop_monotonic_ns"])
    duration = (stop_ns - origin_ns) / 1e9

    timeline, _ = reconstruct_take(take, interpolate_gaps=True, on_progress=on_progress)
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
    _save_variant_outputs(out_folder, cal, data, duration, rot_origin, on_progress=on_progress)


def _generate_vision_or_cad(take: Path, out_folder: Path, variant: str, on_progress=None) -> None:
    from rig.cad_keypoint_assist import create_cad_tracker
    from rig.vision_motion import VisionMotion

    initialize = create_cad_tracker if variant == "cad" else VisionMotion
    setup = load_json(take / "calibration.json")
    session = load_json(take / "session.json")
    rig = setup["rig"]
    if session["status"] != "completed" or any(
        session["cameras"][str(s)]["device"]["path"] != rig["devices"][s - 1]
        or session["cameras"][str(s)]["actual"]["size_px"] != rig["size"]
        for s in (1, 2, 3)
    ):
        raise ValueError("보정된 세 카메라의 완료된 촬영이 필요합니다.")

    slots = (1, 2, 3)
    workers = {s: ReplayCamera(session["cameras"][str(s)]) for s in slots}
    times = {s: timestamps(take, s) for s in slots}
    start_ns, stop_ns = session["start_monotonic_ns"], session["stop_monotonic_ns"]
    consumed = {}
    last_primary_stamp = 0
    tracker = None
    reference_frames = {}
    rows = {}
    with closing(replay_arrivals(take, workers, times, stop_ns, on_progress=on_progress)) as arrivals:
        for now, slot, idx, _ in arrivals:
            if tracker is None:
                bundle = synchronized_views(workers, consumed, now)
                choices = [bundle] if len(bundle) == 3 else []
            else:
                choices = tracking_view_sets(workers, consumed, now, last_primary_stamp)
            if not choices:
                # A missing synchronized bundle is normal between individual arrivals.
                # Record a gap once the live display could no longer hold its last pose.
                if now - max(consumed.values(), default=start_ns) > 350_000_000:
                    row = np.full(len(OUTPUT_FIELDS), np.nan)
                    row[0] = (now-start_ns)/1e9
                    row[OUTPUT_FIELDS.index(f"camera{slot}_frame")] = idx
                    row[OUTPUT_FIELDS.index("used_camera_mask")] = 0
                    row[OUTPUT_FIELDS.index("measurement_gap")] = 1
                    rows.setdefault(now, row)
                continue
            bundle = choices[0]
            consumed.update(view_stamps(bundle))
            cycle_started = perf_counter()
            try:
                if tracker is None:
                    tracker = initialize(rig, [bundle[s].data[0] for s in slots])
                    reference_frames = {str(s): v.data[1] for s, v in bundle.items()}
                primary = measure_candidates(tracker, workers, choices, history_slots=False)
            except TrackingGap:
                primary = None

            if primary is None:
                stamp = bundle[min(bundle)].data[2]
                row = np.full(len(OUTPUT_FIELDS), np.nan)
                row[0] = (stamp-start_ns)/1e9
                row[OUTPUT_FIELDS.index("used_camera_mask")] = 0
                row[OUTPUT_FIELDS.index("measurement_gap")] = 1
            else:
                consumed.update(primary.consumed)
                stamp = last_primary_stamp = primary.stamp
                bundle = primary.candidate
                row, _ = _build_pose_row(
                    (stamp-start_ns)/1e9, {}, tracker.last, tracker.origin.translation,
                    tracker.rotation_origin.rotation, None, has_rot=primary.has_rotation,
                    used_slots=tracker.used_slots, pose_source=1,
                )
                row[OUTPUT_FIELDS.index("verified_camera_mask")] = camera_mask(tracker.verified_slots)
                row[OUTPUT_FIELDS.index("keypoint_camera_mask")] = camera_mask(tracker.keypoint_slots)
            for s, view in bundle.items():
                row[OUTPUT_FIELDS.index(f"camera{s}_frame")] = view.data[1]
            row[OUTPUT_FIELDS.index("supplied_camera_mask")] = camera_mask(bundle)
            row[OUTPUT_FIELDS.index("compute_ms")] = (perf_counter()-cycle_started)*1000.
            if primary is not None or stamp not in rows:
                rows[stamp] = row

    if tracker is None or tracker.origin is None:
        raise ValueError("촬영 영상에서 유효한 물체 자세를 확인하지 못했습니다.")

    frame_key = "registration_frames" if variant == "cad" else "reconstruction_frames"
    extra = {frame_key: reference_frames}
    if variant == "cad":
        extra["keypoint_recovery"] = tracker.keypoint_recovery_info
    _save_variant_outputs(
        out_folder, dict(meta=setup["meta"], rig=rig),
        np.stack([rows[t] for t in sorted(rows)]), (stop_ns-start_ns)/1e9,
        tracker.rotation_origin.rotation, shape=tracker.shape, calibration_extra=extra, on_progress=on_progress,
    )


def generate_variant(take: Path, out_folder: Path, variant: str, *, on_progress=None) -> None:
    """Compute a pose-estimation variant for `take` and save Studio-compatible outputs to `out_folder`."""
    if variant not in VARIANT_IDS:
        raise ValueError(f"지원하지 않는 알고리즘입니다: {variant}")
    if take.resolve() == out_folder.resolve() or (out_folder / "motion_pose.csv").exists():
        raise FileExistsError("원본 촬영과 기존 측정 CSV를 보존하려면 새 결과 폴더를 선택하세요.")
    if not can_compute_variants(take):
        raise ValueError("3카메라 보정 및 녹화가 완료된 촬영에서만 알고리즘을 실행할 수 있습니다.")

    if variant == "online_hw" or variant in PARTIAL_VARIANTS:
        _generate_online(take, out_folder, hardware_aware=True, partial_mode=PARTIAL_VARIANTS.get(variant),
                         on_progress=on_progress)
    elif variant == "online_stock":
        _generate_online(take, out_folder, hardware_aware=False, on_progress=on_progress)
    elif variant == "offline_mocap":
        _generate_offline(take, out_folder, on_progress=on_progress)
    else:
        _generate_vision_or_cad(take, out_folder, variant, on_progress=on_progress)
