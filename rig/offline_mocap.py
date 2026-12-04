"""Offline non-causal multi-view spatiotemporal trajectory reconstruction.

Strictly separated from live causal tracking (`FrameMotion` / `StereoSession`).
Every output state carries an explicit provenance label distinguishing
image-verified measurements (`measured_3cam`, `measured_2cam`, `recovered_offline`)
from unverified kinematic gap fills (`interpolated_gap`) and rejected false
positives (`rejected_outlier`).
"""
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np

from concurrent.futures import ThreadPoolExecutor
from capture.live_board import tracking_view_sets
from pose.fusion import Pose, visible
from rig.box_motion import TrackingGap
from rig.common import load_json
from rig.frame_detector import SCALE, protrudes_into_background
from rig.frame_flow import CameraFlow
from rig.frame_motion import FrameMotion, SYMMETRIES
from rig.silhouette_pose import fit_edges, observed_edges, shift_pose
from tools.motion_results import timestamps
from tools.rehearse_pose_handover import ReplayCamera


@dataclass
class OfflineSample:
    stamp_ns: int
    time_s: float
    pose: Pose | None
    provenance: str  # measured_3cam | measured_2cam | recovered_offline | interpolated_gap
    used_slots: tuple
    stamps_by_slot: dict
    edge_med_px: float = float("nan")


def _so3_log(R):
    return cv2.Rodrigues(R)[0].ravel()


def _so3_exp(w):
    return cv2.Rodrigues(np.asarray(w, dtype=float))[0]


def _geodesic_angle_deg(R1, R2):
    return float(np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1.0) / 2.0, -1.0, 1.0))))


def _se3_interp(p0: Pose, p1: Pose, alpha: float) -> Pose:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    dR = _so3_log(p1.rotation @ p0.rotation.T)
    R = _so3_exp(alpha * dR) @ p0.rotation
    t = (1.0 - alpha) * p0.translation + alpha * p1.translation
    return Pose(R, t)


def _verify_offline_seed(tracker: FrameMotion, prepared: dict, stamps: dict, seed: Pose,
                         lin_vel: np.ndarray, ang_vel: np.ndarray):
    """Attempt strict image-supported verification of a bidirectional seed on raw edges."""
    available = tuple(sorted(prepared))
    if len(available) < 2:
        return None
    ref_stamp = min(stamps[i] for i in available)
    grads = {i: (cv2.Sobel(prepared[i][1], cv2.CV_32F, 1, 0),
                 cv2.Sobel(prepared[i][1], cv2.CV_32F, 0, 1), prepared[i][2]) for i in available}
    subsets = [available] if len(available) == 3 else []
    if len(available) >= 2:
        from itertools import combinations
        subsets.extend(combinations(available, 2))

    probes = [seed]
    for axis in np.eye(3):
        for deg in (-10.0, 10.0):
            probes.append(Pose(_so3_exp(axis * np.deg2rad(deg)) @ seed.rotation, seed.translation))

    for sub_ids in subsets:
        sub_det = tracker.detector if len(sub_ids) == 3 else tracker.pairs.get(sub_ids)
        if sub_det is None:
            continue
        sub_ref = min(stamps[i] for i in sub_ids)
        sub_dt = [(stamps[i] - sub_ref) * 1e-9 for i in sub_ids]
        sub_grads = [grads[i] for i in sub_ids]
        best = None
        for probe in probes:
            probe_sub = shift_pose(probe, (sub_ref - ref_stamp) * 1e-9, lin_vel, ang_vel)
            res = fit_edges(sub_det, probe_sub, sub_grads, SCALE,
                            view_dt=sub_dt, lin_vel=lin_vel, ang_vel=ang_vel)
            if res is None:
                continue
            pose_fit, _ = res
            if np.linalg.norm(pose_fit.translation - probe.translation) > 0.040:
                continue
            if _geodesic_angle_deg(probe.rotation, pose_fit.rotation) > 26.0:
                continue
            ok_views = True
            meds = []
            for k, (i, dt_i) in enumerate(zip(sub_ids, sub_dt)):
                p_i = shift_pose(pose_fit, dt_i, lin_vel, ang_vel)
                uv_i = tracker.detector.geometry.pixels(p_i, i)
                if (protrudes_into_background(prepared[i][1], uv_i) or
                        not tracker._solid_dark_support(prepared[i][1], uv_i)):
                    ok_views = False
                    break
                err_k, _, (_, sup_k), ver_k = observed_edges(sub_det, p_i, k, sub_grads[k], SCALE)
                vis_ids = visible(sub_det.geometry.box, p_i, sub_det.cameras[k])[2]
                if not ver_k or sup_k.sum() < max(4, int(np.ceil(0.55 * len(vis_ids)))) or np.median(np.abs(err_k)) > 2.8:
                    ok_views = False
                    break
                meds.append(float(np.median(np.abs(err_k))))
            if not ok_views:
                continue
            # Also check unused 3rd view if present in prepared
            vetoed = False
            for k_other in available:
                if k_other in sub_ids:
                    continue
                dt_o = (stamps[k_other] - sub_ref) * 1e-9
                p_o = shift_pose(pose_fit, dt_o, lin_vel, ang_vel)
                uv_o = tracker.detector.geometry.pixels(p_o, k_other)
                c_uv = uv_o.mean(axis=0)
                if protrudes_into_background(prepared[k_other][1], c_uv + 0.88 * (uv_o - c_uv)):
                    vetoed = True
                    break
            if vetoed:
                continue
            # Align symmetry closest to bidirectional seed
            best_sym_r = min((pose_fit.rotation @ s for s, _ in SYMMETRIES),
                             key=lambda R: _geodesic_angle_deg(seed.rotation, R))
            if _geodesic_angle_deg(seed.rotation, best_sym_r) > 28.0:
                continue
            score = float(np.mean(meds))
            if best is None or score < best[0]:
                best = (score, Pose(best_sym_r, pose_fit.translation), tuple(i + 1 for i in sub_ids), sub_ref)
        if best is not None:
            return best
    return None


def reconstruct_take(take_folder: Path, *, interpolate_gaps: bool = True, max_interp_gap_s: float = 1.0, frames_cache: dict | None = None):
    """Run full offline non-causal spatiotemporal reconstruction on a recorded take."""
    cal = load_json(take_folder / "calibration.json")
    sess = load_json(take_folder / "session.json")
    rig = cal["rig"]
    origin_ns = sess["start_monotonic_ns"]

    workers = {int(s): ReplayCamera(sess["cameras"][s]) for s in ("1", "2", "3")}
    ts = {s: timestamps(take_folder, s) for s in workers}
    caps = None
    if frames_cache is not None:
        arrivals = sorted((int(ts[s][i]), s, i) for s in workers for i in range(min(len(ts[s]), len(frames_cache[s]))))
    else:
        caps = {s: cv2.VideoCapture(str(take_folder / f"camera_{s}.avi")) for s in workers}
        arrivals = sorted((int(ts[s][i]), s, i) for s in workers for i in range(len(ts[s])))

    flows = {s - 1: CameraFlow() for s in workers}
    pool = ThreadPoolExecutor(max_workers=3)
    tracker = FrameMotion(rig, camera_pool=pool, camera_flow=flows, hardware_aware=True)
    consumed = {}
    last_primary_stamp = 0

    bundles = []  # store bundle metadata + raw causal outcome
    try:
        for now_ns, slot, idx in arrivals:
            if frames_cache is not None:
                im_cur = frames_cache[slot][idx]
            else:
                ok, im_cur = caps[slot].read()
                if not ok:
                    continue
            workers[slot].frames.append((now_ns, idx, 0, im_cur))
            flows[slot - 1].observe(now_ns, im_cur)
            if not all(workers[s].frames for s in workers):
                continue
            choices = tracking_view_sets(workers, consumed, now_ns, last_primary_stamp)
            if not choices:
                continue
            consumed.update({i: v.data[2] for i, v in choices[0].items()})
            snap_stamps = {}
            snap_frames = {}
            for s in (1, 2, 3):
                if workers[s].frames and abs(now_ns - workers[s].frames[-1][0]) <= 45_000_000:
                    snap_stamps[s - 1] = workers[s].frames[-1][0]
                    snap_frames[s - 1] = workers[s].frames[-1][3]

            measured_sample = None
            for candidate in choices:
                c_frames = [candidate[s].data[0] if s in candidate else None for s in (1, 2, 3)]
                c_stamps = {s: v.data[2] for s, v in candidate.items()}
                hist = {s: workers[s].recent_frames() for s in (1, 2, 3)}
                try:
                    _, _, angles = tracker.measure(c_frames, c_stamps, history=hist)
                    consumed.update(c_stamps)
                    used_views = {s: candidate[s] for s in tracker.used_slots}
                    stamp = used_views[min(used_views)].data[2]
                    last_primary_stamp = stamp
                    if angles is not None:
                        prov = "measured_3cam" if len(tracker.used_slots) == 3 else "measured_2cam"
                        measured_sample = OfflineSample(
                            stamp_ns=stamp,
                            time_s=(stamp - origin_ns) / 1e9,
                            pose=Pose(tracker.last.rotation.copy(), tracker.last.translation.copy()),
                            provenance=prov,
                            used_slots=tracker.used_slots,
                            stamps_by_slot={s: candidate[s].data[2] for s in tracker.used_slots},
                        )
                    break
                except TrackingGap:
                    continue

            gap_prepared = None
            if measured_sample is None and len(snap_frames) >= 2:
                gap_prepared = {i: tracker.detector.prepare(im) for i, im in snap_frames.items()}

            bundles.append(dict(
                now_ns=now_ns,
                gap_prepared=gap_prepared,
                snap_stamps=snap_stamps,
                sample=measured_sample,
            ))
    finally:
        if caps is not None:
            for cap in caps.values():
                cap.release()
        pool.shutdown(wait=True)

    # Pass 1: Bidirectional outlier rejection (reject isolated spikes contradicting both neighbors!)
    valid_idxs = [k for k, b in enumerate(bundles) if b["sample"] is not None]
    rejected_outliers = 0
    for m_i in range(1, len(valid_idxs) - 1):
        k_prev, k_cur, k_next = valid_idxs[m_i - 1], valid_idxs[m_i], valid_idxs[m_i + 1]
        s_prev, s_cur, s_next = bundles[k_prev]["sample"], bundles[k_cur]["sample"], bundles[k_next]["sample"]
        if s_prev is None or s_cur is None or s_next is None:
            continue
        dt_span = s_next.time_s - s_prev.time_s
        if 0.02 < dt_span <= 0.35:
            alpha = (s_cur.time_s - s_prev.time_s) / dt_span
            interp = _se3_interp(s_prev.pose, s_next.pose, alpha)
            ang_ends = _geodesic_angle_deg(s_prev.pose.rotation, s_next.pose.rotation)
            ang_dev = _geodesic_angle_deg(interp.rotation, s_cur.pose.rotation)
            pos_dev = float(np.linalg.norm(interp.translation - s_cur.pose.translation))
            if (ang_dev > max(18.0, 1.5 * ang_ends) or pos_dev > 0.025) and s_cur.provenance == "measured_2cam":
                bundles[k_cur]["sample"] = None
                bundles[k_cur]["rejected"] = True
                rejected_outliers += 1

    # Pass 2: Non-causal bidirectional re-verification across short gaps using future + past poses
    recovered_count = 0
    for k, b in enumerate(bundles):
        if b["sample"] is not None or not b.get("gap_prepared"):
            continue
        # Find nearest valid before & after
        prev_s = next((bundles[j]["sample"] for j in range(k - 1, -1, -1) if bundles[j]["sample"] is not None), None)
        next_s = next((bundles[j]["sample"] for j in range(k + 1, len(bundles)) if bundles[j]["sample"] is not None), None)
        if prev_s is None or next_s is None:
            continue
        ref_ns = min(b["snap_stamps"].values())
        t_ref = (ref_ns - origin_ns) / 1e9
        dt_gap = next_s.time_s - prev_s.time_s
        if not (0.02 < dt_gap <= 1.2 and prev_s.time_s <= t_ref <= next_s.time_s):
            continue
        alpha = (t_ref - prev_s.time_s) / dt_gap
        seed = _se3_interp(prev_s.pose, next_s.pose, alpha)
        lin_v = (next_s.pose.translation - prev_s.pose.translation) / dt_gap
        ang_v = _so3_log(next_s.pose.rotation @ prev_s.pose.rotation.T) / dt_gap
        rec = _verify_offline_seed(tracker, b["gap_prepared"], b["snap_stamps"], seed, lin_v, ang_v)
        if rec is not None:
            score, pose_rec, used_slots, sub_ref = rec
            b["sample"] = OfflineSample(
                stamp_ns=sub_ref,
                time_s=(sub_ref - origin_ns) / 1e9,
                pose=pose_rec,
                provenance="recovered_offline",
                used_slots=used_slots,
                stamps_by_slot={s: b["snap_stamps"][s - 1] for s in used_slots},
                edge_med_px=score,
            )
            recovered_count += 1

    # Pass 3: Subset extrinsic bias de-stepping (2-cam subsets vs 3-cam reference)
    samples = [b["sample"] for b in bundles if b["sample"] is not None]
    subset_trans_bias = {}
    subset_rot_bias = {}
    s3 = [s for s in samples if s.provenance == "measured_3cam"]
    if len(s3) >= 15:
        t3 = np.array([s.time_s for s in s3])
        for pair_slots in ((1, 2), (1, 3), (2, 3)):
            trans_diffs = []
            rot_diffs = []
            for s in samples:
                if s.used_slots != pair_slots:
                    continue
                idx = int(np.searchsorted(t3, s.time_s))
                if 0 < idx < len(s3) and (t3[idx] - t3[idx - 1]) <= 0.25:
                    a, b_s = s3[idx - 1], s3[idx]
                    # Only use low-motion intervals so motion curvature doesn't alias into bias
                    if np.linalg.norm(b_s.pose.translation - a.pose.translation) > 0.004:
                        continue
                    if _geodesic_angle_deg(a.pose.rotation, b_s.pose.rotation) > 2.5:
                        continue
                    w = (s.time_s - a.time_s) / max(1e-6, b_s.time_s - a.time_s)
                    ref_p = _se3_interp(a.pose, b_s.pose, w)
                    trans_diffs.append(s.pose.translation - ref_p.translation)
                    rot_diffs.append(_so3_log(s.pose.rotation @ ref_p.rotation.T))
            if len(trans_diffs) >= 5:
                subset_trans_bias[pair_slots] = np.median(trans_diffs, axis=0)
                subset_rot_bias[pair_slots] = np.median(rot_diffs, axis=0)

    for s in samples:
        if s.used_slots in subset_trans_bias:
            dt_b = subset_trans_bias[s.used_slots]
            dr_b = subset_rot_bias[s.used_slots]
            s.pose = Pose(_so3_exp(-dr_b) @ s.pose.rotation, s.pose.translation - dt_b)

    # Pass 4: Spatiotemporal SE(3) trajectory refinement with observation-anchored prior + C^2 smoothness
    # Each knot k stays anchored to its multi-view observation (weight w_obs: 3-cam=1.0, 2-cam=0.45)
    # while minimizing discrete second-difference acceleration weighted by 1/dt^2.
    if len(samples) >= 5:
        obs_p = [Pose(s.pose.rotation.copy(), s.pose.translation.copy()) for s in samples]
        cur_p = [Pose(s.pose.rotation.copy(), s.pose.translation.copy()) for s in samples]
        w_obs = np.array([1.0 if len(s.used_slots) == 3 else 0.45 for s in samples])
        times = np.array([s.time_s for s in samples])
        lam_pos = 0.00035
        lam_rot = 0.00045
        for _ in range(8):
            next_p = [cur_p[0]]
            for k in range(1, len(samples) - 1):
                dt1 = times[k] - times[k - 1]
                dt2 = times[k + 1] - times[k]
                if dt1 > 0.20 or dt2 > 0.20 or dt1 <= 1e-4 or dt2 <= 1e-4:
                    next_p.append(cur_p[k])
                    continue
                # Predicted midpoint on SE(3) between neighbors
                alpha = dt1 / (dt1 + dt2)
                mid = _se3_interp(cur_p[k - 1], cur_p[k + 1], alpha)
                eff_dt = 0.5 * (dt1 + dt2)
                w_smooth_p = lam_pos / (eff_dt ** 2 + 1e-4)
                w_smooth_r = lam_rot / (eff_dt ** 2 + 1e-4)
                # Huber clamp so sudden genuine stops/impacts are not over-smoothed
                dp_smooth = mid.translation - cur_p[k].translation
                n_dp = np.linalg.norm(dp_smooth)
                if n_dp > 0.004:
                    dp_smooth *= 0.004 / n_dp
                dr_smooth = _so3_log(mid.rotation @ cur_p[k].rotation.T)
                n_dr = np.linalg.norm(dr_smooth)
                if n_dr > np.deg2rad(3.0):
                    dr_smooth *= np.deg2rad(3.0) / n_dr

                dp_obs = obs_p[k].translation - cur_p[k].translation
                dr_obs = _so3_log(obs_p[k].rotation @ cur_p[k].rotation.T)

                step_t = (w_obs[k] * dp_obs + w_smooth_p * dp_smooth) / (w_obs[k] + w_smooth_p)
                step_r = (w_obs[k] * dr_obs + w_smooth_r * dr_smooth) / (w_obs[k] + w_smooth_r)
                next_p.append(Pose(_so3_exp(step_r) @ cur_p[k].rotation, cur_p[k].translation + step_t))
            next_p.append(cur_p[-1])
            cur_p = next_p
        for s, p_opt in zip(samples, cur_p):
            s.pose = p_opt

    # Pass 5: Optional explicit gap interpolation (strictly tagged as 'interpolated_gap')
    timeline = []
    for k, b in enumerate(bundles):
        if b["sample"] is not None:
            timeline.append(b["sample"])
            continue
        ref_ns = b["now_ns"]
        t_ref = (ref_ns - origin_ns) / 1e9
        if interpolate_gaps:
            prev_s = next((bundles[j]["sample"] for j in range(k - 1, -1, -1) if bundles[j]["sample"] is not None), None)
            next_s = next((bundles[j]["sample"] for j in range(k + 1, len(bundles)) if bundles[j]["sample"] is not None), None)
            if (prev_s is not None and next_s is not None and
                    0.0 < next_s.time_s - prev_s.time_s <= max_interp_gap_s and
                    prev_s.time_s <= t_ref <= next_s.time_s):
                alpha = (t_ref - prev_s.time_s) / (next_s.time_s - prev_s.time_s)
                timeline.append(OfflineSample(
                    stamp_ns=ref_ns,
                    time_s=t_ref,
                    pose=_se3_interp(prev_s.pose, next_s.pose, alpha),
                    provenance="interpolated_gap",
                    used_slots=(),
                    stamps_by_slot={},
                ))
                continue
        timeline.append(OfflineSample(
            stamp_ns=ref_ns,
            time_s=t_ref,
            pose=None,
            provenance="rejected_outlier" if b.get("rejected") else "missing",
            used_slots=(),
            stamps_by_slot={},
        ))

    summary = dict(
        total_bundles=len(bundles),
        measured_3cam=sum(1 for s in timeline if s.provenance == "measured_3cam"),
        measured_2cam=sum(1 for s in timeline if s.provenance == "measured_2cam"),
        recovered_offline=recovered_count,
        rejected_outliers=rejected_outliers,
        interpolated_gaps=sum(1 for s in timeline if s.provenance == "interpolated_gap"),
        missing=sum(1 for s in timeline if s.provenance == "missing"),
        subset_trans_bias_mm={str(k): np.round(v * 1000, 3).tolist() for k, v in subset_trans_bias.items()},
        subset_rot_bias_deg={str(k): np.round(np.degrees(v), 3).tolist() for k, v in subset_rot_bias.items()},
    )
    obs_supported = summary["measured_3cam"] + summary["measured_2cam"] + summary["recovered_offline"]
    summary["observation_supported_6dof"] = obs_supported
    summary["observation_supported_pct"] = round(100.0 * obs_supported / max(1, len(bundles)), 2)
    return timeline, summary
