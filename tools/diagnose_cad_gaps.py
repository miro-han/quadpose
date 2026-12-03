"""Step 0 diagnostic: decompose CadMotion failures, test constant-velocity Baseline+,
and audit the 32 B-Rep corner candidates on real calibrated RGB footage.
"""
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from pose.fusion import Pose
from rig.box_motion import TrackingGap
from rig.cad_motion import CadMotion, Observation, model as cad_model
from rig.common import load_json
from tools.motion_results import timestamps


def diagnose_observe(tracker, frame, prior, slot):
    """Mirror CadMotion.observe() and return (Observation | None, reason_str)."""
    if frame is None:
        return None, 'no_frame'
    try:
        uv = tracker.projected(prior, slot)[0]
    except TrackingGap:
        return None, 'depth_out'
    low = np.maximum(0, np.floor(uv.min(0) - 60).astype(int))
    high = np.minimum(frame.shape[1::-1], np.ceil(uv.max(0) + 60).astype(int))
    if min(high - low) < 12:
        return None, 'small_crop'
    crop = frame[low[1]:high[1], low[0]:high[0]]
    mask = tracker.foreground(crop, slot)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return None, 'empty_fg'
    area = cv2.contourArea(cv2.convexHull(np.float32(uv)))
    options = []
    area_rejected = 0
    border_rejected = 0
    for k in range(1, count):
        x, y, w, h, n = stats[k]
        if not 0.25 * area < n < 1.5 * area:
            area_rejected += 1
            continue
        if x == 0 or y == 0 or x + w == mask.shape[1] or y + h == mask.shape[0]:
            border_rejected += 1
            continue
        dist = np.linalg.norm(centers[k] - (uv.mean(0) - low)) / np.sqrt(area)
        options.append((dist + 0.25 * abs(np.log(n / area)), k))
    if not options:
        if border_rejected > 0:
            return None, 'border_touch'
        return None, f'area_filter(n_comp={count-1})'
    k = min(options)[1]
    x, y, w, h, _ = stats[k]
    return Observation(labels[y:y + h, x:x + w] == k, low + [x, y], pixel_size=1), 'ok'


def diagnose_match(tracker, frames, prior):
    """Mirror CadMotion.match() and return (result | None, reason_str, detail_dict)."""
    obs = {}
    cam_reasons = {}
    for s, f in enumerate(frames, 1):
        o, r = diagnose_observe(tracker, f, prior, s)
        cam_reasons[s] = r
        if o is not None:
            obs[s] = o
    if len(obs) < 2:
        return None, 'observe_fail', {'cam_reasons': cam_reasons, 'n_obs': len(obs)}
    hulls = {s: o.hull for s, o in obs.items()}
    try:
        fit = tracker.fit(prior, hulls)
    except TrackingGap:
        return None, 'fit_depth_fail', {'cam_reasons': cam_reasons}
    if fit is None:
        return None, 'fit_svd_fail', {'cam_reasons': cam_reasons, 'n_obs': len(obs)}
    dropped_slot = None
    if len(obs) == 3:
        scores = {s: tracker.render(fit[0], s, o)[0] for s, o in obs.items()}
        weakest = min(scores, key=scores.get)
        if scores[weakest] < 0.78:
            dropped_slot = weakest
            del obs[weakest]
            del hulls[weakest]
            fit = tracker.fit(prior, hulls)
            if fit is None:
                return None, 'fit_after_drop_fail', {'dropped': dropped_slot, 'scores': scores}
    try:
        result = tracker.refine_pose(fit[0], obs)
    except TrackingGap:
        return None, 'refine_depth_fail', {'cam_reasons': cam_reasons}
    if result is None:
        return None, 'refine_none', {'cam_reasons': cam_reasons, 'dropped': dropped_slot}
    min_iou = min(result[1].values())
    if min_iou < 0.74:
        return None, 'refine_low_iou', {'min_iou': round(min_iou, 3), 'ious': {k: round(v, 3) for k, v in result[1].items()}}
    if not tracker.check_cutouts(result[0], obs):
        return None, 'cutout_fail', {'min_iou': round(min_iou, 3)}
    return result, 'ok', {'min_iou': round(min_iou, 3), 'dropped': dropped_slot}


class ConstantVelocityCadMotion(CadMotion):
    """Non-learning Baseline+: simple constant-velocity SE(3) prior + optional crop margin."""
    def __init__(self, rig, frames, *, crop_margin=60, max_extrap_s=0.15):
        super().__init__(rig, frames)
        self.prev_pose = None
        self.prev_stamp = None
        self.crop_margin = crop_margin
        self.max_extrap_s = max_extrap_s

    def observe(self, frame, prior, slot):
        if self.crop_margin == 60:
            return super().observe(frame, prior, slot)
        uv = self.projected(prior, slot)[0]
        m = self.crop_margin
        low = np.maximum(0, np.floor(uv.min(0) - m).astype(int))
        high = np.minimum(frame.shape[1::-1], np.ceil(uv.max(0) + m).astype(int))
        if min(high - low) < 12:
            return None
        crop = frame[low[1]:high[1], low[0]:high[0]]
        mask = self.foreground(crop, slot)
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
        area = cv2.contourArea(cv2.convexHull(np.float32(uv)))
        options = []
        for k in range(1, count):
            x, y, w, h, n = stats[k]
            if not 0.25 * area < n < 1.5 * area or x == 0 or y == 0 or x + w == mask.shape[1] or y + h == mask.shape[0]:
                continue
            dist = np.linalg.norm(centers[k] - (uv.mean(0) - low)) / np.sqrt(area)
            options.append((dist + 0.25 * abs(np.log(n / area)), k))
        if not options:
            return None
        k = min(options)[1]
        x, y, w, h, _ = stats[k]
        return Observation(labels[y:y + h, x:x + w] == k, low + [x, y], pixel_size=1)

    def _predicted_prior(self, stamp):
        if self.last is None or self.prev_pose is None or self.prev_stamp is None:
            return None
        dt_prev = (self.last_stamp - self.prev_stamp) * 1e-9
        dt_next = (stamp - self.last_stamp) * 1e-9
        if dt_prev <= 1e-3 or dt_prev > 0.35 or dt_next <= 0 or dt_next > self.max_extrap_s:
            return None
        vel = (self.last.translation - self.prev_pose.translation) / dt_prev
        rvec = cv2.Rodrigues(self.last.rotation @ self.prev_pose.rotation.T)[0].ravel()
        omega = rvec / dt_prev
        pred_t = self.last.translation + vel * dt_next
        pred_R = cv2.Rodrigues(omega * dt_next)[0] @ self.last.rotation
        return Pose(pred_R, pred_t)

    def measure(self, frames, stamps):
        stamp = max(stamps.values())
        if self.last_stamp is not None and stamp <= self.last_stamp:
            raise TrackingGap('새 물체 영상을 기다립니다.')
        recent = self.last_stamp is not None and stamp - self.last_stamp <= 500_000_000
        priors = []
        pred = self._predicted_prior(stamp)
        if pred is not None:
            priors.append(('pred', pred))
        if self.last is not None:
            priors.append(('last', self.last))
        if not recent:
            priors.append(('start', self.start))

        chosen = None
        for tag, prior in priors:
            fit = self.match(frames, prior)
            if fit is None:
                continue
            pose, overlaps, outlines = fit
            # Check gate against self.last (or self.start) so extrapolation cannot drift unbounded
            ref = self.start if tag == 'start' else (self.last if self.last is not None else prior)
            angle = np.linalg.norm(cv2.Rodrigues(pose.rotation @ ref.rotation.T)[0])
            max_disp = 0.025 if tag == 'start' else 0.06
            if angle <= np.deg2rad(32) and np.linalg.norm(pose.translation - ref.translation) <= max_disp:
                chosen = (pose, overlaps, outlines)
                break
        if chosen is None:
            recovered = self.recover(frames, stamp)
            if recovered is None:
                raise TrackingGap('두 카메라 이상에서 물체의 현재 외곽을 확인할 수 없습니다.')
            pose, overlaps, outlines = recovered
        else:
            pose, overlaps, outlines = chosen

        self.prev_pose, self.prev_stamp = self.last, self.last_stamp
        self.last, self.last_stamp = pose, stamp
        self.used_slots = tuple(sorted(overlaps))
        if self.origin is None:
            self.origin = self.rotation_origin = pose
        return None, (pose.translation - self.origin.translation) * 1000, None


def iter_synced_frames(take, *, causal=False):
    """Yield (i, t_s, frames, stamps, sync_ok) matching tools/replay_vision.py."""
    setup, session = load_json(take / 'calibration.json'), load_json(take / 'session.json')
    rig = setup['rig']
    times = [timestamps(take, s) for s in (1, 2, 3)]
    t0 = session['start_monotonic_ns']
    last_used = [-1] * 3
    with ExitStack() as stack:
        caps = [cv2.VideoCapture(str(take / f'camera_{s}.avi')) for s in (1, 2, 3)]
        for cap in caps:
            stack.callback(cap.release)
        for i, stamp in enumerate(times[0]):
            t_s = (stamp - t0) * 1e-9
            indices = [i]
            for ts in times[1:]:
                after = int(ts.searchsorted(stamp))
                if causal:
                    # Only frames arrived at or before stamp
                    k = after - 1 if (after >= len(ts) or ts[after] > stamp) else after
                    indices.append(max(0, k))
                else:
                    indices.append(min((k for k in (after - 1, after) if 0 <= k < len(ts)),
                                       key=lambda k: abs(ts[k] - stamp)))
            candidates = [(s, idx) for s, idx in enumerate(indices)
                          if idx > last_used[s] and abs(times[s][idx] - stamp) <= 40_000_000
                          and (not causal or times[s][idx] <= stamp)]
            if candidates and np.ptp([times[s][idx] for s, idx in candidates]) > 40_000_000:
                candidates.remove(max(candidates, key=lambda item: abs(times[item[0]][item[1]] - stamp)))
            if len(candidates) < 2:
                yield i, t_s, [None] * 3, {}, False, rig
                continue
            frames, stamps = [None] * 3, {}
            for s, idx in candidates:
                if int(caps[s].get(cv2.CAP_PROP_POS_FRAMES)) != idx:
                    caps[s].set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frames[s] = caps[s].read()
                if not ok:
                    raise OSError(f'Cannot read camera {s + 1} frame {idx}')
                stamps[s + 1] = times[s][idx]
                last_used[s] = idx
            yield i, t_s, frames, stamps, True, rig


def run_detailed_diagnosis(take, *, causal=False):
    tracker = None
    records = []
    latencies_ms = []
    measured_poses = {}

    for i, t_s, frames, stamps, sync_ok, rig in iter_synced_frames(take, causal=causal):
        if not sync_ok:
            records.append({'frame': i, 't': t_s, 'status': 'frame_sync_fail', 'detail': {}})
            continue
        if tracker is None:
            if len(stamps) != 3:
                records.append({'frame': i, 't': t_s, 'status': 'init_wait_3cam', 'detail': {'n_cams': len(stamps)}})
                continue
            try:
                tracker = CadMotion(rig, frames)
            except TrackingGap as exc:
                records.append({'frame': i, 't': t_s, 'status': 'init_fail', 'detail': {'msg': str(exc)}})
                continue

        # Diagnose match BEFORE calling measure (read-only on tracker state)
        stamp = max(stamps.values())
        prior = tracker.last if tracker.last is not None else tracker.start
        match_res, match_reason, match_detail = diagnose_match(tracker, frames, prior)

        gate_info = {}
        if match_res is not None:
            angle_deg = float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(match_res[0].rotation @ prior.rotation.T)[0])))
            disp_mm = float(np.linalg.norm(match_res[0].translation - prior.translation) * 1000)
            gate_info = {'angle_deg': round(angle_deg, 2), 'disp_mm': round(disp_mm, 2)}

        t_start = perf_counter()
        try:
            tracker.measure(frames, stamps)
            dt_ms = (perf_counter() - t_start) * 1e3
            latencies_ms.append(dt_ms)
            measured_poses[i] = (t_s, tracker.last, tuple(tracker.used_slots))
            records.append({'frame': i, 't': t_s, 'status': 'measured',
                            'used_slots': tracker.used_slots, 'latency_ms': round(dt_ms, 2),
                            'detail': {**match_detail, **gate_info}})
        except TrackingGap:
            dt_ms = (perf_counter() - t_start) * 1e3
            latencies_ms.append(dt_ms)
            # Determine exact root cause
            if match_res is not None and (gate_info.get('angle_deg', 0) > 32.0 or gate_info.get('disp_mm', 0) > 60.0):
                status = 'gate_fail'
            else:
                status = match_reason
            rec_state = ('missing_3cam' if any(f is None for f in frames) else
                         'wait_500ms' if (tracker.last_stamp is not None and stamp - tracker.last_stamp < 500_000_000) else
                         'cooldown_800ms' if (tracker.recovery_stamp is not None and stamp - tracker.recovery_stamp < 800_000_000) else
                         'recover_attempted_failed')
            records.append({'frame': i, 't': t_s, 'status': status,
                            'recover': rec_state, 'latency_ms': round(dt_ms, 2),
                            'detail': {**match_detail, **gate_info}})

    return records, latencies_ms, measured_poses, tracker


def run_variant(take, cls, kwargs, *, causal=False):
    tracker = None
    measured_t = []
    moving_measured = 0
    moving_total = 0
    total = 0
    latencies = []

    for i, t_s, frames, stamps, sync_ok, rig in iter_synced_frames(take, causal=causal):
        total += 1
        in_moving = 5.0 <= t_s <= 16.5
        if in_moving:
            moving_total += 1
        if not sync_ok:
            continue
        if tracker is None:
            if len(stamps) != 3:
                continue
            try:
                tracker = cls(rig, frames, **kwargs)
            except TrackingGap:
                continue
        t0 = perf_counter()
        try:
            tracker.measure(frames, stamps)
            latencies.append((perf_counter() - t0) * 1e3)
            measured_t.append(t_s)
            if in_moving:
                moving_measured += 1
        except TrackingGap:
            latencies.append((perf_counter() - t0) * 1e3)

    gaps = np.diff(measured_t) if len(measured_t) > 1 else np.array([0.0])
    max_gap = float(gaps.max())
    idx = int(gaps.argmax()) if len(gaps) else 0
    gap_span = (measured_t[idx], measured_t[idx + 1]) if len(measured_t) > 1 else (0.0, 0.0)
    return {
        'measured': len(measured_t),
        'total': total,
        'rate_pct': round(100.0 * len(measured_t) / max(1, total), 1),
        'moving_measured': moving_measured,
        'moving_total': moving_total,
        'moving_rate_pct': round(100.0 * moving_measured / max(1, moving_total), 1),
        'max_gap_s': round(max_gap, 3),
        'max_gap_span': (round(gap_span[0], 2), round(gap_span[1], 2)),
        'mean_ms': round(float(np.mean(latencies)), 2) if latencies else 0.0,
        'p95_ms': round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
    }


def extract_brep_corners():
    """Extract candidate physical corners where >=3 CAD patches intersect."""
    shape, patch_ids = cad_model()
    verts = np.array(shape['vertices_mm']) * 0.001
    faces = np.asarray(shape['faces'])
    vp = [set() for _ in range(len(verts))]
    for tri, p in zip(faces, patch_ids):
        for idx in tri:
            vp[idx].add(int(p))
    corner_ids = np.array([i for i, s in enumerate(vp) if len(s) >= 3], dtype=int)
    return corner_ids, verts, faces, patch_ids


def audit_keypoints_on_real(take, measured_poses, tracker):
    """Check geometric visibility (with Z-buffer occlusion) and real-image corner/gradient strength
    for the 32 B-Rep corner candidates across measured real frames.
    """
    corner_ids, verts, faces, _ = extract_brep_corners()
    n_kp = len(corner_ids)
    # Build face normals & offsets
    a, b, c = verts[faces].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    face_offset = np.einsum('ij,ij->i', normals, a)
    # Adjacent faces per corner
    corner_faces = [np.flatnonzero(np.any(faces == cid, axis=1)) for cid in corner_ids]

    vis_per_cam_counts = []
    vis_union_counts = []
    kp_vis_frames = np.zeros(n_kp, dtype=int)
    kp_grad_sum = np.zeros(n_kp, dtype=float)
    kp_harris_sum = np.zeros(n_kp, dtype=float)
    kp_obs_count = np.zeros(n_kp, dtype=int)

    # Sample every 3rd measured frame for speed (~88 frames)
    sample_indices = set(sorted(measured_poses.keys())[::3])
    for i, t_s, frames, stamps, sync_ok, rig in iter_synced_frames(take, causal=False):
        if i not in sample_indices:
            continue
        _, pose, _ = measured_poses[i]
        union_vis = np.zeros(n_kp, dtype=bool)
        cam_vis_counts = []
        for s in (1, 2, 3):
            frame = frames[s - 1]
            if frame is None:
                cam_vis_counts.append(0)
                continue
            cam = tracker.cameras[s - 1]
            h, w = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            gmag = np.hypot(gx, gy)
            harris = cv2.cornerHarris(np.float32(gray), 3, 3, 0.04)

            eye = (cam.center - pose.translation) @ pose.rotation
            front = normals @ eye > face_offset
            xyz = (verts @ pose.rotation.T + pose.translation - cam.center) @ cam.rotation.T
            uv = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), cam.intrinsic, tracker.distortion[s - 1])[0][:, 0]

            # Render coarse Z-buffer using front faces sorted far-to-near (painter's depth map)
            zbuf = np.full((h, w), np.inf, dtype=np.float32)
            front_idx = np.flatnonzero(front)
            tri_z = xyz[faces[front_idx], 2].mean(axis=1)
            order = front_idx[np.argsort(-tri_z)]
            pts2d = np.int32(np.rint(uv))
            for fidx in order:
                zval = float(xyz[faces[fidx], 2].mean())
                cv2.fillConvexPoly(zbuf, pts2d[faces[fidx]], zval)

            c_vis = 0
            for j, cid in enumerate(corner_ids):
                # Must have at least one front-facing adjacent face
                if not np.any(front[corner_faces[j]]):
                    continue
                u, v = uv[cid]
                ui, vi = int(round(u)), int(round(v))
                if not (4 <= ui < w - 4 and 4 <= vi < h - 4):
                    continue
                # Z-buffer check: allow 8mm tolerance for mesh/rasterization thickness
                z_pt = float(xyz[cid, 2])
                patch_z = zbuf[vi - 2:vi + 3, ui - 2:ui + 3]
                if np.min(patch_z) < z_pt - 0.008:
                    continue
                c_vis += 1
                union_vis[j] = True
                kp_obs_count[j] += 1
                kp_grad_sum[j] += float(gmag[vi - 2:vi + 3, ui - 2:ui + 3].max())
                kp_harris_sum[j] += float(harris[vi - 2:vi + 3, ui - 2:ui + 3].max())
            cam_vis_counts.append(c_vis)
        vis_per_cam_counts.append(cam_vis_counts)
        vis_union_counts.append(int(union_vis.sum()))
        kp_vis_frames += union_vis.astype(int)

    arr = np.array(vis_per_cam_counts)
    mean_grad = np.divide(kp_grad_sum, np.maximum(1, kp_obs_count))
    mean_harris = np.divide(kp_harris_sum, np.maximum(1, kp_obs_count))
    return {
        'n_candidates': n_kp,
        'n_sampled_frames': len(vis_union_counts),
        'mean_visible_cam1': round(float(arr[:, 0].mean()), 1),
        'mean_visible_cam2': round(float(arr[:, 1].mean()), 1),
        'mean_visible_cam3': round(float(arr[:, 2].mean()), 1),
        'mean_visible_union': round(float(np.mean(vis_union_counts)), 1),
        'pct_frames_ge6_single_cam_avg': round(float((arr >= 6).mean() * 100), 1),
        'pct_frames_ge6_union': round(float((np.array(vis_union_counts) >= 6).mean() * 100), 1),
        'kp_strong_gradient_count(>=80)': int((mean_grad >= 80).sum()),
        'kp_median_max_grad': round(float(np.median(mean_grad[kp_obs_count > 0])), 1),
        'kp_min_max_grad': round(float(np.min(mean_grad[kp_obs_count > 0])), 1),
        'kp_max_max_grad': round(float(np.max(mean_grad[kp_obs_count > 0])), 1),
    }


def main():
    take = Path('recordings/20261203_142509_9228b6')
    print(f'=== Step 0 Diagnosis on {take} ===')
    records, latencies, measured_poses, tracker = run_detailed_diagnosis(take, causal=False)

    counts = Counter(r['status'] for r in records)
    print('\n[1] Stock CadMotion Frame Breakdown (299 frames, replay_vision sync):')
    for k, v in counts.most_common():
        print(f'  {k:24s}: {v:3d}')
    print(f'  Latency mean={np.mean(latencies):.1f} ms, p95={np.percentile(latencies, 95):.1f} ms '
          f'(~{1000/np.mean(latencies):.1f} FPS)')

    print('\n[2] Detailed Failed Frames (all non-measured frames):')
    for r in records:
        if r['status'] != 'measured':
            print(f"  f={r['frame']:3d} t={r['t']:5.2f}s | {r['status']:18s} | rec={r.get('recover','-'):22s} | {r['detail']}")

    print('\n[3] Variant Comparison (Stock vs Causal vs Baseline+ Constant-Velocity):')
    variants = [
        ('Stock CadMotion (non-causal sync)', CadMotion, {}, False),
        ('Stock CadMotion (causal sync)', CadMotion, {}, True),
        ('Baseline+ CV (margin=60px, causal)', ConstantVelocityCadMotion, {'crop_margin': 60}, True),
        ('Baseline+ CV (margin=100px, causal)', ConstantVelocityCadMotion, {'crop_margin': 100}, True),
        ('Baseline+ CV (margin=100px, non-causal)', ConstantVelocityCadMotion, {'crop_margin': 100}, False),
    ]
    for name, cls, kw, causal in variants:
        res = run_variant(take, cls, kw, causal=causal)
        print(f"  {name:40s} | {res['measured']:3d}/{res['total']} ({res['rate_pct']:4.1f}%) "
              f"| mov {res['moving_measured']:3d}/{res['moving_total']} ({res['moving_rate_pct']:4.1f}%) "
              f"| max_gap={res['max_gap_s']:.3f}s {res['max_gap_span']} "
              f"| {res['mean_ms']:.1f}ms (p95 {res['p95_ms']:.1f}ms)")

    print('\n[4] 32 B-Rep Corner Candidates Audit on Real Measured Frames:')
    kp_audit = audit_keypoints_on_real(take, measured_poses, tracker)
    for k, v in kp_audit.items():
        print(f'  {k:34s}: {v}')


if __name__ == '__main__':
    main()
