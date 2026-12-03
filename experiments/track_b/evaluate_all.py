"""Track B Comprehensive Evaluation:
1. Synthetic GT Benchmark (independent test trajectories & unseen backgrounds):
   - Oracle GT vs Non-learning L07 KLT+RANSAC vs Learned ResNet-18 Keypoint+RANSAC
   - Same estimator across 1-cam, 2-cam, and 3-cam configurations + >45 deg jump re-acquisition
2. Real Static Regression (140908, 142150): measurement rate & static jitter
3. Real Dynamic Compound Rotation (142509) under identical sync:
   - Stock CadMotion vs CadMotion + KLT Bridging vs CadMotion + Learned Keypoint Bridging/Re-acq
   - Held-out Camera (CAM 3) independent full-frame foreground mask IoU
   - Throughput (FPS) & latency (ms)
"""
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from pose.fusion import Pose
from rig.box_motion import TrackingGap
from rig.cad_motion import CadMotion, Observation
from rig.common import load_json
from rig.live_cuboid import calibrated_views
from learning.track_b.detector import ResNetKeypointDetector, predict_roi_keypoints
from learning.track_b.keypoints import load_cad_geometry, select_identifiable_keypoints
from learning.track_b.pose_solver import KltKeypointBaseline, solve_multiview_keypoints
from learning.track_b.synth_data import (
    extract_roi_sample,
    load_background_pool,
    render_cad_on_bg,
    sample_smooth_trajectory,
)
from tools.diagnose_cad_gaps import iter_synced_frames


def pose_errors(pred, gt):
    mm = float(np.linalg.norm(pred.translation - gt.translation) * 1000.0)
    deg = float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(pred.rotation @ gt.rotation.T)[0])))
    return mm, deg


def load_detector(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    state_dict = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt['state_dict'].items()}
    model = ResNetKeypointDetector(num_keypoints=ckpt['num_keypoints'], pretrained=False).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def eval_synthetic_benchmark(model, device, n_trajs=8, frames_per_traj=25, seed=777):
    """Evaluate Oracle GT, KLT (L07), and Learned ResNet-18 on unseen test trajectories & backgrounds
    using the EXACT SAME solve_multiview_keypoints() estimator across 1, 2, and 3 cameras.
    Includes a 45-deg jump at frame 12 of each trajectory to test re-acquisition!
    """
    rig = load_json(Path('recordings/20261203_142509_9228b6/calibration.json'))['rig']
    cams = calibrated_views(rig)
    dists = [np.asarray(d) for d in rig['D']]
    geom = load_cad_geometry()
    kp_indices = select_identifiable_keypoints(geom, min_dist_mm=12.0, max_k=20)
    kp_xyz = geom['corner_xyz'][kp_indices]
    bgs = load_background_pool('test', per_session=10)
    rng = np.random.default_rng(seed)

    # Pre-render 8 independent test trajectories (3 cameras each) so all methods see IDENTICAL frames.
    # Fix one background image per (trajectory, camera) to guarantee temporal continuity for KLT!
    episodes = []
    for _ in range(n_trajs):
        traj = sample_smooth_trajectory(frames_per_traj, rng)
        # Inject a 45-deg rotation jump at frame 12 to test >32 deg re-acquisition
        jump_R = cv2.Rodrigues(np.array([0.55, -0.45, 0.35]))[0]  # ~45 deg
        for k in range(12, len(traj)):
            traj[k] = Pose(jump_R @ traj[k].rotation, traj[k].translation)
        ep_bgs = {s: bgs[int(rng.integers(0, len(bgs)))] for s in (1, 2, 3)}
        ep_frames = []
        for k, pose in enumerate(traj):
            cam_data = {}
            for s in (1, 2, 3):
                img, uv_gt, vis_gt, _, bbox = render_cad_on_bg(
                    geom, kp_indices, pose, cams[s - 1], dists[s - 1], ep_bgs[s], rng,
                    add_occluder=(k > 0 and rng.random() < 0.45), add_noise=True,
                )
                cam_data[s] = (img, uv_gt, vis_gt, bbox)
            ep_frames.append((pose, cam_data))
        episodes.append(ep_frames)

    configs = [
        ('Oracle_GT', 'oracle'),
        ('KLT_L07', 'klt'),
        ('ResNet18_TrackB', 'learned'),
    ]
    cam_sets = [
        ('1-cam', [(1,), (2,), (3,)]),
        ('2-cam', [(1, 2), (1, 3), (2, 3)]),
        ('3-cam', [(1, 2, 3)]),
    ]

    results = {}
    for method_name, mode in configs:
        results[method_name] = {}
        for cam_label, slot_combos in cam_sets:
            tot = ok_cnt = valid_cnt = fv_cnt = 0
            jump_tot = jump_ok = 0
            pos_errs, rot_errs, latencies = [], [], []
            max_gaps = []

            for slots in slot_combos:
                for ep in episodes:
                    klt = KltKeypointBaseline(geom, kp_indices, cams, dists)
                    init_pose, init_data = ep[0]
                    klt.reset(init_pose, {s: init_data[s][0] for s in slots})
                    last_pose = init_pose
                    cur_gap = 0
                    ep_max_gap = 0

                    for k in range(1, len(ep)):
                        gt_pose, cam_data = ep[k]
                        tot += 1
                        is_jump = (k == 12)
                        if is_jump:
                            jump_tot += 1

                        t0 = perf_counter()
                        if mode == 'oracle':
                            obs = {s: (cam_data[s][1].astype(np.float64), cam_data[s][2], np.ones(len(kp_indices)))
                                   for s in slots}
                            res = solve_multiview_keypoints(obs, kp_xyz, cams, dists, prior_pose=None)
                        elif mode == 'klt':
                            res = klt.step({s: cam_data[s][0] for s in slots}, active_slots=slots)
                        else:
                            obs = {}
                            for s in slots:
                                img, _, _, bbox = cam_data[s]
                                if bbox is None:
                                    continue
                                crop, meta, _, _ = extract_roi_sample(img, bbox, rng=None)
                                uv_p, mask_p, conf_p = predict_roi_keypoints(model, crop, meta, device, vis_thresh=0.45)
                                obs[s] = (uv_p, mask_p, conf_p)
                            # Closed-loop: pass last_pose unconditionally (no GT or jump-flag leakage)
                            res = solve_multiview_keypoints(obs, kp_xyz, cams, dists, prior_pose=last_pose)
                        latencies.append((perf_counter() - t0) * 1e3)

                        if res is not None:
                            valid_cnt += 1
                            # Always feed the estimator's own accepted pose to the next frame (GT is eval-only)
                            last_pose = res['pose']
                            pe, re = pose_errors(res['pose'], gt_pose)
                            pos_errs.append(pe)
                            rot_errs.append(re)
                            if pe <= 20.0 and re <= 8.0:
                                ok_cnt += 1
                                cur_gap = 0
                                if is_jump:
                                    jump_ok += 1
                            else:
                                fv_cnt += 1
                                cur_gap += 1
                        else:
                            cur_gap += 1
                        ep_max_gap = max(ep_max_gap, cur_gap)
                    max_gaps.append(ep_max_gap)

            results[method_name][cam_label] = {
                'success_pct': round(100.0 * ok_cnt / max(1, tot), 1),
                'fvr_pct': round(100.0 * fv_cnt / max(1, valid_cnt), 1) if valid_cnt else None,
                'pos_rmse_mm': round(float(np.sqrt(np.mean(np.square(pos_errs)))), 2) if pos_errs else None,
                'rot_rmse_deg': round(float(np.sqrt(np.mean(np.square(rot_errs)))), 2) if rot_errs else None,
                'mean_max_gap_f': round(float(np.mean(max_gaps)), 2),
                'jump_reacq_pct': round(100.0 * jump_ok / max(1, jump_tot), 1),
                'mean_ms': round(float(np.mean(latencies)), 2),
            }
    return results


class KeypointAssistedCadMotion(CadMotion):
    """Preserves stock CadMotion (including its 32-deg local gate) and adds Track B
    physical keypoint bridging & >32-deg re-acquisition verified by CAD silhouette IoU.
    """
    def __init__(self, rig, frames, *, kp_mode='learned', model=None, device='cpu'):
        super().__init__(rig, frames)
        self.kp_mode = kp_mode
        self.model = model
        self.device = device
        self.geom = load_cad_geometry()
        self.kp_indices = select_identifiable_keypoints(self.geom, min_dist_mm=12.0, max_k=20)
        self.kp_xyz = self.geom['corner_xyz'][self.kp_indices]
        self.klt = KltKeypointBaseline(self.geom, self.kp_indices, self.cameras, self.distortion)
        self.klt.reset(self.start, {s: frames[s - 1] for s in (1, 2, 3)})
        self.kp_rescues = 0

    def _roi_bbox_from_prior(self, frame, prior, slot):
        try:
            uv = self.projected(prior, slot)[0]
        except TrackingGap:
            return None
        x0, y0 = uv.min(axis=0)
        x1, y1 = uv.max(axis=0)
        h, w = frame.shape[:2]
        if x1 < 0 or y1 < 0 or x0 >= w or y0 >= h or (x1 - x0) < 16 or (y1 - y0) < 16:
            return None
        return (int(max(0, x0)), int(max(0, y0)), int(min(w - 1, x1)), int(min(h - 1, y1)))

    def _verify_pose_with_silhouette(self, pose, frames):
        """Independent geometry verification: check projected CAD mask overlap on at least 1 clean view."""
        ious = {}
        for s, f in enumerate(frames, 1):
            if f is None:
                continue
            obs = self.observe(f, pose, s)
            if obs is None:
                continue
            try:
                iou, _, _ = self.render(pose, s, obs)
            except TrackingGap:
                continue
            ious[s] = iou
        if not ious:
            return False, {}
        # Accept if >=2 views have IoU >= 0.70, OR 1 clean view has strong IoU >= 0.80
        good2 = sum(1 for v in ious.values() if v >= 0.70) >= 2
        good1 = max(ious.values()) >= 0.80
        return (good2 or good1), ious

    def measure(self, frames, stamps):
        # First try stock CadMotion (preserves exact 32-deg local gate & product behavior)
        try:
            out = super().measure(frames, stamps)
            self.klt.reset(self.last, {s: frames[s - 1] for s in (1, 2, 3) if frames[s - 1] is not None})
            return out
        except TrackingGap:
            pass

        # Fallback: Track B physical keypoint bridging / >32-deg re-acquisition
        stamp = max(stamps.values())
        if self.last is None or (self.last_stamp is not None and stamp <= self.last_stamp):
            raise TrackingGap('No prior pose for keypoint fallback.')

        active = [s for s in (1, 2, 3) if frames[s - 1] is not None]
        if not active:
            raise TrackingGap('No frames available.')

        if self.kp_mode == 'klt':
            res = self.klt.step({s: frames[s - 1] for s in active}, active_slots=tuple(active))
        else:
            obs = {}
            for s in active:
                bbox = self._roi_bbox_from_prior(frames[s - 1], self.last, s)
                if bbox is None:
                    continue
                crop, meta, _, _ = extract_roi_sample(frames[s - 1], bbox, rng=None, pad_scale=1.45)
                uv_p, mask_p, conf_p = predict_roi_keypoints(self.model, crop, meta, self.device, vis_thresh=0.40)
                obs[s] = (uv_p, mask_p, conf_p)
            res = solve_multiview_keypoints(
                obs, self.kp_xyz, self.cameras, self.distortion,
                prior_pose=self.last, inlier_px=10.0, min_inliers=5, max_median_err=7.5,
            )

        if res is None:
            raise TrackingGap('Keypoint fallback failed PnP validation.')

        cand_pose = res['pose']
        # Optional silhouette polish on any clean views, followed by independent silhouette verification
        clean_obs = {s: o for s in active if (o := self.observe(frames[s - 1], cand_pose, s)) is not None}
        if len(clean_obs) >= 1:
            polished = self.refine_pose(cand_pose, clean_obs)
            if polished is not None and max(polished[1].values()) >= 0.78:
                cand_pose = polished[0]

        verified, ious = self._verify_pose_with_silhouette(cand_pose, frames)
        if not verified:
            raise TrackingGap('Keypoint pose rejected by independent silhouette verification.')

        self.last, self.last_stamp = cand_pose, stamp
        self.used_slots = tuple(sorted(res['used_cams']))
        self.kp_rescues += 1
        self.klt.reset(self.last, {s: frames[s - 1] for s in active})
        return None, (cand_pose.translation - self.origin.translation) * 1000, None


def eval_real_take(take, cls, kwargs, *, causal=False):
    tracker = None
    measured_t = []
    positions = []
    rotations = []
    moving_measured = moving_total = total = 0
    latencies = []

    for i, t_s, frames, stamps, sync_ok, rig in iter_synced_frames(take, causal=causal):
        total += 1
        in_mov = 5.0 <= t_s <= 16.5
        if in_mov:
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
            positions.append(tracker.last.translation * 1000.0)
            rotations.append(tracker.last.rotation)
            if in_mov:
                moving_measured += 1
        except TrackingGap:
            latencies.append((perf_counter() - t0) * 1e3)

    gaps = np.diff(measured_t) if len(measured_t) > 1 else np.array([0.0])
    pos_std = float(np.linalg.norm(np.std(positions, axis=0))) if len(positions) > 2 else 0.0
    if len(rotations) > 2:
        r0 = rotations[0]
        angs = [float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(r @ r0.T)[0]))) for r in rotations]
        rot_std = float(np.std(angs))
    else:
        rot_std = 0.0
    return {
        'measured': len(measured_t),
        'total': total,
        'rate_pct': round(100.0 * len(measured_t) / max(1, total), 1),
        'moving': f'{moving_measured}/{moving_total}',
        'max_gap_s': round(float(gaps.max()), 3),
        'mean_ms': round(float(np.mean(latencies)), 1) if latencies else 0.0,
        'p95_ms': round(float(np.percentile(latencies, 95)), 1) if latencies else 0.0,
        'fps': round(1000.0 / float(np.mean(latencies)), 1) if latencies else 0.0,
        'pos_std_mm': round(pos_std, 2),
        'rot_std_deg': round(rot_std, 2),
        'kp_rescues': getattr(tracker, 'kp_rescues', 0),
    }


def eval_heldout_cam3_iou(take, model, device):
    """Held-out Camera Evaluation (Rule 7):
    Estimate pose using ONLY CAM 1 & CAM 2, then project the CAD mesh onto CAM 3 and measure IoU
    against a pose-INDEPENDENT full-frame LAB foreground mask of CAM 3!
    """
    tracker_stock = None
    tracker_kp = None
    init_area3 = None
    stock_ious, kp_ious, rescue_ious = [], [], []

    for i, t_s, frames, stamps, sync_ok, rig in iter_synced_frames(take, causal=False):
        if not sync_ok or frames[0] is None or frames[1] is None or frames[2] is None:
            continue
        if tracker_stock is None:
            try:
                tracker_stock = CadMotion(rig, frames)
                tracker_kp = KeypointAssistedCadMotion(rig, frames, kp_mode='learned', model=model, device=device)
                uv0 = tracker_stock.projected(tracker_stock.start, 3)[0]
                init_area3 = cv2.contourArea(cv2.convexHull(np.float32(uv0)))
            except TrackingGap:
                continue
        # Pose-independent full-frame foreground mask on CAM 3 (uses only initial frame appearance & area)
        fg3 = cv2.morphologyEx(tracker_stock.foreground(frames[2], 3), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cnt, labels, stats, _ = cv2.connectedComponentsWithStats(fg3)
        valid_c = [
            k for k in range(1, cnt)
            if 0.35 * init_area3 <= stats[k, cv2.CC_STAT_AREA] <= 2.2 * init_area3
            and stats[k, cv2.CC_STAT_LEFT] > 0 and stats[k, cv2.CC_STAT_TOP] > 0
            and stats[k, cv2.CC_STAT_LEFT] + stats[k, cv2.CC_STAT_WIDTH] < fg3.shape[1]
            and stats[k, cv2.CC_STAT_TOP] + stats[k, cv2.CC_STAT_HEIGHT] < fg3.shape[0]
        ]
        if not valid_c:
            continue
        best_c = min(valid_c, key=lambda k: abs(np.log(stats[k, cv2.CC_STAT_AREA] / init_area3)))
        x, y, w, h, _ = stats[best_c]
        indep_obs = Observation(labels[y:y + h, x:x + w] == best_c, np.array([x, y]), pixel_size=1)

        # Feed ONLY CAM 1 and CAM 2 to both trackers!
        frames_12 = [frames[0], frames[1], None]
        stamps_12 = {1: stamps[1], 2: stamps[2]}
        prev_rescues = tracker_kp.kp_rescues

        try:
            tracker_stock.measure(frames_12, stamps_12)
            iou_s, _, _ = tracker_stock.render(tracker_stock.last, 3, indep_obs)
            stock_ious.append(iou_s)
        except TrackingGap:
            pass

        try:
            tracker_kp.measure(frames_12, stamps_12)
            iou_k, _, _ = tracker_kp.render(tracker_kp.last, 3, indep_obs)
            kp_ious.append(iou_k)
            if tracker_kp.kp_rescues > prev_rescues:
                rescue_ious.append(iou_k)
        except TrackingGap:
            pass

    return {
        'stock_2cam_measured': len(stock_ious),
        'stock_heldout_cam3_iou_mean': round(float(np.mean(stock_ious)), 3) if stock_ious else None,
        'stock_heldout_cam3_iou_med': round(float(np.median(stock_ious)), 3) if stock_ious else None,
        'kp_2cam_measured': len(kp_ious),
        'kp_heldout_cam3_iou_mean': round(float(np.mean(kp_ious)), 3) if kp_ious else None,
        'kp_heldout_cam3_iou_med': round(float(np.median(kp_ious)), 3) if kp_ious else None,
        'rescued_only_count': len(rescue_ious),
        'rescued_only_cam3_iou_mean': round(float(np.mean(rescue_ious)), 3) if rescue_ious else None,
        'rescued_only_cam3_iou_med': round(float(np.median(rescue_ious)), 3) if rescue_ious else None,
    }


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = Path('models/cad_keypoints_resnet18.pt')
    if not ckpt.is_file():
        ckpt = Path('outputs/track_b/resnet18_kp.pt')
    model = load_detector(ckpt, device)

    print('=== [1] Synthetic GT Benchmark (Independent Trajectories & Unseen Backgrounds) ===')
    synth = eval_synthetic_benchmark(model, device, n_trajs=8, frames_per_traj=25)
    for m, cams_dict in synth.items():
        print(f'\nMethod: {m}')
        for cl, metrics in cams_dict.items():
            print(f'  {cl:6s} | succ={metrics["success_pct"]:5.1f}% | FVR={str(metrics["fvr_pct"]):>5s}% '
                  f'| pos={metrics["pos_rmse_mm"]}mm | rot={metrics["rot_rmse_deg"]}deg '
                  f'| max_gap={metrics["mean_max_gap_f"]}f | jump45={metrics["jump_reacq_pct"]:5.1f}% '
                  f'| {metrics["mean_ms"]:5.1f}ms')

    print('\n=== [2] Real Static Regression (140908 & 142150) ===')
    real_static = {}
    for name in ('20261203_140908_2a3baa', '20261203_142150_f24590'):
        take = Path('recordings') / name
        r_stock = eval_real_take(take, CadMotion, {}, causal=False)
        r_kp = eval_real_take(take, KeypointAssistedCadMotion, {'kp_mode': 'learned', 'model': model, 'device': device}, causal=False)
        real_static[name] = {'stock': r_stock, 'kp_assisted': r_kp}
        print(f'  {name} | Stock: {r_stock["measured"]}/{r_stock["total"]} (pos_std={r_stock["pos_std_mm"]}mm, rot_std={r_stock["rot_std_deg"]}deg, {r_stock["fps"]} FPS)')
        print(f'  {name} | TrackB: {r_kp["measured"]}/{r_kp["total"]} (pos_std={r_kp["pos_std_mm"]}mm, rot_std={r_kp["rot_std_deg"]}deg, {r_kp["fps"]} FPS, rescues={r_kp["kp_rescues"]})')

    print('\n=== [3] Real Dynamic Compound Rotation (142509, Same Sync Conditions) ===')
    take_dyn = Path('recordings/20261203_142509_9228b6')
    real_dyn = {}
    for sync_label, causal in [('non_causal_replay', False), ('causal_sync', True)]:
        r_stock = eval_real_take(take_dyn, CadMotion, {}, causal=causal)
        r_klt = eval_real_take(take_dyn, KeypointAssistedCadMotion, {'kp_mode': 'klt'}, causal=causal)
        r_kp = eval_real_take(take_dyn, KeypointAssistedCadMotion, {'kp_mode': 'learned', 'model': model, 'device': device}, causal=causal)
        real_dyn[sync_label] = {'stock': r_stock, 'klt': r_klt, 'learned': r_kp}
        print(f'  [{sync_label}]')
        for tag, r in [('Stock CadMotion', r_stock), ('CadMotion + KLT (L07)', r_klt), ('CadMotion + ResNet18 KP', r_kp)]:
            print(f'    {tag:25s} | {r["measured"]:3d}/{r["total"]} ({r["rate_pct"]:4.1f}%) | mov {r["moving"]:7s} '
                  f'| max_gap={r["max_gap_s"]:.3f}s | {r["mean_ms"]:5.1f}ms ({r["fps"]:4.1f} FPS) | rescues={r["kp_rescues"]}')

    print('\n=== [4] Held-out Camera (CAM 3) Independent Foreground Mask Evaluation (142509) ===')
    heldout = eval_heldout_cam3_iou(take_dyn, model, device)
    print(f'  {heldout}')

    out_path = Path('outputs/track_b/evaluation_results.json')
    out_path.write_text(json.dumps({
        'synthetic': synth,
        'real_static': real_static,
        'real_dynamic': real_dyn,
        'heldout_cam3': heldout,
    }, indent=2), encoding='utf-8')
    print(f'\nSaved full results to {out_path}')


if __name__ == '__main__':
    main()
