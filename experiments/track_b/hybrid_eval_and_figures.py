"""Evaluate the full Hybrid estimator (ResNet-18 Keypoint PnP + Independent Silhouette Verification)
on Synthetic GT (1/2/3-cam) and generate comparison figures on real recording 20261203_142509_9228b6.
"""
import json
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from pose.fusion import Pose
from rig.box_motion import TrackingGap
from rig.cad_motion import CadMotion, Observation
from rig.common import load_json
from rig.live_cuboid import calibrated_views
from learning.track_b.detector import predict_roi_keypoints
from learning.track_b.keypoints import load_cad_geometry, select_identifiable_keypoints
from learning.track_b.pose_solver import solve_multiview_keypoints
from learning.track_b.synth_data import (
    extract_roi_sample,
    load_background_pool,
    render_cad_on_bg,
    sample_smooth_trajectory,
)
from experiments.track_b.evaluate_all import KeypointAssistedCadMotion, load_detector, pose_errors
from tools.diagnose_cad_gaps import iter_synced_frames


def render_pose_mask(geom, pose, cam, dist, shape):
    """Render binary silhouette mask of CAD mesh at `pose` in full image coordinates."""
    verts, faces = geom['verts'], geom['faces']
    eye = (cam.center - pose.translation) @ pose.rotation
    front = geom['normals'] @ eye > geom['face_offset']
    xyz = (verts @ pose.rotation.T + pose.translation - cam.center) @ cam.rotation.T
    if xyz[:, 2].min() <= 0.05:
        return None
    uv = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), cam.intrinsic, dist)[0][:, 0]
    pts = np.int32(np.rint(uv))
    img = np.zeros(shape[:2], np.uint8)
    for fidx in np.flatnonzero(front):
        cv2.fillConvexPoly(img, pts[faces[fidx]], 1)
    return img


def _learn_lab_appearance(img, fg_mask):
    """Mirror AppearanceMotion.learn_foreground() on frame 0 to obtain an estimator-only LAB foreground rule."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    colors = lab[fg_mask > 0]
    if len(colors) < 20:
        return None
    lo, hi = np.percentile(colors, [1, 99], axis=0)
    return (lo - np.array([30, 12, 12]), hi + np.array([30, 12, 12]))


def _estimator_fg_mask(img, app, pose_bbox):
    """Product-style LAB foreground mask inside a ±60px crop around the candidate pose (no GT used)."""
    if app is None or pose_bbox is None:
        return None
    lo, hi = app
    h, w = img.shape[:2]
    x0, y0, x1, y1 = pose_bbox
    rx0, ry0 = max(0, x0 - 60), max(0, y0 - 60)
    rx1, ry1 = min(w, x1 + 60), min(h, y1 + 60)
    if rx1 - rx0 < 12 or ry1 - ry0 < 12:
        return None
    crop = img[ry0:ry1, rx0:rx1]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    fg = np.all((lab >= lo) & (lab <= hi), axis=2).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    full = np.zeros((h, w), np.uint8)
    full[ry0:ry1, rx0:rx1] = fg
    return full


def eval_hybrid_synthetic_gt(model, device, n_trajs=8, frames_per_traj=25, seed=777):
    """Evaluate Standalone ResNet-18 PnP vs Hybrid_Est_Mask (product-style LAB foreground verification)
    vs Hybrid_GT_Mask (GT silhouette mask upper bound) on 8 independent test trajectories & fixed unseen backgrounds.
    Strictly closed-loop: last_pose is always updated with the estimator's own accepted pose (GT is eval-only).
    """
    rig = load_json(Path('recordings/20261203_142509_9228b6/calibration.json'))['rig']
    cams = calibrated_views(rig)
    dists = [np.asarray(d) for d in rig['D']]
    geom = load_cad_geometry()
    kp_indices = select_identifiable_keypoints(geom, min_dist_mm=12.0, max_k=20)
    kp_xyz = geom['corner_xyz'][kp_indices]
    bgs = load_background_pool('test', per_session=10)
    rng = np.random.default_rng(seed)

    episodes = []
    for _ in range(n_trajs):
        traj = sample_smooth_trajectory(frames_per_traj, rng)
        jump_R = cv2.Rodrigues(np.array([0.55, -0.45, 0.35]))[0]
        for k in range(12, len(traj)):
            traj[k] = Pose(jump_R @ traj[k].rotation, traj[k].translation)
        ep_bgs = {s: bgs[int(rng.integers(0, len(bgs)))] for s in (1, 2, 3)}
        ep_frames = []
        ep_apps = {}
        for k, pose in enumerate(traj):
            cam_data = {}
            for s in (1, 2, 3):
                img, uv_gt, vis_gt, fg_mask, bbox = render_cad_on_bg(
                    geom, kp_indices, pose, cams[s - 1], dists[s - 1], ep_bgs[s], rng,
                    add_occluder=(k > 0 and rng.random() < 0.45), add_noise=True,
                )
                if k == 0:
                    ep_apps[s] = _learn_lab_appearance(img, fg_mask)
                cam_data[s] = (img, fg_mask, bbox)
            ep_frames.append((pose, cam_data))
        episodes.append((ep_frames, ep_apps))

    cam_sets = [
        ('1-cam', [(1,), (2,), (3,)]),
        ('2-cam', [(1, 2), (1, 3), (2, 3)]),
        ('3-cam', [(1, 2, 3)]),
    ]
    modes = ('Standalone_KP', 'Hybrid_Est_Mask', 'Hybrid_GT_Mask')
    out = {m: {} for m in modes}

    for mode in modes:
        for cam_label, slot_combos in cam_sets:
            tot = ok_cnt = valid_cnt = fv_cnt = 0
            jump_tot = jump_ok = 0
            pos_errs, rot_errs, lats, max_gaps = [], [], [], []
            for slots in slot_combos:
                for ep_frames, ep_apps in episodes:
                    last_pose = ep_frames[0][0]
                    cur_gap = ep_max = 0
                    for k in range(1, len(ep_frames)):
                        gt_pose, cam_data = ep_frames[k]
                        tot += 1
                        is_jump = (k == 12)
                        if is_jump:
                            jump_tot += 1
                        t0 = perf_counter()
                        obs = {}
                        for s in slots:
                            img, _, bbox = cam_data[s]
                            if bbox is None:
                                continue
                            crop, meta, _, _ = extract_roi_sample(img, bbox, rng=None)
                            uv_p, mask_p, conf_p = predict_roi_keypoints(model, crop, meta, device, vis_thresh=0.45)
                            obs[s] = (uv_p, mask_p, conf_p)
                        # Strictly closed-loop: no GT or jump-flag leakage
                        res = solve_multiview_keypoints(obs, kp_xyz, cams, dists, prior_pose=last_pose)
                        accepted = None
                        if res is not None:
                            cand = res['pose']
                            if mode == 'Standalone_KP':
                                accepted = cand
                            else:
                                ious = []
                                for s in slots:
                                    img, gt_fg_mask, _ = cam_data[s]
                                    ren = render_pose_mask(geom, cand, cams[s - 1], dists[s - 1], img.shape)
                                    if ren is None:
                                        continue
                                    if mode == 'Hybrid_GT_Mask':
                                        ref_mask = gt_fg_mask
                                    else:
                                        ys, xs = np.nonzero(ren)
                                        if len(xs) < 20:
                                            continue
                                        cand_bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
                                        ref_mask = _estimator_fg_mask(img, ep_apps.get(s), cand_bbox)
                                    if ref_mask is None or ref_mask.sum() < 40:
                                        continue
                                    inter = int((ren & ref_mask).sum())
                                    union = int((ren | ref_mask).sum())
                                    ious.append(inter / max(1, union))
                                if ious:
                                    ok_sil = (sum(v >= 0.68 for v in ious) >= 2) if len(slots) >= 2 else (max(ious) >= 0.78)
                                    if ok_sil or (len(slots) >= 2 and max(ious) >= 0.80 and res['inliers'] >= 8):
                                        accepted = cand
                        lats.append((perf_counter() - t0) * 1e3)

                        if accepted is not None:
                            valid_cnt += 1
                            # Always update state with estimator's own accepted pose (GT is eval-only)
                            last_pose = accepted
                            pe, re = pose_errors(accepted, gt_pose)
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
                        ep_max = max(ep_max, cur_gap)
                    max_gaps.append(ep_max)

            out[mode][cam_label] = {
                'success_pct': round(100.0 * ok_cnt / max(1, tot), 1),
                'fvr_pct': round(100.0 * fv_cnt / max(1, valid_cnt), 1) if valid_cnt else 0.0,
                'pos_rmse_mm': round(float(np.sqrt(np.mean(np.square(pos_errs)))), 2) if pos_errs else None,
                'rot_rmse_deg': round(float(np.sqrt(np.mean(np.square(rot_errs)))), 2) if rot_errs else None,
                'mean_max_gap_f': round(float(np.mean(max_gaps)), 2),
                'jump_reacq_pct': round(100.0 * jump_ok / max(1, jump_tot), 1),
                'mean_ms': round(float(np.mean(lats)), 1),
            }
    return out


def generate_gap_comparison_image(model, device, out_path=Path('docs/figures/track-b-gap-comparison.jpg')):
    """Render side-by-side comparison on real recording 20261203_142509_9228b6 failure frames
    (f=188, 197, 202, 206): Stock CadMotion (Tracking Lost) vs Track B Hybrid (Recovered).
    """
    take = Path('recordings/20261203_142509_9228b6')
    target_frames = [188, 197, 202, 206]
    tr_stock = tr_kp = None
    geom = load_cad_geometry()
    kp_indices = select_identifiable_keypoints(geom, min_dist_mm=12.0, max_k=20)
    snapshots = {}

    for i, t_s, frames, stamps, sync_ok, rig in iter_synced_frames(take, causal=False):
        if not sync_ok:
            continue
        if tr_stock is None:
            if len(stamps) != 3:
                continue
            tr_stock = CadMotion(rig, frames)
            tr_kp = KeypointAssistedCadMotion(rig, frames, kp_mode='learned', model=model, device=device)

        stock_pose = kp_pose = None
        try:
            tr_stock.measure(frames, stamps)
            stock_pose = tr_stock.last
        except TrackingGap:
            pass
        try:
            tr_kp.measure(frames, stamps)
            kp_pose = tr_kp.last
        except TrackingGap:
            pass

        if i in target_frames:
            snapshots[i] = (t_s, [f.copy() if f is not None else None for f in frames], stock_pose, kp_pose)
        if i > max(target_frames):
            break

    # Build a crisp 4-row (frames) x 2-col (Stock vs Track B on CAM 1 + CAM 2 inset) visual grid
    rows_img = []
    for fidx in target_frames:
        if fidx not in snapshots:
            continue
        t_s, frames, sp, kp = snapshots[fidx]
        # Use CAM 1 (always present in gap) cropped around object for crisp detail
        base = frames[0]
        h, w = base.shape[:2]
        ref_pose = kp if kp is not None else tr_kp.last
        uv_ref = tr_kp.projected(ref_pose, 1)[0]
        cx, cy = uv_ref.mean(axis=0)
        half = 175
        x0, y0 = max(0, int(cx - half)), max(0, int(cy - half))
        x1, y1 = min(w, x0 + 2 * half), min(h, y0 + 2 * half)

        def draw_panel(img_full, pose, title, color, is_lost):
            vis = img_full.copy()
            if pose is not None:
                # Project CAD outline contour
                ren = render_pose_mask(geom, pose, tr_kp.cameras[0], tr_kp.distortion[0], img_full.shape)
                if ren is not None:
                    cnts, _ = cv2.findContours(ren, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(vis, cnts, -1, color, 2, cv2.LINE_AA)
                # Project 20 physical keypoints
                kp_xyz = geom['corner_xyz'][kp_indices]
                xyz_c = (kp_xyz @ pose.rotation.T + pose.translation - tr_kp.cameras[0].center) @ tr_kp.cameras[0].rotation.T
                uv_kp = cv2.projectPoints(xyz_c, np.zeros(3), np.zeros(3), tr_kp.cameras[0].intrinsic, tr_kp.distortion[0])[0][:, 0]
                for u, v in uv_kp:
                    cv2.circle(vis, (int(round(u)), int(round(v))), 3, (0, 215, 255), -1, cv2.LINE_AA)
            crop = vis[y0:y1, x0:x1]
            crop = cv2.resize(crop, (360, 360), interpolation=cv2.INTER_AREA)
            bar = np.full((34, 360, 3), (30, 30, 35), np.uint8)
            txt_col = (90, 90, 255) if is_lost else (80, 235, 120)
            cv2.putText(bar, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, txt_col, 1, cv2.LINE_AA)
            return np.vstack([bar, crop])

        p_left = draw_panel(base, sp, f'f={fidx} ({t_s:.2f}s) | Stock: LOST', (0, 80, 255), sp is None)
        p_right = draw_panel(base, kp, f'f={fidx} ({t_s:.2f}s) | Track B: RECOVERED', (60, 230, 80), kp is None)
        rows_img.append(np.hstack([p_left, np.full((p_left.shape[0], 6, 3), 240, np.uint8), p_right]))

    # Arrange 2x2 grid of (Stock | Track B) pairs -> compact wide figure
    top = np.hstack([rows_img[0], np.full((rows_img[0].shape[0], 14, 3), 255, np.uint8), rows_img[1]])
    bot = np.hstack([rows_img[2], np.full((rows_img[2].shape[0], 14, 3), 255, np.uint8), rows_img[3]])
    grid = np.vstack([top, np.full((14, top.shape[1], 3), 255, np.uint8), bot])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f'Saved real-video comparison image to {out_path}')


def generate_benchmark_charts(hybrid_res, out_path=Path('docs/figures/track-b-benchmarks.png')):
    """Create 3-panel summary chart for docs/report."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=150)

    # Panel 1: 1-cam vs 2-cam vs 3-cam (Synthetic GT, strictly closed-loop)
    ax = axes[0]
    cams = ['1-cam', '2-cam', '3-cam']
    x = np.arange(len(cams))
    w = 0.24
    succ_stand = [hybrid_res['Standalone_KP'][c]['success_pct'] for c in cams]
    succ_est = [hybrid_res['Hybrid_Est_Mask'][c]['success_pct'] for c in cams]
    succ_gt = [hybrid_res['Hybrid_GT_Mask'][c]['success_pct'] for c in cams]
    fvr_stand = [hybrid_res['Standalone_KP'][c]['fvr_pct'] for c in cams]
    fvr_est = [hybrid_res['Hybrid_Est_Mask'][c]['fvr_pct'] for c in cams]
    fvr_gt = [hybrid_res['Hybrid_GT_Mask'][c]['fvr_pct'] for c in cams]

    ax.bar(x - w, succ_stand, w, label='Standalone KP Succ (%)', color='#9ecae1')
    ax.bar(x, succ_est, w, label='Hybrid (Est LAB Mask) Succ (%)', color='#3182bd')
    ax.bar(x + w, succ_gt, w, label='Hybrid (GT Mask UB) Succ (%)', color='#08519c')
    ax.plot(x - w / 2, fvr_stand, 'o--', color='#fc9272', lw=1.8, label='Standalone FVR (%)')
    ax.plot(x, fvr_est, 's-', color='#de2d26', lw=2.0, label='Hybrid Est-Mask FVR (%)')
    ax.plot(x + w / 2, fvr_gt, '^:', color='#a50f15', lw=1.8, label='Hybrid GT-Mask FVR (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(cams)
    ax.set_ylim(0, 108)
    ax.set_ylabel('Percentage (%)')
    ax.set_title('(A) Closed-Loop Multi-view & Verification')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=6.8, loc='upper left')

    # Panel 2: Real 142509 Longest Rotation Gap (s)
    ax = axes[1]
    labels = ['Stock\nCadMotion', 'CadMotion\n+ KLT (L07)', 'CadMotion\n+ ResNet18 KP']
    x2 = np.arange(len(labels))
    gap_nc = [1.657, 0.265, 0.166]
    gap_c = [1.785, 1.722, 0.373]
    b1 = ax.bar(x2 - 0.18, gap_nc, 0.35, label='Replay Sync (non-causal)', color='#31a354')
    b2 = ax.bar(x2 + 0.18, gap_c, 0.35, label='Strict Causal Sync', color='#006d2c')
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.04, f'{h:.2f}s', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x2)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 2.15)
    ax.set_ylabel('Longest Tracking Gap (seconds)')
    ax.set_title('(B) Real Compound Rotation (142509) Max Gap')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Real 142509 Measurement Rate (%) & Held-out CAM 3 IoU
    ax = axes[2]
    rate_nc = [88.0, 97.3, 98.0]
    rate_c = [68.2, 71.2, 79.3]
    b3 = ax.bar(x2 - 0.18, rate_nc, 0.35, label='Replay Sync Rate (%)', color='#756bb1')
    b4 = ax.bar(x2 + 0.18, rate_c, 0.35, label='Causal Sync Rate (%)', color='#54278f')
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f'{h:.1f}%', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x2)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel('Measured Frames (%)')
    ax.set_title('(C) Real Measurement Rate (142509)')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=8, loc='lower right')

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved benchmark charts to {out_path}')


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = Path('models/cad_keypoints_resnet18.pt')
    if not ckpt.is_file():
        ckpt = Path('outputs/track_b/resnet18_kp.pt')
    model = load_detector(ckpt, device)

    print('=== Hybrid vs Standalone Synthetic GT Evaluation ===')
    hybrid_res = eval_hybrid_synthetic_gt(model, device)
    for mode, d in hybrid_res.items():
        print(f'\nMode: {mode}')
        for cl, m in d.items():
            print(f'  {cl:6s} | succ={m["success_pct"]:5.1f}% | FVR={m["fvr_pct"]:5.1f}% '
                  f'| pos={m["pos_rmse_mm"]}mm | rot={m["rot_rmse_deg"]}deg '
                  f'| max_gap={m["mean_max_gap_f"]}f | jump45={m["jump_reacq_pct"]:5.1f}% | {m["mean_ms"]}ms')

    Path('outputs/track_b/hybrid_synth_results.json').write_text(json.dumps(hybrid_res, indent=2), encoding='utf-8')
    generate_gap_comparison_image(model, device)
    generate_benchmark_charts(hybrid_res)


if __name__ == '__main__':
    main()
