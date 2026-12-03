"""Train ResNet-18 CAD Physical Keypoint Detector with trajectory- and background-independent splits."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from rig.common import load_json
from rig.live_cuboid import calibrated_views
from learning.track_b.detector import (
    ResNetKeypointDetector,
    keypoint_loss,
    predict_roi_keypoints,
    preprocess_bgr_batch,
)
from learning.track_b.keypoints import load_cad_geometry, select_identifiable_keypoints
from learning.track_b.pose_solver import solve_multiview_keypoints
from learning.track_b.synth_data import (
    build_roi_dataset,
    extract_roi_sample,
    load_background_pool,
    render_cad_on_bg,
    sample_smooth_trajectory,
)


def evaluate_val(model, loader, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    pix_errs = []
    tp = fp = fn = 0
    with torch.no_grad():
        for xb, uvb, visb in loader:
            xb, uvb, visb = xb.to(device), uvb.to(device), visb.to(device)
            coords, vis_logits, hm_logits = model(xb)
            loss, _ = keypoint_loss(coords, vis_logits, hm_logits, uvb, visb)
            total_loss += float(loss)
            n_batches += 1
            mask = visb > 0.5
            if mask.any():
                err = torch.linalg.norm(coords[mask] - uvb[mask], dim=-1)
                pix_errs.append(err.cpu().numpy())
            pred_v = (torch.sigmoid(vis_logits) >= 0.5)
            gt_v = mask
            tp += int((pred_v & gt_v).sum())
            fp += int((pred_v & ~gt_v).sum())
            fn += int((~pred_v & gt_v).sum())
    mean_err = float(np.mean(np.concatenate(pix_errs))) if pix_errs else 999.0
    med_err = float(np.median(np.concatenate(pix_errs))) if pix_errs else 999.0
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    return total_loss / max(1, n_batches), mean_err, med_err, f1


def quick_pnp_check(model, device, n_frames=15, seed=999):
    """Verify end-to-end detector -> multi-view RANSAC PnP connection on unseen test backgrounds."""
    rig = load_json(Path('recordings/20261203_142509_9228b6/calibration.json'))['rig']
    cams = calibrated_views(rig)
    dists = [np.asarray(d) for d in rig['D']]
    geom = load_cad_geometry()
    kp_indices = select_identifiable_keypoints(geom, min_dist_mm=12.0, max_k=20)
    kp_xyz = geom['corner_xyz'][kp_indices]
    bgs = load_background_pool('test', per_session=6)
    rng = np.random.default_rng(seed)
    traj = sample_smooth_trajectory(n_frames, rng)

    model.eval()
    ok_cnt = 0
    pos_errs, rot_errs = [], []
    for pose in traj:
        obs = {}
        for s in (1, 2, 3):
            bg = bgs[int(rng.integers(0, len(bgs)))]
            img, uv_gt, vis_gt, _, bbox = render_cad_on_bg(
                geom, kp_indices, pose, cams[s - 1], dists[s - 1], bg, rng,
                add_occluder=True, add_noise=True,
            )
            if bbox is None:
                continue
            crop, meta, _, _ = extract_roi_sample(img, bbox, rng=None)
            uv_p, mask_p, conf_p = predict_roi_keypoints(model, crop, meta, device, vis_thresh=0.5)
            obs[s] = (uv_p, mask_p, conf_p)
        res = solve_multiview_keypoints(obs, kp_xyz, cams, dists, prior_pose=None)
        if res is not None:
            p = res['pose']
            pe = float(np.linalg.norm(p.translation - pose.translation) * 1000)
            re = float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(p.rotation @ pose.rotation.T)[0])))
            pos_errs.append(pe)
            rot_errs.append(re)
            if pe <= 20.0 and re <= 8.0:
                ok_cnt += 1
    return {
        'success_rate': round(100.0 * ok_cnt / max(1, n_frames), 1),
        'valid_rate': round(100.0 * len(pos_errs) / max(1, n_frames), 1),
        'pos_rmse_mm': round(float(np.sqrt(np.mean(np.square(pos_errs)))), 2) if pos_errs else None,
        'rot_rmse_deg': round(float(np.sqrt(np.mean(np.square(rot_errs)))), 2) if rot_errs else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sanity', action='store_true', help='Run small-scale sanity check')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--out', type=Path, default=Path('outputs/track_b'))
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    if args.sanity:
        n_tr_traj, f_tr = 16, 25   # ~400 train ROIs
        n_va_traj, f_va = 5, 20    # ~100 val ROIs
        epochs = args.epochs or 15
        ckpt_name = 'resnet18_kp_sanity.pt'
        cache_path = None
    else:
        # Dense SO(3) coverage: 550 independent train trajectories x 8 frames (~4,400 ROIs),
        # strictly separated from 40 val trajectories x 12 frames (~480 ROIs) on unseen val backgrounds.
        n_tr_traj, f_tr = 550, 8
        n_va_traj, f_va = 40, 12
        epochs = args.epochs or 45
        ckpt_name = 'resnet18_kp.pt'
        cache_path = args.out / 'synth_cache.npz'

    args.out.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    if cache_path is not None and cache_path.exists():
        d = np.load(cache_path)
        tr_imgs, tr_uv, tr_vis = d['tr_imgs'], d['tr_uv'], d['tr_vis']
        va_imgs, va_uv, va_vis = d['va_imgs'], d['va_uv'], d['va_vis']
        print(f'Loaded cached datasets in {perf_counter() - t0:.1f}s: train={len(tr_imgs)}, val={len(va_imgs)}')
    else:
        tr_imgs, tr_uv, tr_vis = build_roi_dataset('train', n_tr_traj, f_tr, seed=101)
        va_imgs, va_uv, va_vis = build_roi_dataset('val', n_va_traj, f_va, seed=202)
        print(f'Generated datasets in {perf_counter() - t0:.1f}s: train={len(tr_imgs)}, val={len(va_imgs)}')
        if cache_path is not None:
            np.savez(cache_path, tr_imgs=tr_imgs, tr_uv=tr_uv, tr_vis=tr_vis,
                     va_imgs=va_imgs, va_uv=va_uv, va_vis=va_vis)

    tr_ds = TensorDataset(preprocess_bgr_batch(tr_imgs), torch.from_numpy(tr_uv), torch.from_numpy(tr_vis))
    va_ds = TensorDataset(preprocess_bgr_batch(va_imgs), torch.from_numpy(va_uv), torch.from_numpy(va_vis))
    tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=64, shuffle=False)

    model = ResNetKeypointDetector(num_keypoints=tr_uv.shape[1], pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ckpt_path = args.out / ckpt_name
    best_err = 999.0
    patience = 12
    no_improve = 0
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, uvb, visb in tr_loader:
            xb, uvb, visb = xb.to(device), uvb.to(device), visb.to(device)
            optimizer.zero_grad()
            coords, vis_logits, hm_logits = model(xb)
            loss, _ = keypoint_loss(coords, vis_logits, hm_logits, uvb, visb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.detach())
        scheduler.step()
        va_loss, mean_px, med_px, vis_f1 = evaluate_val(model, va_loader, device)
        history.append({'epoch': ep, 'train_loss': round(tr_loss / len(tr_loader), 4),
                        'val_loss': round(va_loss, 4), 'val_mean_px': round(mean_px, 2),
                        'val_med_px': round(med_px, 2), 'val_vis_f1': round(vis_f1, 4)})
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f'Epoch {ep:2d}/{epochs} | tr_loss={tr_loss/len(tr_loader):.4f} | '
                  f'va_loss={va_loss:.4f} | roi_err={mean_px:.2f}px (med {med_px:.2f}px) | vis_F1={vis_f1:.3f}')
        if mean_px < best_err:
            best_err = mean_px
            no_improve = 0
            torch.save({'state_dict': model.state_dict(), 'num_keypoints': tr_uv.shape[1],
                        'best_val_mean_px': best_err, 'val_vis_f1': vis_f1}, ckpt_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f'Early stopping at epoch {ep} (best val_mean_px={best_err:.2f}px)')
                break

    # Load best checkpoint and run end-to-end PnP sanity verification
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt['state_dict'])
    pnp_res = quick_pnp_check(model, device, n_frames=15)
    print(f'End-to-end 3-cam PnP check (unseen test bg/traj, NO prior): {pnp_res}')
    (args.out / (ckpt_name.replace('.pt', '_history.json'))).write_text(
        json.dumps({'history': history, 'pnp_check': pnp_res}, indent=2), encoding='utf-8'
    )


if __name__ == '__main__':
    main()
