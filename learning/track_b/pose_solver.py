"""Unified 1/2/3-camera physical keypoint pose estimator (L07: RANSAC PnP + Least Squares)
and non-learning KLT optical-flow correspondence baseline.
"""
import cv2
import numpy as np

from pose.fusion import Pose
from rig.silhouette_pose import pose_step


def _reproject(pose, kp_xyz, cam, dist):
    xyz = (kp_xyz @ pose.rotation.T + pose.translation - cam.center) @ cam.rotation.T
    uv, jac = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), cam.intrinsic, dist)
    return uv[:, 0], xyz[:, 2], jac[:, 3:6].reshape(-1, 2, 3)


def _refine_multiview_ls(init_pose, observations, kp_xyz, cameras, distortions,
                         inlier_thresh=10.0, max_iters=8):
    """Damped Huber-weighted Gauss-Newton (Least Squares) minimizing 2D reprojection error
    across 1, 2, or 3 cameras simultaneously.
    """
    pose = init_pose
    for _ in range(max_iters):
        rows_J = []
        rows_r = []
        rows_w = []
        for slot, (uv_obs, mask, conf) in observations.items():
            idx = np.flatnonzero(mask)
            if len(idx) == 0:
                continue
            cam = cameras[slot - 1]
            dist = distortions[slot - 1]
            uv_pred, z, jac = _reproject(pose, kp_xyz[idx], cam, dist)
            valid = z > 0.05
            if not np.any(valid):
                continue
            idx = idx[valid]
            uv_pred = uv_pred[valid]
            jac = jac[valid]
            res = uv_obs[idx] - uv_pred  # (N, 2)
            err = np.linalg.norm(res, axis=1)
            keep = err <= inlier_thresh
            if not np.any(keep):
                continue
            idx = idx[keep]
            res = res[keep]
            jac = jac[keep]
            err = err[keep]
            w_conf = np.sqrt(np.clip(conf[idx], 0.1, 1.0))
            w_huber = np.sqrt(np.minimum(1.0, 3.0 / np.maximum(err, 1e-6)))
            w = w_conf * w_huber

            # Chain rule: d(uv)/d(dtheta_world, dt_world)
            offsets = kp_xyz[idx] @ pose.rotation.T  # (N, 3)
            # J_cam = jac @ cam.rotation -> (N, 2, 3) = d(uv)/d(X_world)
            J_t = jac @ cam.rotation
            # delta(R P) = dtheta x offsets = - [offsets]_x dtheta -> d(uv)/d(dtheta) = J_t @ (-[offsets]_x)
            # For each row d in J_t: d . (dtheta x o) = (o x d) . dtheta
            J_r = np.cross(offsets[:, None, :], J_t)
            J = np.concatenate((J_r, J_t), axis=-1)  # (N, 2, 6)

            rows_J.append(J.reshape(-1, 6))
            rows_r.append(res.reshape(-1))
            rows_w.append(np.repeat(w, 2))

        if not rows_J:
            return None
        J_all = np.concatenate(rows_J, axis=0)
        r_all = np.concatenate(rows_r, axis=0)
        w_all = np.concatenate(rows_w, axis=0)
        if len(r_all) < 8:
            return None

        # Conditioning check (rotation scaled by 20 for ~50mm object radius)
        Jw = J_all * w_all[:, None]
        sv = np.linalg.svd(Jw * np.array([20.0, 20.0, 20.0, 1.0, 1.0, 1.0]), compute_uv=False)
        if sv[-1] < sv[0] / 250.0:
            return None

        # Levenberg-Marquardt damping for stability
        H = Jw.T @ Jw + np.diag([1e-2, 1e-2, 1e-2, 1e-4, 1e-4, 1e-4])
        g = Jw.T @ (r_all * w_all)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None
        step_scale = min(1.0, 0.25 / max(np.linalg.norm(step[:3]), 1e-9))
        step = step * step_scale
        pose = pose_step(pose, step)
        if np.linalg.norm(step[:3]) < 5e-4 and np.linalg.norm(step[3:]) < 1e-4:
            break
    return pose


def _score_pose(pose, observations, kp_xyz, cameras, distortions, inlier_px=8.0):
    inliers = 0
    total_cost = 0.0
    errs = []
    used_cams = []
    for slot, (uv_obs, mask, conf) in observations.items():
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            continue
        cam = cameras[slot - 1]
        dist = distortions[slot - 1]
        uv_pred, z, _ = _reproject(pose, kp_xyz[idx], cam, dist)
        valid = z > 0.05
        if not np.any(valid):
            continue
        err = np.linalg.norm(uv_obs[idx[valid]] - uv_pred[valid], axis=1)
        inl = err <= inlier_px
        n_inl = int(inl.sum())
        if n_inl > 0:
            used_cams.append(slot)
            inliers += n_inl
            errs.extend(err[inl].tolist())
        total_cost += float(np.minimum(err, inlier_px * 2.0).sum())
    med_err = float(np.median(errs)) if errs else 999.0
    return inliers, med_err, total_cost, tuple(sorted(used_cams))


def solve_multiview_keypoints(observations, kp_xyz, cameras, distortions, *,
                              prior_pose=None, inlier_px=8.0, min_inliers=None,
                              max_median_err=6.0):
    """Estimate 6-DoF Pose in CAM 01 world frame from 1, 2, or 3 camera keypoint observations.

    Args:
        observations: dict {slot (1..3): (uv_obs (K,2), vis_mask (K,), conf (K,))}
        kp_xyz: (K, 3) float64 3D physical coordinates in object frame (meters)
        cameras: list of 3 calibrated Camera objects
        distortions: list of 3 distortion arrays
    Returns:
        dict with pose, inliers, median_err_px, used_cams, or None if validation fails.
    """
    n_cams_active = sum(1 for _, (_, m, _) in observations.items() if np.any(m))
    if n_cams_active == 0:
        return None
    if min_inliers is None:
        min_inliers = 5 if n_cams_active == 1 else 6

    candidates = []
    if prior_pose is not None:
        candidates.append(prior_pose)

    # Generate RANSAC PnP hypotheses from each camera with >= 4 keypoints
    for slot, (uv_obs, mask, conf) in observations.items():
        idx = np.flatnonzero(mask)
        if len(idx) < 4:
            continue
        cam = cameras[slot - 1]
        dist = distortions[slot - 1]
        pts3d = kp_xyz[idx].astype(np.float64)
        pts2d = uv_obs[idx].astype(np.float64)
        for flag in (cv2.SOLVEPNP_EPNP, cv2.SOLVEPNP_SQPNP):
            try:
                ok, rvec, tvec, _ = cv2.solvePnPRansac(
                    pts3d, pts2d, cam.intrinsic, dist,
                    iterationsCount=120, reprojectionError=inlier_px,
                    confidence=0.99, flags=flag,
                )
            except cv2.error:
                continue
            if not ok or not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
                continue
            R_c, _ = cv2.Rodrigues(rvec)
            t_c = tvec.ravel()
            if t_c[2] <= 0.05 or t_c[2] > 5.0:
                continue
            # Convert camera-frame pose to CAM 01 world frame:
            # X_c = cam.rotation @ (R_w @ P + t_w - cam.center) = R_c @ P + t_c
            R_w = cam.rotation.T @ R_c
            t_w = cam.rotation.T @ t_c + cam.center
            candidates.append(Pose(R_w, t_w))

    if not candidates:
        return None

    # Pick top 2 hypotheses by multi-view consensus and refine with multi-view Least Squares
    scored = []
    for cand in candidates:
        inl, med, cost, uc = _score_pose(cand, observations, kp_xyz, cameras, distortions, inlier_px=inlier_px * 1.5)
        scored.append((-inl, cost, cand))
    scored.sort(key=lambda x: (x[0], x[1]))

    best = None
    for _, _, seed in scored[:2]:
        refined = _refine_multiview_ls(seed, observations, kp_xyz, cameras, distortions,
                                       inlier_thresh=inlier_px * 1.5, max_iters=8)
        if refined is None:
            continue
        # Tight second pass
        refined2 = _refine_multiview_ls(refined, observations, kp_xyz, cameras, distortions,
                                        inlier_thresh=inlier_px, max_iters=6)
        pose = refined2 if refined2 is not None else refined
        inl, med, cost, uc = _score_pose(pose, observations, kp_xyz, cameras, distortions, inlier_px=inlier_px)
        if inl < min_inliers or med > max_median_err:
            continue
        # Physical workspace depth sanity across active cameras
        if any(((pose.translation - cameras[s - 1].center) @ cameras[s - 1].rotation[2]) <= 0.1 for s in uc):
            continue
        if best is None or (inl, -med) > (best['inliers'], -best['median_err_px']):
            best = {
                'pose': pose,
                'inliers': inl,
                'median_err_px': med,
                'used_cams': uc,
            }
    return best


class KltKeypointBaseline:
    """Non-learning L07 baseline: projects visible CAD keypoints from last valid pose,
    tracks them with forward-backward Lucas-Kanade optical flow (KLT), and solves pose
    using the EXACT SAME solve_multiview_keypoints() estimator.
    """
    def __init__(self, geom, kp_indices, cameras, distortions, fb_thresh=2.0):
        self.geom = geom
        self.kp_indices = kp_indices
        self.kp_xyz = geom['corner_xyz'][kp_indices]
        self.cameras = cameras
        self.distortions = distortions
        self.fb_thresh = fb_thresh
        self.prev_grays = {}
        self.last_pose = None

    def reset(self, init_pose, init_frames):
        self.last_pose = init_pose
        self.prev_grays = {
            s: cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
            for s, f in init_frames.items() if f is not None
        }

    def step(self, frames_dict, active_slots=(1, 2, 3)):
        from learning.track_b.keypoints import project_and_visibility
        if self.last_pose is None:
            return None

        cur_grays = {
            s: cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
            for s, f in frames_dict.items() if f is not None and s in active_slots
        }
        observations = {}
        k = len(self.kp_indices)
        for s, cur_g in cur_grays.items():
            prev_g = self.prev_grays.get(s)
            if prev_g is None:
                continue
            uv_prev, vis_prev, _ = project_and_visibility(
                self.geom, self.last_pose, self.cameras[s - 1], self.distortions[s - 1],
                prev_g.shape, kp_indices=self.kp_indices,
            )
            idx = np.flatnonzero(vis_prev)
            if len(idx) < 4:
                continue
            p0 = uv_prev[idx].reshape(-1, 1, 2).astype(np.float32)
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(
                prev_g, cur_g, p0, None, winSize=(21, 21), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
            )
            p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(
                cur_g, prev_g, p1, None, winSize=(21, 21), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
            )
            fb_err = np.linalg.norm((p0 - p0_back).reshape(-1, 2), axis=1)
            ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err <= self.fb_thresh)

            uv_obs = np.zeros((k, 2), dtype=np.float64)
            mask = np.zeros(k, dtype=bool)
            conf = np.zeros(k, dtype=np.float64)
            if np.any(ok):
                good_idx = idx[ok]
                uv_obs[good_idx] = p1.reshape(-1, 2)[ok]
                mask[good_idx] = True
                conf[good_idx] = np.clip(1.0 - fb_err[ok] / (self.fb_thresh * 2.0), 0.2, 1.0)
            observations[s] = (uv_obs, mask, conf)

        res = solve_multiview_keypoints(
            observations, self.kp_xyz, self.cameras, self.distortions,
            prior_pose=self.last_pose,
        )
        # Update KLT reference only when pose is verified (prevents drift accumulation)
        if res is not None:
            self.last_pose = res['pose']
            for s, g in cur_grays.items():
                self.prev_grays[s] = g
        return res
