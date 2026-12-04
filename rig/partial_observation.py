"""Partial-pixel observation fusion and partial-face KLT seeding from failed views.

When full silhouette/contour recognition fails in one camera of a multi-view rig
(e.g., due to partial occlusion by a hand, clamp, or obstacle), 2-camera fallback
normally discards 100% of the failed camera's pixels. This module investigates
extracting and fusing surviving unoccluded edge/pixel observations from that
excluded view around the verified 2-camera pose estimate.

Three candidate-selection regimes are explicitly separated for controlled ablation:
- ``proximity``: Naive model-proximity normal hits (tests correspondence ambiguity).
- ``geometric``: Appearance-agnostic single-peak + polarity-coherent + intra-edge
  collinear line support with uncertainty weighting (generalizes beyond black objects).
- ``photometric``: Adds specimen-specific dark/achromatic interior vs bright exterior
  gating (tailored to the matte-black test cuboid, limited on arbitrary objects).
"""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from pose.fusion import EDGES, EDGE_AXES, SIGNS, Pose, project
from rig.frame_detector import SCALE, protrudes_into_background
from rig.silhouette_pose import EDGE_FRACTIONS, NORMAL_OFFSETS, image_jacobian, pose_step, shift_pose


@dataclass(frozen=True)
class PartialFusionConfig:
    mode: str = "geometric"          # "none" | "proximity" | "geometric" | "photometric"
    max_skew_s: float = 0.045        # Maximum |t_k - t_ref| for the failed 3rd view
    max_residual_px: float = 3.2     # Maximum full-resolution normal residual |r|
    min_edge_inliers: int = 5        # Out of 11 interior fractions per 3D edge
    collinear_mad_px: float = 0.90   # Max residual from intra-edge affine fit a + b*f
    max_edge_slope_px: float = 2.6   # Max |b| across one edge in full-res pixels
    ambiguity_band_px: float = 4.5   # Reject sample if >=2 Canny peaks appear within +/-band
    weight_3rd: float = 0.35         # Base Fisher weight of partial 3rd view vs verified 2 views
    cal_sigma_px: float = 1.6        # Assumed 3rd-view calibration floor (px) for adaptive weighting
    adaptive_weight: bool = True     # Down-weight 3rd view when residual scatter or cal floor is high
    weak_subspace_only: bool = False # Project 3rd-view gradient onto weak 2-cam translational subspace
    trust_trans_m: float = 0.003     # 3.0 mm trust-region cap on translation step
    trust_rot_deg: float = 2.0       # 2.0 deg trust-region cap on rotation step
    damping_rot: float = 6.0         # Tikhonov damping on rotational rad
    damping_trans: float = 35.0      # Tikhonov damping on translational m
    # Specimen-specific photometric thresholds (used ONLY when mode == "photometric")
    dark_interior_max: float = 95.0
    max_interior_chroma: float = 16.0
    min_boundary_contrast: float = 28.0


@dataclass
class PartialObservationDiagnostics:
    applied: bool
    mode: str
    third_cam_idx: int
    dt_ms: float
    visible_edges: int
    accepted_edges: int
    accepted_samples: int
    raw_proximity_samples: int
    step_trans_mm: float
    step_rot_deg: float
    trust_clipped: bool
    effective_weight: float
    cond_2cam_trans: float
    depth_info_gain_ratio: float
    median_abs_res_3rd_before_px: float
    median_abs_res_3rd_after_px: float
    rms_2cam_before_px: float
    rms_2cam_after_px: float


def _huber_weights(residual: np.ndarray, delta: float = 2.5) -> np.ndarray:
    abs_r = np.maximum(np.abs(residual), 1e-8)
    return np.minimum(1.0, delta / abs_r)


def _edge_visibility_and_silhouette(box, pose: Pose, camera) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (visible_edge_ids, is_silhouette_edge, uv_vertices) in full-res pixels."""
    vertices = box.vertices
    uv, depth = project(vertices, pose, camera)
    inside = depth > 0
    if camera.image_size is not None:
        inside &= np.all((uv >= 0) & (uv < camera.image_size), axis=1)
    camera_local = pose.rotation.T @ (camera.center - pose.translation)
    front_faces = SIGNS * camera_local > np.asarray(box.size_m) / 2
    edge_faces = front_faces[EDGES[:, 0]].copy()
    edge_faces[np.arange(len(EDGES)), EDGE_AXES] = False
    face_counts = np.sum(edge_faces, axis=1)
    spans = np.linalg.norm(uv[EDGES[:, 1]] - uv[EDGES[:, 0]], axis=1)
    vis_mask = np.all(inside[EDGES], axis=1) & (face_counts >= 1) & (spans >= 10.0)
    vis_ids = np.flatnonzero(vis_mask)
    is_sil = face_counts[vis_ids] == 1
    return vis_ids, is_sil, uv


def extract_partial_third_view(
    full_detector,
    pose_k: Pose,
    cam_idx: int,
    gradient: tuple[np.ndarray, np.ndarray, np.ndarray],
    scale: float = SCALE,
    *,
    gray_full: np.ndarray | None = None,
    bgr_full: np.ndarray | None = None,
    config: PartialFusionConfig = PartialFusionConfig(),
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """Extract partial subpixel edge residuals and Jacobians from excluded camera ``cam_idx``.

    Returns ``(residuals_px, jacobians, n_visible_edges, n_accepted_edges, n_raw_proximity_hits)``.
    """
    cam = full_detector.cameras[cam_idx]
    gx, gy, canny = gradient
    vis_ids, is_sil, uv_verts = _edge_visibility_and_silhouette(full_detector.geometry.box, pose_k, cam)
    if not vis_ids.size:
        return np.empty(0), np.empty((0, 6)), 0, 0, 0

    segments_full = full_detector.geometry.pixels(pose_k, cam_idx)[EDGES[vis_ids]]
    center_2d = uv_verts.mean(axis=0)
    direction = segments_full[:, 1] - segments_full[:, 0]
    normals = direction[:, [1, 0]] * np.array([-1.0, 1.0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    # Orient normals consistently outward from projected polyhedron centroid
    midpoints = 0.5 * (segments_full[:, 0] + segments_full[:, 1])
    outward_sign = np.where(np.sum((midpoints - center_2d) * normals, axis=1) >= 0.0, 1.0, -1.0)
    normals *= outward_sign[:, None]

    ends = full_detector.vertices[EDGES[vis_ids]]
    fracs_1d = EDGE_FRACTIONS.ravel()  # length 11 in [0.12, 0.88]
    offsets = ((1.0 - EDGE_FRACTIONS) * ends[:, 0, None] + EDGE_FRACTIONS * ends[:, 1, None]) @ pose_k.rotation.T
    xyz = (offsets + pose_k.translation - cam.center) @ cam.rotation.T
    uv_raw, jac_raw = cv2.projectPoints(
        xyz.reshape(-1, 3), np.zeros(3), np.zeros(3), cam.intrinsic, full_detector.geometry.dist[cam_idx]
    )
    uv_full = uv_raw.reshape(len(vis_ids), len(fracs_1d), 2)
    uv_scaled = (uv_full + 0.5) * scale - 0.5
    jac_reshaped = jac_raw[:, 3:6].reshape(len(vis_ids), len(fracs_1d), 2, 3)

    scan = np.rint(uv_scaled[:, :, None] + normals[:, None, None] * NORMAL_OFFSETS[None, None, :, None]).astype(int)
    x, y = scan[..., 0], scan[..., 1]
    h, w = canny.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x_clip, y_clip = x.clip(0, w - 1), y.clip(0, h - 1)
    dx, dy = gx[y_clip, x_clip], gy[y_clip, x_clip]
    normal_grad = dx * normals[:, 0, None, None] + dy * normals[:, 1, None, None]
    hits = inside & (canny[y_clip, x_clip] > 0) & (normal_grad ** 2 > 0.70 * (dx ** 2 + dy ** 2))

    nearest = np.where(hits, np.abs(NORMAL_OFFSETS), 100).argmin(axis=2)
    rows_idx = np.arange(uv_scaled.shape[0])[:, None]
    cols_idx = np.arange(uv_scaled.shape[1])[None, :]
    xh = x[rows_idx, cols_idx, nearest]
    yh = y[rows_idx, cols_idx, nearest]
    base_off = (xh - uv_scaled[..., 0]) * normals[:, 0, None] + (yh - uv_scaled[..., 1]) * normals[:, 1, None]

    g_abs = np.abs(normal_grad)
    k_prev = np.maximum(nearest - 1, 0)
    k_next = np.minimum(nearest + 1, len(NORMAL_OFFSETS) - 1)
    g0 = g_abs[rows_idx, cols_idx, nearest]
    gm = g_abs[rows_idx, cols_idx, k_prev]
    gp = g_abs[rows_idx, cols_idx, k_next]
    denom = 2.0 * (gm - 2.0 * g0 + gp)
    valid_peak = (nearest > 0) & (nearest < len(NORMAL_OFFSETS) - 1) & (g0 >= gm) & (g0 >= gp) & (denom < -1e-5)
    delta_k = np.where(valid_peak, np.clip((gm - gp) / np.where(valid_peak, denom, -1.0), -0.5, 0.5), 0.0)
    residual_px = (base_off + delta_k) / scale
    grad_sign = np.sign(normal_grad[rows_idx, cols_idx, nearest])

    matched_prox = hits.any(axis=2) & (np.abs(residual_px) <= config.max_residual_px)
    raw_prox_count = int(matched_prox.sum())

    if config.mode == "proximity":
        keep = matched_prox
        accepted_edges = int(np.sum(keep.sum(axis=1) >= 1))
    else:
        # Geometric gating:
        # 1. Single-peak non-ambiguity within +/- ambiguity_band_px (scaled)
        band_scaled = config.ambiguity_band_px * scale
        in_band_hits = hits & (np.abs(NORMAL_OFFSETS)[None, None, :] <= band_scaled)
        # Merge adjacent 1-px Canny split responses before counting distinct edge peaks
        distinct_peaks = np.sum(
            in_band_hits & ~np.concatenate((np.zeros_like(in_band_hits[..., :1]), in_band_hits[..., :-1]), axis=2),
            axis=2,
        )
        unambiguous = matched_prox & (distinct_peaks == 1)

        # Optional photometric sample gating (ONLY in specimen-specific "photometric" mode)
        if config.mode == "photometric" and gray_full is not None:
            gh, gw = gray_full.shape[:2]
            # Sample at +/- 3.0 full-res pixels around the detected edge location
            edge_uv = uv_full + residual_px[:, :, None] * normals[:, None, :]
            in_xy = np.rint(edge_uv - 3.0 * normals[:, None, :]).astype(int)
            out_xy = np.rint(edge_uv + 3.0 * normals[:, None, :]).astype(int)
            in_valid = (
                (in_xy[..., 0] >= 0) & (in_xy[..., 0] < gw) & (in_xy[..., 1] >= 0) & (in_xy[..., 1] < gh)
                & (out_xy[..., 0] >= 0) & (out_xy[..., 0] < gw) & (out_xy[..., 1] >= 0) & (out_xy[..., 1] < gh)
            )
            ix, iy = in_xy[..., 0].clip(0, gw - 1), in_xy[..., 1].clip(0, gh - 1)
            ox, oy = out_xy[..., 0].clip(0, gw - 1), out_xy[..., 1].clip(0, gh - 1)
            i_in = gray_full[iy, ix].astype(float)
            i_out = gray_full[oy, ox].astype(float)
            # For silhouette edges, interior is dark and exterior is bright background;
            # for internal creases, both sides belong to the dark body.
            sil_ok = (i_in < config.dark_interior_max) & ((i_out - i_in) >= config.min_boundary_contrast)
            crease_ok = (i_in < config.dark_interior_max + 15.0) & (i_out < config.dark_interior_max + 15.0)
            photo_ok = in_valid & np.where(is_sil[:, None], sil_ok, crease_ok)
            if bgr_full is not None and bgr_full.ndim == 3:
                b_in = bgr_full[iy, ix, 0].astype(float)
                g_in = bgr_full[iy, ix, 1].astype(float)
                r_in = bgr_full[iy, ix, 2].astype(float)
                chroma_in = np.maximum(np.maximum(r_in, g_in), b_in) - np.minimum(np.minimum(r_in, g_in), b_in)
                photo_ok &= chroma_in <= config.max_interior_chroma
            unambiguous &= photo_ok

        keep = np.zeros_like(unambiguous)
        accepted_edges = 0
        for e_idx in range(len(vis_ids)):
            cand = np.flatnonzero(unambiguous[e_idx])
            if len(cand) < config.min_edge_inliers:
                continue
            # Enforce dominant gradient polarity along the same 3D edge
            signs_e = grad_sign[e_idx, cand]
            pos_n = int(np.sum(signs_e > 0))
            neg_n = int(np.sum(signs_e < 0))
            dom_sign = 1.0 if pos_n >= neg_n else -1.0
            cand = cand[signs_e == dom_sign]
            if len(cand) < config.min_edge_inliers:
                continue
            # Robust affine collinearity check r(f) ~ a + b * (f - 0.5)
            f_c = fracs_1d[cand] - 0.5
            r_c = residual_px[e_idx, cand]
            # RANSAC-like 2-point / Theil-Sen line fit on 5..11 1D samples
            best_inliers = None
            best_line = None
            for p_a in range(len(cand) - 1):
                for p_b in range(p_a + 1, len(cand)):
                    df = f_c[p_b] - f_c[p_a]
                    if abs(df) < 0.18:
                        continue
                    slope = (r_c[p_b] - r_c[p_a]) / df
                    if abs(slope) > config.max_edge_slope_px:
                        continue
                    intercept = r_c[p_a] - slope * f_c[p_a]
                    pred = intercept + slope * f_c
                    inl = np.abs(r_c - pred) <= config.collinear_mad_px
                    if best_inliers is None or int(inl.sum()) > int(best_inliers.sum()):
                        best_inliers = inl
                        best_line = (intercept, slope)
            if best_inliers is None or int(best_inliers.sum()) < config.min_edge_inliers:
                continue
            # Refit least-squares on the consensus set and verify tight scatter
            f_in = f_c[best_inliers]
            r_in = r_c[best_inliers]
            if np.ptp(f_in) < 0.24:
                continue
            design = np.column_stack((np.ones_like(f_in), f_in))
            a_ls, b_ls = np.linalg.lstsq(design, r_in, rcond=None)[0]
            if abs(b_ls) > config.max_edge_slope_px:
                continue
            final_inl = np.abs(r_c - (a_ls + b_ls * f_c)) <= config.collinear_mad_px
            if int(final_inl.sum()) < config.min_edge_inliers:
                continue
            mad = float(np.median(np.abs(r_c[final_inl] - (a_ls + b_ls * f_c[final_inl]))))
            if mad > config.collinear_mad_px:
                continue
            keep[e_idx, cand[final_inl]] = True
            accepted_edges += 1

    if not keep.any():
        return np.empty(0), np.empty((0, 6)), int(len(vis_ids)), 0, raw_prox_count

    jac_kept = image_jacobian(
        jac_reshaped[keep],
        cam,
        np.broadcast_to(normals[:, None, :], uv_full.shape)[keep],
        offsets[keep],
    )
    res_kept = residual_px[keep]
    return res_kept, jac_kept, int(len(vis_ids)), accepted_edges, raw_prox_count


def refine_with_partial_third_view(
    full_detector,
    pair_detector,
    pair_ids: tuple[int, int],
    pose_2cam: Pose,
    prepared: dict[int, tuple],
    stamps: dict[int, int] | None = None,
    *,
    frames_bgr: list[np.ndarray | None] | None = None,
    lin_vel: np.ndarray | None = None,
    ang_vel: np.ndarray | None = None,
    config: PartialFusionConfig = PartialFusionConfig(),
) -> tuple[Pose, list, PartialObservationDiagnostics]:
    """Fuse partial edge observations from the excluded 3rd view with a verified 2-camera pose.

    Preserves the verified 2-camera constraints directly in the joint Gauss-Newton normal
    equations while incorporating gated partial residuals from the failed 3rd camera.
    """
    from rig.silhouette_pose import observed_edges

    all_slots = tuple(range(len(full_detector.cameras)))
    excluded = [k for k in all_slots if k not in pair_ids]
    ref_stamp = min(stamps[i] for i in pair_ids) if stamps is not None else 0
    sub_dt_2 = [(stamps[i] - ref_stamp) * 1e-9 if stamps is not None else 0.0 for i in pair_ids]

    def eval_pair(p_ref: Pose):
        errs, jacs, ovs, oks = [], [], [], []
        for local_j, (slot_i, dt_i) in enumerate(zip(pair_ids, sub_dt_2)):
            gray_small = prepared[slot_i][1]
            grad_i = (
                cv2.Sobel(gray_small, cv2.CV_32F, 1, 0),
                cv2.Sobel(gray_small, cv2.CV_32F, 0, 1),
                prepared[slot_i][2],
            )
            p_i = shift_pose(p_ref, dt_i, lin_vel, ang_vel)
            err, jac, ov, ok = observed_edges(pair_detector, p_i, local_j, grad_i, SCALE, subpixel=True)
            if dt_i and ang_vel is not None and len(jac):
                jac = jac.copy()
                jac[:, :3] = jac[:, :3] @ cv2.Rodrigues(ang_vel * dt_i)[0]
            errs.append(err)
            jacs.append(jac)
            ovs.append(ov)
            oks.append(ok)
        return errs, jacs, ovs, oks

    errs_0, jacs_0, ovs_0, oks_0 = eval_pair(pose_2cam)
    r2_0 = np.concatenate(errs_0) if errs_0 else np.empty(0)
    rms_2_before = float(np.sqrt(np.mean(r2_0 ** 2))) if len(r2_0) else np.nan

    empty_diag = lambda k_idx=-1, dt_ms=0.0, vis_e=0, acc_e=0, acc_s=0, raw_s=0: PartialObservationDiagnostics(
        applied=False, mode=config.mode, third_cam_idx=k_idx, dt_ms=dt_ms,
        visible_edges=vis_e, accepted_edges=acc_e, accepted_samples=acc_s,
        raw_proximity_samples=raw_s, step_trans_mm=0.0, step_rot_deg=0.0,
        trust_clipped=False, effective_weight=0.0, cond_2cam_trans=np.nan,
        depth_info_gain_ratio=1.0, median_abs_res_3rd_before_px=np.nan,
        median_abs_res_3rd_after_px=np.nan, rms_2cam_before_px=rms_2_before,
        rms_2cam_after_px=rms_2_before,
    )

    if config.mode == "none" or not excluded or not all(oks_0) or len(r2_0) < 12:
        return pose_2cam, ovs_0, empty_diag()

    k = excluded[0]
    if k not in prepared:
        return pose_2cam, ovs_0, empty_diag(k_idx=k)

    dt_k = (stamps[k] - ref_stamp) * 1e-9 if (stamps is not None and k in stamps) else 0.0
    if abs(dt_k) > config.max_skew_s:
        return pose_2cam, ovs_0, empty_diag(k_idx=k, dt_ms=dt_k * 1000.0)

    gray_k_full, small_k, canny_k, _ = prepared[k]
    grad_k = (
        cv2.Sobel(small_k, cv2.CV_32F, 1, 0),
        cv2.Sobel(small_k, cv2.CV_32F, 0, 1),
        canny_k,
    )
    bgr_k = frames_bgr[k] if (frames_bgr is not None and k < len(frames_bgr)) else None
    p_k0 = shift_pose(pose_2cam, dt_k, lin_vel, ang_vel)

    r3_0, j3_0, vis_e, acc_e, raw_s = extract_partial_third_view(
        full_detector, p_k0, k, grad_k, SCALE, gray_full=gray_k_full, bgr_full=bgr_k, config=config
    )
    min_total_samples = 3 if config.mode == "proximity" else config.min_edge_inliers
    if len(r3_0) < min_total_samples:
        return pose_2cam, ovs_0, empty_diag(k_idx=k, dt_ms=dt_k * 1000.0, vis_e=vis_e, acc_e=acc_e,
                                            acc_s=len(r3_0), raw_s=raw_s)

    j2_0 = np.concatenate(jacs_0)
    w2_0 = _huber_weights(r2_0)
    h2 = (j2_0 * w2_0[:, None]).T @ j2_0

    if dt_k and ang_vel is not None and len(j3_0):
        j3_use = j3_0.copy()
        j3_use[:, :3] = j3_use[:, :3] @ cv2.Rodrigues(ang_vel * dt_k)[0]
    else:
        j3_use = j3_0

    # Conditioning & depth-direction information diagnostics on translational block
    h2_tt = h2[3:, 3:]
    eigvals_2, eigvecs_2 = np.linalg.eigh(h2_tt)
    eigvals_2 = np.maximum(eigvals_2, 1e-9)
    cond_2_trans = float(np.sqrt(eigvals_2[-1] / eigvals_2[0]))
    weak_dir = eigvecs_2[:, 0]  # Weakest 3D translational eigenvector (typically epipolar depth)

    # Compute effective weight w_eff
    if config.mode == "proximity":
        w_eff = 1.0
    else:
        w_eff = float(config.weight_3rd)
        if config.adaptive_weight:
            sigma2_est = max(0.55, float(np.median(np.abs(r2_0))) * 1.4826)
            mad3 = float(np.median(np.abs(r3_0 - np.median(r3_0)))) * 1.4826
            med3 = float(np.median(np.abs(r3_0)))
            # Down-weight when 3rd-view scatter or calibration bias floor exceeds 2-cam precision
            sigma3_eff = np.sqrt(mad3 ** 2 + (0.5 * config.cal_sigma_px) ** 2 + (0.35 * med3) ** 2)
            w_eff *= float(np.clip((sigma2_est / max(sigma3_eff, 1e-4)) ** 2, 0.08, 1.0))

    w3_0 = _huber_weights(r3_0)
    h3 = (j3_use * w3_0[:, None]).T @ j3_use
    weak_info_before = float(weak_dir @ h2_tt @ weak_dir)
    weak_info_after = float(weak_dir @ (h2_tt + w_eff * h3[3:, 3:]) @ weak_dir)
    depth_gain = weak_info_after / max(weak_info_before, 1e-9)

    med_3_before = float(np.median(np.abs(r3_0)))

    # Perform up to 2 damped Gauss-Newton steps anchored on the live 2-camera edges
    pose_cur = pose_2cam
    for it in range(2):
        if it == 0:
            errs_c, jacs_c, r3_c, j3_c = errs_0, jacs_0, r3_0, j3_use
        else:
            errs_c, jacs_c, _, oks_c = eval_pair(pose_cur)
            if not all(oks_c):
                break
            p_kc = shift_pose(pose_cur, dt_k, lin_vel, ang_vel)
            r3_c, j3_raw, _, _, _ = extract_partial_third_view(
                full_detector, p_kc, k, grad_k, SCALE, gray_full=gray_k_full, bgr_full=bgr_k, config=config
            )
            if len(r3_c) < min_total_samples:
                break
            if dt_k and ang_vel is not None:
                j3_c = j3_raw.copy()
                j3_c[:, :3] = j3_c[:, :3] @ cv2.Rodrigues(ang_vel * dt_k)[0]
            else:
                j3_c = j3_raw

        r2_c = np.concatenate(errs_c)
        j2_c = np.concatenate(jacs_c)
        w2_c = _huber_weights(r2_c)
        w3_c = _huber_weights(r3_c)

        h2_c = (j2_c * w2_c[:, None]).T @ j2_c
        g2_c = j2_c.T @ (w2_c * r2_c)
        h3_c = (j3_c * w3_c[:, None]).T @ j3_c
        g3_c = j3_c.T @ (w3_c * r3_c)

        if config.weak_subspace_only:
            # Restrict translational 3rd-view contribution strictly to the weakest 2-cam direction
            proj = np.eye(6)
            proj[3:, 3:] = np.outer(weak_dir, weak_dir)
            h3_c = proj.T @ h3_c @ proj
            g3_c = proj.T @ g3_c

        damp = np.diag([
            config.damping_rot ** 2, config.damping_rot ** 2, config.damping_rot ** 2,
            config.damping_trans ** 2, config.damping_trans ** 2, config.damping_trans ** 2,
        ])
        step = np.linalg.solve(h2_c + w_eff * h3_c + damp, g2_c + w_eff * g3_c)
        pose_cur = pose_step(pose_cur, step)

    # Enforce total trust-region bound relative to pose_2cam (Caveat #6)
    d_trans = pose_cur.translation - pose_2cam.translation
    d_rvec = cv2.Rodrigues(pose_cur.rotation @ pose_2cam.rotation.T)[0].ravel()
    trans_norm = float(np.linalg.norm(d_trans))
    rot_norm_rad = float(np.linalg.norm(d_rvec))
    max_rot_rad = np.deg2rad(config.trust_rot_deg)

    scale_t = min(1.0, config.trust_trans_m / max(trans_norm, 1e-12))
    scale_r = min(1.0, max_rot_rad / max(rot_norm_rad, 1e-12))
    clip_scale = min(scale_t, scale_r)
    trust_clipped = clip_scale < 0.9999
    if trust_clipped:
        pose_cur = Pose(
            cv2.Rodrigues(d_rvec * clip_scale)[0] @ pose_2cam.rotation,
            pose_2cam.translation + d_trans * clip_scale,
        )

    # Re-verify that both primary cameras still pass strict silhouette/edge & background checks
    errs_f, _, ovs_f, oks_f = eval_pair(pose_cur)
    if not all(oks_f):
        return pose_2cam, ovs_0, empty_diag(k_idx=k, dt_ms=dt_k * 1000.0, vis_e=vis_e, acc_e=acc_e,
                                            acc_s=len(r3_0), raw_s=raw_s)
    for slot_i, dt_i in zip(pair_ids, sub_dt_2):
        p_i = shift_pose(pose_cur, dt_i, lin_vel, ang_vel)
        if protrudes_into_background(prepared[slot_i][1], full_detector.geometry.pixels(p_i, slot_i)):
            return pose_2cam, ovs_0, empty_diag(k_idx=k, dt_ms=dt_k * 1000.0, vis_e=vis_e, acc_e=acc_e,
                                                acc_s=len(r3_0), raw_s=raw_s)

    r2_f = np.concatenate(errs_f)
    rms_2_after = float(np.sqrt(np.mean(r2_f ** 2))) if len(r2_f) else rms_2_before
    # Reject if 2-camera RMS degrades excessively (> +0.45 px)
    if rms_2_after > rms_2_before + 0.45:
        return pose_2cam, ovs_0, empty_diag(k_idx=k, dt_ms=dt_k * 1000.0, vis_e=vis_e, acc_e=acc_e,
                                            acc_s=len(r3_0), raw_s=raw_s)

    p_kf = shift_pose(pose_cur, dt_k, lin_vel, ang_vel)
    r3_f, _, _, _, _ = extract_partial_third_view(
        full_detector, p_kf, k, grad_k, SCALE, gray_full=gray_k_full, bgr_full=bgr_k, config=config
    )
    med_3_after = float(np.median(np.abs(r3_f))) if len(r3_f) else med_3_before

    final_trans_mm = float(np.linalg.norm(pose_cur.translation - pose_2cam.translation) * 1000.0)
    final_rot_deg = float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(pose_cur.rotation @ pose_2cam.rotation.T)[0])))

    diag = PartialObservationDiagnostics(
        applied=True,
        mode=config.mode,
        third_cam_idx=k,
        dt_ms=round(dt_k * 1000.0, 3),
        visible_edges=vis_e,
        accepted_edges=acc_e,
        accepted_samples=int(len(r3_0)),
        raw_proximity_samples=raw_s,
        step_trans_mm=round(final_trans_mm, 4),
        step_rot_deg=round(final_rot_deg, 4),
        trust_clipped=trust_clipped,
        effective_weight=round(w_eff, 4),
        cond_2cam_trans=round(cond_2_trans, 3),
        depth_info_gain_ratio=round(depth_gain, 4),
        median_abs_res_3rd_before_px=round(med_3_before, 4),
        median_abs_res_3rd_after_px=round(med_3_after, 4),
        rms_2cam_before_px=round(rms_2_before, 4),
        rms_2cam_after_px=round(rms_2_after, 4),
    )
    return pose_cur, ovs_f, diag


def fuse_partial_third_view(
    full_detector,
    pair_detector,
    pair_ids: tuple[int, int],
    pose_2cam: Pose,
    prepared: dict[int, tuple],
    stamps: dict[int, int] | None = None,
    *,
    frames_bgr: list[np.ndarray | None] | None = None,
    mode: str | PartialFusionConfig = "geometric",
    lin_vel: np.ndarray | None = None,
    ang_vel: np.ndarray | None = None,
) -> tuple[Pose, PartialObservationDiagnostics]:
    """Convenience wrapper accepting either a mode string or ``PartialFusionConfig``."""
    cfg = mode if isinstance(mode, PartialFusionConfig) else PartialFusionConfig(mode=str(mode))
    pose_out, _, diag = refine_with_partial_third_view(
        full_detector,
        pair_detector,
        pair_ids,
        pose_2cam,
        prepared,
        stamps,
        frames_bgr=frames_bgr,
        lin_vel=lin_vel,
        ang_vel=ang_vel,
        config=cfg,
    )
    return pose_out, diag


def seed_partial_face_tracks(
    motion_tracker,
    pose: Pose,
    cam_idx: int,
    small_gray: np.ndarray,
    stamp_ns: int,
    *,
    bgr_full: np.ndarray | None = None,
    photometric_check: bool = True,
):
    """Extract KLT tracks strictly on unoccluded visible faces of an excluded view.

    Normally ``seed_views`` requires ``closed_outline_matches`` (IoU > 0.90 of the
    entire convex hull), rejecting a view even when 1-2 faces are completely clean
    and only one corner/face is occluded by a hand or obstacle. Here each visible
    face polygon is verified independently before extracting interior GFTT tracks.
    """
    from rig.frame_flow import CornerTracks

    geometry = motion_tracker.detector.geometry
    cam = geometry.views[cam_idx]
    eye = pose.rotation.T @ (cam.center - pose.translation)
    half = motion_tracker.detector.sizes / 2.0
    uv_scaled = ((geometry.pixels(pose, cam_idx).astype(np.float32) + 0.5) * SCALE - 0.5)
    h, w = small_gray.shape[:2]

    local_list = []
    points_list = []

    for axis, side in enumerate(np.sign(eye)):
        if side == 0 or (abs(eye[axis]) - half[axis]) < 0.22 * np.linalg.norm(eye):
            continue
        face_verts = SIGNS[:, axis] == side
        poly = cv2.convexHull(np.int32(np.rint(uv_scaled[face_verts])))
        x, y, pw, ph = cv2.boundingRect(poly)
        if x < 2 or y < 2 or x + pw >= w - 2 or y + ph >= h - 2 or min(pw, ph) < 14:
            continue
        crop = small_gray[y:y + ph, x:x + pw]
        mask = np.zeros_like(crop)
        cv2.fillConvexPoly(mask, poly - np.int32([x, y]), 255)
        eroded = cv2.erode(mask, np.ones((7, 7), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        area_px = int(np.count_nonzero(eroded))
        if area_px < 65:
            continue
        if photometric_check:
            # Specimen-specific check: face interior is predominantly dark & low-chroma
            dark_frac = float(np.mean(crop[eroded > 0] < 95))
            if dark_frac < 0.85:
                continue
            if bgr_full is not None and bgr_full.ndim == 3:
                # Map eroded centroid neighborhood to full-res BGR to reject skin/colored occluders
                fx0 = max(0, int(x / SCALE))
                fy0 = max(0, int(y / SCALE))
                fx1 = min(bgr_full.shape[1], int((x + pw) / SCALE))
                fy1 = min(bgr_full.shape[0], int((y + ph) / SCALE))
                sub_bgr = bgr_full[fy0:fy1, fx0:fx1]
                if sub_bgr.size:
                    chroma = sub_bgr.max(axis=2).astype(int) - sub_bgr.min(axis=2).astype(int)
                    if float(np.percentile(chroma, 85)) > 18.0:
                        continue
        extra = cv2.goodFeaturesToTrack(crop, 6, 0.025, 7, mask=eroded)
        if extra is None:
            continue
        xy = extra.reshape(-1, 2) + np.float32([x, y])
        good, surf = motion_tracker.surface_coordinates(pose, cam_idx, xy.astype(float))
        if not np.any(good):
            continue
        same_face = np.isclose(surf[:, axis], side * half[axis], atol=2e-3)
        if int(np.sum(same_face)) >= 2:
            local_list.append(surf[same_face])
            points_list.append(xy[good][same_face])

    if not points_list:
        return None
    local_all = np.vstack(local_list)
    points_all = np.vstack(points_list)
    if len(points_all) < 4 or cv2.contourArea(cv2.convexHull(points_all.astype(np.float32))) < 35.0:
        return None
    on_surface = np.ones(len(points_all), dtype=bool)
    return CornerTracks(local_all, points_all, on_surface, small_gray, stamp_ns, stamp_ns)
