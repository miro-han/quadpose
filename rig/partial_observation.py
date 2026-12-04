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

from pose.fusion import EDGES, EDGE_AXES, SIGNS, Pose
from rig.frame_detector import SCALE, protrudes_into_background
from rig.silhouette_pose import (
    EDGE_FRACTIONS, NORMAL_OFFSETS, image_jacobian, observed_edges, pose_step, save_edge_matches, shift_pose,
)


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
    reason: str = ""
    weak_direction: tuple[float, ...] = ()
    marginal_eigenvalues_before: tuple[float, ...] = ()
    marginal_eigenvalues_after: tuple[float, ...] = ()
    hessian_condition: float = np.nan
    retained_samples: int = 0
    klt_tracks: int = 0


def _huber_weights(residual: np.ndarray, delta: float = 2.5) -> np.ndarray:
    abs_r = np.maximum(np.abs(residual), 1e-8)
    return np.minimum(1.0, delta / abs_r)


def _edge_visibility_and_silhouette(box, pose: Pose, camera, uv) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (visible_edge_ids, is_silhouette_edge, uv_vertices) in full-res pixels."""
    vertices = box.vertices
    xyz = (vertices @ pose.rotation.T + pose.translation - camera.center) @ camera.rotation.T
    depth = xyz[:, 2]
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
    matches: list | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """Extract partial subpixel edge residuals and Jacobians from excluded camera ``cam_idx``.

    Returns ``(residuals_px, jacobians, n_visible_edges, n_accepted_edges, n_raw_proximity_hits)``.
    """
    cam = full_detector.cameras[cam_idx]
    gx, gy, canny = gradient
    uv_verts = full_detector.geometry.pixels(pose_k, cam_idx)
    vis_ids, is_sil, _ = _edge_visibility_and_silhouette(full_detector.geometry.box, pose_k, cam, uv_verts)
    if not vis_ids.size:
        return np.empty(0), np.empty((0, 6)), 0, 0, 0

    segments_full = uv_verts[EDGES[vis_ids]]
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
    points = (1.0 - EDGE_FRACTIONS) * ends[:, 0, None] + EDGE_FRACTIONS * ends[:, 1, None]
    offsets = points @ pose_k.rotation.T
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

    if config.mode == "photometric" and gray_full is None:
        return np.empty(0), np.empty((0, 6)), int(len(vis_ids)), 0, raw_prox_count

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
    save_edge_matches(matches, vis_ids, points, normals, uv_full, residual_px, keep)
    res_kept = residual_px[keep]
    return res_kept, jac_kept, int(len(vis_ids)), accepted_edges, raw_prox_count


def _reference_jacobian(jac, dt, ang_vel):
    if not dt or ang_vel is None:
        return jac
    result = jac.copy()
    result[:, :3] = jac[:, :3] @ cv2.Rodrigues(ang_vel * dt)[0]
    return result


def marginal_translation(weighted_jac):
    """Schur complement via projection off the rotation columns (SVD pseudoinverse)."""
    angular, translation = weighted_jac[:, :3], weighted_jac[:, 3:]
    remaining = translation - angular @ np.linalg.lstsq(angular, translation, rcond=None)[0]
    return remaining.T @ remaining


def _huber_cost(residual, delta=2.5):
    magnitude = np.abs(residual)
    quadratic = np.minimum(magnitude, delta)
    return float(np.sum(.5 * quadratic**2 + delta * (magnitude - quadratic)))


def _trust_step(step, config):
    factor = min(1., config.trust_trans_m / max(np.linalg.norm(step[3:]), 1e-12),
                 np.deg2rad(config.trust_rot_deg) / max(np.linalg.norm(step[:3]), 1e-12))
    return step * factor, bool(factor < 1.)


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
    """Attempt one bounded joint update using fixed physical edge samples."""
    if config.mode not in ("none", "proximity", "geometric", "photometric"):
        raise ValueError(f"Unknown partial fusion mode: {config.mode}")
    diag = PartialObservationDiagnostics(
        False, config.mode, -1, 0., 0, 0, 0, 0, 0., 0., False, 0., np.nan, np.nan,
        np.nan, np.nan, np.nan, np.nan,
    )
    overlays = []

    def fallback(reason):
        diag.reason = reason
        return pose_2cam, overlays, diag

    if config.mode == "none":
        return fallback("disabled")
    excluded = set(range(len(full_detector.cameras))) - set(pair_ids)
    if len(excluded) != 1 or len(pair_ids) != 2:
        return fallback("requires_pair_and_third")
    k = diag.third_cam_idx = excluded.pop()
    slots = (*pair_ids, k)
    if any(i not in prepared or (stamps is not None and i not in stamps) for i in slots):
        return fallback("missing_view")
    ref_stamp = min(stamps[i] for i in pair_ids) if stamps is not None else 0
    times = {i: (stamps[i] - ref_stamp) * 1e-9 if stamps is not None else 0. for i in slots}
    diag.dt_ms = times[k] * 1000.
    if abs(times[k]) > config.max_skew_s:
        return fallback("skew")
    inputs = (pose_2cam.rotation, pose_2cam.translation, lin_vel, ang_vel)
    if any(a is not None and not np.isfinite(a).all() for a in inputs):
        return fallback("nonfinite")

    def shifted(pose, slot):
        return shift_pose(pose, times[slot], lin_vel, ang_vel)

    gradients = {}
    for i in slots:
        _, small, canny, _ = prepared[i]
        gradients[i] = cv2.Sobel(small, cv2.CV_32F, 1, 0), cv2.Sobel(small, cv2.CV_32F, 0, 1), canny

    def pair_observations(pose, matches):
        return [observed_edges(pair_detector, shifted(pose, i), j, gradients[i], SCALE, matches=matches)
                for j, i in enumerate(pair_ids)]

    bgr = frames_bgr[k] if frames_bgr is not None and k < len(frames_bgr) else None

    def third_observations(pose, matches):
        return extract_partial_third_view(
            full_detector, shifted(pose, k), k, gradients[k], SCALE, gray_full=prepared[k][0],
            bgr_full=bgr, config=config, matches=matches,
        )

    fixed_pair = []
    initial = pair_observations(pose_2cam, fixed_pair)
    overlays = [v[2] for v in initial]
    if not all(v[3] for v in initial):
        return fallback("initial_pair")
    r2 = np.concatenate([v[0] for v in initial])
    diag.rms_2cam_before_px = diag.rms_2cam_after_px = float(np.sqrt(np.mean(r2**2)))
    j2 = np.concatenate([_reference_jacobian(v[1], times[i], ang_vel) for i, v in zip(pair_ids, initial)])

    fixed_third = []
    r3, j3, diag.visible_edges, diag.accepted_edges, diag.raw_proximity_samples = third_observations(
        pose_2cam, fixed_third,
    )
    diag.accepted_samples = len(r3)
    minimum = 3 if config.mode == "proximity" else config.min_edge_inliers
    if len(r3) < minimum:
        return fallback("insufficient_third")
    j3 = _reference_jacobian(j3, times[k], ang_vel)
    if any(not np.isfinite(a).all() for a in (r2, r3, j2, j3)):
        return fallback("nonfinite")

    weight = 1. if config.mode == "proximity" else config.weight_3rd
    if config.mode != "proximity" and config.adaptive_weight:
        sigma2 = max(.55, float(np.median(np.abs(r2))) * 1.4826)
        mad3 = float(np.median(np.abs(r3 - np.median(r3))) * 1.4826)
        sigma3 = np.linalg.norm([mad3, .5 * config.cal_sigma_px, .35 * np.median(np.abs(r3))])
        weight *= float(np.clip((sigma2 / max(sigma3, 1e-4))**2, .08, 1.))
    diag.effective_weight = weight
    diag.median_abs_res_3rd_before_px = float(np.median(np.abs(r3)))
    w2 = np.sqrt(_huber_weights(r2))
    w3 = np.sqrt(weight * _huber_weights(r3))
    a2 = j2 * w2[:, None]
    a3 = j3 * w3[:, None]
    try:
        # Normalize rotation by cuboid size before testing conditioning across m/rad.
        units = np.array([1. / np.linalg.norm(full_detector.geometry.box.size_m)] * 3 + [1.] * 3)
        if np.linalg.matrix_rank(a2 * units) < 6:
            return fallback("degenerate_pair")
        before = marginal_translation(a2)
        eigenvalues, eigenvectors = np.linalg.eigh(before)
        weak = eigenvectors[:, 0]
        if eigenvalues[0] <= eigenvalues[-1] * 1e-12:
            return fallback("degenerate_pair")
        diag.weak_direction = tuple(weak)
        diag.marginal_eigenvalues_before = tuple(eigenvalues)
        diag.cond_2cam_trans = float(eigenvalues[-1] / eigenvalues[0])
        if config.weak_subspace_only:
            a3[:, 3:] = np.outer(a3[:, 3:] @ weak, weak)
        design = np.vstack((a2, a3))
        after = marginal_translation(design)
        diag.marginal_eigenvalues_after = tuple(np.linalg.eigvalsh(after))
        diag.depth_info_gain_ratio = float(weak @ after @ weak / eigenvalues[0])
        diag.hessian_condition = float(np.linalg.cond(design * units)**2)
        if not np.isfinite(diag.hessian_condition) or diag.hessian_condition > 1e12:
            return fallback("ill_conditioned")
        damping = np.diag([config.damping_rot] * 3 + [config.damping_trans] * 3)
        step = np.linalg.lstsq(np.vstack((design, damping)) * units, np.r_[r2*w2, r3*w3, np.zeros(6)],
                               rcond=None)[0] * units
    except np.linalg.LinAlgError:
        return fallback("linear_solve")
    if not np.isfinite(step).all():
        return fallback("nonfinite")
    step, diag.trust_clipped = _trust_step(step, config)

    third_match = fixed_third[0]
    initial_cost = _huber_cost(r2) + weight * _huber_cost(r3)
    for fraction in (1., .5, .25):
        trial_step = fraction * step
        trial = pose_step(pose_2cam, trial_step)
        fixed2 = [matches.residuals(pair_detector, shifted(trial, i), j)
                  for j, (i, matches) in enumerate(zip(pair_ids, fixed_pair))]
        fixed3 = third_match.residuals(full_detector, shifted(trial, k), k)
        if not all(np.isfinite(a).all() for a in (*fixed2, fixed3)):
            continue
        cost3 = _huber_cost(fixed3)
        cost = sum(map(_huber_cost, fixed2)) + weight * cost3
        if cost >= initial_cost - 1e-8 or cost3 >= _huber_cost(r3) - 1e-8:
            continue
        if any(np.sqrt(np.mean(a**2)) > np.sqrt(np.mean(v[0]**2)) + .45 for a, v in zip(fixed2, initial)):
            continue
        verified_pair = pair_observations(trial, None)
        if any(not v[3] or len(v[0]) < len(old[0])
               or np.sqrt(np.mean(v[0]**2)) > np.sqrt(np.mean(old[0]**2)) + .45
               or protrudes_into_background(prepared[i][1], full_detector.geometry.pixels(shifted(trial, i), i))
               for i, v, old in zip(pair_ids, verified_pair, initial)):
            return fallback("pair_revalidation")
        new_matches = []
        r3_new, _, _, _, _ = third_observations(trial, new_matches)
        if new_matches:
            # Both scans must support the same model samples with compatible observed pixels.
            comparable = {tuple(key): r for key, r in zip(new_matches[0].ids, r3_new)}
            diag.retained_samples = int(sum(abs(comparable.get(tuple(key), np.inf) - r) <= 1.5
                                            for key, r in zip(third_match.ids, fixed3)))
        if diag.retained_samples < max(minimum, (len(r3) + 1) // 2):
            return fallback("third_revalidation")
        diag.applied = True
        diag.reason = "applied"
        diag.step_trans_mm = float(np.linalg.norm(trial_step[3:]) * 1000.)
        diag.step_rot_deg = float(np.rad2deg(np.linalg.norm(trial_step[:3])))
        diag.median_abs_res_3rd_after_px = float(np.median(np.abs(fixed3)))
        diag.rms_2cam_after_px = float(np.sqrt(np.mean(np.concatenate(fixed2)**2)))
        return trial, [v[2] for v in verified_pair], diag
    return fallback("fixed_objective")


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
