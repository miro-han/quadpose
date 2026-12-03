"""Trajectory- and background-independent synthetic CAD renderer & ROI dataset generator
for Track B physical keypoint detection and 1/2/3-camera evaluation.
"""
from pathlib import Path
import cv2
import numpy as np

from pose.fusion import Pose
from rig.common import load_json
from rig.live_cuboid import calibrated_views
from learning.track_b.keypoints import load_cad_geometry, select_identifiable_keypoints


ROI_SIZE = 192
HEATMAP_SIZE = 48

# Strictly separated background sessions (none are the STEP test recordings 140908/142150/142509)
BG_SPLITS = {
    'train': ['20261203_123100_6e6da7', '20261203_050025_d06928', '20261203_050140_e753f6'],
    'val':   ['20261203_135713_0445bb'],
    'test':  ['20261203_052620_20fff9', '20261203_052935_273c5b'],
}


def load_background_pool(split, per_session=12, recordings_dir=Path('recordings')):
    """Sample diverse full-frame backgrounds from sessions assigned strictly to `split`."""
    pool = []
    for name in BG_SPLITS[split]:
        folder = recordings_dir / name
        if not folder.exists():
            continue
        for cam_slot in (1, 2, 3):
            avi = folder / f'camera_{cam_slot}.avi'
            if not avi.exists():
                continue
            cap = cv2.VideoCapture(str(avi))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if n <= 0:
                cap.release()
                continue
            step = max(1, n // max(1, per_session // 3))
            for idx in range(0, n, step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    pool.append(frame)
                if len(pool) >= per_session * len(BG_SPLITS[split]):
                    break
            cap.release()
    if not pool:
        # Fallback synthetic gray backgrounds if recordings unavailable
        pool = [np.full((720, 1280, 3), 180, np.uint8)]
    return pool


def render_cad_on_bg(geom, kp_indices, pose, cam, dist, bg, rng, *,
                     add_occluder=True, add_noise=True):
    """Render shaded STEP CAD solid onto `bg` with exact Z-buffer keypoint visibility
    and optional external hand-like occluder.

    Returns:
        img: (H, W, 3) uint8 BGR image
        uv_kp: (K, 2) float32 2D keypoint coordinates in full image
        vis_kp: (K,) bool visibility (False if self-occluded, out-of-frame, or externally occluded)
        mask: (H, W) uint8 binary silhouette mask (1 on visible object pixels)
        bbox: (x0, y0, x1, y1) tight projected object bounding box
    """
    verts = geom['verts']
    faces = geom['faces']
    normals = geom['normals']
    face_offset = geom['face_offset']
    corner_ids = geom['corner_ids'][kp_indices]
    corner_faces = [geom['corner_faces'][i] for i in kp_indices]

    img = bg.copy()
    h, w = img.shape[:2]

    eye = (cam.center - pose.translation) @ pose.rotation
    front = normals @ eye > face_offset
    xyz = (verts @ pose.rotation.T + pose.translation - cam.center) @ cam.rotation.T
    if xyz[:, 2].min() <= 0.08:
        return img, np.zeros((len(kp_indices), 2), np.float32), np.zeros(len(kp_indices), bool), np.zeros((h, w), np.uint8), None

    uv_all = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), cam.intrinsic, dist)[0][:, 0]
    pts2d = np.int32(np.rint(uv_all))

    # Random directional lighting & dark matte/metallic albedo matching real 3D-printed specimen
    light_dir = rng.normal(size=3)
    light_dir[2] = -abs(light_dir[2]) - 0.3  # roughly from camera side
    light_dir /= np.linalg.norm(light_dir)
    base_val = float(rng.uniform(22, 62))
    diff_gain = float(rng.uniform(35, 95))
    tint = rng.uniform(0.92, 1.08, size=3)

    # Painter's algorithm (far-to-near) for both shaded RGB and Z-buffer
    front_idx = np.flatnonzero(front)
    tri_z = xyz[faces[front_idx], 2].mean(axis=1)
    order = front_idx[np.argsort(-tri_z)]

    # Compute world/camera-frame unit face normals for shading
    v_cam = xyz[faces[order]]
    fn = np.cross(v_cam[:, 1] - v_cam[:, 0], v_cam[:, 2] - v_cam[:, 0])
    fn_norm = np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    fn_unit = fn / fn_norm
    lambert = np.clip(-fn_unit @ light_dir, 0.0, 1.0)
    shades = np.clip(base_val + diff_gain * lambert, 10, 185)

    mask = np.zeros((h, w), np.uint8)
    scale = 0.5
    hs, ws = int(h * scale), int(w * scale)
    zbuf = np.full((hs, ws), np.inf, dtype=np.float32)
    pts2d_s = np.int32(np.rint(uv_all * scale))

    for fidx, shade, zv in zip(order, shades, tri_z[np.argsort(-tri_z)]):
        tri = pts2d[faces[fidx]]
        col = tuple(int(np.clip(shade * t, 0, 255)) for t in tint)
        cv2.fillConvexPoly(img, tri, col, lineType=cv2.LINE_AA)
        cv2.fillConvexPoly(mask, tri, 1)
        cv2.fillConvexPoly(zbuf, pts2d_s[faces[fidx]], float(zv))

    # Geometric visibility (self-occlusion via Z-buffer)
    uv_kp = uv_all[corner_ids].astype(np.float32)
    z_kp = xyz[corner_ids, 2].astype(np.float32)
    vis = np.zeros(len(kp_indices), dtype=bool)
    for j in range(len(kp_indices)):
        if not np.any(front[corner_faces[j]]):
            continue
        u, v = uv_kp[j]
        if not (4 <= u < w - 4 and 4 <= v < h - 4):
            continue
        us, vs = int(round(u * scale)), int(round(v * scale))
        patch = zbuf[max(0, vs - 1):min(hs, vs + 2), max(0, us - 1):min(ws, us + 2)]
        if patch.size and np.min(patch) < z_kp[j] - 0.008:
            continue
        vis[j] = True

    ys, xs = np.nonzero(mask)
    if len(xs) < 40:
        return img, uv_kp, np.zeros(len(kp_indices), bool), mask, None
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

    # Optional external hand/finger-like occluder (updates both mask and vis!)
    if add_occluder and rng.random() < 0.45:
        bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
        cx = int(rng.uniform(bbox[0], bbox[2]))
        cy = int(rng.uniform(bbox[1], bbox[3]))
        ax1 = int(rng.uniform(0.12, 0.38) * max(bw, 20))
        ax2 = int(rng.uniform(0.18, 0.55) * max(bh, 20))
        ang = float(rng.uniform(0, 180))
        # Skin-tone or dark sleeve color
        if rng.random() < 0.7:
            occ_col = (int(rng.uniform(110, 165)), int(rng.uniform(135, 190)), int(rng.uniform(165, 225)))
        else:
            occ_col = (int(rng.uniform(25, 70)),) * 3
        occ_mask = np.zeros((h, w), np.uint8)
        cv2.ellipse(occ_mask, (cx, cy), (ax1, ax2), ang, 0, 360, 1, -1)
        img[occ_mask > 0] = occ_col
        mask[occ_mask > 0] = 0
        for j in range(len(kp_indices)):
            if vis[j]:
                ui, vi = int(round(uv_kp[j, 0])), int(round(uv_kp[j, 1]))
                if 0 <= vi < h and 0 <= ui < w and occ_mask[vi, ui] > 0:
                    vis[j] = False

    if add_noise:
        if rng.random() < 0.35:
            ksize = int(rng.choice([3, 5]))
            img = cv2.GaussianBlur(img, (ksize, ksize), 0)
        if rng.random() < 0.5:
            alpha = float(rng.uniform(0.85, 1.15))
            beta = float(rng.uniform(-15, 15))
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        if rng.random() < 0.5:
            noise = rng.normal(0, rng.uniform(2.0, 7.0), img.shape)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return img, uv_kp, vis, mask, bbox


def extract_roi_sample(img, bbox, uv_kp=None, vis_kp=None, *, rng=None,
                       roi_size=ROI_SIZE, pad_scale=1.35):
    """Crop a square ROI around `bbox` (with optional train-time center/scale jitter)
    and map keypoint coordinates to ROI pixels [0, roi_size).
    Returns:
        crop: (roi_size, roi_size, 3) uint8 BGR
        meta: (x0, y0, scale_x, scale_y) to map ROI coords back to full image: u_full = x0 + u_roi / scale_x
        uv_roi: (K, 2) float32 or None
        vis_roi: (K,) bool or None
    """
    x0, y0, x1, y1 = bbox
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    side = max(x1 - x0, y1 - y0, 32) * pad_scale
    if rng is not None:
        side *= float(rng.uniform(0.88, 1.25))
        cx += float(rng.uniform(-0.12, 0.12)) * side
        cy += float(rng.uniform(-0.12, 0.12)) * side

    half = 0.5 * side
    rx0, ry0 = int(round(cx - half)), int(round(cy - half))
    rx1, ry1 = int(round(cx + half)), int(round(cy + half))
    rw, rh = max(1, rx1 - rx0), max(1, ry1 - ry0)

    h, w = img.shape[:2]
    # Pad with border replication if ROI extends outside frame
    pad_l = max(0, -rx0)
    pad_t = max(0, -ry0)
    pad_r = max(0, rx1 - w)
    pad_b = max(0, ry1 - h)
    src = img[max(0, ry0):min(h, ry1), max(0, rx0):min(w, rx1)]
    if pad_l or pad_t or pad_r or pad_b:
        src = cv2.copyMakeBorder(src, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    crop = cv2.resize(src, (roi_size, roi_size), interpolation=cv2.INTER_LINEAR)
    sx, sy = roi_size / float(rw), roi_size / float(rh)

    uv_roi = vis_roi = None
    if uv_kp is not None and vis_kp is not None:
        uv_roi = np.empty_like(uv_kp, dtype=np.float32)
        uv_roi[:, 0] = (uv_kp[:, 0] - rx0) * sx
        uv_roi[:, 1] = (uv_kp[:, 1] - ry0) * sy
        in_roi = (uv_roi[:, 0] >= 0) & (uv_roi[:, 0] < roi_size) & (uv_roi[:, 1] >= 0) & (uv_roi[:, 1] < roi_size)
        vis_roi = vis_kp & in_roi
    return crop, (rx0, ry0, sx, sy), uv_roi, vis_roi


def sample_smooth_trajectory(n_frames, rng, center_mean=np.array([0.0, 0.08, 0.82])):
    """Generate a smooth 6-DoF compound rotation + translation trajectory (30 FPS)."""
    # Random initial orientation on SO(3)
    u1, u2, u3 = rng.random(3)
    q = np.array([
        np.sqrt(1 - u1) * np.sin(2 * np.pi * u2),
        np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
        np.sqrt(u1) * np.sin(2 * np.pi * u3),
        np.sqrt(u1) * np.cos(2 * np.pi * u3),
    ])
    w, x, y, z = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    t = center_mean + rng.uniform([-0.08, -0.06, -0.10], [0.08, 0.06, 0.10])
    vel = rng.uniform(-0.08, 0.08, size=3)  # m/s
    omega = rng.uniform(-1.4, 1.4, size=3)  # rad/s (~80 deg/s per axis)
    dt = 1.0 / 15.0  # 15 Hz matching real recording

    poses = []
    for k in range(n_frames):
        poses.append(Pose(R.copy(), t.copy()))
        # Smooth acceleration + occasional direction change
        vel = 0.9 * vel + rng.normal(0, 0.03, size=3)
        omega = 0.92 * omega + rng.normal(0, 0.25, size=3)
        omega = np.clip(omega, -2.0, 2.0)
        t = t + vel * dt
        # Keep inside calibrated 3-camera common workspace
        t = np.clip(t, center_mean - np.array([0.11, 0.09, 0.14]), center_mean + np.array([0.11, 0.09, 0.14]))
        R = cv2.Rodrigues(omega * dt)[0] @ R
    return poses


def render_roi_directly(geom, kp_indices, pose, cam, dist, bg, rng, *,
                        add_occluder=True, add_noise=True, jitter=True,
                        roi_size=ROI_SIZE, pad_scale=1.35):
    """Fast ROI-space renderer (~10x faster than full-frame rendering) for training/val datasets."""
    verts = geom['verts']
    faces = geom['faces']
    normals = geom['normals']
    face_offset = geom['face_offset']
    corner_ids = geom['corner_ids'][kp_indices]
    corner_faces = [geom['corner_faces'][i] for i in kp_indices]

    h, w = bg.shape[:2]
    eye = (cam.center - pose.translation) @ pose.rotation
    front = normals @ eye > face_offset
    xyz = (verts @ pose.rotation.T + pose.translation - cam.center) @ cam.rotation.T
    if xyz[:, 2].min() <= 0.08:
        return None
    uv_all = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), cam.intrinsic, dist)[0][:, 0]
    x0, y0 = uv_all.min(axis=0)
    x1, y1 = uv_all.max(axis=0)
    if x1 - x0 < 20 or y1 - y0 < 20 or x1 < 0 or y1 < 0 or x0 >= w or y0 >= h:
        return None

    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    side = max(x1 - x0, y1 - y0, 32.0) * pad_scale
    if jitter:
        side *= float(rng.uniform(0.88, 1.25))
        cx += float(rng.uniform(-0.12, 0.12)) * side
        cy += float(rng.uniform(-0.12, 0.12)) * side

    half = 0.5 * side
    rx0, ry0 = int(round(cx - half)), int(round(cy - half))
    rx1, ry1 = int(round(cx + half)), int(round(cy + half))
    rw, rh = max(1, rx1 - rx0), max(1, ry1 - ry0)
    sx, sy = roi_size / float(rw), roi_size / float(rh)

    pad_l, pad_t = max(0, -rx0), max(0, -ry0)
    pad_r, pad_b = max(0, rx1 - w), max(0, ry1 - h)
    src = bg[max(0, ry0):min(h, ry1), max(0, rx0):min(w, rx1)]
    if pad_l or pad_t or pad_r or pad_b:
        src = cv2.copyMakeBorder(src, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    crop = cv2.resize(src, (roi_size, roi_size), interpolation=cv2.INTER_LINEAR)

    # Map all vertices to ROI pixels
    uv_roi_all = np.empty_like(uv_all, dtype=np.float32)
    uv_roi_all[:, 0] = (uv_all[:, 0] - rx0) * sx
    uv_roi_all[:, 1] = (uv_all[:, 1] - ry0) * sy
    pts2d = np.int32(np.rint(uv_roi_all))

    light_dir = rng.normal(size=3)
    light_dir[2] = -abs(light_dir[2]) - 0.3
    light_dir /= np.linalg.norm(light_dir)
    base_val = float(rng.uniform(22, 62))
    diff_gain = float(rng.uniform(35, 95))
    tint = rng.uniform(0.92, 1.08, size=3)

    front_idx = np.flatnonzero(front)
    tri_z = xyz[faces[front_idx], 2].mean(axis=1)
    sort_ord = np.argsort(-tri_z)
    order = front_idx[sort_ord]
    sorted_z = tri_z[sort_ord]

    v_cam = xyz[faces[order]]
    fn = np.cross(v_cam[:, 1] - v_cam[:, 0], v_cam[:, 2] - v_cam[:, 0])
    fn_unit = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    lambert = np.clip(-fn_unit @ light_dir, 0.0, 1.0)
    shades = np.clip(base_val + diff_gain * lambert, 10, 185)

    zbuf = np.full((roi_size, roi_size), np.inf, dtype=np.float32)
    for fidx, shade, zv in zip(order, shades, sorted_z):
        tri = pts2d[faces[fidx]]
        col = tuple(int(np.clip(shade * t, 0, 255)) for t in tint)
        cv2.fillConvexPoly(crop, tri, col, lineType=cv2.LINE_AA)
        cv2.fillConvexPoly(zbuf, tri, float(zv))

    uv_kp = uv_roi_all[corner_ids]
    z_kp = xyz[corner_ids, 2].astype(np.float32)
    vis = np.zeros(len(kp_indices), dtype=bool)
    for j in range(len(kp_indices)):
        if not np.any(front[corner_faces[j]]):
            continue
        u, v = uv_kp[j]
        if not (2 <= u < roi_size - 2 and 2 <= v < roi_size - 2):
            continue
        ui, vi = int(round(u)), int(round(v))
        patch = zbuf[max(0, vi - 2):min(roi_size, vi + 3), max(0, ui - 2):min(roi_size, ui + 3)]
        if patch.size and np.min(patch) < z_kp[j] - 0.008:
            continue
        vis[j] = True

    if add_occluder and rng.random() < 0.45:
        cx_o = int(rng.uniform(0.2 * roi_size, 0.8 * roi_size))
        cy_o = int(rng.uniform(0.2 * roi_size, 0.8 * roi_size))
        ax1 = int(rng.uniform(0.10, 0.30) * roi_size)
        ax2 = int(rng.uniform(0.15, 0.42) * roi_size)
        ang = float(rng.uniform(0, 180))
        occ_col = (
            (int(rng.uniform(110, 165)), int(rng.uniform(135, 190)), int(rng.uniform(165, 225)))
            if rng.random() < 0.7 else (int(rng.uniform(25, 70)),) * 3
        )
        occ_mask = np.zeros((roi_size, roi_size), np.uint8)
        cv2.ellipse(occ_mask, (cx_o, cy_o), (ax1, ax2), ang, 0, 360, 1, -1)
        crop[occ_mask > 0] = occ_col
        for j in range(len(kp_indices)):
            if vis[j]:
                ui, vi = int(round(uv_kp[j, 0])), int(round(uv_kp[j, 1]))
                if 0 <= vi < roi_size and 0 <= ui < roi_size and occ_mask[vi, ui] > 0:
                    vis[j] = False

    if add_noise:
        if rng.random() < 0.35:
            ksize = int(rng.choice([3, 5]))
            crop = cv2.GaussianBlur(crop, (ksize, ksize), 0)
        if rng.random() < 0.5:
            alpha = float(rng.uniform(0.85, 1.15))
            beta = float(rng.uniform(-15, 15))
            crop = np.clip(crop.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        if rng.random() < 0.5:
            noise = rng.normal(0, rng.uniform(2.0, 7.0), crop.shape)
            crop = np.clip(crop.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if vis.sum() < 4:
        return None
    return crop, uv_kp, vis


def build_roi_dataset(split, n_trajectories, frames_per_traj, seed, rig_path='recordings/20261203_142509_9228b6/calibration.json'):
    """Generate a trajectory- and background-independent ROI dataset in memory (fast uint8 arrays)."""
    rig = load_json(Path(rig_path))['rig']
    cams = calibrated_views(rig)
    dists = [np.asarray(d) for d in rig['D']]
    geom = load_cad_geometry()
    kp_indices = select_identifiable_keypoints(geom, min_dist_mm=12.0, max_k=20)
    bgs = load_background_pool(split, per_session=12)

    rng = np.random.default_rng(seed)
    imgs, uvs, viss = [], [], []
    for _ in range(n_trajectories):
        traj = sample_smooth_trajectory(frames_per_traj, rng)
        for pose in traj:
            s = int(rng.integers(1, 4))
            bg = bgs[int(rng.integers(0, len(bgs)))]
            out = render_roi_directly(
                geom, kp_indices, pose, cams[s - 1], dists[s - 1], bg, rng,
                add_occluder=(split == 'train' or rng.random() < 0.4),
                add_noise=True,
                jitter=(split == 'train'),
            )
            if out is None:
                continue
            crop, uv_roi, vis_roi = out
            imgs.append(crop)
            uvs.append(uv_roi)
            viss.append(vis_roi)
    return np.asarray(imgs, np.uint8), np.asarray(uvs, np.float32), np.asarray(viss, np.float32)
