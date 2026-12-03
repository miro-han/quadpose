"""Physical keypoint candidate extraction, visibility (Z-buffer), and real-frame audit
for the stepped STEP CAD solid (models/stepped_cad.npz).
"""
from pathlib import Path
import cv2
import numpy as np

from rig.cad_motion import model as cad_model


def load_cad_geometry():
    """Return mesh vertices (meters), faces, patch_ids, face normals, face offsets, and 32 B-Rep corners."""
    shape, patch_ids = cad_model()
    verts = np.array(shape['vertices_mm'], dtype=np.float64) * 0.001
    faces = np.asarray(shape['faces'], dtype=np.int32)
    patch_ids = np.asarray(patch_ids, dtype=np.int32)

    a, b, c = verts[faces].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    face_offset = np.einsum('ij,ij->i', normals, a)

    # Identify planar vs curved patches (curved cylinder patches have many triangles with varying normals)
    unit_normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    patch_is_planar = {}
    for pid in np.unique(patch_ids):
        pn = unit_normals[patch_ids == pid]
        mean_n = pn.mean(axis=0)
        mean_n /= max(np.linalg.norm(mean_n), 1e-12)
        patch_is_planar[int(pid)] = bool(np.min(pn @ mean_n) > 0.995)

    vp = [set() for _ in range(len(verts))]
    for tri, p in zip(faces, patch_ids):
        for idx in tri:
            vp[idx].add(int(p))
    corner_ids = np.array([i for i, s in enumerate(vp) if len(s) >= 3], dtype=np.int32)
    corner_patches = [sorted(vp[i]) for i in corner_ids]
    corner_planar_only = np.array([all(patch_is_planar[p] for p in ps) for ps in corner_patches], dtype=bool)
    corner_faces = [np.flatnonzero(np.any(faces == cid, axis=1)) for cid in corner_ids]

    return {
        'verts': verts,
        'faces': faces,
        'patch_ids': patch_ids,
        'normals': normals,
        'face_offset': face_offset,
        'corner_ids': corner_ids,
        'corner_xyz': verts[corner_ids],
        'corner_patches': corner_patches,
        'corner_planar_only': corner_planar_only,
        'corner_faces': corner_faces,
        'patch_is_planar': patch_is_planar,
    }


def project_and_visibility(geom, pose, cam, dist, img_shape, kp_indices=None, z_tol=0.008):
    """Project selected keypoints and compute geometric visibility using front-face + painter's Z-buffer.

    Returns:
        uv: (K, 2) float32 projected pixel coordinates
        visible: (K,) bool geometric visibility (in-frame, front-facing, not self-occluded)
        z_kp: (K,) float32 depth in camera frame (meters)
    """
    verts = geom['verts']
    faces = geom['faces']
    normals = geom['normals']
    face_offset = geom['face_offset']
    corner_ids = geom['corner_ids'] if kp_indices is None else geom['corner_ids'][kp_indices]
    corner_faces = geom['corner_faces'] if kp_indices is None else [geom['corner_faces'][i] for i in kp_indices]

    h, w = img_shape[:2]
    eye = (cam.center - pose.translation) @ pose.rotation
    front = normals @ eye > face_offset
    xyz = (verts @ pose.rotation.T + pose.translation - cam.center) @ cam.rotation.T
    if xyz[:, 2].min() <= 0.05:
        k = len(corner_ids)
        return np.zeros((k, 2), np.float32), np.zeros(k, dtype=bool), np.zeros(k, np.float32)

    uv_all = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), cam.intrinsic, dist)[0][:, 0]

    # Coarse Z-buffer at half resolution for speed (2x faster, still <1px error)
    scale = 0.5
    hs, ws = int(h * scale), int(w * scale)
    zbuf = np.full((hs, ws), np.inf, dtype=np.float32)
    front_idx = np.flatnonzero(front)
    tri_z = xyz[faces[front_idx], 2].mean(axis=1)
    order = front_idx[np.argsort(-tri_z)]
    pts2d = np.int32(np.rint(uv_all * scale))
    for fidx in order:
        cv2.fillConvexPoly(zbuf, pts2d[faces[fidx]], float(xyz[faces[fidx], 2].mean()))

    uv_kp = uv_all[corner_ids].astype(np.float32)
    z_kp = xyz[corner_ids, 2].astype(np.float32)
    vis = np.zeros(len(corner_ids), dtype=bool)
    for j in range(len(corner_ids)):
        if not np.any(front[corner_faces[j]]):
            continue
        u, v = uv_kp[j]
        if not (4 <= u < w - 4 and 4 <= v < h - 4):
            continue
        us, vs = int(round(u * scale)), int(round(v * scale))
        patch = zbuf[max(0, vs - 1):min(hs, vs + 2), max(0, us - 1):min(ws, us + 2)]
        if patch.size and np.min(patch) < z_kp[j] - z_tol:
            continue
        vis[j] = True
    return uv_kp, vis, z_kp


def select_identifiable_keypoints(geom, min_dist_mm=12.0, max_k=16):
    """Select well-separated, planar-intersection physical keypoints from the 32 B-Rep candidates.
    Prioritizes planar 3-face sharp corners (avoiding curved cylinder seam junctions) and
    greedily maximizes 3D spatial spread (farthest-point sampling) for strong PnP conditioning.
    """
    xyz_mm = geom['corner_xyz'] * 1000.0
    planar = geom['corner_planar_only']
    # Start with planar corners only
    pool = list(np.flatnonzero(planar))
    if not pool:
        pool = list(range(len(xyz_mm)))

    # Filter pairs closer than min_dist_mm (keep first deterministically)
    filtered = []
    for idx in pool:
        if all(np.linalg.norm(xyz_mm[idx] - xyz_mm[j]) >= min_dist_mm for j in filtered):
            filtered.append(idx)

    if len(filtered) <= max_k:
        return np.array(filtered, dtype=np.int32)

    # Farthest-point sampling starting from vertex farthest from centroid
    dists_center = [np.linalg.norm(xyz_mm[i]) for i in filtered]
    selected = [filtered[int(np.argmax(dists_center))]]
    remaining = [i for i in filtered if i != selected[0]]
    while len(selected) < max_k and remaining:
        best_i = max(remaining, key=lambda i: min(np.linalg.norm(xyz_mm[i] - xyz_mm[s]) for s in selected))
        selected.append(best_i)
        remaining.remove(best_i)
    return np.array(sorted(selected), dtype=np.int32)


if __name__ == '__main__':
    geom = load_cad_geometry()
    xyz_mm = geom['corner_xyz'] * 1000.0
    planar = geom['corner_planar_only']
    print(f'Total B-Rep corners: {len(xyz_mm)}, planar-only: {planar.sum()}, cylinder-adjacent: {(~planar).sum()}')
    sel = select_identifiable_keypoints(geom, min_dist_mm=12.0, max_k=20)
    print(f'Selected well-separated planar corners ({len(sel)}): {sel.tolist()}')
    for idx in sel:
        x, y, z = xyz_mm[idx]
        print(f'  kp[{idx:2d}] xyz=({x:6.1f}, {y:6.1f}, {z:6.1f}) mm | patches={geom["corner_patches"][idx]}')
