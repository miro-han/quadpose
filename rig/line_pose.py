"""Local pose check for a frozen line map, initialized at its recorded reference pose."""
import cv2
import numpy as np

from pose.fusion import Pose, greedy_pairs
from rig.line_map import line_support, unit_rows
from rig.silhouette_pose import image_jacobian, pose_step, solve_step
from rig.take_coordinates import camera_quaternion, frd_attitude, frd_vector


def pixel_derivatives(camera, pose, local):
    offsets = local @ pose.rotation.T
    xyz = (offsets + pose.translation - camera.center) @ camera.rotation.T
    if np.any(xyz[:,2] <= 0):
        return None, None
    uv, jac = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), camera.intrinsic, None)
    derivative = jac[:,3:6].reshape(-1,2,3)
    axes = np.broadcast_to(np.eye(2), (len(xyz),2,2))
    j = image_jacobian(derivative[:,None], camera, axes, offsets[:,None])
    return uv[:,0], j


def check_pose(cameras, points, edges, corners, segments):
    if len(points) < 4:
        return None
    mapped = np.array([p['point_cam1_m'] for p in points])
    origin = np.median(mapped, axis=0)
    local = mapped-origin
    radius = np.median(np.linalg.norm(local, axis=1))
    if radius <= 1e-6:
        return None
    local_edges = np.array([e['endpoints_cam1_m'] for e in edges]).reshape(-1,2,3)-origin
    pose = Pose(np.eye(3), origin)
    for iteration in range(8):
        residuals, jacobians, supported_views = [], [], 0
        for cam, pixels, lines in zip(cameras, corners, segments):
            uv, jac = pixel_derivatives(cam, pose, local)
            if uv is None or len(pixels) < 4:
                continue
            pairs = greedy_pairs(np.linalg.norm(uv[:,None]-pixels, axis=2), 6.)
            if len(pairs) < 4:
                continue
            supported_views += 1
            idx, obs = pairs.T
            residuals.extend((pixels[obs]-uv[idx]).ravel())
            jacobians.extend(jac[idx].reshape(-1,6))
            for edge in local_edges:
                projected, edge_jac = pixel_derivatives(cam, pose, edge)
                matches = line_support(projected, lines)
                if not matches:
                    continue
                j, _ = min(matches, key=lambda m: m[1])
                a, b = lines[j]
                normal = unit_rows((b-a)[[1,0]] * [-1,1])
                residuals.extend((a-projected) @ normal)
                jacobians.extend(normal @ edge_jac)
        if supported_views < 2:
            return None
        jac = np.asarray(jacobians)
        # Normalize rotational columns by object radius before testing observability.
        scaled = jac.copy()
        scaled[:,:3] /= radius
        singular = np.linalg.svd(scaled, compute_uv=False)
        if singular[-1] < singular[0]/100:
            return None
        residual = np.asarray(residuals)
        step = solve_step(jac, residual)
        if np.linalg.norm(step[:3]) > .15 or np.linalg.norm(step[3:]) > .02:
            return None
        if np.linalg.norm(step[:3]) < .0005 and np.linalg.norm(step[3:]) < .00005:
            q = camera_quaternion(pose.rotation)
            return dict(reference_origin_cam1_m=origin.tolist(), delta_frd_mm=frd_vector(
                        (pose.translation-origin)*1000).tolist(), rotation_frd_wxyz=frd_attitude(q).tolist(),
                        rotation_angle_deg=float(np.rad2deg(2*np.arctan2(np.linalg.norm(q[1:]), abs(q[0])))),
                        median_residual_px=float(np.median(np.abs(residual))), contributing_views=supported_views)
        pose = pose_step(pose, step)
    return None
