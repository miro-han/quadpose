"""Fit a rigid cuboid to labelled image points observed in the current camera frames."""
import cv2
import numpy as np

from rig.frame_detector import SCALE, protrudes_into_background
from rig.silhouette_pose import fit_edges, observed_edges, pose_step, solve_step


def point_residuals(detector, pose, index, track):
    cam = detector.cameras[index]
    offsets = track.local @ pose.rotation.T
    xyz = (offsets + pose.translation - cam.center) @ cam.rotation.T
    if np.min(xyz[:,2]) <= .05:
        return None
    uv, jac = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), cam.intrinsic, detector.geometry.dist[index])
    residual = track.points - ((uv.reshape(-1,2)+.5)*SCALE-.5)
    translation = jac[:,3:6].reshape(-1,2,3) @ cam.rotation * SCALE
    jacobian = np.concatenate((np.cross(offsets[:,None], translation), translation), axis=2)
    return residual, jacobian


def supported(track, residual, radius):
    good = np.linalg.norm(residual, axis=1) <= radius
    if good.sum() < max(4, .55*len(good)) or np.count_nonzero(good & track.surface) < 2:
        return None
    if cv2.contourArea(cv2.convexHull(track.points[good])) < 75:
        return None
    return good


def refine_points(detector, seed, tracks):
    pose = seed
    for radius in (14, 8, 5, 4):
        kept, errors, jacobians = [], [], []
        for i,track in tracks.items():
            terms = point_residuals(detector, pose, i, track)
            if terms is None:
                continue
            residual, jacobian = terms
            mask = supported(track, residual, radius)
            if mask is not None:
                kept.append(i)
                errors.extend(residual[mask].ravel())
                jacobians.extend(jacobian[mask].reshape(-1,6))
        if len(kept) < 2 or np.linalg.matrix_rank(jacobians) < 6:
            return None
        step = solve_step(np.asarray(jacobians), np.asarray(errors))
        if np.linalg.norm(step[:3]) > .35 or np.linalg.norm(step[3:]) > .035:
            return None
        pose = pose_step(pose, step)
    return pose, kept


def surface_fit(detector, pairs, prepared, anchors, stamps):
    tracks = {i:anchors[i] for i in prepared if i in anchors and anchors[i].stamp == stamps[i]
              and np.count_nonzero(anchors[i].surface) >= 2}
    if len(tracks) < 2:
        return None
    gradients = {}
    for i,track in sorted(tracks.items(), key=lambda item: -len(item[1].points)):
        if len(track.points) < 6:
            continue
        cam = detector.cameras[i]
        sensor = (track.points+.5)/SCALE-.5
        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                track.local, sensor, cam.intrinsic, detector.geometry.dist[i], iterationsCount=48,
                reprojectionError=4/SCALE, confidence=.99, flags=cv2.SOLVEPNP_EPNP)
        except cv2.error:
            continue
        if not ok or inliers is None or len(inliers) < 5 or not (np.isfinite(tvec).all() and np.isfinite(rvec).all()):
            continue
        seed = cam.pose_to_world(cv2.Rodrigues(rvec)[0], tvec)
        fit = refine_points(detector, seed, tracks)
        if fit is None:
            continue
        pose, ids = fit
        verified = {}
        for j in ids:
            _, image, edges, _ = prepared[j]
            if j not in gradients:
                gradients[j] = (cv2.Sobel(image,cv2.CV_32F,1,0), cv2.Sobel(image,cv2.CV_32F,0,1), edges)
            evidence = observed_edges(detector, pose, j, gradients[j], SCALE)
            if evidence[3]:
                verified[j] = evidence
        ids = tuple(sorted(verified))
        if len(ids) < 2:
            continue
        geometry = detector if len(ids) == len(detector.cameras) else pairs[ids]
        if len(ids) == 2:
            rays = np.array([pose.translation-c.center for c in geometry.cameras])
            rays /= np.linalg.norm(rays,axis=1,keepdims=True)
            if np.linalg.norm(np.cross(*rays)) < np.sin(np.deg2rad(5)):
                continue
        fit = fit_edges(geometry, pose, [gradients[j] for j in ids], SCALE,
                        first_views=[verified[j] for j in ids])
        if fit is None:
            continue
        fitted, overlays = fit
        for j in ids:
            terms = point_residuals(detector, fitted, j, tracks[j])
            if (terms is None or supported(tracks[j], terms[0], 5) is None or
                    protrudes_into_background(prepared[j][1], detector.geometry.pixels(fitted,j))):
                break
        else:
            return ids, (fitted, overlays, [prepared[j][1] for j in ids], 'surface')
    return None
