"""Locate a solid, dark cuboid by its outlines and verify it in every camera."""
from dataclasses import dataclass
from itertools import combinations, product

import cv2
import numpy as np

from pose.fusion import EDGES, EDGE_AXES, Pose, visible
from rig.box_motion import TrackingGap
from rig.native import edge_scan, fit_edge_pose


angles = np.arange(24) * np.pi / 12
DIRECTIONS = np.stack((np.cos(angles), np.sin(angles)))
EDGE_FRACTIONS = np.linspace(.12, .88, 11)[None, :, None]
NORMAL_OFFSETS = np.arange(-9, 10)
EDGE_LAYOUT = np.column_stack((EDGES, EDGE_AXES)).astype(np.float64)
MONOCULAR_REGULARIZER = np.diag([18., 18., 18., 80., 80., 80.])
OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def orientations():
    # Sample the undirected short axis, then rotate the square face around it.
    rotations = []
    for pitch in (0, 30, 60, 90):
        azimuths = range(0, 180 if pitch == 0 else 360, 20) if pitch < 90 else (0,)
        elevation = np.deg2rad(pitch)
        for azimuth in np.deg2rad(azimuths):
            z = np.array([np.sin(azimuth)*np.cos(elevation), np.sin(elevation),
                          np.cos(azimuth)*np.cos(elevation)])
            x = np.array([np.cos(azimuth), 0, -np.sin(azimuth)])
            y = np.cross(z, x)
            for spin in np.deg2rad([0, 30, 60]):
                u = x*np.cos(spin) + y*np.sin(spin)
                rotations.append(np.column_stack((u, np.cross(z, u), z)))
    return np.array(rotations)


ROTATIONS = orientations()
UPRIGHT_ROTATIONS = np.array([cv2.Rodrigues(np.array([0.,angle,0.]))[0]
                              for angle in np.deg2rad(np.arange(0,180,4))])
PAIR_ROTATIONS = np.concatenate((ROTATIONS, UPRIGHT_ROTATIONS))


def silhouettes(gray):
    small = cv2.resize(gray, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    threshold = cv2.threshold(small, 0, 255, cv2.THRESH_OTSU)[0]
    height, width = small.shape
    candidates = []
    for fraction in (.4, .56, .72):
        binary = np.uint8(small < threshold*fraction)
        mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, OPEN_KERNEL)
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(contour)
            if min(w,h) < 18 or max(w,h) > .7*min(width,height) or not .32 < w/h < 3:
                continue
            if x == 0 or y == 0 or x+w == width or y+h == height:
                continue
            area = cv2.contourArea(contour)
            hull = cv2.convexHull(contour)
            if area < .83*cv2.contourArea(hull):
                continue
            if area < .6*w*h:
                # A tilted face leaves empty triangles in an axis-aligned box.
                short, long = sorted(cv2.minAreaRect(hull)[1])
                if short < 18 or short <= .32*long or area < .6*short*long:
                    continue
            center = np.float64([2*x+w, 2*y+h])
            if all(np.linalg.norm(center-old) > 12 for old, _, _ in candidates):
                # Opening disconnects thin supports but rounds the corners.
                # Recover original boundary pixels immediately around this component.
                component = np.zeros((h+8,w+8), np.uint8)
                cv2.drawContours(component, [contour - np.int32([x-4,y-4])], -1, 1, cv2.FILLED)
                roi = cv2.dilate(component, OPEN_KERNEL)[4:4+h,4:4+w] & binary[y:y+h,x:x+w]
                boundary = cv2.findNonZero(roi)
                hull = (cv2.convexHull(boundary) + np.int32([x,y]))*2
                x0, y0 = max(0, 2*x-6), max(0, 2*y-6)
                crop = gray[y0:2*(y+h)+6, x0:2*(x+w)+6]
                envelope = np.zeros_like(crop)
                origin = np.int32([x0,y0])
                cv2.fillConvexPoly(envelope, hull-origin, 1)
                body = cv2.dilate(envelope, OPEN_KERNEL) & np.uint8(crop < threshold*fraction)
                parts = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                if parts:
                    hull = cv2.convexHull(max(parts, key=cv2.contourArea)) + origin
                    candidates.append((center, hull.reshape(-1,2), area))
    return sorted(candidates, key=lambda c: -c[2])[:6]


def outline_seeds(detector, contours):
    proposals = []
    cameras = detector.cameras
    offsets = detector.vertices @ ROTATIONS.transpose(0,2,1)
    for i, j in combinations(range(len(cameras)), 2):
        for left, right in product(contours[i], contours[j]):
            pair = ((i, left), (j, right))
            pixels = [cv2.undistortPoints(center.reshape(1,1,2), cameras[s].intrinsic,
                                          detector.geometry.dist[s], P=cameras[s].intrinsic).reshape(2,1)
                      for s, (center, _, _) in pair]
            point = cv2.triangulatePoints(detector.projections[i], detector.projections[j], *pixels).ravel()
            if abs(point[3]) < 1e-8:
                continue
            center = point[:3] / point[3]
            world = offsets + center
            matches = dict(pair)
            for s, cam in enumerate(cameras):
                if s in matches or not contours[s] or (center-cam.center) @ cam.rotation[2] <= .12:
                    continue
                middle = cv2.projectPoints(center.reshape(1,3), cv2.Rodrigues(cam.rotation)[0],
                                           -cam.rotation @ cam.center, cam.intrinsic, detector.geometry.dist[s])[0].ravel()
                closest = min(contours[s], key=lambda c: np.linalg.norm(c[0]-middle))
                if np.linalg.norm(closest[0]-middle) <= 24:
                    matches[s] = closest
            scores, references = [], []
            for s, (measured, hull, _) in matches.items():
                cam = cameras[s]
                if (center-cam.center) @ cam.rotation[2] <= .12:
                    break
                uv = cv2.projectPoints(world.reshape(-1,3), cv2.Rodrigues(cam.rotation)[0],
                                       -cam.rotation @ cam.center, cam.intrinsic, detector.geometry.dist[s])[0]
                uv = uv.reshape(-1,8,2)
                if np.linalg.norm(uv.mean(axis=(0,1))-measured) > 24:
                    break
                reference = (hull @ DIRECTIONS).max(axis=0)
                difference = (uv @ DIRECTIONS).max(axis=1)-reference
                if len(matches) > 2:
                    widths = difference + np.roll(difference, len(angles)//2, axis=1)
                    scores.append(np.abs(widths).mean(axis=1) + .2*np.abs(difference).mean(axis=1))
                else:
                    scores.append(np.abs(difference).mean(axis=1))
                references.append((s, reference))
            if len(scores) == len(matches):
                costs = np.mean(scores, axis=0) if len(matches)>2 else np.max(scores, axis=0)
                order = np.argsort(costs)[:8 if len(matches)>2 else 1]
                if costs[order[0]] < 17:
                    seeds = [Pose(ROTATIONS[k], center) for k in order]
                    proposals.append((costs[order[0]], references, seeds))
    return sorted(proposals, key=lambda p: p[0])


def camera_points(points, pose, camera):
    """Return rotated body offsets and the corresponding optical-frame points."""
    offsets = points @ pose.rotation.T
    return offsets, (offsets + pose.translation - camera.center) @ camera.rotation.T


def image_jacobian(jacobian, camera, normals, offsets):
    # projectPoints gives d(pixel)/d(camera translation). Chain through
    # camera extrinsics and the infinitesimal rotation about the box center.
    derivative = np.einsum('...i,...ij->...j', normals, jacobian @ camera.rotation)
    return np.concatenate((np.cross(offsets, derivative), derivative), axis=-1)


def pose_step(pose, step):
    return Pose(cv2.Rodrigues(step[:3])[0] @ pose.rotation, pose.translation+step[3:])


def shift_pose(pose, dt_s, lin_vel=None, ang_vel=None):
    if not dt_s or (lin_vel is None and ang_vel is None):
        return pose
    rot = pose.rotation if ang_vel is None else cv2.Rodrigues(ang_vel * dt_s)[0] @ pose.rotation
    trans = pose.translation if lin_vel is None else pose.translation + lin_vel * dt_s
    return Pose(rot, trans)


def solve_step(jacobian, residual):
    weights = np.sqrt(np.minimum(1., 3 / np.maximum(np.abs(residual), 1e-8)))
    return np.linalg.lstsq(jacobian*weights[:,None], residual*weights, rcond=None)[0]


def fit_outlines(detector, pose, references):
    return fit_outline_seeds(detector, [pose], references)[0]


def outline_residuals(detector, references, rotations, centers):
    """Evaluate projected support and its Jacobian for a batch of poses."""
    offsets = detector.vertices @ rotations.transpose(0, 2, 1)
    batch = np.arange(len(centers))[:, None]
    errors, jacobians = [], []
    for i, reference in references:
        cam = detector.cameras[i]
        xyz = (offsets + centers[:, None] - cam.center) @ cam.rotation.T
        uv, jac = cv2.projectPoints(xyz.reshape(-1, 3), np.zeros(3), np.zeros(3),
                                    cam.intrinsic, detector.geometry.dist[i])
        projected = uv.reshape(-1, 8, 2) @ DIRECTIONS
        vertices = projected.argmax(axis=1)
        errors.append(reference - projected.max(axis=1))
        jacobians.append(image_jacobian(jac[:, 3:6].reshape(-1, 8, 2, 3)[batch, vertices],
                                        cam, DIRECTIONS.T, offsets[batch, vertices]))
    return np.concatenate(errors, axis=1), np.concatenate(jacobians, axis=1)

def fit_outline_seeds(detector, seeds, references):
    """Fit independent seeds together; each keeps its own robust step and stopping decision."""
    rotations = np.stack([p.rotation for p in seeds])
    centers = np.stack([p.translation for p in seeds])
    active = np.arange(len(seeds))
    residual, jacobian = outline_residuals(detector, references, rotations, centers)
    for _ in range(10):
        steps = np.stack([solve_step(j, r) for j, r in zip(jacobian, residual)])
        steps *= np.minimum(1., .2 / np.maximum(1e-8, np.linalg.norm(steps[:, :3], axis=1)))[:, None]
        moving = np.linalg.norm(steps, axis=1) >= .0001
        if not moving.any():
            break
        active, steps = active[moving], steps[moving]
        trial_rotations = np.stack([cv2.Rodrigues(step[:3])[0] for step in steps]) @ rotations[active]
        trial_centers = centers[active] + steps[:, 3:]
        errors, derivatives = outline_residuals(detector, references, trial_rotations, trial_centers)
        improved = np.sqrt(9 + errors**2).sum(axis=1) < np.sqrt(9 + residual[moving]**2).sum(axis=1)
        if not improved.any():
            break
        active = active[improved]
        rotations[active], centers[active] = trial_rotations[improved], trial_centers[improved]
        residual, jacobian = errors[improved], derivatives[improved]
    return [Pose(r, t) for r, t in zip(rotations, centers)]


@dataclass(frozen=True)
class EdgeMatches:
    ids: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    targets: np.ndarray

    def residuals(self, detector, pose, i):
        cam = detector.cameras[i]
        xyz = (self.points @ pose.rotation.T + pose.translation - cam.center) @ cam.rotation.T
        uv = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), cam.intrinsic, detector.geometry.dist[i])[0]
        return self.targets - np.sum(uv.reshape(-1, 2) * self.normals, axis=1)


def save_edge_matches(matches, ids, points, normals, pixels, residual, keep):
    if matches is not None and keep.any():
        keys = np.column_stack(np.nonzero(keep))
        keys[:, 0] = ids[keys[:, 0]]
        normals = np.broadcast_to(normals[:, None], pixels.shape)[keep]
        targets = np.sum(pixels[keep] * normals, axis=1) + residual[keep]
        matches.append(EdgeMatches(keys, points[keep], normals, targets))


def _edge_scan_python(uv, normals, gx, gy, canny, scale, subpixel):
    scan = np.rint(uv[:,:,None] + normals[:,None,None]*NORMAL_OFFSETS[None,None,:,None]).astype(int)
    x, y = scan[...,0], scan[...,1]
    h, w = canny.shape
    inside = (x>=0) & (x<w) & (y>=0) & (y<h)
    x_clip, y_clip = x.clip(0,w-1), y.clip(0,h-1)
    dx, dy = gx[y_clip,x_clip], gy[y_clip,x_clip]
    normal_gradient = dx*normals[:,0,None,None] + dy*normals[:,1,None,None]
    hits = inside & (canny[y_clip,x_clip]>0) & (normal_gradient**2 > .70*(dx**2+dy**2))
    nearest = np.where(hits, abs(NORMAL_OFFSETS), 100).argmin(axis=2)
    if subpixel:
        rows_idx = np.arange(uv.shape[0])[:, None]
        cols_idx = np.arange(uv.shape[1])[None, :]
        xh = x[rows_idx, cols_idx, nearest]
        yh = y[rows_idx, cols_idx, nearest]
        base_off = (xh - uv[...,0])*normals[:,0,None] + (yh - uv[...,1])*normals[:,1,None]
        g_abs = np.abs(normal_gradient)
        k_prev = np.maximum(nearest - 1, 0)
        k_next = np.minimum(nearest + 1, len(NORMAL_OFFSETS) - 1)
        g0 = g_abs[rows_idx, cols_idx, nearest]
        gm = g_abs[rows_idx, cols_idx, k_prev]
        gp = g_abs[rows_idx, cols_idx, k_next]
        denom = 2.0 * (gm - 2.0*g0 + gp)
        valid_peak = (nearest > 0) & (nearest < len(NORMAL_OFFSETS) - 1) & (g0 >= gm) & (g0 >= gp) & (denom < -1e-5)
        delta_k = np.where(valid_peak, np.clip((gm - gp) / np.where(valid_peak, denom, -1.0), -0.5, 0.5), 0.0)
        residual = (base_off + delta_k) / scale
    else:
        residual = NORMAL_OFFSETS[nearest] / scale
    matched = hits.any(axis=2)
    # The two middle finite samples give the exact median for each visible edge.
    ordered = np.sort(np.where(matched, residual, np.inf), axis=1)
    counts = matched.sum(axis=1)
    rows = np.arange(len(counts))
    medians = .5 * (ordered[rows, np.maximum(counts-1, 0)//2] + ordered[rows, counts//2])
    matched &= np.abs(residual - medians[:, None]) < 4
    supported = matched.sum(axis=1) >= 6
    matched &= supported[:,None]
    return residual, matched, supported


def observed_edges(detector, pose, i, gradient, scale, *, subpixel=True, matches=None):
    cam = detector.cameras[i]
    gx, gy, canny = gradient
    ids = visible(detector.geometry.box, pose, cam)[2]
    if not ids.size:
        return np.empty(0), np.empty((0, 6)), (np.empty((0, 2, 2)), np.empty(0, bool)), False
    segments = detector.geometry.pixels(pose, i)[EDGES[ids]]
    direction = segments[:,1] - segments[:,0]
    normals = direction[:,[1,0]] * [-1,1]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1)
    ends = detector.vertices[EDGES[ids]]
    points = (1-EDGE_FRACTIONS)*ends[:,0,None] + EDGE_FRACTIONS*ends[:,1,None]
    offsets = points @ pose.rotation.T
    xyz = (offsets + pose.translation - cam.center) @ cam.rotation.T
    uv, jac = cv2.projectPoints(xyz.reshape(-1,3), np.zeros(3), np.zeros(3), cam.intrinsic,
                                detector.geometry.dist[i])
    uv = (uv.reshape(*offsets.shape[:2],2)+.5)*scale-.5
    scan = _edge_scan_python if edge_scan is None else edge_scan
    residual, matched, supported = scan(uv, normals, gx, gy, canny, scale, subpixel)
    jacobian = image_jacobian(jac[:,3:6].reshape(*offsets.shape[:2],2,3)[matched], cam,
                              np.broadcast_to(normals[:,None], uv.shape)[matched], offsets[matched])
    save_edge_matches(matches, ids, points, normals, (uv+.5)/scale-.5, residual, matched)
    error = residual[matched]
    verified = (supported.sum() >= max(4, len(ids)/2) and len(np.unique(EDGE_AXES[ids[supported]])) >= 2
                and np.median(abs(error)) <= 3.5)
    return error, jacobian, (segments, supported), verified


def _edge_step(jacobian, residual, monocular):
    if np.linalg.matrix_rank(jacobian) < 6:
        return None
    if monocular:
        # A single view weakly constrains range and out-of-plane rotation.
        jacobian = np.vstack((jacobian, MONOCULAR_REGULARIZER))
        residual = np.r_[residual, np.zeros(6)]
    return solve_step(jacobian, residual)


def fit_edges(detector, pose, gradients, scale, *, first_views=None, view_dt=None, lin_vel=None, ang_vel=None, subpixel=True):
    if fit_edge_pose is not None:
        cameras = tuple((cam.rotation, cam.center, cam.intrinsic, detector.geometry.dist[i],
                         cam.image_size or (-1, -1))
                        for i, cam in enumerate(detector.cameras[:len(gradients)]))
        fit = fit_edge_pose(
            pose.rotation, pose.translation, detector.vertices, EDGE_LAYOUT, EDGE_FRACTIONS.ravel(),
            cameras, tuple(gradients), scale, first_views,
            () if view_dt is None else tuple(float(dt) for dt in view_dt),
            lin_vel, ang_vel, subpixel, cv2.projectPoints, cv2.Rodrigues, _edge_step,
        )
        if fit is None:
            return None
        rotation, translation, overlays = fit
        return Pose(rotation, translation), overlays

    use_async = view_dt is not None and (lin_vel is not None or ang_vel is not None)
    for iteration in range(6):
        if iteration == 0 and first_views is not None and not use_async:
            views = first_views
        elif use_async:
            views = []
            for i, g in enumerate(gradients):
                dt_i = float(view_dt[i])
                p_i = shift_pose(pose, dt_i, lin_vel, ang_vel)
                err, jac, ov, ok = observed_edges(detector, p_i, i, g, scale, subpixel=subpixel)
                if dt_i and ang_vel is not None and len(jac):
                    jac = jac.copy()
                    jac[:, :3] = jac[:, :3] @ cv2.Rodrigues(ang_vel * dt_i)[0]
                views.append((err, jac, ov, ok))
        else:
            views = [observed_edges(detector, pose, i, g, scale, subpixel=subpixel)
                     for i, g in enumerate(gradients)]
        residual = np.concatenate([v[0] for v in views])
        if len(residual) < 18:
            return None
        jacobian = np.concatenate([v[1] for v in views])
        step = _edge_step(jacobian, residual, len(gradients) == 1)
        if step is None:
            return None
        if iteration == 5 or (np.linalg.norm(step[:3]) < .001 and np.linalg.norm(step[3:]) < .0001):
            return (pose, [v[2] for v in views]) if all(v[3] for v in views) else None
        if np.linalg.norm(step[:3]) > .14 or np.linalg.norm(step[3:]) > .015:
            return None
        pose = pose_step(pose, step)


def boundary_cost(detector, pose, images, scale):
    costs = []
    for i, image in enumerate(images):
        pixels = detector.geometry.pixels(pose,i)*scale
        hull = cv2.convexHull(np.float32(pixels)).reshape(-1,2)
        sides = np.roll(hull,-1,axis=0)-hull
        lengths = np.linalg.norm(sides,axis=1)
        keep = lengths > 5
        if not keep.any():
            return np.inf
        points = hull[keep,None] + EDGE_FRACTIONS*sides[keep,None]
        normals = sides[keep][:,[1,0]]*[-1,1] / lengths[keep,None]
        normals *= np.sign(((points[:,5]-hull.mean(axis=0))*normals).sum(axis=1))[:,None]
        samples = points[:,:,None] + normals[:,None,None]*NORMAL_OFFSETS[None,None,:,None]
        def intensity(offset):
            xy = np.rint(samples + offset*normals[:,None,None]).astype(int)
            return image[xy[...,1].clip(0,image.shape[0]-1), xy[...,0].clip(0,image.shape[1]-1)].astype(float)
        inside, outside = intensity(-2.5), intensity(2.5)
        transitions = (outside-inside > 18) & (inside < 90)
        distance = np.where(transitions, abs(NORMAL_OFFSETS), 12).min(axis=2)
        costs.append(np.average(np.median(distance,axis=1), weights=lengths[keep]))
    return np.mean(costs) + .45*max(costs)


def single_outline(detector, contours, gradients, edges, scale, images, upright=False):
    """A clear silhouette constrains depth by metric size. Score all views before fitting."""
    distances = [cv2.distanceTransform(255-edge, cv2.DIST_L2, 3) for edge in edges]
    pair = len(contours) == 2
    rotations = UPRIGHT_ROTATIONS if upright else (PAIR_ROTATIONS if pair else ROTATIONS)
    depth_factors = np.array([.97,1.,1.03] if upright else ([.94,.97,1.,1.03,1.06] if pair else [1.]))
    trials = np.tile(rotations, (len(depth_factors),1,1))
    proposals = []
    for i, candidates in enumerate(contours):
        cam = detector.cameras[i]
        intrinsic = cam.intrinsic
        focal = intrinsic.diagonal()[:2]
        offsets = detector.vertices @ rotations.transpose(0,2,1) @ cam.rotation.T
        extent = np.ptp(offsets[:,:,:2], axis=1) * focal
        for center, hull, _ in candidates[:3]:
            low, high = hull.min(axis=0), hull.max(axis=0)
            size = high-low
            if size.min() < 30:
                continue
            ray = cv2.undistortPoints(center.reshape(1,1,2), intrinsic, detector.geometry.dist[i]).ravel()
            depth = np.mean(extent/size, axis=1)
            positions = depth[:,None] * np.r_[ray, 1.]
            for _ in range(2):
                vertices = offsets + positions[:,None]
                uv = cv2.projectPoints(vertices.reshape(-1,3), np.zeros(3), np.zeros(3),
                                       intrinsic, detector.geometry.dist[i])[0].reshape(-1,8,2)
                lower, upper = uv.min(axis=1), uv.max(axis=1)
                correction = np.mean((upper-lower)/size, axis=1)
                positions[:,:2] += positions[:,2,None] * (.5*(low+high-lower-upper)/focal)
                positions *= correction[:,None]
            centers = (positions[None]*depth_factors[:,None,None]).reshape(-1,3) @ cam.rotation + cam.center
            reference = (hull @ DIRECTIONS).max(axis=0)
            outline_cost = np.abs((uv @ DIRECTIONS).max(axis=1)-reference).mean(axis=1)
            costs = detector.costs(trials, centers, distances) + (.09 if pair else .14)*np.tile(outline_cost,len(depth_factors))
            for index in np.argsort(costs)[:14 if pair else 4]:
                proposals.append((costs[index], Pose(trials[index], centers[index]), i, reference))
    fits = []
    for _, seed, i, reference in sorted(proposals, key=lambda p: p[0])[:5 if upright else (18 if pair else 8)]:
        if not pair and fits and np.linalg.norm(fits[0][1][0].translation-seed.translation) < .025:
            continue
        fit = fit_edges(detector, seed, gradients, scale)
        if fit is None:
            continue
        pixels = detector.geometry.pixels(fit[0], i)
        outline_error = np.abs((pixels @ DIRECTIONS).max(axis=0)-reference).mean()
        if upright:
            # The expedited upright search is for a solid dark box in two
            # images. A wireframe still needs the unrestricted orientation fit.
            dark_views = 0
            for j, gray in enumerate(images):
                uv = detector.geometry.pixels(fit[0], j)
                inner = np.rint((.5*uv + .5*uv.mean(axis=0))*scale).astype(int)
                x, y = inner.T
                if ((x>=0) & (x<gray.shape[1]) & (y>=0) & (y<gray.shape[0])).all():
                    dark_views += np.median(gray[y,x]) < 85
            if dark_views < 2:
                continue
        if outline_error < (5 if upright else 10):
            cost = 0.
            if pair:
                cost = boundary_cost(detector, fit[0], images, scale) + .06*outline_error
                cost -= .6*np.mean([np.mean(mask) for _, mask in fit[1]])
            fits.append((cost, fit))
    if not fits:
        return None
    best_cost, best = min(fits, key=lambda item:item[0])
    if any(cost < best_cost+.5 and np.linalg.norm(best[0].translation-fit[0].translation) > .025
           for cost, fit in fits):
        raise TrackingGap('여러 위치에서 같은 크기의 상자가 검출됐습니다.')
    return best


def locate(detector, contours, small, edges, scale, *, extended=False, closed_only=False, single_only=False):
    if not any(contours):
        return None
    gradients = [(cv2.Sobel(im,cv2.CV_32F,1,0), cv2.Sobel(im,cv2.CV_32F,0,1), edge)
                 for im, edge in zip(small, edges)]
    if extended or single_only:
        return single_outline(detector, contours, gradients, edges, scale, small, upright=single_only)
    proposals = outline_seeds(detector, contours)
    best = None
    for _, references, seeds in proposals[:6]:
        if best is not None and np.linalg.norm(best[0].translation-seeds[0].translation) < .025:
            continue
        fitted = fit_outline_seeds(detector, seeds, references)
        def outline_error(pose):
            return max(np.abs((detector.geometry.pixels(pose,i) @ DIRECTIONS).max(axis=0)-ref).mean()
                       for i, ref in references)
        error, pose = min(((outline_error(p), p) for p in fitted), key=lambda item: item[0])
        result = views = None
        if len(references) == len(small) and error < 2.5:
            # A featureless face has no internal seams. Pulling it toward
            # unrelated lines can degrade a tightly measured external outline.
            views = [observed_edges(detector, pose, i, g, scale) for i, g in enumerate(gradients)]
            if all(v[3] for v in views):
                result = pose, [v[2] for v in views]
        if result is None:
            result = fit_edges(detector, pose, gradients, scale, first_views=views)
        if result is not None:
            if best is not None:
                raise TrackingGap('여러 위치에서 같은 크기의 상자가 검출됐습니다.')
            best = result
    if best is None and not closed_only:
        return single_outline(detector, contours, gradients, edges, scale, small, upright=True)
    return best
