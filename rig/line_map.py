"""Three-view reconstruction of finite, co-visible edges in the CAM 01 optical frame.

Input segments are in undistorted pixels with the original K. Camera centres
and reconstructed points are in metres. No object dimensions are required.
"""
from itertools import combinations

import cv2
import numpy as np


def project(camera, xyz):
    local = (xyz - camera.center) @ camera.rotation.T
    if np.any(local[:, 2] <= 1e-6):
        return None
    pixels = local @ camera.intrinsic.T
    return pixels[:, :2] / pixels[:, 2:3]


def unit_rows(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-15)


def rays_for(camera, segments):
    homogeneous = np.concatenate((segments, np.ones((*segments.shape[:-1], 1))), axis=-1)
    return unit_rows(homogeneous @ np.linalg.inv(camera.intrinsic).T @ camera.rotation)


def interval_on_line(point, direction, center, rays):
    # Closest points on the 3D line to the two endpoint rays. No correspondence
    # between endpoints from different cameras is assumed.
    cosine = rays @ direction
    denominator = 1 - cosine**2
    if np.min(denominator) < 1e-6:
        return None
    offset = point - center
    return np.sort((cosine * (rays @ offset) - direction @ offset) / denominator)


def line_support(prediction, observations):
    """Find collinear observations with overlapping finite support (in pixels)."""
    if prediction is None or not len(observations):
        return []
    span = prediction[1] - prediction[0]
    length = np.linalg.norm(span)
    if length < 8:
        return []
    direction = span / length
    normal = np.array([-direction[1], direction[0]])
    spans = observations[:, 1] - observations[:, 0]
    lengths = np.linalg.norm(spans, axis=1)
    positions = (observations - prediction[0]) @ direction
    overlap = np.minimum(length, positions.max(axis=1)) - np.maximum(0., positions.min(axis=1))
    # Evaluate only the interval seen by both detectors. An LSD fragment may
    # continue beyond a corner or stop early because of an occlusion.
    signed = (observations - prediction[0]) @ normal
    slope = np.divide(signed[:,1]-signed[:,0], positions[:,1]-positions[:,0],
                      out=np.zeros(len(spans)), where=np.abs(positions[:,1]-positions[:,0]) > 1e-9)
    ends = np.stack((np.maximum(0., positions.min(axis=1)), np.minimum(length, positions.max(axis=1))), axis=1)
    distance = signed[:,:1]+slope[:,None]*(ends-positions[:,:1])
    error = np.sqrt(np.mean(distance**2, axis=1))
    accepted = ((np.abs(unit_rows(spans) @ direction) >= np.cos(np.deg2rad(6)))
                & (overlap >= 8) & (overlap >= .6*np.minimum(length, lengths)) & (error <= 3.0))
    return [(int(i), float(error[i])) for i in np.flatnonzero(accepted)]


def corner_support(cameras, corners, pixels, xyz):
    """Count distinct positions on the line with an observed corner in all three images."""
    direction = unit_rows(xyz[1]-xyz[0])
    length = np.linalg.norm(xyz[1]-xyz[0])
    positions = []
    for i, uv in enumerate(pixels):
        tangent = unit_rows(uv[1]-uv[0])
        delta = corners[i]-uv[0]
        along = delta @ tangent
        close = ((np.abs(delta @ np.array([-tangent[1], tangent[0]])) <= 4)
                 & (along >= -5) & (along <= np.linalg.norm(uv[1]-uv[0])+5))
        for ray in rays_for(cameras[i], corners[i][close]):
            value = interval_on_line(xyz[0], direction, cameras[i].center, ray[None])
            if value is None:
                continue
            point = xyz[0]+value[0]*direction
            observations = [project(cam, point[None]) for cam in cameras]
            if all(p is not None and len(seen) and np.min(np.linalg.norm(seen-p, axis=1)) <= 4
                   for seen, p in zip(corners, observations)):
                positions.append(float(np.clip(value[0], 0., length)))
    separated = []
    for position in sorted(positions):
        # Multiple images and nearby samples may observe the same corner.
        if not separated or position-separated[-1] > max(.006, .15*length):
            separated.append(position)
    return separated


def triangulated_junctions(cameras, corners):
    """Triangulate actual corner observations; the third camera checks pixel identity."""
    if any(not len(points) for points in corners):
        return []
    projections = [cam.intrinsic @ np.column_stack((cam.rotation, -cam.rotation @ cam.center))
                   for cam in cameras]
    rays = [rays_for(cam, points) for cam, points in zip(cameras, corners)]
    hypotheses = {}
    for a, b in combinations(range(3), 2):
        c = 3-a-b
        baseline = cameras[b].center-cameras[a].center
        normals = unit_rows(np.cross(rays[a], baseline))
        near = np.abs(normals @ rays[b].T)*cameras[b].intrinsic[0,0] < 5
        left, right = np.where(near)
        if not len(left):
            continue
        h = cv2.triangulatePoints(projections[a], projections[b], corners[a][left].T, corners[b][right].T)
        for i, j, homogeneous in zip(left, right, h.T):
            if abs(homogeneous[3]) < 1e-9:
                continue
            point = homogeneous[:3]/homogeneous[3]
            px = [project(cam, point[None]) for cam in cameras]
            if any(p is None for p in px):
                continue
            third_error = np.linalg.norm(corners[c]-px[c], axis=1)
            k = np.argmin(third_error)
            ids = [0]*3
            ids[a], ids[b], ids[c] = int(i), int(j), int(k)
            errors = [np.linalg.norm(view[idx]-p) for view,idx,p in zip(corners,ids,px)]
            angle = np.linalg.norm(np.cross(rays[a][i], rays[b][j]))
            if max(errors) <= 4 and angle > .20:
                hypotheses.setdefault(tuple(ids), {})[c] = (point, float(third_error[k]), angle)
    used = [set() for _ in cameras]
    accepted = []
    for ids, fits in sorted(hypotheses.items(), key=lambda item:
                            (-len(item[1]), min(v[1] for v in item[1].values()))):
        if any(i in taken for i,taken in zip(ids,used)):
            continue
        for i,taken in zip(ids,used):
            taken.add(i)
        directions = np.stack([ray[idx] for ray,idx in zip(rays,ids)])
        weights = np.eye(3)-directions[:,:,None]*directions[:,None,:]
        point = np.linalg.solve(weights.sum(axis=0),
                                sum(w @ cam.center for w,cam in zip(weights,cameras)))
        accepted.append((point, ids, fits))
    return accepted


def supported_span(pixel, segments):
    """Fraction of a projected edge covered by the union of collinear image fragments."""
    matches = line_support(pixel, segments)
    if not matches:
        return None
    length = np.linalg.norm(pixel[1]-pixel[0])
    along = (segments[[idx for idx,_ in matches]]-pixel[0]) @ ((pixel[1]-pixel[0])/length)
    intervals = np.clip(np.sort(along, axis=1), 0., length)
    covered = previous = 0.
    for lo, hi in sorted(intervals.tolist()):
        covered += max(0., hi-max(lo, previous))
        previous = max(hi, previous)
    # The longest single supporting fragment is used for assignment conflicts.
    best = int(np.argmax(intervals[:,1]-intervals[:,0]))
    return matches[best][0], covered/length, matches[best][1]


def junction_edges(cameras, segments, junctions):
    candidates = []
    for (p, _, start), (q, _, end) in combinations(junctions, 2):
        common = start.keys() & end.keys()
        if not common:
            continue
        # Both endpoints must be independently seen in the same third camera.
        c = max(common, key=lambda k: min(start[k][2], end[k][2]))
        pair_xyz = np.stack((start[c][0], end[c][0]))
        xyz = np.stack((p, q))
        supports = [supported_span(project(cam, xyz), lines) for cam,lines in zip(cameras,segments)]
        if any(s is None for s in supports):
            continue
        ids, coverage, _ = zip(*supports)
        independent = dict(line_support(project(cameras[c], pair_xyz), segments[c])).get(ids[c])
        if independent is None:
            continue
        if min(coverage) < .45 or np.median(coverage) < .70:
            continue
        candidates.append(dict(construction='junctions', observations=list(ids), endpoints_cam1_m=xyz.tolist(),
                               supported_length_mm=float(np.linalg.norm(xyz[1]-xyz[0])*1000),
                               span_coverage=list(coverage), held_out_camera=c+1, held_out_rms_px=independent,
                               held_out_junction_errors_px=[start[c][1], end[c][1]],
                               corner_support_cam1_m=xyz.tolist()))
    return sorted(candidates, key=lambda e: -min(e['span_coverage']))


def reconstruct(cameras, segments, corners):
    if len(cameras) != 3 or len(segments) != 3 or len(corners) != 3:
        raise ValueError('Line mapping requires three calibrated views')
    rays = [rays_for(cam, lines) for cam, lines in zip(cameras, segments)]
    normals = [unit_rows(np.cross(r[:, 0], r[:, 1])) for r in rays]
    proposals = {}
    for a, b in combinations(range(3), 2):
        c = 3 - a - b
        for ia, na in enumerate(normals[a]):
            crosses = np.cross(na, normals[b])
            sines = np.linalg.norm(crosses, axis=1)
            for ib in np.flatnonzero(sines > np.sin(np.deg2rad(12))):
                direction = crosses[ib] / sines[ib]
                nb = normals[b][ib]
                point = np.linalg.solve([na, nb, direction],
                                        [na @ cameras[a].center, nb @ cameras[b].center, 0.])
                intervals = [interval_on_line(point, direction, cameras[k].center, rays[k][idx])
                             for k, idx in ((a, ia), (b, ib))]
                if any(v is None for v in intervals):
                    continue
                lo = max(v[0] for v in intervals)
                hi = min(v[1] for v in intervals)
                if hi <= lo:
                    continue
                endpoints = point + np.array([lo, hi])[:, None]*direction
                for ic, error in line_support(project(cameras[c], endpoints), segments[c]):
                    interval = interval_on_line(point, direction, cameras[c].center, rays[c][ic])
                    if interval is None:
                        continue
                    bounds = np.array([max(lo, interval[0]), min(hi, interval[1])])
                    if bounds[1] <= bounds[0]:
                        continue
                    xyz = point + bounds[:, None]*direction
                    pixels = [project(cam, xyz) for cam in cameras]
                    if any(p is None or np.linalg.norm(p[1]-p[0]) < 8 for p in pixels):
                        continue
                    ids = [0]*3
                    ids[a], ids[b], ids[c] = ia, int(ib), ic
                    ids = tuple(ids)
                    fractions = [np.linalg.norm(p[1]-p[0])/np.linalg.norm(seg[idx,1]-seg[idx,0])
                                 for p, seg, idx in zip(pixels, segments, ids)]
                    coverage = float(np.median(fractions))
                    if coverage >= .4:
                        proposals.setdefault(ids, []).append((sines[ib], error, c, xyz, coverage))

    # Compare complete three-view assignments. A second unrelated association
    # must not re-use the same image edge as a different 3D landmark.
    ranked = []
    for ids, fits in proposals.items():
        sine, error, held_out, xyz, coverage = max(fits, key=lambda v: v[0])
        anchors = corner_support(cameras, corners, [project(cam, xyz) for cam in cameras], xyz)
        if anchors:
            ranked.append((ids, len(fits), sine, error, held_out, xyz, coverage, anchors))
    ranked.sort(key=lambda v: (-min(2,len(v[7])), -v[1], -v[6], v[3]))
    used = [set() for _ in cameras]
    result = []
    junctions = triangulated_junctions(cameras, corners)
    for edge in junction_edges(cameras, segments, junctions):
        ids = edge['observations']
        if not any(idx in used[k] for k,idx in enumerate(ids)):
            result.append(edge)
            for k, idx in enumerate(ids):
                used[k].add(idx)
    for ids, votes, sine, error, held_out, xyz, coverage, anchors in ranked:
        if any(idx in used[k] for k, idx in enumerate(ids)):
            continue
        for k, idx in enumerate(ids):
            used[k].add(idx)
        result.append(dict(construction='planes', observations=list(ids), endpoints_cam1_m=xyz.tolist(),
                           supported_length_mm=float(np.linalg.norm(xyz[1]-xyz[0])*1000),
                           pair_angle_deg=float(np.rad2deg(np.arcsin(np.clip(sine, 0., 1.)))),
                           held_out_camera=held_out+1, held_out_rms_px=error, supporting_pairs=votes,
                           corner_support_cam1_m=(xyz[0]+np.array(anchors)[:,None]
                                                  *unit_rows(xyz[1]-xyz[0])).tolist()))
    return result, [dict(point_cam1_m=p.tolist(), observations=list(ids),
                         held_out_errors_px={str(c+1): v[1] for c,v in fits.items()})
                    for p,ids,fits in junctions]
