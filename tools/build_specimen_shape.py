"""Fit a prismatic stepped specimen to a static, calibrated three-view recording."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from rig.common import load_json
from rig.line_map import rays_for
from rig.live_cuboid import calibrated_views


def ray(camera, distortion, pixel):
    raw = np.array(pixel, float).reshape(1, 1, 2)
    uv = cv2.undistortPoints(raw, camera.intrinsic, np.asarray(distortion), P=camera.intrinsic)
    return rays_for(camera, uv.reshape(2))


def front_geometry(marks, cameras, rig, profile):
    points = {}
    for name, pixels in marks.items():
        planes = []
        for cam, d, pixel in zip(cameras, rig['D'], pixels):
            v = ray(cam, d, pixel)
            planes.append(np.eye(3) - np.outer(v, v))
        points[name] = np.linalg.solve(sum(planes), sum(p @ c.center for p, c in zip(planes, cameras)))
    # The front face, its bottom edge and the visible opening fix the body profile.
    centroid = np.mean(list(points.values()), axis=0)
    normal = np.linalg.svd(np.array(list(points.values())) - centroid)[2][-1]
    if normal @ (centroid - cameras[0].center) < 0:
        normal = -normal
    x = points['front_base_right'] - points['front_base_left']
    x -= normal * (normal @ x)
    x /= np.linalg.norm(x)
    y = np.cross(normal, x)
    basis = np.array([x, y])
    coords = {key: basis @ (p - centroid) for key, p in points.items()}
    for name, pixel in profile.items():
        direction = ray(cameras[0], rig['D'][0], pixel)
        xyz = cameras[0].center + direction * ((centroid - cameras[0].center) @ normal) / (direction @ normal)
        coords[name] = basis @ (xyz - centroid)
    return centroid, basis, normal, coords


def prism(coords):
    """Tile the two flat caps around the step and bore, then close each exposed edge."""
    left, bottom = coords['front_base_left']
    notch, shoulder = coords['inside_step_front']
    hole_left, hole_top = coords['opening_top_left']
    hole_right = coords['opening_top_right'][0]
    hole_bottom = coords['opening_bottom_left'][1]
    bevel_bottom = coords['front_base_right'][0]
    right, bevel_top = coords['bevel_top']
    xs = [left, notch, hole_left, hole_right, bevel_bottom, right]
    ys = [coords['top'][1], hole_top, hole_bottom, shoulder, bevel_top, bottom]
    if min(np.diff(xs)) <= 0 or min(np.diff(ys)) <= 0:
        raise ValueError('Invalid ordering of the measured front-face landmarks')
    vertices, ids, faces, cap_edges = [], {}, [], {}

    def vertex(i, j, rear):
        if i == len(xs)-1 and j == len(ys)-1:
            i -= 1  # clipped bottom corner, shared by both adjacent cap patches
        key = (i, j, rear)
        if key not in ids:
            ids[key] = len(vertices)
            vertices.append([xs[i], ys[j], rear])
        return ids[key]

    for j in range(len(ys)-1):
        for i in range(len(xs)-1):
            if (i == 0 and j < 3) or (i == 2 and j == 1):
                continue
            cell = [(i,j), (i+1,j), (i+1,j+1), (i,j+1)]
            front = list(dict.fromkeys(vertex(*p, 0) for p in cell))
            back = list(dict.fromkeys(vertex(*p, 1) for p in cell))
            faces.extend([front[::-1], back])
            for k, a in enumerate(front):
                b = front[(k+1) % len(front)]
                if (b,a) in cap_edges:
                    del cap_edges[b,a]
                else:
                    cap_edges[a,b] = [a, b, back[(k+1) % len(back)], back[k]]
    return np.array(vertices), faces + list(cap_edges.values())


def fit_depth(uvz, faces, center, basis, normal, cameras, rig, masks):
    plane = uvz[:, :2] @ basis + center
    # Work only in the annotated image windows. External contours include solid
    # interior pixels even when the camera sees background through the bore.
    views = []
    for i, cam in enumerate(cameras):
        poly = np.int32(masks[str(i+1)]['outline'])
        low = poly.min(0)-35
        target = np.zeros(tuple((poly.max(0)-low+35)[::-1]), np.uint8)
        cv2.fillPoly(target, [poly-low], 1)
        views.append((cam, low, target, np.asarray(rig['D'][i])))

    def evaluate(depth):
        xyz = plane + uvz[:, 2:3]*normal*depth
        overlaps = []
        for cam, low, target, d in views:
            camera_xyz = (xyz-cam.center) @ cam.rotation.T
            pixels = cv2.projectPoints(camera_xyz, np.zeros(3), np.zeros(3), cam.intrinsic, d)[0][:,0]
            pixels = np.int32(np.rint(pixels)) - low
            rendered = np.zeros_like(target)
            for face in faces:
                cv2.fillConvexPoly(rendered, pixels[face], 1)
            outline, _ = cv2.findContours(rendered, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rendered, outline, -1, 1, -1)
            overlaps.append(np.sum(rendered & target)/np.sum(rendered | target))
        return np.mean(overlaps), overlaps, xyz

    span = np.ptp(uvz[:, :2], axis=0).max()
    candidates = np.linspace(.02*span, 2*span, 65)
    coarse = max(candidates, key=lambda d: evaluate(d)[0])
    spacing = candidates[1]-candidates[0]
    depth = max(np.linspace(max(0,coarse-spacing),coarse+spacing,33), key=lambda d: evaluate(d)[0])
    _, overlaps, xyz = evaluate(depth)
    if min(overlaps) < .8:
        raise ValueError(f'Profile does not match the three reference silhouettes: {overlaps}')
    return xyz, depth, overlaps


def build(take, line_map, silhouettes, opening_points, output):
    mapping, masks, marks = map(load_json, (line_map, silhouettes, opening_points))
    rig = load_json(take/'calibration.json')['rig']
    if any(data['take'] != take.name for data in (mapping, masks, marks)) or mapping['calibration_id'] != rig['calibration_id']:
        raise ValueError('All observations must share the same recording and calibration')
    cameras = calibrated_views(rig)
    center, basis, normal, coords = front_geometry(marks['raw_pixels_by_camera_1_2_3'], cameras, rig, masks['profile_cam1'])
    vertices, faces = prism(coords)
    xyz, depth, scores = fit_depth(vertices, faces, center, basis, normal, cameras, rig, masks)
    origin = np.median([p['point_cam1_m'] for p in mapping['junctions']], axis=0)
    triangles = [[face[0], face[i], face[i+1]] for face in faces for i in range(1, len(face)-1)]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, vertices_mm=np.round((xyz-origin)*1000, 2).astype('float32'),
                        faces=np.array(triangles, 'int32'), origin=origin, calibration_id=rig['calibration_id'],
                        source_take=take.name)
    print(f'Fitted depth {depth*1000:.1f} mm; silhouette IoU {np.round(scores, 3)}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('take', 'line_map', 'silhouettes', 'opening_points', 'output'):
        p.add_argument(name, type=Path)
    build(**vars(p.parse_args()))
