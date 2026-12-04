"""Detect the known cuboid from a single set of calibrated images."""
from itertools import combinations

import cv2
import numpy as np

from pose.fusion import EDGES, EDGE_AXES, SIGNS, Pose, skew, visible
from rig.box_motion import TrackingGap
from rig.face_recognition import front_faces
from rig.live_cuboid import CuboidMotion
from rig import silhouette_pose


SCALE = .65
EDGE_SAMPLES = np.linspace(.08, .92, 7)[None, None, :, None]
MAX_FITS = 8


def protrudes_into_background(gray, pixels):
    """Check whether a proposed dark body includes a large, connected patch of background."""
    hull = cv2.convexHull(np.int32(np.rint((pixels + .5)*SCALE - .5)))
    left, top, width, height = cv2.boundingRect(hull)
    x, y = max(0, left-3), max(0, top-3)
    crop = gray[y:max(0,top+height+3), x:max(0,left+width+3)]
    if not crop.size:
        return True
    mask = np.zeros_like(crop)
    cv2.fillConvexPoly(mask, hull-np.int32([x,y]), 1)
    inside = mask.astype(bool)
    values = crop[inside]
    if not values.size or np.mean(values < 85) < .50:
        return False
    bright = crop > max(110, np.median(values)+55)
    if np.mean(bright[inside]) < .12:
        return False
    _, labels = cv2.connectedComponents(bright.astype(np.uint8))
    exterior = np.unique(labels[bright & ~inside])
    return np.mean(np.isin(labels[inside], exterior)) >= .12


def solid_dark_support(gray, pixels):
    hull = cv2.convexHull(np.int32(np.rint((pixels + .5)*SCALE - .5)))
    x, y, w, h = cv2.boundingRect(hull)
    x0, y0 = max(0, x), max(0, y)
    crop = gray[y0:min(gray.shape[0], y+h), x0:min(gray.shape[1], x+w)]
    if min(crop.shape, default=0) < 12:
        return False
    mask = np.zeros_like(crop)
    cv2.fillConvexPoly(mask, hull - np.int32([x0, y0]), 1)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    inside = mask > 0
    return int(inside.sum()) >= 80 and float(np.mean(crop[inside] < 105)) >= .55

def edge_fit_bundles(detector, pairs, prepared, stamps, available):
    """Prepare the full-view trial followed by pair trials in input order."""
    gradients = {i: (cv2.Sobel(prepared[i][1], cv2.CV_32F, 1, 0),
                     cv2.Sobel(prepared[i][1], cv2.CV_32F, 0, 1), prepared[i][2]) for i in available}
    full_count = len(detector.cameras)
    subsets = [available] if len(available) == full_count else []
    subsets.extend(combinations(available, 2))
    for ids in subsets:
        subset_detector = detector if len(ids) == full_count else pairs.get(ids)
        if subset_detector is not None:
            stamp = min(stamps[i] for i in ids)
            yield ids, subset_detector, stamp, [(stamps[i] - stamp) * 1e-9 for i in ids], [gradients[i] for i in ids]


def verified_edge_errors(geometry, detector, pose, prepared, ids, view_dt, gradients, lin_vel, ang_vel):
    """Return per-view edge medians after independent image support checks."""
    medians = []
    for k, (i, dt) in enumerate(zip(ids, view_dt)):
        shifted = silhouette_pose.shift_pose(pose, dt, lin_vel, ang_vel)
        gray = prepared[i][1]
        pixels = geometry.pixels(shifted, i)
        if protrudes_into_background(gray, pixels) or not solid_dark_support(gray, pixels):
            return None
        errors, _, (_, support), verified = silhouette_pose.observed_edges(detector, shifted, k, gradients[k], SCALE)
        visible_edges = visible(detector.geometry.box, shifted, detector.cameras[k])[2]
        if not verified or support.sum() < max(4, int(np.ceil(.55 * len(visible_edges)))):
            return None
        median = np.median(np.abs(errors))
        if median > 2.8:
            return None
        medians.append(float(median))
    return medians


class FrameDetector:
    def __init__(self, rig, view_indices=None):
        self.geometry = CuboidMotion(rig, None, view_indices)
        self.cameras = self.geometry.views
        self.vertices = self.geometry.box.vertices
        self.sizes = np.array(self.geometry.box.size_m)
        self.projections = [c.intrinsic @ np.column_stack((c.rotation, -c.rotation @ c.center))
                            for c in self.cameras]
        self.fundamentals = {}
        for i, j in combinations(range(len(self.cameras)), 2):
            a, b = self.cameras[i], self.cameras[j]
            rotation = b.rotation @ a.rotation.T
            translation = b.rotation @ (a.center - b.center)
            self.fundamentals[i, j] = (np.linalg.inv(b.intrinsic).T @ skew(translation)
                                       @ rotation @ np.linalg.inv(a.intrinsic))

    def face_poses(self, frame, gray, i):
        cam = self.cameras[i]
        basis = np.eye(3)
        unit_quad = np.float64([[-1,-1,0], [1,-1,0], [1,1,0], [-1,1,0]]) / 2
        for rough in front_faces(frame, limit=4):
            precise = cv2.cornerSubPix(gray, rough.copy(), (6,6), (-1,-1),
                                       (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 18, .05))
            quads = [rough]
            if np.max(np.linalg.norm(precise - rough, axis=1)) < 9:
                quads.append(precise)
            for u, v in ((0, 1), (2, 1), (0, 2)):
                axes = np.column_stack((basis[u], basis[v], np.cross(basis[u], basis[v])))
                pattern = unit_quad * [self.sizes[u], self.sizes[v], 0]
                half_depth = self.sizes[3-u-v] / 2
                for quad in quads:
                    _, rotations, offsets, errors = cv2.solvePnPGeneric(
                        pattern, quad, cam.intrinsic, self.geometry.dist[i], flags=cv2.SOLVEPNP_IPPE)
                    if errors is None:
                        continue
                    for rv, tv, error in zip(rotations, offsets, errors.ravel()):
                        if not np.isfinite(error) or error > 5 or tv[2, 0] <= 0:
                            continue
                        rotation = cv2.Rodrigues(rv)[0]
                        normal = rotation[:, 2]
                        center = tv.ravel() + np.sign(tv.ravel() @ normal) * half_depth * normal
                        yield cam.pose_to_world(rotation @ axes.T, center)

    def image_lines(self, small, i):
        raw = self.geometry.lines.detect(small)[0]
        if raw is None:
            return np.empty((0, 2, 2))
        lines = (raw.reshape(-1, 2, 2) + .5) / SCALE - .5
        lengths = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
        indices = np.flatnonzero((lengths > 31) & (lengths < .64 * min(self.cameras[i].image_size)))
        indices = indices[np.argsort(-lengths[indices])[:200]]
        if not len(indices):
            return np.empty((0, 2, 2))
        k = self.cameras[i].intrinsic
        return cv2.undistortPoints(np.float64(lines[indices]).reshape(-1,1,2), k,
                                   self.geometry.dist[i], P=k).reshape(-1,2,2)

    def matched_edges(self, lines):
        def homogeneous(points):
            return np.concatenate((points, np.ones_like(points[..., :1])), axis=-1)

        matches = []
        for (i, j), fundamental in self.fundamentals.items():
            if not len(lines[i]) or not len(lines[j]):
                continue
            rays = homogeneous(lines[i]) @ fundamental.T
            norms = np.maximum(np.linalg.norm(rays[..., :2], axis=-1), 1e-10)
            for other in (lines[j], lines[j][:, ::-1]):
                errors = np.abs(np.einsum('mdk,ndk->mnd', rays, homogeneous(other))) / norms[:, None, :]
                left, right = np.where(errors.max(axis=-1) < 7)
                if not len(left):
                    continue
                xyz = cv2.triangulatePoints(self.projections[i], self.projections[j],
                                            lines[i][left].reshape(-1,2).T, other[right].reshape(-1,2).T)
                with np.errstate(divide='ignore', invalid='ignore'):
                    ends = (xyz[:3] / xyz[3]).T.reshape(-1,2,3)
                    centers = ends.mean(axis=1)
                    spans = ends[:, 1] - ends[:, 0]
                    lengths = np.linalg.norm(spans, axis=1)
                    in_front = np.logical_and.reduce([((centers-c.center) @ c.rotation[2]) > .1
                                                      for c in self.cameras])
                for size in np.unique(self.sizes):
                    keep = in_front & (np.abs(lengths - size) < .18 * size)
                    for k in np.flatnonzero(keep):
                        cost = errors[left[k],right[k]].mean()/6 + abs(lengths[k]-size)/(.16*size)
                        matches.append((cost, centers[k], spans[k] / lengths[k], size))
        return sorted(matches, key=lambda m: m[0])[:100]

    def edge_poses(self, small):
        lines = [self.image_lines(im, i) for i, im in enumerate(small)]
        angles = np.radians(np.arange(0, 360, 12))[:, None]
        rotations, centers = [], []
        for _, middle, axis, size in self.matched_edges(lines):
            if axis[1] < 0:
                axis = -axis
            tangent = np.cross(np.eye(3)[np.argmin(abs(axis))], axis)
            tangent /= np.linalg.norm(tangent)
            x = np.cos(angles)*tangent + np.sin(angles)*np.cross(axis, tangent)
            fixed = np.broadcast_to(axis, x.shape)
            if size == self.sizes[1]:
                y, z = fixed, np.cross(x, fixed)
                offset = (self.sizes[0]*x + self.sizes[2]*z) / 2
            else:
                y, z = np.cross(fixed, x), fixed
                offset = (self.sizes[0]*x + self.sizes[1]*y) / 2
            rotations.append(np.stack((x, y, z), axis=-1))
            centers.append(middle + offset)
        if not centers:
            return [], []
        return np.concatenate(rotations), np.concatenate(centers)

    def costs(self, rotations, centers, distances):
        """Score metric edges in all images, in batches to bound working memory."""
        scores = []
        for start in range(0, len(centers), 192):
            rot, xyz = rotations[start:start+192], centers[start:start+192]
            world = np.einsum('vi,nji->nvj', self.vertices, rot) + xyz[:, None, :]
            costs = []
            for i, (cam, dist) in enumerate(zip(self.cameras, distances)):
                pixels = cv2.projectPoints(world.reshape(-1,3), cv2.Rodrigues(cam.rotation)[0],
                                           -cam.rotation @ cam.center, cam.intrinsic, self.geometry.dist[i])[0]
                edges = ((pixels.reshape(-1,8,2) + .5) * SCALE - .5)[:, EDGES]
                camera_local = np.einsum('nji,nj->ni', rot, cam.center-xyz)
                facing = SIGNS[None] * camera_local[:, None] > self.sizes / 2
                adjacent = facing[:, EDGES[:,0]].copy()
                adjacent[:, np.arange(len(EDGES)), EDGE_AXES] = False
                visible_edges = adjacent.any(axis=2)
                samples = edges[:,:,0,None]*(1-EDGE_SAMPLES) + edges[:,:,1,None]*EDGE_SAMPLES
                pixels = np.rint(np.nan_to_num(samples).clip(-10000,10000)).astype(int)
                x, y = pixels[...,0], pixels[...,1]
                h, w = dist.shape
                distance = np.where((x>=0) & (x<w) & (y>=0) & (y<h),
                                    dist[y.clip(0,h-1), x.clip(0,w-1)], 30)
                cost = (np.minimum(np.median(distance, axis=-1), 12) * visible_edges).sum(axis=1)
                front = np.min((world-cam.center) @ cam.rotation[2], axis=1) > .05
                costs.append(np.where(front, cost / np.maximum(1, visible_edges.sum(axis=1)), np.inf))
            scores.extend(np.mean(costs, axis=0) + .65*np.max(costs, axis=0))
        return np.asarray(scores)

    def verify(self, frames, rotations, centers, distances, *, deduplicate):
        costs = self.costs(rotations, centers, distances)
        tried = []
        best = None
        for i in np.argsort(costs):
            if len(tried) >= MAX_FITS or not np.isfinite(costs[i]):
                break
            if best is not None:
                if costs[i] > best[0] + .5:
                    break
                if np.linalg.norm(centers[i] - best[1].translation) < .025:
                    continue
            if deduplicate and any(np.linalg.norm(centers[i]-centers[j]) < .005 and
                                   abs(rotations[i,:,2] @ rotations[j,:,2]) > .98 for j in tried):
                continue
            tried.append(i)
            try:
                fit = self.geometry.fit_image_seed(frames, Pose(rotations[i], centers[i]))
            except (TrackingGap, cv2.error):
                continue
            if fit is None:
                continue
            _, pose, overlays = fit
            if best is None:
                best = costs[i], pose, overlays
            elif np.linalg.norm(pose.translation - best[1].translation) > .025:
                raise TrackingGap('서로 다른 두 위치가 영상에 맞아 상자를 구분하는 중')
        return None if best is None else best[1:]

    @staticmethod
    def prepare(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        edges = cv2.Canny(small, 25, 65)
        # The target is neutral black. Separate a touching coloured foreground
        # object before extracting its hull; verify edges on the original image.
        b, g, r = cv2.split(frame)
        chroma = cv2.max(cv2.max(r, g), b) - cv2.min(cv2.min(r, g), b)
        body = gray.copy()
        body[(gray < 100) & (chroma > 12)] = 160
        return gray, small, edges, silhouette_pose.silhouettes(body)

    def detect(self, frames, prepared=None, *, stage='all'):
        if len(frames) != len(self.cameras) or any(f is None for f in frames):
            raise TrackingGap('보정된 모든 카메라의 영상을 기다리는 중')
        grays, small, outlines, contours = zip(*(prepared or [self.prepare(f) for f in frames]))
        if not all(np.any(edge) for edge in outlines):
            raise TrackingGap('참여 카메라에서 모서리를 기다리는 중')
        fit = None
        if stage != 'lines':
            fit = silhouette_pose.locate(self, contours, small, outlines, SCALE, extended=stage == 'extended',
                                         closed_only=stage == 'closed', single_only=stage == 'single')
            if fit is None and stage == 'all':
                fit = silhouette_pose.locate(self, contours, small, outlines, SCALE, extended=True)
        if fit is not None:
            return *fit, small, 'silhouette'
        if stage in ('outline', 'closed', 'single', 'extended'):
            raise TrackingGap('두 시점에서 확인되는 상자 외곽을 기다리는 중')
        distances = [cv2.distanceTransform(255-edge, cv2.DIST_L2, 3) for edge in outlines]
        faces = [p for i, (frame, gray) in enumerate(zip(frames, grays))
                 for p in self.face_poses(frame, gray, i)]
        if faces:
            fit = self.verify(frames, np.array([p.rotation for p in faces]),
                              np.array([p.translation for p in faces]), distances, deduplicate=False)
            if fit is not None:
                return *fit, small, 'face'
        rotations, centers = self.edge_poses(small)
        if len(centers):
            fit = self.verify(frames, rotations, centers, distances, deduplicate=True)
            if fit is not None:
                return *fit, small, 'edges'
        raise TrackingGap('현재 영상에서 같은 상자의 면과 모서리를 다시 찾는 중')
