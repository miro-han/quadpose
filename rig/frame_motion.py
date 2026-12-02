"""Relative motion from independently verified poses of the square-faced cuboid."""
from itertools import combinations, product
from dataclasses import dataclass

import cv2
import numpy as np

from pose.fusion import Pose, SIGNS, visible
from rig.frame_detector import FrameDetector, SCALE
from rig.box_motion import TrackingGap


# A 100 x 100 x 50 cuboid has eight indistinguishable rotations by shape.
def symmetries():
    result = []
    for u, v in ((0,1), (1,0)):
        for sx, sy in product((-1, 1), repeat=2):
            x, y = sx*np.eye(3)[u], sy*np.eye(3)[v]
            rotation = np.column_stack((x, y, np.cross(x, y)))
            rotated = SIGNS @ rotation.T
            indices = (rotated[:, None] == SIGNS[None]).all(axis=2).argmax(axis=1)
            result.append((rotation, indices))
    return result


SYMMETRIES = symmetries()
MAX_FLOW_GAP_NS = 650_000_000


@dataclass
class SurfaceFeatures:
    pixels: np.ndarray
    local: np.ndarray
    descriptors: np.ndarray


class FrameMotion:
    def __init__(self, rig):
        self.detector = FrameDetector(rig)
        self.pairs = {ids: FrameDetector(rig, ids) for ids in combinations(range(3), 2)} if 'third' in rig else {}
        self.used_slots = ()
        self.origin = self.last = self.rotation_origin = None
        self.anchors = {}
        self.source = None
        self.needs_rotation_reference = False
        self.features = cv2.SIFT_create(nfeatures=140, contrastThreshold=.012, edgeThreshold=8, sigma=1.2)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.appearance = []

    def reset_rotation(self):
        self.anchors.clear()
        self.rotation_origin = None
        self.needs_rotation_reference = False
        self.appearance.clear()

    def surface_features(self, pose, images):
        geometry = self.detector.geometry
        half = self.detector.sizes / 2
        features = []
        for i, (cam, gray) in enumerate(zip(geometry.views, images)):
            if gray is None:
                features.append(None)
                continue
            pixels = (geometry.pixels(pose, i) + .5)*SCALE - .5
            hull = cv2.convexHull(np.int32(np.rint(pixels)))
            left, top, width, height = cv2.boundingRect(hull)
            x, y = max(0, left-4), max(0, top-4)
            crop = gray[y: max(0,top+height+4), x: max(0,left+width+4)]
            if min(crop.shape, default=0) < 12:
                features.append(None)
                continue
            mask = np.zeros_like(crop)
            cv2.fillConvexPoly(mask, hull - np.int32([x, y]), 255)
            mask = cv2.erode(mask, np.ones((7,7), np.uint8))
            points, desc = self.features.detectAndCompute(crop, mask)
            if len(points) < 4:
                features.append(None)
                continue
            xy = np.float64([p.pt for p in points]) + [x, y]
            sensor = (xy + .5)/SCALE - .5
            rays = cv2.undistortPoints(sensor.reshape(-1,1,2), cam.intrinsic, geometry.dist[i])
            directions = np.column_stack((rays.reshape(-1,2), np.ones(len(xy)))) @ cam.rotation @ pose.rotation
            origin = pose.rotation.T @ (cam.center - pose.translation)
            with np.errstate(divide='ignore', invalid='ignore'):
                near = (-half-origin) / directions
                far = (half-origin) / directions
                entry = np.minimum(near,far).max(axis=1)
                exit_dist = np.maximum(near,far).min(axis=1)
            good = (entry > 0) & (entry <= exit_dist) & np.isfinite(entry)
            features.append(SurfaceFeatures(xy[good], origin + directions[good]*entry[good,None],
                                            desc[good]) if good.sum() >= 4 else None)
        return features

    def appearance_orientation(self, pose, current):
        """Match distinctive points on labelled surfaces, even across a tracking gap."""
        geometry = self.detector.geometry
        for _, reference in reversed(self.appearance):
            votes = []
            for i, (old, new, camera) in enumerate(zip(reference, current, geometry.views)):
                if old is None or new is None:
                    continue
                forward = self.matcher.knnMatch(old.descriptors, new.descriptors, k=2)
                reverse = self.matcher.match(new.descriptors, old.descriptors)
                matches = [a for a,b in forward if a.distance < .72*b.distance
                           and reverse[a.trainIdx].trainIdx == a.queryIdx]
                if len(matches) < 4:
                    continue
                local = old.local[[m.queryIdx for m in matches]]
                xy = new.pixels[[m.trainIdx for m in matches]]
                costs = []
                for symmetry, _ in SYMMETRIES:
                    rotation = camera.rotation @ pose.rotation @ symmetry
                    uv = cv2.projectPoints(local, cv2.Rodrigues(rotation)[0],
                                           camera.rotation @ (pose.translation-camera.center),
                                           camera.intrinsic, geometry.dist[i])[0].reshape(-1,2)
                    error = np.linalg.norm((uv + .5)*SCALE - .5 - xy, axis=1)
                    hits = error < 4
                    # Distributed matches prevent a single repeated stripe or corner from voting.
                    area = cv2.contourArea(cv2.convexHull(np.float32(xy[hits]))) if hits.sum() >= 4 else 0
                    costs.append(np.median(error) if area > 30 and hits.mean() >= .65 else np.inf)
                order = np.argsort(costs)
                if np.isfinite(costs[order[0]]) and costs[order[1]] > costs[order[0]] + 2:
                    votes.append(int(order[0]))
            if len(votes) >= 2 and len(set(votes)) == 1:
                return Pose(pose.rotation @ SYMMETRIES[votes[0]][0], pose.translation)
        return None

    def match_orientation(self, pose, images, stamp):
        """Label equivalent corners after the fit, using observed pixel motion."""
        if not any(0 < stamp-t <= MAX_FLOW_GAP_NS for _, _, t in self.anchors.values()):
            self.needs_rotation_reference = True
            return None
        geometry = self.detector.geometry
        votes = []
        for i, (cam, after) in enumerate(zip(geometry.views, images)):
            if after is None or i not in self.anchors:
                continue
            previous, before, t = self.anchors[i]
            if not 0 < stamp-t <= MAX_FLOW_GAP_NS:
                continue
            ids = visible(geometry.box, previous, cam)[0]
            if len(ids) < 3:
                continue
            old = (geometry.pixels(previous, i)[ids].astype(np.float32) + .5)*SCALE - .5
            current, status, _ = cv2.calcOpticalFlowPyrLK(before, after, old, None)
            back, back_status, _ = cv2.calcOpticalFlowPyrLK(after, before, current, None)
            good = (status.ravel() != 0) & (back_status.ravel() != 0) & (np.linalg.norm(back-old, axis=1) < 1.5)
            if good.sum() < 3:
                continue
            projected = (geometry.pixels(pose, i) + .5)*SCALE - .5
            costs = [np.median(np.linalg.norm(projected[indices[ids[good]]] - current[good], axis=1))
                     for _, indices in SYMMETRIES]
            order = np.argsort(costs)
            if costs[order[0]] < 5 and costs[order[1]] - costs[order[0]] > 3:
                votes.append(int(order[0]))
        if len(votes) < 2 or len(set(votes)) != 1:
            return None
        return Pose(pose.rotation @ SYMMETRIES[votes[0]][0], pose.translation)

    def detect_views(self, frames):
        available = tuple(i for i, f in enumerate(frames)
                          if f is not None and np.ptp(f[::12,::12]) >= 12)
        if len(available) == len(self.detector.cameras):
            try:
                return available, self.detector.detect(frames)
            except TrackingGap:
                if not self.pairs:
                    raise
        candidates = []
        for ids in combinations(available, 2):
            detector = self.pairs.get(ids)
            if detector is None:
                continue
            try:
                fit = detector.detect([frames[i] for i in ids])
            except TrackingGap:
                continue
            pose, overlays, _, _ = fit
            rays = np.array([pose.translation-c.center for c in detector.cameras])
            rays /= np.linalg.norm(rays, axis=1, keepdims=True)
            baseline = np.linalg.norm(np.cross(*rays))
            if baseline < np.sin(np.deg2rad(5)):
                continue
            support = min(np.mean(mask) for _,mask in overlays)
            candidates.append((support+.2*baseline, ids, fit))
        if not candidates:
            raise TrackingGap('두 카메라 이상에서 같은 상자의 모서리를 기다립니다.')
        def agrees(a, b):
            if np.linalg.norm(a.translation-b.translation) > .015:
                return False
            trace = max(np.trace(a.rotation.T @ b.rotation @ symmetry) for symmetry, _ in SYMMETRIES)
            return trace >= 1+2*np.cos(np.deg2rad(20))
        ranked = sorted(((sum(agrees(c[2][0], other[2][0]) for other in candidates), *c) for c in candidates),
                        key=lambda c: (c[0], c[1]), reverse=True)
        votes, score, ids, best = ranked[0]
        if any(count == votes and score-quality < .10 and not agrees(best[0], other[0])
               for count, quality, _, other in ranked[1:]):
            raise TrackingGap('카메라 쌍이 서로 다른 자세를 측정했습니다.')
        return ids, best

    def measure(self, frames, stamp):
        if len(frames) != len(self.detector.cameras):
            raise ValueError('보정 순서에 맞는 카메라 슬롯이 필요합니다.')
        ids, (pose, overlays, selected_images, self.source) = self.detect_views(frames)
        self.used_slots = tuple(i+1 for i in ids)
        images = [None] * len(frames)
        for i, image in zip(ids, selected_images):
            images[i] = image
        if isinstance(stamp, dict):
            stamp = stamp[self.used_slots[0]]
        if self.origin is None:
            self.origin = pose
        aligned = None
        if self.rotation_origin is None:
            # Pick equivalent labels nearest the CAM 01 axes for the first
            # reading, so an upright box has a horizontal X and downward Y.
            labels = max((pose.rotation @ s for s, _ in SYMMETRIES), key=np.trace)
            self.rotation_origin = aligned = Pose(labels, pose.translation)
        else:
            if not self.needs_rotation_reference:
                aligned = self.match_orientation(pose, images, stamp)
            if aligned is None:
                aligned = self.appearance_orientation(pose, self.surface_features(pose, images))
        self.last = pose if aligned is None else aligned
        angles = None
        if aligned is not None:
            self.needs_rotation_reference = False
            if all(np.trace(aligned.rotation.T @ r) < 1 + 2*np.cos(np.deg2rad(25))
                   for r, _ in self.appearance):
                if len(self.appearance) >= 5:
                    self.appearance.pop(1)
                self.appearance.append((aligned.rotation, self.surface_features(aligned, images)))
            self.anchors.update({i:(aligned, images[i], stamp) for i in ids})
            angles = cv2.RQDecomp3x3(self.rotation_origin.rotation.T @ aligned.rotation)[0]
        return overlays, (pose.translation-self.origin.translation)*1000, angles
