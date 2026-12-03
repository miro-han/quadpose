"""Relative motion from independently verified poses of the square-faced cuboid."""
from itertools import combinations, product
from dataclasses import dataclass

import cv2
import numpy as np

from pose.fusion import Pose, SIGNS, visible
from rig.frame_detector import FrameDetector, SCALE, protrudes_into_background
from rig.frame_flow import CornerTracks, MAX_UNVERIFIED_FLOW_NS
from rig.box_motion import TrackingGap
from rig.rotation_angles import camera1_motion_rpy
from rig.surface_pose import surface_fit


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


@dataclass
class SurfaceFeatures:
    pixels: np.ndarray
    local: np.ndarray
    descriptors: np.ndarray


class FrameMotion:
    def __init__(self, rig, *, camera_pool=None, camera_flow=None):
        self.camera_pool = camera_pool
        self.camera_flow = camera_flow
        self.detector = FrameDetector(rig)
        self.pairs = {ids: FrameDetector(rig, ids) for ids in combinations(range(3), 2)} if 'third' in rig else {}
        self.used_slots = ()
        self.origin = self.last = self.rotation_origin = None
        self.last_label = None
        self.last_angles = None
        self.last_outline_stamp = None
        self.anchors = {}
        self.source = None
        self.needs_rotation_reference = False
        self.features = cv2.SIFT_create(nfeatures=140, contrastThreshold=.012, edgeThreshold=8, sigma=1.2)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.appearance = []

    def reset_rotation(self):
        self.anchors.clear()
        for flow in (self.camera_flow or {}).values():
            flow.reset()
        self.rotation_origin = None
        self.last_label = None
        self.last_angles = None
        self.needs_rotation_reference = False
        self.appearance.clear()

    def surface_coordinates(self, pose, i, xy):
        geometry = self.detector.geometry
        cam = geometry.views[i]
        half = self.detector.sizes / 2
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
        return good, origin + directions[good]*entry[good,None]

    def surface_features(self, pose, images):
        geometry = self.detector.geometry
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
            good, local = self.surface_coordinates(pose, i, xy)
            features.append(SurfaceFeatures(xy[good], local,
                                            desc[good]) if good.sum() >= 4 else None)
        return features

    def image_tracks(self, pose, i, gray, stamp):
        geometry = self.detector.geometry
        corners = visible(geometry.box, pose, geometry.views[i])[0]
        uv = (geometry.pixels(pose,i).astype(np.float32) + .5)*SCALE - .5
        local, points = self.detector.vertices[corners], uv[corners]
        on_surface = np.zeros(len(points), dtype=bool)
        hull = cv2.convexHull(np.int32(np.rint(uv)))
        left, top, width, height = cv2.boundingRect(hull)
        x, y = max(0,left), max(0,top)
        crop = gray[y:max(0,top+height),x:max(0,left+width)]
        if crop.size:
            mask = np.zeros_like(crop)
            cv2.fillConvexPoly(mask, hull-np.int32([x,y]), 255)
            mask = cv2.erode(mask, np.ones((9,9),np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
            solid = np.count_nonzero((mask != 0) & (crop < 95)) > .5*np.count_nonzero(mask)
            mask[crop >= 95] = 0
            extra = cv2.goodFeaturesToTrack(crop, 16, .025, 10, mask=mask)
            if extra is not None:
                xy = extra.reshape(-1,2) + np.float32([x,y])
                good, surface = self.surface_coordinates(pose, i, xy.astype(float))
                local = np.vstack((local,surface))
                points = np.vstack((points,xy[good]))
                on_surface = np.r_[on_surface, np.full(len(surface), solid)]
            if solid and self.camera_flow is not None:
                # A high-contrast face can occupy the entire global GFTT quota.
                # Look inside other front-facing material before the first face disappears.
                eye = pose.rotation.T @ (geometry.views[i].center - pose.translation)
                half = self.detector.sizes / 2
                for axis, side in enumerate(np.sign(eye)):
                    face = side * half[axis]
                    if ((abs(eye[axis])-half[axis]) < .3*np.linalg.norm(eye) or
                            np.count_nonzero(on_surface & np.isclose(local[:,axis], face)) >= 3):
                        continue
                    polygon = cv2.convexHull(np.int32(np.rint(uv[SIGNS[:,axis] == side] - [x,y])))
                    interior = np.zeros_like(crop)
                    cv2.fillConvexPoly(interior, polygon, 255)
                    interior = cv2.erode(interior, np.ones((7,7), np.uint8),
                                         borderType=cv2.BORDER_CONSTANT, borderValue=0)
                    if np.count_nonzero(interior & mask) < max(60, .65*np.count_nonzero(interior)):
                        continue
                    interior &= mask
                    for pixel in np.int32(np.rint(points-[x,y])):
                        cv2.circle(interior, tuple(pixel), 7, 0, -1)
                    extra = cv2.goodFeaturesToTrack(crop, 4, .025, 8, mask=interior)
                    if extra is None:
                        continue
                    xy = extra.reshape(-1,2) + np.float32([x,y])
                    good, surface = self.surface_coordinates(pose, i, xy.astype(float))
                    same_face = np.isclose(surface[:,axis], face)
                    local = np.vstack((local, surface[same_face]))
                    points = np.vstack((points, xy[good][same_face]))
                    on_surface = np.r_[on_surface, np.ones(same_face.sum(), dtype=bool)]
        return CornerTracks(local, points, on_surface, gray, stamp, stamp) if len(points) >= 3 else None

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

    def flow_costs(self, pose, ids, stamps, *, material_only=False):
        costs = []
        for i in ids:
            track = self.anchors.get(i)
            if track is None or track.stamp != stamps[i]:
                continue
            if not material_only and track.stamp-track.measured > MAX_UNVERIFIED_FLOW_NS:
                continue
            local, points = track.local, track.points
            if material_only:
                local, points = local[track.surface], points[track.surface]
                if len(points) < 4:
                    continue
            geometry = self.detector.geometry
            cam = geometry.views[i]
            equivalent = np.stack([local @ symmetry.T for symmetry, _ in SYMMETRIES])
            rotation = cv2.Rodrigues(cam.rotation @ pose.rotation)[0]
            pixels = cv2.projectPoints(equivalent.reshape(-1,3), rotation,
                                       cam.rotation @ (pose.translation-cam.center), cam.intrinsic,
                                       geometry.dist[i])[0].reshape(len(SYMMETRIES),-1,2)
            errors = np.linalg.norm((pixels+.5)*SCALE-.5 - points, axis=2)
            cost = np.median(errors, axis=1)
            if material_only:
                # A long-lived track is just a hypothesis until physically
                # distributed interior points agree on the current projection.
                for k in range(len(cost)):
                    keep = errors[k] <= 4
                    if (keep.sum() < max(4, .65*len(points)) or
                            cv2.contourArea(cv2.convexHull(points[keep])) < 35):
                        cost[k] = np.inf
            costs.append(cost)
        return costs

    def match_orientation(self, pose, costs, stamp, *, allow_single=True):
        votes = []
        decisive = False
        for error in costs:
            first, second = np.argsort(error)[:2]
            if not np.isfinite(error[first]):
                continue
            close = error[first] < 9 and error[second] - error[first] > 3
            separated = error[first] < 14 and error[second] > max(20, 3*error[first])
            if close or separated:
                votes.append(first)
                decisive |= close and error[second] > max(20, 4*error[first])
        if votes and len(set(votes)) == 1:
            aligned = Pose(pose.rotation @ SYMMETRIES[votes[0]][0], pose.translation)
            if len(votes) >= 2:
                return aligned
            # Geometry has already passed in at least two views. A distinctive
            # image correspondence in one can label it over a short motion.
            if allow_single and decisive and self.last_label is not None:
                previous, then = self.last_label
                conflict = any(err.min() < 14 and err[votes[0]] > err.min()+3 for err in costs)
                if (not conflict and 0 < stamp-then <= 250_000_000 and
                        np.trace(previous.T @ aligned.rotation) > 1+2*np.cos(np.deg2rad(25))):
                    return aligned
        return None

    def prepare_views(self, frames, stamp=None, history=None):
        def observe(item):
            i, frame = item
            if frame is None or np.ptp(frame[::12, ::12]) < 12:
                return i, None, None
            view = self.detector.prepare(frame)
            track = self.anchors.get(i)
            if stamp is not None:
                received = stamp[i+1] if isinstance(stamp, dict) else stamp
                recent = history.get(i+1, ()) if history else ()
                if self.camera_flow is not None:
                    track = self.camera_flow[i].at(received, view[1], recent)
                elif track is not None:
                    track = track.advance_through(view[1], received, recent)
            return i, view, track

        # Only same-camera observations run concurrently. Commit them in slot
        # order before multi-view fitting, even if this bundle later has no 3D fit.
        dispatch = self.camera_pool.map if self.camera_pool is not None else map
        observations = list(dispatch(observe, enumerate(frames)))
        prepared = {}
        for i, view, track in observations:
            if view is None:
                continue
            prepared[i] = view
            if stamp is not None:
                if track is None:
                    self.anchors.pop(i, None)
                else:
                    self.anchors[i] = track
        return prepared

    def detect_views(self, frames, prepared=None, stamps=None):
        if prepared is None:
            prepared = self.prepare_views(frames)
        available = tuple(prepared)
        contradicted = False
        complete_outlines = set()
        recently_seen = (stamps and self.last_outline_stamp is not None and
                         0 < max(stamps.values()) - self.last_outline_stamp <= 350_000_000)

        def detect(detector, ids, stage):
            nonlocal contradicted
            fit = detector.detect([frames[i] for i in ids], [prepared[i] for i in ids], stage=stage)
            if any(protrudes_into_background(image, detector.geometry.pixels(fit[0], j))
                   for j, image in enumerate(fit[2])):
                contradicted = True
                raise TrackingGap('검출한 상자 외곽 안에 배경이 넓게 들어왔습니다.')
            if stamps is not None and sum(err.min() > 14 for err in self.flow_costs(fit[0], ids, stamps)) >= 2:
                contradicted = True
                # Closed silhouettes in both views justify trying the unrestricted
                # 3D orientations even when the quicker fit chose the wrong face.
                if stage in ('closed','single','outline') and all(
                        self.closed_outline_matches(fit[0], i, prepared[i][3]) for i in ids):
                    complete_outlines.add(ids)
                raise TrackingGap('두 영상에서 관측한 모서리 이동이 검출된 자세와 다릅니다.')
            return fit
        full_stage = 'outline'
        if self.anchors and stamps and len(available) >= 2:
            closed = None
            if len(available) == len(self.detector.cameras):
                try:
                    closed = detect(self.detector, available, 'closed')
                except TrackingGap:
                    full_stage = 'single'
                if closed is not None:
                    costs = self.flow_costs(closed[0], available, stamps)
                    if sum(c.min() > 3 for c in costs) < 2:
                        return available, closed
            surface = surface_fit(self.detector, self.pairs, prepared, self.anchors, stamps)
            if surface is not None:
                if closed is None:
                    return surface
                # Compare on the same sensors. A closed outline can still give
                # a tilted pose inconsistent with the motion inside that outline.
                ids, fit = surface
                before = self.flow_costs(closed[0], ids, stamps)
                after = self.flow_costs(fit[0], ids, stamps)
                if sum(b.min() < min(3., a.min()-1.) for a,b in zip(before,after)) >= 2:
                    return surface
            if closed is not None:
                return available, closed
        for stage in ('outline', 'extended', 'lines'):
            if stage == 'extended' and self.camera_flow is not None and stamps:
                # A full search can occupy the solver for over a second. While
                # two cameras still carry recent surface labels, let the next
                # bundle try its outlines and surface fit before those labels expire.
                recent_label = (self.last_label is not None and
                                0 < max(stamps.values()) - self.last_label[1] <= 350_000_000)
                tracked_views = sum(
                    track.stamp == stamps[i] and 0 <= track.stamp-track.measured <= MAX_UNVERIFIED_FLOW_NS
                    and np.count_nonzero(track.surface) >= 4
                    for i, track in self.anchors.items() if i in prepared)
                if recent_label or tracked_views >= 2:
                    break
            restrict = stage != 'outline' and recently_seen and contradicted
            if restrict and (stage == 'lines' or not complete_outlines):
                break
            if len(available) == len(self.detector.cameras) and (not restrict or available in complete_outlines):
                try:
                    return available, detect(self.detector, available, full_stage if stage == 'outline' else stage)
                except TrackingGap:
                    pass
            candidates = []
            for ids in combinations(available, 2):
                detector = self.pairs.get(ids)
                if detector is None or (restrict and ids not in complete_outlines):
                    continue
                try:
                    fit = detect(detector, ids, stage)
                except TrackingGap:
                    continue
                pose, overlays, _, _ = fit
                rays = np.array([pose.translation-c.center for c in detector.cameras])
                rays /= np.linalg.norm(rays, axis=1, keepdims=True)
                baseline = np.linalg.norm(np.cross(*rays))
                if baseline >= np.sin(np.deg2rad(5)):
                    support = min(np.mean(mask) for _,mask in overlays)
                    candidates.append((support+.2*baseline, ids, fit))
            if candidates:
                return self.select_pair(candidates)
        raise TrackingGap('두 카메라 이상에서 같은 상자의 모서리를 기다립니다.')

    def closed_outline_matches(self, pose, i, contours):
        hull = cv2.convexHull(np.float32(self.detector.geometry.pixels(pose,i)))
        area = cv2.contourArea(hull)
        for _, contour, _ in contours:
            intersection, _ = cv2.intersectConvexConvex(hull, np.float32(contour))
            if intersection > .9 * (area + cv2.contourArea(contour) - intersection):
                return True
        return False

    def seed_views(self, pose, ids, prepared, stamps):
        first_stamp = min(stamps[i] for i in ids)
        for i, (_, image, _, contours) in prepared.items():
            if i not in ids:
                if self.camera_flow is None or abs(stamps[i]-first_stamp) > 40_000_000:
                    continue
                pixels = self.detector.geometry.pixels(pose, i)
                if not self.closed_outline_matches(pose, i, contours) or protrudes_into_background(image, pixels):
                    continue
            track = self.image_tracks(pose, i, image, stamps[i])
            if track is None:
                continue
            if i not in ids:
                material = track.points[track.surface]
                if len(material) < 4 or cv2.contourArea(cv2.convexHull(material)) < 35:
                    continue
            self.anchors[i] = track
            if self.camera_flow is not None:
                self.camera_flow[i].seed(track)

    @staticmethod
    def select_pair(candidates):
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

    def measure(self, frames, stamp, *, history=None):
        if len(frames) != len(self.detector.cameras):
            raise ValueError('보정 순서에 맞는 카메라 슬롯이 필요합니다.')
        prepared = self.prepare_views(frames, stamp, history)
        stamps = {i:stamp[i+1] if isinstance(stamp, dict) else stamp for i in prepared}
        ids, (pose, overlays, selected_images, self.source) = self.detect_views(frames, prepared, stamps)
        self.used_slots = tuple(i+1 for i in ids)
        if self.source == 'silhouette':
            self.last_outline_stamp = max(stamps[i] for i in ids)
        images = [None] * len(frames)
        for i, image in zip(ids, selected_images):
            images[i] = image
        if self.origin is None:
            self.origin = pose
        aligned = None
        verified = True
        label_stamp = min(stamps[i] for i in ids)
        aged = any(i in self.anchors and self.anchors[i].stamp == stamps[i] and
                   stamps[i]-self.anchors[i].measured > MAX_UNVERIFIED_FLOW_NS for i in ids)
        if self.rotation_origin is None:
            # Pick equivalent labels nearest the CAM 01 axes for the first
            # reading, so an upright box has a horizontal X and downward Y.
            labels = max((pose.rotation @ s for s, _ in SYMMETRIES), key=np.trace)
            self.rotation_origin = aligned = Pose(labels, pose.translation)
        elif self.source == 'surface' and not aged:
            # Its labelled 3D-to-2D correspondences were verified in two or more current images.
            aligned = pose
        else:
            costs = self.flow_costs(pose, ids, stamps)
            aligned = self.match_orientation(pose, costs, label_stamp, allow_single=False)
            if aligned is None and aged:
                material = self.flow_costs(pose, ids, stamps, material_only=True)
                aligned = self.match_orientation(pose, material, label_stamp, allow_single=False)
            if aligned is None:
                aligned = self.match_orientation(pose, costs, label_stamp)
                verified = False
            if aligned is None:
                aligned = self.appearance_orientation(pose, self.surface_features(pose, images))
                verified = aligned is not None
                self.needs_rotation_reference = not any(
                    0 <= max(stamps.values()) - t.measured <= MAX_UNVERIFIED_FLOW_NS for t in self.anchors.values())
        self.last = pose if aligned is None else aligned
        angles = None
        if aligned is not None:
            self.needs_rotation_reference = False
            if verified:
                self.last_label = aligned.rotation, label_stamp
                if all(np.trace(aligned.rotation.T @ r) < 1 + 2*np.cos(np.deg2rad(25))
                       for r, _ in self.appearance):
                    if len(self.appearance) >= 5:
                        self.appearance.pop(1)
                    self.appearance.append((aligned.rotation, self.surface_features(aligned, images)))
                self.seed_views(aligned, ids, prepared, stamps)
            angles = self.last_angles = camera1_motion_rpy(self.rotation_origin.rotation, aligned.rotation, self.last_angles)
        return overlays, (pose.translation-self.origin.translation)*1000, angles
