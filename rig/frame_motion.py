"""Relative motion from independently verified poses of the square-faced cuboid."""
from itertools import combinations, product
from dataclasses import dataclass

import cv2
import numpy as np

from pose.fusion import EDGE_AXES, EDGES, Pose, SIGNS, visible
from rig.frame_detector import FrameDetector, SCALE, protrudes_into_background
from rig.frame_flow import CornerTracks, MAX_UNVERIFIED_FLOW_NS, tracking_gray
from rig.box_motion import TrackingGap
from rig.rotation_angles import camera1_motion_rpy
from rig.partial_observation import PartialFusionConfig, fuse_partial_third_view, seed_partial_face_tracks
from rig.silhouette_pose import fit_edges, observed_edges, shift_pose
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
    def __init__(self, rig, *, camera_pool=None, camera_flow=None, hardware_aware=True, partial_fusion=None):
        self.camera_pool = camera_pool
        self.camera_flow = camera_flow
        self.hardware_aware = hardware_aware
        self.partial_fusion = (PartialFusionConfig(mode=partial_fusion)
                               if isinstance(partial_fusion, str) else partial_fusion)
        self.partial_tracks = {}
        self.output_pose = None
        self.last_partial_diagnostics = None
        self.detector = FrameDetector(rig)
        self.pairs = {ids: FrameDetector(rig, ids) for ids in combinations(range(3), 2)} if 'third' in rig else {}
        self.used_slots = ()
        self.origin = self.last = self.rotation_origin = None
        self.last_label = None
        self.last_angles = None
        self.last_outline_stamp = None
        self.last_pose_stamp = None
        self.lin_vel = np.zeros(3)
        self.ang_vel = np.zeros(3)
        self.recent_gray = {}
        self.anchors = {}
        self.source = None
        self.needs_rotation_reference = False
        self.features = cv2.SIFT_create(nfeatures=140, contrastThreshold=.012, edgeThreshold=8, sigma=1.2)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.appearance = []

    def reset_rotation(self):
        self.anchors.clear()
        self.partial_tracks.clear()
        for flow in (self.camera_flow or {}).values():
            flow.reset()
        self.rotation_origin = None
        self.last_label = None
        self.last_angles = None
        self.last_pose_stamp = None
        self.lin_vel = np.zeros(3)
        self.ang_vel = np.zeros(3)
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
        ref_stamp = min(stamps[i] for i in ids) if (self.hardware_aware and stamps) else None
        use_vel = (ref_stamp is not None and
                   (np.linalg.norm(self.lin_vel) > .025 or np.linalg.norm(self.ang_vel) > np.deg2rad(15)))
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
            p_i = shift_pose(pose, (stamps[i] - ref_stamp) * 1e-9, self.lin_vel, self.ang_vel) if use_vel else pose
            geometry = self.detector.geometry
            cam = geometry.views[i]
            equivalent = np.stack([local @ symmetry.T for symmetry, _ in SYMMETRIES])
            rotation = cv2.Rodrigues(cam.rotation @ p_i.rotation)[0]
            pixels = cv2.projectPoints(equivalent.reshape(-1,3), rotation,
                                       cam.rotation @ (p_i.translation-cam.center), cam.intrinsic,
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
                if self.hardware_aware and history and (i+1) in history and history[i+1]:
                    h_stamp, _, _, h_frame = history[i+1][-1]
                    if h_frame is not None and (i not in self.recent_gray or h_stamp > self.recent_gray[i][0]):
                        self.recent_gray[i] = (h_stamp, tracking_gray(h_frame))
                continue
            prepared[i] = view
            if stamp is not None:
                received = stamp[i+1] if isinstance(stamp, dict) else stamp
                self.recent_gray[i] = (received, view[1])
                if track is None:
                    self.anchors.pop(i, None)
                else:
                    self.anchors[i] = track
        return prepared

    def _is_sudden_jump(self, pose, ref_stamp):
        if self.last is None or self.last_pose_stamp is None:
            return False
        dt_s = (ref_stamp - self.last_pose_stamp) * 1e-9
        if not 0 < dt_s <= .22:
            return False
        pred = shift_pose(self.last, min(dt_s, .12), self.lin_vel, self.ang_vel)
        pos_jump = np.linalg.norm(pose.translation - pred.translation)
        best_cos = max((np.trace(pred.rotation.T @ pose.rotation @ s) - 1) / 2 for s, _ in SYMMETRIES)
        ang_jump = np.rad2deg(np.arccos(np.clip(best_cos, -1., 1.)))
        return pos_jump > .018 or ang_jump > 16.

    def _vetoed_by_other_views(self, pose, ids, stamps):
        if not self.hardware_aware or stamps is None or len(ids) >= len(self.detector.cameras):
            return False
        ref_stamp = min(stamps[i] for i in ids)
        if not self._is_sudden_jump(pose, ref_stamp):
            return False
        vel = self.lin_vel if np.linalg.norm(self.lin_vel) > .01 else None
        avel = self.ang_vel if np.linalg.norm(self.ang_vel) > .05 else None
        for k in range(len(self.detector.cameras)):
            if k in ids or k not in self.recent_gray:
                continue
            t_k, gray_k = self.recent_gray[k]
            dt_s = (t_k - ref_stamp) * 1e-9
            if abs(dt_s) > .085:
                continue
            p_k = shift_pose(pose, dt_s, vel, avel)
            uv = self.detector.geometry.pixels(p_k, k)
            if protrudes_into_background(gray_k, uv):
                return True
        return False

    def _refine_async_fit(self, detector, ids, fit, prepared, stamps):
        if not self.hardware_aware or stamps is None:
            return fit
        ref_stamp = min(stamps[i] for i in ids)
        sub_dt = [(stamps[i] - ref_stamp) * 1e-9 for i in ids]
        if max(sub_dt, default=0.) < .006:
            return fit
        if np.linalg.norm(self.lin_vel) < .025 and np.linalg.norm(self.ang_vel) < np.deg2rad(15):
            return fit
        grads = [(cv2.Sobel(prepared[i][1], cv2.CV_32F, 1, 0),
                  cv2.Sobel(prepared[i][1], cv2.CV_32F, 0, 1), prepared[i][2]) for i in ids]
        mean_dt = float(np.mean(sub_dt))
        seed_ref = shift_pose(fit[0], -mean_dt, self.lin_vel, self.ang_vel)
        refined = fit_edges(detector, seed_ref, grads, SCALE, view_dt=sub_dt,
                            lin_vel=self.lin_vel, ang_vel=self.ang_vel)
        if refined is None:
            return fit
        pose_ref, overlays = refined
        for i, dt_i in zip(ids, sub_dt):
            p_i = shift_pose(pose_ref, dt_i, self.lin_vel, self.ang_vel)
            if protrudes_into_background(prepared[i][1], self.detector.geometry.pixels(p_i, i)):
                return fit
        return pose_ref, overlays, fit[2], fit[3]

    def _solid_dark_support(self, gray, pixels):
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

    def _prior_edge_fit(self, prepared, stamps):
        if (not self.hardware_aware or stamps is None or self.last is None or
                self.last_pose_stamp is None or len(prepared) < 2):
            return None
        available = tuple(prepared)
        ref_stamp = min(stamps[i] for i in available)
        dt_s = (ref_stamp - self.last_pose_stamp) * 1e-9
        if not 0 < dt_s <= .25:
            return None
        step_dt = min(dt_s, .12)
        pred = shift_pose(self.last, step_dt, self.lin_vel, self.ang_vel)
        seeds = [pred, self.last]
        if np.linalg.norm(self.ang_vel) > np.deg2rad(35) or dt_s > .09:
            for axis in np.eye(3):
                for deg in (-9., 9.):
                    seeds.append(Pose(cv2.Rodrigues(axis * np.deg2rad(deg))[0] @ pred.rotation,
                                      pred.translation))
        grads = {i: (cv2.Sobel(prepared[i][1], cv2.CV_32F, 1, 0),
                     cv2.Sobel(prepared[i][1], cv2.CV_32F, 0, 1), prepared[i][2]) for i in available}
        subsets = [available] if len(available) == len(self.detector.cameras) else []
        subsets.extend(combinations(available, 2))
        for sub_ids in subsets:
            sub_det = self.detector if len(sub_ids) == len(self.detector.cameras) else self.pairs.get(sub_ids)
            if sub_det is None:
                continue
            sub_ref = min(stamps[i] for i in sub_ids)
            sub_dt = [(stamps[i] - sub_ref) * 1e-9 for i in sub_ids]
            sub_grads = [grads[i] for i in sub_ids]
            best = None
            for seed in seeds:
                seed_sub = shift_pose(seed, (sub_ref - ref_stamp) * 1e-9, self.lin_vel, self.ang_vel)
                res = fit_edges(sub_det, seed_sub, sub_grads, SCALE, view_dt=sub_dt,
                                lin_vel=self.lin_vel, ang_vel=self.ang_vel)
                if res is None:
                    continue
                pose_fit, overlays = res
                if np.linalg.norm(pose_fit.translation - pred.translation) > .035:
                    continue
                cos_ang = np.clip((np.trace(pred.rotation.T @ pose_fit.rotation) - 1) / 2, -1., 1.)
                if np.rad2deg(np.arccos(cos_ang)) > 24.:
                    continue
                if len(sub_ids) == 2:
                    rays = np.array([pose_fit.translation - c.center for c in sub_det.cameras])
                    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
                    if np.linalg.norm(np.cross(*rays)) < np.sin(np.deg2rad(5)):
                        continue
                # Strict per-view verification: tight edge median, dark body interior, no bg protrusion.
                ok_views = True
                med_errs = []
                for k, (i, dt_i) in enumerate(zip(sub_ids, sub_dt)):
                    p_i = shift_pose(pose_fit, dt_i, self.lin_vel, self.ang_vel)
                    uv_i = self.detector.geometry.pixels(p_i, i)
                    if (protrudes_into_background(prepared[i][1], uv_i) or
                            not self._solid_dark_support(prepared[i][1], uv_i)):
                        ok_views = False
                        break
                    err_k, _, (_, sup_k), ver_k = observed_edges(sub_det, p_i, k, sub_grads[k], SCALE)
                    vis_ids = visible(sub_det.geometry.box, p_i, sub_det.cameras[k])[2]
                    if (not ver_k or sup_k.sum() < max(4, int(np.ceil(.55 * len(vis_ids))))
                            or np.median(np.abs(err_k)) > 2.8):
                        ok_views = False
                        break
                    med_errs.append(float(np.median(np.abs(err_k))))
                if not ok_views or self._vetoed_by_other_views(pose_fit, sub_ids, stamps):
                    continue
                fc = self.flow_costs(pose_fit, sub_ids, stamps)
                if sum(c.min() > 12 for c in fc) >= (1 if len(sub_ids) == 2 else 2):
                    continue
                score = float(np.mean(med_errs))
                if best is None or score < best[0]:
                    best = (score, pose_fit, overlays)
            if best is not None:
                _, pose_fit, overlays = best
                return sub_ids, (pose_fit, overlays, [prepared[i][1] for i in sub_ids], 'prior_edge')
        return None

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
            fit = self._refine_async_fit(detector, ids, fit, prepared, stamps)
            ref_stamp = min(stamps[i] for i in ids) if stamps is not None else 0
            vel = self.lin_vel if (self.hardware_aware and stamps is not None) else None
            avel = self.ang_vel if (self.hardware_aware and stamps is not None) else None
            if any(protrudes_into_background(
                    image, detector.geometry.pixels(
                        shift_pose(fit[0], (stamps[ids[j]] - ref_stamp)*1e-9, vel, avel) if stamps is not None else fit[0], j))
                   for j, image in enumerate(fit[2])):
                contradicted = True
                raise TrackingGap('검출한 상자 외곽 안에 배경이 넓게 들어왔습니다.')
            if self._vetoed_by_other_views(fit[0], ids, stamps):
                contradicted = True
                raise TrackingGap('미참여 시점의 배경과 충돌하는 자세를 기각했습니다.')
            if stamps is not None:
                fc = self.flow_costs(fit[0], ids, stamps)
                bad_flow = sum(err.min() > 14 for err in fc)
                single_veto = False
                if self.hardware_aware and len(ids) == 2 and self._is_sudden_jump(fit[0], ref_stamp):
                    # In a 2-camera fallback, if a participating camera has a fresh KLT track
                    # whose points contradict a sudden pose jump (>16 deg or >18 mm), veto it.
                    for i in ids:
                        tr = self.anchors.get(i)
                        if (tr is not None and tr.stamp == stamps[i] and len(tr.points) >= 5
                                and 0 <= tr.stamp - tr.measured <= 500_000_000):
                            c_i = self.flow_costs(fit[0], (i,), stamps)
                            if c_i and c_i[0].min() > 5.5:
                                single_veto = True
                                break
                if bad_flow >= 2 or single_veto:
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
            surface = surface_fit(
                self.detector, self.pairs, prepared, self.anchors, stamps,
                lin_vel=self.lin_vel if self.hardware_aware else None,
                ang_vel=self.ang_vel if self.hardware_aware else None)
            if surface is not None and not self._vetoed_by_other_views(surface[1][0], surface[0], stamps):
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
        prior_fit = self._prior_edge_fit(prepared, stamps)
        if prior_fit is not None:
            return prior_fit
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
        use_vel = (self.hardware_aware and
                   (np.linalg.norm(self.lin_vel) > .025 or np.linalg.norm(self.ang_vel) > np.deg2rad(15)))
        for i, (_, image, _, contours) in prepared.items():
            dt_i = (stamps[i] - first_stamp) * 1e-9
            p_i = shift_pose(pose, dt_i, self.lin_vel, self.ang_vel) if use_vel else pose
            if i not in ids:
                if self.camera_flow is None or abs(stamps[i]-first_stamp) > 40_000_000:
                    continue
                pixels = self.detector.geometry.pixels(p_i, i)
                if not self.closed_outline_matches(p_i, i, contours) or protrudes_into_background(image, pixels):
                    continue
            track = self.image_tracks(p_i, i, image, stamps[i])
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
        self.last_partial_diagnostics = None
        prepared = self.prepare_views(frames, stamp, history)
        stamps = {i:stamp[i+1] if isinstance(stamp, dict) else stamp for i in prepared}
        if (self.hardware_aware and stamps and self.last_pose_stamp is not None
                and min(stamps.values()) - self.last_pose_stamp > 220_000_000):
            self.lin_vel[:] = 0.
            self.ang_vel[:] = 0.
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
            if (aligned is None and self.source == 'prior_edge' and self.last_label is not None
                    and 0 < label_stamp - self.last_label[1] <= 250_000_000 and self.last is not None):
                best_sym, best_cos = None, -2.
                for sym, _ in SYMMETRIES:
                    cand_r = pose.rotation @ sym
                    c = (np.trace(self.last.rotation.T @ cand_r) - 1) / 2
                    if c > best_cos:
                        best_cos, best_sym = c, cand_r
                if best_cos >= np.cos(np.deg2rad(24)):
                    aligned = Pose(best_sym, pose.translation)
                    verified = False
            if aligned is None:
                aligned = self.appearance_orientation(pose, self.surface_features(pose, images))
                verified = aligned is not None
                self.needs_rotation_reference = not any(
                    0 <= max(stamps.values()) - t.measured <= MAX_UNVERIFIED_FLOW_NS for t in self.anchors.values())
        lin_vel, ang_vel = self.lin_vel.copy(), self.ang_vel.copy()
        prev_pose, prev_stamp = self.last, self.last_pose_stamp
        self.last = pose if aligned is None else aligned
        if stamp is not None:
            if prev_pose is not None and prev_stamp is not None:
                dt_v = (label_stamp - prev_stamp) * 1e-9
                if .015 <= dt_v <= .25:
                    inst_lin = np.clip((self.last.translation - prev_pose.translation) / dt_v, -1.2, 1.2)
                    self.lin_vel = .55 * self.lin_vel + .45 * inst_lin
                    if aligned is not None:
                        rvec = cv2.Rodrigues(aligned.rotation @ prev_pose.rotation.T)[0].ravel()
                        if np.linalg.norm(rvec) <= np.deg2rad(35):
                            inst_ang = np.clip(rvec / dt_v, -6., 6.)
                            self.ang_vel = .55 * self.ang_vel + .45 * inst_ang
                        else:
                            self.ang_vel *= .3
                    else:
                        self.ang_vel *= .5
                elif dt_v > .25:
                    self.lin_vel[:] = 0.
                    self.ang_vel[:] = 0.
            self.last_pose_stamp = label_stamp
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
        self.output_pose = self.last
        if (self.partial_fusion is not None and self.partial_fusion.mode != "none"
                and len(ids) == 2 and ids in self.pairs):
            corrected, diag = fuse_partial_third_view(
                self.detector, self.pairs[ids], ids, pose, prepared, stamps, frames_bgr=frames,
                mode=self.partial_fusion, lin_vel=lin_vel if self.hardware_aware else None,
                ang_vel=ang_vel if self.hardware_aware else None,
            )
            self.last_partial_diagnostics = diag
            if diag.applied:
                correction = corrected.rotation @ pose.rotation.T
                self.output_pose = Pose(correction @ self.last.rotation, corrected.translation)
                if aligned is not None:
                    angles = camera1_motion_rpy(self.rotation_origin.rotation, self.output_pose.rotation, angles)
                if aligned is not None and verified:
                    i = diag.third_cam_idx
                    p_i = shift_pose(aligned, diag.dt_ms / 1000., lin_vel, ang_vel) if self.hardware_aware else aligned
                    track = self.partial_tracks.get(i)
                    if track is not None:
                        track = track.advance_through(prepared[i][1], stamps[i], (history or {}).get(i+1, ()))
                    if track is None:
                        track = seed_partial_face_tracks(self, p_i, i, prepared[i][1], stamps[i], bgr_full=frames[i])
                    # Keep unverified tracks on their own clock, separate from full-view anchors.
                    if track is not None:
                        self.partial_tracks[i] = track
                        diag.klt_tracks = len(track.points)
                    else:
                        self.partial_tracks.pop(i, None)
        return overlays, (self.output_pose.translation-self.origin.translation)*1000, angles
