"""Fit one metric cuboid to segmented silhouettes and lines in two camera images."""
from dataclasses import dataclass

import cv2
import numpy as np

from pose.fusion import BoxModel, Camera, Detections, EDGES, EDGE_AXES, Pose, visible
from pose.refinement import Config, refine_frame
from rig.box_motion import FACE, TrackingGap, pose_from_face
from rig.box_pair import BOX_M
from rig.rotation_angles import camera1_motion_rpy


@dataclass
class Observation:
    detection: Detections
    hull: np.ndarray | None


def table_heading(initial, current):
    """Azimuth of the box X edge, positive counterclockwise from above.

    The initially upright square has edge 1 -> 4 pointing down, so -Y is up.
    A nearly vertical X edge has no reliable heading.
    """
    edge = initial.T @ current[:,0]
    if np.hypot(edge[0],edge[2]) < .15:
        return np.nan
    return np.rad2deg(np.arctan2(edge[2],edge[0]))


def calibrated_views(rig):
    """Calibrated cameras in the CAM 01 optical frame, with centres in metres."""
    extrinsics = [(np.eye(3), np.zeros(3)), (rig['R'], rig['t'])]
    if 'third' in rig:
        extrinsics.append((rig['third']['R'], rig['third']['t']))
    views = []
    for i, (rotation, translation) in enumerate(extrinsics):
        rotation = np.asarray(rotation, dtype=np.float64)
        center = -rotation.T @ np.reshape(translation, 3)
        views.append(Camera(str(i+1), np.array(rig['K'][i]), rotation, center, tuple(rig['size'])))
    return tuple(views)


class CuboidMotion:
    def __init__(self, rig, segmenter, view_indices=None):
        self.segmenter = segmenter
        self.box = BoxModel(tuple(BOX_M))
        self.views = calibrated_views(rig)
        self.dist = np.array(rig['D'])
        if view_indices is not None:
            self.views = tuple(self.views[i] for i in view_indices)
            self.dist = self.dist[list(view_indices)]
        self.lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        self.config = Config(min_views=len(self.views),edge_distance_px=11,point_gate_px=17,
                             support_median_px=4,max_residual_rms_px=5,budget_ms=180)
        self.seeds = []
        self.origin = None
        self.last = None
        self.rotation_step = None
        self.search_rotation = False
        self.last_angles = None

    def pixels(self, pose, i):
        cam = self.views[i]
        return cv2.projectPoints(self.box.vertices,cv2.Rodrigues(cam.rotation@pose.rotation)[0],
                                 cam.rotation@(pose.translation-cam.center),cam.intrinsic,self.dist[i])[0].reshape(8,2)

    def initial_seeds(self, points, view=0):
        points = np.asarray(points,np.float32)
        camera = self.views[view]
        k = camera.intrinsic
        pose_from_face(points,k,self.dist[view])
        _,rs,ts,errors = cv2.solvePnPGeneric(FACE,points,k,self.dist[view],flags=cv2.SOLVEPNP_IPPE)
        seeds = []
        for rv,tv,error in zip(rs,ts,errors):
            rot = cv2.Rodrigues(rv)[0]
            center = tv.ravel()
            if not np.isfinite(error).all() or error.item()>5 or center[2]<=0:
                continue
            normal = rot[:,2]
            center = center+np.sign(center@normal)*normal*BOX_M[2]/2
            seeds.append(camera.pose_to_world(rot, center))
        return seeds

    def observe(self, frame, pose, i):
        corners = self.pixels(pose,i)
        h,w = frame.shape[:2]
        lo,hi = corners.min(0),corners.max(0)
        extent = hi-lo
        if np.any(extent<12) or np.any(extent>[2*w,2*h]):
            raise TrackingGap('상자가 보이는 범위를 확인하세요.')
        # Context around the prediction lets the mask follow motion; keep the
        # prompt tight so a hand or background object doesn't become the target.
        a = np.maximum(0,np.floor(lo-.65*extent)).astype(int)
        b = np.minimum([w,h],np.ceil(hi+.65*extent)).astype(int)
        if np.any(b-a<20):
            raise TrackingGap('상자가 화면 밖에 있습니다.')
        roi = frame[a[1]:b[1],a[0]:b[0]]
        prompt = np.clip(np.r_[lo-.10*extent-a,hi+.10*extent-a],0,np.tile(b-a-1,2))
        mask = np.uint8(self.segmenter.segment(roi,prompt)!=0)
        contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise TrackingGap(f'{i+1}번 상자 윤곽 대기')
        contour = max(contours,key=cv2.contourArea)
        area = cv2.contourArea(contour)
        if not .23*np.prod(extent)<area<1.9*np.prod(extent):
            raise TrackingGap(f'{i+1}번 상자 영역 재확인 중')
        boundary = cv2.convexHull(contour)
        hull = cv2.approxPolyDP(boundary,max(1.6,.005*cv2.arcLength(boundary,True)),True).reshape(-1,2)
        if len(hull)<4 or cv2.contourArea(boundary)>1.32*area:
            raise TrackingGap(f'{i+1}번 상자 가림 · 윤곽 대기')
        gray = cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
        raw = self.lines.detect(gray)[0]
        segments = np.stack((hull,np.roll(hull,-1,axis=0)),axis=1)
        if raw is not None:
            lines = raw.reshape(-1,2,2)
            mid = lines.mean(1).round().astype(int)
            near = cv2.dilate(mask,np.ones((7,7),np.uint8))
            keep = (near[mid[:,1],mid[:,0]]!=0) & (np.linalg.norm(lines[:,1]-lines[:,0],axis=1)>12)
            segments = np.concatenate((segments,lines[keep]))
        def undistort(p):
            xy = np.float64(p+a).reshape(-1,1,2)
            return cv2.undistortPoints(xy,self.views[i].intrinsic,self.dist[i],
                                       P=self.views[i].intrinsic).reshape(p.shape)
        return Observation(Detections(undistort(hull),undistort(segments)),np.float32(hull+a))

    def shift_seed(self, seed, observations):
        # Compensate frame-to-frame translation using both silhouette centres.
        rows,rhs = [],[]
        for i,(cam,obs) in enumerate(zip(self.views,observations)):
            hull = cv2.convexHull(np.float32(self.pixels(seed,i)))
            def centroid(poly):
                m = cv2.moments(poly)
                return np.array([m['m10'],m['m01']])/max(m['m00'],1e-6)
            shift = centroid(obs.hull)-centroid(hull)
            xyz = cam.rotation@(seed.translation-cam.center)
            uv = (cam.intrinsic@xyz)[:2]/xyz[2]
            rows.extend((cam.intrinsic[:2]-uv[:,None]*cam.intrinsic[2])@cam.rotation/xyz[2])
            rhs.extend(shift)
        delta = np.linalg.lstsq(rows,rhs,rcond=None)[0]
        return Pose(seed.rotation,seed.translation+delta)

    def line_observation(self, frame, seed, i):
        # The prior only bounds the search. All measurements here come from
        # image line segments, with no mask, silhouette or corner detections.
        corners = self.pixels(seed,i)
        h,w = frame.shape[:2]
        lo,hi = corners.min(0),corners.max(0)
        pad = .35*(hi-lo)+8
        a = np.maximum(0,np.floor(lo-pad)).astype(int)
        b = np.minimum([w,h],np.ceil(hi+pad)).astype(int)
        if np.any(b-a<12):
            raise TrackingGap('예측한 상자 주변에 선분을 찾을 수 없습니다.')
        crop = cv2.cvtColor(frame[a[1]:b[1],a[0]:b[0]],cv2.COLOR_BGR2GRAY)
        raw = self.lines.detect(crop)[0]
        if raw is None:
            raise TrackingGap(f'{i+1}번 영상에서 선분 검출 대기')
        lines = raw.reshape(-1,2,2)+a
        lines = lines[np.linalg.norm(lines[:,1]-lines[:,0],axis=1)>=10]
        if len(lines)<3:
            raise TrackingGap(f'{i+1}번 영상의 선분 부족')
        k = self.views[i].intrinsic
        xy = cv2.undistortPoints(lines.reshape(-1,1,2).astype(float),k,self.dist[i],P=k)
        return Observation(Detections(np.empty((0,2)),xy.reshape(-1,2,2)),None)

    def upright_seed(self, observations):
        """Estimate a local turn and translation from the two upright side profiles."""
        prior = self.last
        up = -self.origin.rotation[:,1]
        if prior.rotation[:,1] @ -up < np.cos(np.deg2rad(20)):
            return None
        profiles = []
        jacobians = []
        for cam,obs in zip(self.views,observations):
            _,_,ids,segments = visible(self.box,prior,cam)
            sides = segments[EDGE_AXES[ids]==1]
            if len(sides)<2:
                return None
            direction = sides[0,1]-sides[0,0]
            direction /= np.linalg.norm(direction)
            normal = direction[::-1]*[-1,1]
            height = np.median(np.abs((sides[:,1]-sides[:,0])@direction))
            lines = obs.detection.segments
            span = lines[:,1]-lines[:,0]
            centers = lines.mean(axis=1)
            keep = ((np.abs(span@normal)<.11*height) & (np.abs(span@direction)>.60*height)
                    & (np.abs(span@direction)<1.25*height)
                    & (np.abs((centers-sides.mean(axis=(0,1)))@direction)<.33*height))
            if keep.sum()<2:
                return None
            centers = centers[keep]
            side_positions = centers@normal
            if np.ptp(side_positions)<.22*height:
                return None
            middle = (side_positions.min()+side_positions.max())/2
            measured = middle*normal+np.median(centers@direction)*direction
            profiles.append((normal,direction,side_positions-middle,measured))
            xyz = cam.rotation@(prior.translation-cam.center)
            uv = (cam.intrinsic@xyz)[:2]/xyz[2]
            jacobians.extend((cam.intrinsic[:2]-uv[:,None]*cam.intrinsic[2])@cam.rotation/xyz[2])
        best = None
        for degrees in range(-32,33,4):
            rotation = cv2.Rodrigues(up*np.deg2rad(degrees))[0]@prior.rotation
            probe = Pose(rotation,prior.translation)
            shifts = []
            cost = .035*abs(degrees)
            for cam,(normal,direction,measured,center) in zip(self.views,profiles):
                _,_,ids,segments = visible(self.box,probe,cam)
                sides = segments[EDGE_AXES[ids]==1]
                if len(sides)<2:
                    break
                mids = sides.mean(axis=1)
                pos = mids@normal
                middle = (pos.min()+pos.max())/2
                shifts.extend(center-(normal*middle+direction*np.median(mids@direction)))
                gaps = np.abs((pos-middle)[:,None]-measured)
                cost += abs(np.ptp(pos)-np.ptp(measured)) + np.mean(gaps.min(axis=0))
            if len(shifts)!=2*len(self.views):
                continue
            shift = np.linalg.lstsq(jacobians,shifts,rcond=None)[0]
            if np.linalg.norm(shift)>.07:
                continue
            cost += np.linalg.norm(np.asarray(jacobians)@shift-shifts)
            if best is None or cost<best[0]:
                best = cost,Pose(rotation,prior.translation+shift)
        return None if best is None else best[1]

    def measure(self, frame, second=None, initial=None, *, edges_only=False):
        return self.measure_views((frame, second), initial, edges_only=edges_only)

    def verified_overlay(self, result, observations, edges_only):
        scores, overlays = [], []
        for i, (cam, obs, pairs) in enumerate(zip(self.views, observations, result.verified_edge_pairs)):
            ids = np.unique(pairs[:, 0])
            if len(ids) < 3 or len(np.unique(EDGE_AXES[ids])) < 2:
                return None
            vertices = self.pixels(result.pose, i)
            edges = visible(self.box, result.pose, cam)[2]
            if edges_only:
                if len(ids) < max(4, .5 * len(edges)):
                    return None
                scores.append(len(ids) / len(edges))
            else:
                hull = cv2.convexHull(np.float32(vertices))
                overlap, _ = cv2.intersectConvexConvex(hull, obs.hull)
                union = cv2.contourArea(hull) + cv2.contourArea(obs.hull) - overlap
                scores.append(overlap / max(union, 1))
            overlays.append((vertices[EDGES[edges]], np.isin(edges, ids)))
        if not edges_only and min(scores) < .74:
            return None
        return min(scores) - .007 * result.diagnostics.residual_rms_px, result.pose, overlays

    def fit_image_seed(self, frames, seed):
        """Verify one current-frame hypothesis without reading or changing tracking history."""
        observations = [self.line_observation(frame, seed, i) for i, frame in enumerate(frames)]
        result = refine_frame(seed, self.views, [obs.detection for obs in observations],
                              self.box, config=self.config)
        return self.verified_overlay(result, observations, True) if result.valid else None

    def measure_views(self, frames, initial=None, *, edges_only=False, initial_view=0):
        if initial is not None:
            self.seeds = self.initial_seeds(initial, initial_view)
            self.last = None
            self.origin = None
            self.rotation_step = None
            self.search_rotation = False
            self.last_angles = None
        if not self.seeds:
            raise ValueError('100×100 mm 면의 네 꼭짓점을 선택하세요.')
        if len(frames) != len(self.views) or any(image is None for image in frames):
            raise TrackingGap('보정된 모든 카메라의 같은 시점 영상을 기다리는 중')
        detect = self.line_observation if edges_only else self.observe
        observations = [detect(image,self.seeds[0],i) for i,image in enumerate(frames)]
        best = None
        start_evidence = None
        seeds = list(self.seeds)
        if self.last is not None:
            if edges_only:
                upright = self.upright_seed(observations)
                if upright is not None:
                    seeds.append(upright)
            if self.rotation_step is not None:
                seeds.append(Pose(cv2.Rodrigues(self.rotation_step)[0]@self.last.rotation,self.last.translation))
            if self.search_rotation and not edges_only:
                axes = np.eye(3) if self.rotation_step is None else [
                    self.rotation_step/np.linalg.norm(self.rotation_step)]
                probes = []
                for axis in axes:
                    for degrees in (-28,-14,14,28):
                        rotation = cv2.Rodrigues(axis*np.deg2rad(degrees))[0] @ self.last.rotation
                        probe = self.shift_seed(Pose(rotation,self.last.translation),observations)
                        overlap_scores = []
                        for i,obs in enumerate(observations):
                            hull = cv2.convexHull(np.float32(self.pixels(probe,i)))
                            area,_ = cv2.intersectConvexConvex(hull,obs.hull)
                            overlap_scores.append(area/max(1,cv2.contourArea(hull)+cv2.contourArea(obs.hull)-area))
                        probes.append((min(overlap_scores),probe))
                seeds.extend(probe for _,probe in sorted(probes,key=lambda p:-p[0])[:2])
        for seed in seeds:
            prior = seed if edges_only else self.shift_seed(seed,observations)
            result = refine_frame(prior,self.views,[o.detection for o in observations],self.box,config=self.config)
            if initial is not None and edges_only:
                counts = [len(np.unique(pairs[:,0])) for pairs in result.verified_edge_pairs]
                rank = (min(counts), sum(counts), -result.diagnostics.residual_rms_px)
                if start_evidence is None or rank > start_evidence[0]:
                    start_evidence = rank, counts, result.reason
            if not result.valid:
                continue
            if self.last is not None:
                cosine = (np.trace(self.last.rotation.T@result.pose.rotation)-1)/2
                if cosine<np.cos(np.deg2rad(45)):
                    continue
            checked = self.verified_overlay(result, observations, edges_only)
            if checked is not None and (best is None or checked[0] > best[0]):
                best = checked
        if best is None:
            self.search_rotation = True
            if start_evidence is not None:
                _, counts, reason = start_evidence
                per_camera = ' · '.join(f'CAM {i:02} {count}개' for i,count in enumerate(counts, 1))
                if reason == 'budget_exhausted':
                    raise TrackingGap(f'초기 자세 계산 시간 초과 · 후보에서 확인한 모서리: {per_camera}')
                raise TrackingGap(f'초기 자세 검증 실패 · 후보에서 확인한 모서리: {per_camera}')
            if edges_only:
                raise TrackingGap('모든 시점에서 같은 상자의 모서리를 확인하는 중')
            raise TrackingGap('카메라 영상의 상자 윤곽과 모서리를 맞추는 중')
        _,pose,overlays = best
        self.search_rotation = False
        if self.last is not None:
            step = cv2.Rodrigues(pose.rotation@self.last.rotation.T)[0].ravel()
            self.rotation_step = step if np.deg2rad(2)<np.linalg.norm(step)<np.deg2rad(30) else None
        self.last = pose
        self.seeds = [pose]
        if self.origin is None:
            self.origin = pose
        angles = self.last_angles = camera1_motion_rpy(self.origin.rotation, pose.rotation, self.last_angles)
        return overlays,(pose.translation-self.origin.translation)*1000,angles
