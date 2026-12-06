"""Fit the shape initialized from the current camera triplet to subsequent silhouettes."""
import cv2
import numpy as np

from pose.fusion import Pose
from rig.box_motion import TrackingGap
from rig.live_cuboid import calibrated_views
from rig.rotation_angles import camera1_motion_rpy
from rig.silhouette_pose import camera_points, image_jacobian, pose_step, solve_step
from rig.vision_shape import reconstruct


angles = np.arange(32)*2*np.pi/32
NORMALS = np.column_stack((np.cos(angles),np.sin(angles)))


class SilhouetteMotion:
    def __init__(self, rig, shape):
        if 'third' not in rig or shape['calibration_id'] != rig.get('calibration_id'):
            raise ValueError('형상 초기화에 사용한 세 카메라의 보정이 필요합니다.')
        self.shape = shape
        self.cameras = calibrated_views(rig)
        self.distortion = [np.array(d) for d in rig['D']]
        self.vertices = np.array(shape['vertices_mm'])*.001
        if len(self.vertices)>256:
            # Sample the support function. Only exterior extreme vertices constrain the convex outlines.
            z = np.linspace(-1,1,640)
            az = np.arange(len(z))*np.pi*(3-np.sqrt(5))
            radius = np.sqrt(1-z*z)
            directions = np.array([radius*np.cos(az),radius*np.sin(az),z])
            self.vertices = self.vertices[np.unique((self.vertices@directions).argmax(axis=0))]
        self.start = Pose(np.eye(3),np.array(shape['reference_center_mm'])*.001)
        self.origin = self.last = self.rotation_origin = None
        self.last_stamp = None
        self.used_slots = ()
        self.verified_slots = self.keypoint_slots = ()

    def reset_rotation(self):
        if self.last is None:
            raise ValueError('회전 기준을 설정할 측정 자세가 없습니다.')
        self.rotation_origin = self.last

    def projected(self, pose, slot):
        camera = self.cameras[slot-1]
        offsets, xyz = camera_points(self.vertices, pose, camera)
        if xyz[:,2].min() <= .05:
            raise TrackingGap('물체가 카메라의 유효 깊이를 벗어났습니다.')
        uv, jac = cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),camera.intrinsic,self.distortion[slot-1])
        return uv[:,0], jac[:,3:6].reshape(-1,2,3), offsets

    def observed_outline(self, frame, pose, slot):
        uv, _, _ = self.projected(pose,slot)
        prior = cv2.convexHull(np.float32(uv))
        area = cv2.contourArea(prior)
        low = np.floor(uv.min(0)-55).astype(int).clip(min=0)
        high = np.minimum(np.ceil(uv.max(0)+55).astype(int),frame.shape[1::-1])
        if np.any(high-low < 12):
            return None
        x,y = low
        crop = frame[y:high[1],x:high[0]]
        mask = self.foreground(crop,slot)
        mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        best, best_cost = None, np.inf
        for contour in contours:
            if len(contour)<3:
                continue
            hull = cv2.convexHull(contour).reshape(-1,2)
            ratio = cv2.contourArea(hull)/max(1.,area)
            if not .55 < ratio < 1.65 or (hull.min(0)<=0).any() or (hull.max(0)>=high-low-1).any():
                continue
            hull = np.float32(hull+low)
            center = (hull.min(0)+hull.max(0))/2
            cost = np.linalg.norm(center-(uv.min(0)+uv.max(0))/2)/np.sqrt(area)+abs(np.log(ratio))
            if cost < best_cost:
                best, best_cost = hull, cost
        return best

    def fit(self, prior, views):
        pose = prior
        targets = {s:(h@NORMALS.T).max(axis=0) for s,h in views.items()}
        for _ in range(10):
            residuals, jacobians = [], []
            for s,target in targets.items():
                uv, jac, offsets = self.projected(pose,s)
                scores = uv@NORMALS.T
                extreme = scores.argmax(axis=0)
                residuals.append(target-scores[extreme,np.arange(len(NORMALS))])
                jacobians.append(image_jacobian(jac[extreme],self.cameras[s-1],NORMALS,offsets[extreme]))
            J = np.concatenate(jacobians)
            sv = np.linalg.svd(J*np.array([20.,20.,20.,1.,1.,1.]),compute_uv=False)
            if sv[-1] < sv[0]/100:
                return None
            step = solve_step(J,np.concatenate(residuals))
            step *= min(1., .12/max(np.linalg.norm(step[:3]),1e-9))
            pose = pose_step(pose,step)
            if np.linalg.norm(step[:3])<.002 and np.linalg.norm(step[3:])<.0002:
                break
        overlaps = {}
        outlines = {}
        for s,h in views.items():
            projected = cv2.convexHull(np.float32(self.projected(pose,s)[0])).reshape(-1,2)
            area,_ = cv2.intersectConvexConvex(projected,h)
            overlaps[s] = area/max(1.,cv2.contourArea(projected)+cv2.contourArea(h)-area)
            outlines[s] = projected
        return pose,overlaps,outlines

    def match(self, frames, prior):
        views = {}
        for s,frame in enumerate(frames,1):
            if frame is not None:
                hull = self.observed_outline(frame,prior,s)
                if hull is not None:
                    views[s] = hull
        if len(views) < 2:
            return None
        fit = self.fit(prior,views)
        if fit is not None and len(views)==3 and min(fit[1].values())<.84:
            del views[min(fit[1],key=fit[1].get)]
            fit = self.fit(prior,views)
        if fit is None or min(fit[1].values()) < .84:
            return None
        return fit

    def recover(self, frames, stamp):
        return None

    def measure(self, frames, stamps):
        stamp = max(stamps.values())
        if self.last_stamp is not None and stamp <= self.last_stamp:
            raise TrackingGap('새 물체 영상을 기다립니다.')
        recent = self.last_stamp is not None and stamp-self.last_stamp <= 500_000_000
        priors = [self.last] if self.last is not None else []
        if not recent:
            priors.append(self.start)
        for prior in priors:
            fit = self.match(frames,prior)
            if fit is None:
                continue
            pose, overlaps, outlines = fit
            angle = np.linalg.norm(cv2.Rodrigues(pose.rotation@prior.rotation.T)[0])
            max_displacement = .025 if prior is self.start else .06
            if angle <= np.deg2rad(32) and np.linalg.norm(pose.translation-prior.translation) <= max_displacement:
                break
        else:
            recovered = self.recover(frames,stamp)
            if recovered is None:
                raise TrackingGap('두 카메라 이상에서 물체의 현재 외곽을 확인할 수 없습니다.')
            pose,overlaps,outlines = recovered
        self.last, self.last_stamp = pose, stamp
        self.used_slots = tuple(sorted(overlaps))
        self.verified_slots = self.keypoint_slots = ()
        if self.origin is None:
            self.origin = self.rotation_origin = pose
        overlays = [(np.stack((outlines[s],np.roll(outlines[s],-1,axis=0)),axis=1),
                     np.ones(len(outlines[s]),bool)) for s in self.used_slots]
        return overlays, (pose.translation-self.origin.translation)*1000, camera1_motion_rpy(
            self.rotation_origin.rotation,pose.rotation,None)


class AppearanceMotion(SilhouetteMotion):
    def learn_foreground(self, frames, regions):
        self.appearance = []
        for frame,region in zip(frames,regions):
            small = cv2.resize(frame,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
            lab = cv2.cvtColor(small,cv2.COLOR_BGR2LAB)
            x,y = region.offset//2
            h,w = region.mask.shape
            colors = lab[y:y+h,x:x+w][region.mask]
            lo,hi = np.percentile(colors,[1,99],axis=0)
            self.appearance.append((region.channel,region.level,region.below,lo-[30,12,12],hi+[30,12,12]))

    def foreground(self, crop, slot):
        channel,level,below,low,high = self.appearance[slot-1]
        lab = cv2.cvtColor(crop,cv2.COLOR_BGR2LAB)
        plane = lab[:,:,channel]
        mask = (plane <= level if below else plane > level) & np.all((lab>=low)&(lab<=high),axis=2)
        return np.uint8(mask)*255


class VisionMotion(AppearanceMotion):
    def __init__(self, rig, frames):
        if len(frames)!=3 or any(f is None or list(f.shape[1::-1])!=rig['size'] for f in frames):
            raise ValueError('보정 해상도로 촬영된 세 카메라 영상이 필요합니다.')
        shape, regions = reconstruct(frames,rig)
        super().__init__(rig,shape)
        self.learn_foreground(frames,regions)
