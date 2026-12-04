"""Register the fixed STEP solid to calibrated RGB masks in the CAM 01 frame."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from pose.fusion import Pose
from rig.box_motion import TrackingGap
from rig.live_cuboid import calibrated_views
from rig.silhouette_pose import image_jacobian, pose_step, solve_step
from rig.vision_motion import AppearanceMotion, NORMALS
from rig.vision_shape import refine, select_regions


ASSET = Path(__file__).resolve().parents[1]/'models'/'stepped_cad.npz'


@lru_cache(maxsize=1)
def model():
    with np.load(ASSET, allow_pickle=False) as data:
        digest = str(data['source_sha256'])
        shape = dict(id='step-'+digest[:16], label='계단형 물체 · STEP', source='STEP',
                     source_sha256=digest, volume_mm3=float(data['volume_mm3']),
                     cad_center_mm=data['center_mm'].tolist(),
                     vertices_mm=data['vertices_mm'].tolist(), faces=data['faces'].tolist())
        return shape, data['patch_ids']


class Observation:
    """A segmented component and the transform from mask to camera pixels."""
    def __init__(self, mask, offset, pixel_size=2):
        pad = 28
        self.mask = np.pad(np.uint8(mask), pad)
        self.pixel_size = pixel_size
        self.offset = np.array(offset) + (pixel_size-1)*.5 - pixel_size*pad
        curves = cv2.findContours(self.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        outer = max(curves, key=cv2.contourArea)
        self.hull = np.float32(cv2.convexHull(outer)[:,0]*pixel_size + self.offset)
        inside = cv2.distanceTransform(self.mask,cv2.DIST_L2,5)
        outside = cv2.distanceTransform(1-self.mask,cv2.DIST_L2,5)
        self.distance = outside-inside + self.mask-.5
        dy,dx = np.gradient(self.distance)
        self.gradient = np.stack((dx,dy), axis=-1)


@lru_cache(maxsize=1)
def seed_rotations():
    # Sample the complete sphere, including overturned and end-on starts.
    z = 1-2*(np.arange(60)+.5)/60
    az = np.arange(60)*np.pi*(3-np.sqrt(5))
    axis = np.column_stack((np.sqrt(1-z*z)*np.cos(az),np.sqrt(1-z*z)*np.sin(az),z))
    right = np.column_stack((-np.sin(az),np.cos(az),np.zeros_like(z)))
    up = np.cross(axis,right)
    rotations = []
    for angle in np.arange(12)*np.pi/6:
        x = right*np.cos(angle)+up*np.sin(angle)
        rotations.extend(np.stack((x,np.cross(axis,x),axis),axis=2))
    return np.array(rotations)


class CadMotion(AppearanceMotion):
    def __init__(self, rig, frames):
        if 'third' not in rig or len(frames)!=3 or any(f is None or list(f.shape[1::-1])!=rig['size'] for f in frames):
            raise TrackingGap('STEP 물체를 보정된 세 카메라에 모두 보이도록 잠시 정지시키세요.')
        cameras = calibrated_views(rig)
        center,_,regions = select_regions(frames,cameras,[np.asarray(d) for d in rig['D']])
        regions = [refine(frame,r) for frame,r in zip(frames,regions)]
        shape,patch_ids = model()
        super().__init__(rig,dict(shape,calibration_id=rig['calibration_id'],reference_center_mm=(center*1000).tolist()))
        self.learn_foreground(frames,regions)
        self.mesh = np.array(shape['vertices_mm'])*.001
        self.faces = np.asarray(shape['faces'])
        self.patches = [np.flatnonzero(patch_ids==i) for i in np.unique(patch_ids)]
        a,b,c = self.mesh[self.faces].transpose(1,0,2)
        self.normals = np.cross(b-a,c-a)
        self.face_offset = np.einsum('ij,ij->i',self.normals,a)
        pairs = np.sort(self.faces[:,[[0,1],[1,2],[2,0]]],axis=2).reshape(-1,2)
        self.edges,order,counts = np.unique(pairs,axis=0,return_inverse=True,return_counts=True)
        if not np.all(counts==2):
            raise ValueError('STEP 메시의 경계가 닫혀 있지 않습니다.')
        self.adjacent = (np.argsort(order.ravel())//3).reshape(-1,2)
        obs = {s:Observation(r.mask,r.offset) for s,r in enumerate(regions,1)}
        self.recovery_stamp = None
        self.start = self.locate(center,obs)[0]
        self.shape['reference_center_mm'] = (self.start.translation*1000).tolist()

    def coarse_order(self,center,observations):
        rotations = seed_rotations()
        costs = np.zeros(len(rotations))
        for slot,obs in observations.items():
            cam = self.cameras[slot-1]
            target = (obs.hull@NORMALS.T).max(0)
            for indices in np.array_split(np.arange(len(rotations)),12):
                xyz = (self.vertices@rotations[indices].transpose(0,2,1)+center-cam.center)@cam.rotation.T
                uv = cv2.projectPoints(xyz.reshape(-1,3),np.zeros(3),np.zeros(3),cam.intrinsic,
                                       self.distortion[slot-1])[0].reshape(len(indices),-1,2)
                delta = (uv@NORMALS.T).max(1)-target
                widths = delta+np.roll(delta,len(NORMALS)//2,axis=1)
                costs[indices] += np.abs(widths).mean(1)+.15*np.abs(delta).mean(1)
        return rotations[np.argsort(costs)]

    def locate(self,center,observations):
        hulls = {s:obs.hull for s,obs in observations.items()}
        solutions = []
        for rotation in self.coarse_order(center,observations)[:36]:
            fit = self.fit(Pose(rotation,center),hulls)
            if fit is None:
                continue
            pose = fit[0]
            if any(np.trace(pose.rotation@p.rotation.T)>2.99 for _,p in solutions):
                continue
            overlaps = [self.render(pose,s,obs)[0] for s,obs in observations.items()]
            solutions.append((np.mean(overlaps),pose))
        verified = []
        for _,seed in sorted(solutions,key=lambda pair:-pair[0])[:4]:
            result = self.refine_pose(seed, observations)
            if result is None:
                continue
            score = np.mean(list(result[1].values()))
            if (min(result[1].values())>=.80 and score>=.85 and
                    self.check_cutouts(result[0],observations,require_visible=True)):
                verified.append((score,result))
        if not verified:
            raise TrackingGap('세 영상에서 STEP 단차와 외곽이 일치하는 자세를 찾지 못했습니다.')
        verified.sort(key=lambda item:-item[0])
        best_score,best = verified[0]
        for score,other in verified[1:]:
            if best_score-score<.009 and np.trace(best[0].rotation @ other[0].rotation.T)<2.6:
                raise TrackingGap('서로 다른 STEP 방향이 비슷하게 보입니다. 물체 각도를 조금 바꿔 주세요.')
        return best

    def recover(self,frames,stamp):
        if (any(f is None for f in frames) or
                (self.last_stamp is not None and stamp-self.last_stamp<500_000_000) or
                (self.recovery_stamp is not None and stamp-self.recovery_stamp<800_000_000)):
            return None
        self.recovery_stamp = stamp
        center,_,regions = select_regions(frames,self.cameras,self.distortion)
        regions = [refine(frame,r) for frame,r in zip(frames,regions)]
        obs = {s:Observation(r.mask,r.offset) for s,r in enumerate(regions,1)}
        return self.locate(center,obs)

    def render(self,pose,slot,obs):
        cam = self.cameras[slot-1]
        eye = (cam.center-pose.translation)@pose.rotation
        front = self.normals@eye > self.face_offset
        xyz = (self.mesh@pose.rotation.T + pose.translation-cam.center)@cam.rotation.T
        if xyz[:,2].min()<=.05:
            raise TrackingGap('STEP 모델이 카메라의 유효 깊이를 벗어났습니다.')
        uv = cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),cam.intrinsic,self.distortion[slot-1])[0][:,0]
        pixels = np.int32(np.rint((uv-obs.offset)/obs.pixel_size))
        triangles = pixels[self.faces]
        image = np.zeros_like(obs.mask)
        for patch in self.patches:
            visible = patch[front[patch]]
            if len(visible):
                cv2.fillPoly(image,triangles[visible],1)
        overlap = (image & obs.mask).sum()/max(1,(image | obs.mask).sum())
        return float(overlap),image,front

    def check_cutouts(self,pose,observations,require_visible=False):
        contradicted = False
        for slot,obs in observations.items():
            _,image,_ = self.render(pose,slot,obs)
            pixels = cv2.findNonZero(image)
            if pixels is None:
                continue
            convex = np.zeros_like(image)
            cv2.fillConvexPoly(convex,cv2.convexHull(pixels),1)
            radius = int(2/obs.pixel_size)
            kernel = np.ones((2*radius+1,2*radius+1),np.uint8)
            void = (cv2.erode(convex,kernel)>0) & (cv2.dilate(image,kernel)==0)
            if void.sum()<max(12,.02*image.sum()):
                continue
            filled = obs.mask[void].mean()
            if filled<.40:
                return True
            if filled>.75:
                contradicted = True
        return not require_visible and not contradicted

    def boundary_residuals(self,pose,slot,obs,rendered,front):
        # Only edges between front and back triangles can be silhouette generators.
        # The rendered mask rejects generators hidden behind a nearer face.
        ids = self.edges[front[self.adjacent[:,0]]!=front[self.adjacent[:,1]]]
        a,b = self.mesh[ids].transpose(1,0,2)
        counts = np.maximum(1,np.ceil(np.linalg.norm(b-a,axis=1)/.003).astype(int))
        group = np.repeat(np.arange(len(a)),counts)
        starts = np.cumsum(counts)-counts
        fractions = (np.arange(len(group))-starts[group]+.5)/counts[group]
        points = a[group]+(b-a)[group]*fractions[:,None]
        cam = self.cameras[slot-1]
        offsets = points@pose.rotation.T
        xyz = (offsets+pose.translation-cam.center)@cam.rotation.T
        uv,jac = cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),cam.intrinsic,self.distortion[slot-1])
        local = (uv[:,0]-obs.offset)/obs.pixel_size
        h,w = obs.mask.shape
        x,y = np.rint(local).astype(int).T
        border = cv2.morphologyEx(rendered,cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8))
        valid = (x>0)&(y>0)&(x<w-1)&(y<h-1)&(border[y.clip(0,h-1),x.clip(0,w-1)]>0)
        x,y = x[valid],y[valid]
        grad = obs.gradient[y,x]
        # Linear interpolation around the nearest pixel preserves fractional edge shifts.
        dist = obs.distance[y,x]+np.sum(grad*(local[valid]-np.column_stack((x,y))),axis=1)
        J = image_jacobian(jac[:,3:6].reshape(-1,2,3)[valid],cam,grad,offsets[valid])
        return J,-obs.pixel_size*dist

    def refine_pose(self,prior,observations):
        pose = prior
        best = None
        for _ in range(5):
            renders = {s:self.render(pose,s,obs) for s,obs in observations.items()}
            scores = {s:result[0] for s,result in renders.items()}
            quality = np.mean(list(scores.values()))
            if best is not None and quality<best[0]-.004:
                break
            if best is None or quality>=best[0]:
                best = quality,pose,scores,renders
            parts = [self.boundary_residuals(pose,s,obs,*renders[s][1:]) for s,obs in observations.items()]
            J = np.concatenate([p[0] for p in parts])
            if len(J)<12:
                return None
            sv = np.linalg.svd(J*np.array([20,20,20,1,1,1]),compute_uv=False)
            if sv[-1]<sv[0]/120:
                return None
            step = solve_step(J,np.concatenate([p[1] for p in parts]))
            if np.linalg.norm(step[:3])<.001 and np.linalg.norm(step[3:])<.0001:
                break
            pose = pose_step(pose,step*min(1.,.15/max(np.linalg.norm(step[:3]),1e-9)))
        _,pose,scores,renders = best
        outlines = {}
        for s,(_,image,_) in renders.items():
            curves = cv2.findContours(image,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
            if not curves:
                return None
            obs = observations[s]
            outlines[s] = max(curves,key=cv2.contourArea)[:,0]*obs.pixel_size+obs.offset
        return pose,scores,outlines

    def observe(self,frame,prior,slot):
        uv = self.projected(prior,slot)[0]
        low = np.maximum(0,np.floor(uv.min(0)-60).astype(int))
        high = np.minimum(frame.shape[1::-1],np.ceil(uv.max(0)+60).astype(int))
        if min(high-low)<12:
            return None
        crop = frame[low[1]:high[1],low[0]:high[0]]
        mask = self.foreground(crop,slot)
        count,labels,stats,centers = cv2.connectedComponentsWithStats(mask)
        area = cv2.contourArea(cv2.convexHull(np.float32(uv)))
        options = []
        for k in range(1,count):
            x,y,w,h,n = stats[k]
            if not .25*area<n<1.5*area or x==0 or y==0 or x+w==mask.shape[1] or y+h==mask.shape[0]:
                continue
            dist = np.linalg.norm(centers[k]-(uv.mean(0)-low))/np.sqrt(area)
            options.append((dist+.25*abs(np.log(n/area)),k))
        if not options:
            return None
        k = min(options)[1]
        x,y,w,h,_ = stats[k]
        return Observation(labels[y:y+h,x:x+w]==k,low+[x,y],pixel_size=1)

    def match(self,frames,prior):
        obs = {s:o for s,f in enumerate(frames,1) if f is not None and (o:=self.observe(f,prior,s)) is not None}
        if len(obs)<2:
            return None
        hulls = {s:o.hull for s,o in obs.items()}
        fit = self.fit(prior,hulls)
        if fit is None:
            return None
        # A hand can hide a disproportionate part of one camera's silhouette.
        if len(obs)==3:
            scores = {s:self.render(fit[0],s,o)[0] for s,o in obs.items()}
            weakest = min(scores,key=scores.get)
            if scores[weakest]<.78:
                del obs[weakest]
                del hulls[weakest]
                fit = self.fit(prior,hulls)
                if fit is None:
                    return None
        result = self.refine_pose(fit[0],obs)
        if result is None or min(result[1].values())<.74 or not self.check_cutouts(result[0],obs):
            return None
        return result
