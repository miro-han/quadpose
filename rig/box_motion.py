"""Estimate the centre of the team's 100 x 100 x 50 mm box in camera 1."""
import cv2
import numpy as np

from rig.box_pair import BOX_M

FACE = np.array([[-1,-1,0], [1,-1,0], [1,1,0], [-1,1,0]], np.float64) * BOX_M / 2


class TrackingGap(ValueError):
    """No reliable measurement for this frame; retain the last accepted reference."""


def face_features(gray, polygon):
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, polygon.round().astype(np.int32), 255)
    mask = cv2.erode(mask, np.ones((7,7),np.uint8))
    extra = cv2.goodFeaturesToTrack(gray, 48, .018, 7, mask=mask)
    return polygon if extra is None else np.vstack((polygon,extra.reshape(-1,2)))


def distributed_fit(source, target, polygon):
    if len(source)<3:
        return None
    affine, inliers = cv2.estimateAffinePartial2D(source,target,method=cv2.RANSAC,
                                                  ransacReprojThreshold=2.5)
    if affine is None:
        return None
    supported = source[inliers.ravel().astype(bool)]
    if (len(supported)<3 or len(supported)<len(source)*.55 or
            cv2.contourArea(cv2.convexHull(supported))<.14*cv2.contourArea(polygon)):
        return None
    scale = np.linalg.norm(affine[:,0])
    if not .65<scale<1.55:
        return None
    return cv2.transform(polygon[None],affine)[0]


def patch_matches(reference, gray, polygon):
    """Look for unambiguous local corner patches when flow lost the motion."""
    h,w = gray.shape
    side = np.sqrt(cv2.contourArea(polygon))
    radius = int(np.clip(side*.08,6,15))
    search = int(np.clip(side*.7,28,150))
    before, after = [], []
    for point in polygon:
        x,y = np.rint(point).astype(int)
        if min(x,y,w-1-x,h-1-y)<radius:
            continue
        patch = reference[y-radius:y+radius+1,x-radius:x+radius+1]
        if patch.std()<8:
            continue
        x0,y0 = max(0,x-radius-search),max(0,y-radius-search)
        region = gray[y0:min(h,y+radius+search+1),x0:min(w,x+radius+search+1)]
        scores = cv2.matchTemplate(region,patch,cv2.TM_CCOEFF_NORMED)
        _,best,_,(u,v) = cv2.minMaxLoc(scores)
        if best<.82:
            continue
        scores[max(0,v-radius):v+radius+1,max(0,u-radius):u+radius+1] = -1
        if best-scores.max()<.06:
            continue
        before.append(point)
        after.append(point+[x0+u+radius-x,y0+v+radius-y])
    return np.float32(before),np.float32(after)


def track_face(reference, gray, polygon, features, cameras):
    start = features.reshape(-1,1,2)
    opts = dict(winSize=(25,25),maxLevel=3)
    moved,ok,error = cv2.calcOpticalFlowPyrLK(reference,gray,start,None,**opts)
    if moved is not None:
        back,ok_back,_ = cv2.calcOpticalFlowPyrLK(gray,reference,moved,None,**opts)
        if back is not None:
            valid = ((ok.ravel()!=0) & (ok_back.ravel()!=0) & (error.ravel()<35) &
                     (np.linalg.norm((back-start).reshape(-1,2),axis=1)<1.5))
            target = moved.reshape(-1,2)
            fit = distributed_fit(features[valid],target[valid],polygon)
            candidates = []
            if valid[:4].all():
                candidates.append(target[:4])
            if fit is not None:
                candidates.append(fit)
            for candidate in candidates:
                try:
                    pose_from_face(candidate,*cameras)
                    return candidate
                except ValueError:
                    continue
    before,after = patch_matches(reference,gray,polygon)
    fit = distributed_fit(before,after,polygon)
    if fit is None:
        raise TrackingGap('같은 면의 특징점을 찾는 중')
    return fit


def project(points, rotation, translation, k, d):
    return cv2.projectPoints(points, cv2.Rodrigues(rotation)[0], translation, k, d)[0].reshape(-1, 2)


def pose_from_face(points, k, d):
    polygon = np.float32(points).reshape(4, 2)
    if not cv2.isContourConvex(polygon) or cv2.contourArea(polygon) < 120:
        raise ValueError('100×100 mm 면의 네 꼭짓점을 테두리를 따라 차례로 선택하세요.')
    ok, rv, tv, errors = cv2.solvePnPGeneric(FACE, polygon, k, d, flags=cv2.SOLVEPNP_IPPE)
    if not ok or not np.isfinite(errors[0]).all() or errors[0].item() > 3:
        raise ValueError('정사각형 면과 영상 교점이 맞지 않습니다. 꼭짓점을 다시 지정하세요.')
    rotation, translation = cv2.Rodrigues(rv[0])[0], tv[0].ravel()
    if ((FACE @ rotation.T + translation)[:,2] <= 0).any():
        raise ValueError('상자 깊이를 확인할 수 없습니다.')
    return rotation, translation


def stereo_face(gray, points, rotation, translation, rig, cameras):
    """Corroborate four projected corners with image features and a rigid metric fit."""
    r, t = np.asarray(rig['R']), np.asarray(rig['t'])
    k1,d1,k2,d2 = cameras
    expected = project(FACE, r @ rotation, r @ translation+t, k2,d2)
    corners = []
    for x,y in expected.round().astype(int):
        radius = 9
        if not (radius <= x < gray.shape[1]-radius and radius <= y < gray.shape[0]-radius):
            return None
        crop = gray[y-radius:y+radius+1, x-radius:x+radius+1]
        features = cv2.goodFeaturesToTrack(crop, 2, .12, 4)
        if features is None:
            return None
        offsets = features.reshape(-1,2) - radius
        order = np.argsort(np.linalg.norm(offsets, axis=1))
        nearest = offsets[order[0]]
        if np.linalg.norm(nearest)>6 or (len(order)>1 and
                np.linalg.norm(offsets[order[1]])-np.linalg.norm(nearest)<2):
            return None
        corners.append([x,y]+nearest)
    def rays(p,k,d):
        return cv2.undistortPoints(np.float64(p).reshape(-1,1,2),k,d).reshape(-1,2).T
    hom = cv2.triangulatePoints(np.eye(3,4),np.column_stack((r,t)),
                                rays(points,k1,d1),rays(corners,k2,d2))
    if np.min(np.abs(hom[3])) < 1e-8:
        return None
    world = (hom[:3]/hom[3]).T
    center = world.mean(0)
    u,_,vt = np.linalg.svd(FACE.T @ (world-center))
    sign = np.linalg.det(vt.T @ u.T)
    fitted = vt.T @ np.diag([1,1,sign]) @ u.T
    model = FACE @ fitted.T + center
    if (np.any(model[:,2]<=0) or np.any((model@r.T+t)[:,2]<=0)
            or np.max(np.linalg.norm(model-world,axis=1))>.005):
        return None
    for observed, prediction in [(points,project(FACE,fitted,center,k1,d1)),
                                 (corners,project(FACE,r@fitted,r@center+t,k2,d2))]:
        if np.max(np.linalg.norm(observed-prediction,axis=1))>3:
            return None
    return fitted, center, np.float32(corners)


class BoxMotion:
    def __init__(self, rig, segmenter):
        self.rig, self.segmenter = rig, segmenter
        self.cameras = [np.asarray(rig[name][i],np.float64) for i in (0,1) for name in ('K','D')]
        self.gray = self.pixels = self.origin = None
        self.features = None

    def measure(self, frame, second=None, initial=None):
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        if initial is not None:
            pixels = np.float32(initial).reshape(4,2)
            pose_from_face(pixels,*self.cameras[:2])
            x,y,w,h = cv2.boundingRect(pixels)
            pad = max(4,round(.1*max(w,h)))
            box = [max(0,x-pad),max(0,y-pad),min(gray.shape[1]-1,x+w+pad),min(gray.shape[0]-1,y+h+pad)]
            mask = self.segmenter.segment(frame,box)
            inside = np.zeros_like(gray)
            cv2.fillConvexPoly(inside, pixels.astype(np.int32),1)
            if np.mean(mask[inside!=0] != 0)<.65:
                raise ValueError('선택한 면과 SAM 2 영역이 맞지 않습니다. 네 꼭짓점을 다시 선택하세요.')
        else:
            if self.gray is None:
                raise ValueError('상자 면을 먼저 선택하세요.')
            pixels = track_face(self.gray,gray,self.pixels,self.features,self.cameras[:2])
        if (pixels.min(axis=0)<0).any() or (pixels.max(axis=0)>=[gray.shape[1],gray.shape[0]]).any():
            raise TrackingGap('선택한 면이 화면 밖으로 나갔습니다.')
        try:
            r,t = pose_from_face(pixels,*self.cameras[:2])
        except ValueError as exc:
            if initial is not None:
                raise
            raise TrackingGap('면의 기하를 다시 확인하는 중') from exc
        corroborated = None
        if second is not None:
            corroborated = stereo_face(cv2.cvtColor(second,cv2.COLOR_BGR2GRAY), pixels,r,t,self.rig,self.cameras)
        target = None
        if corroborated is not None:
            r,t,target = corroborated
        normal = r[:,2]
        center = t + normal * np.sign(np.dot(t,normal)) * BOX_M[2]/2
        if self.origin is None:
            self.origin = center.copy()
        self.features = face_features(gray,pixels)
        self.gray, self.pixels = gray, pixels
        return pixels, target, (center-self.origin)*1000
