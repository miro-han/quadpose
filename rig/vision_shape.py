"""Reconstruct a metric visual hull from an unlabelled, calibrated image triplet."""
from dataclasses import dataclass
import hashlib
from itertools import product

import cv2
import numpy as np

from rig.box_motion import TrackingGap
from rig.live_cuboid import calibrated_views


@dataclass
class Region:
    mask: np.ndarray
    offset: np.ndarray
    center: np.ndarray
    span: float
    channel: int
    level: float
    below: bool


def rays_for(camera, segments):
    homogeneous = np.concatenate((segments, np.ones((*segments.shape[:-1], 1))), axis=-1)
    rays = homogeneous @ np.linalg.inv(camera.intrinsic).T @ camera.rotation
    return rays / np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-15)


def components(channel, level, below, minimum):
    mask = np.uint8(channel <= level if below else channel > level)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    for k in range(1,count):
        x,y,w,h,area = stats[k]
        if (area < minimum or min(w,h)<6 or x==0 or y==0 or
                x+w==mask.shape[1] or y+h==mask.shape[0] or area < .12*w*h):
            continue
        yield labels[y:y+h,x:x+w]==k, np.array([x,y]), centers[k], np.hypot(w,h)


def proposals(frame):
    # Search both polarities in luminance and chroma. The same physical region
    # can be fragmented in one channel and separated in another.
    small = cv2.resize(frame, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small,cv2.COLOR_BGR2LAB)
    regions = []
    for ch,plane in enumerate(cv2.split(lab)):
        if np.ptp(plane)<12:
            continue
        level = cv2.threshold(plane,0,255,cv2.THRESH_OTSU)[0]
        for threshold in (level, (level+float(plane.min()))/2, (level+float(plane.max()))/2):
            for below in (True,False):
                for mask,offset,center,span in components(plane,threshold,below,max(35,plane.size*.0007)):
                    if any(np.linalg.norm(center*2-r.center)<span*.055 and abs(span*2/r.span-1)<.12 for r in regions):
                        continue
                    regions.append(Region(mask,offset*2,center*2,span*2,ch,threshold,below))
    # Keep work bounded in textured scenes. Prefer resolved components nearest the optical axis.
    middle = np.array(frame.shape[1::-1])/2
    return sorted(regions,key=lambda r:np.linalg.norm(r.center-middle)/np.linalg.norm(middle)
                  -.3*np.log(r.span/np.linalg.norm(middle)))[:18]


def select_regions(frames, cameras, distortion):
    candidates = [proposals(f) for f in frames]
    rays = []
    for cam, d, regions in zip(cameras, distortion, candidates):
        if not regions:
            raise TrackingGap('세 영상에서 배경과 분리된 물체를 찾는 중입니다.')
        pixels = np.float64([r.center for r in regions])[:,None]
        uv = cv2.undistortPoints(pixels,cam.intrinsic,d,P=cam.intrinsic)[:,0]
        rays.append(rays_for(cam,uv))
    proposals3d = []
    centers = np.array([c.center for c in cameras])
    for ids in product(*(range(len(rs)) for rs in candidates)):
        rs = [candidates[s][i] for s,i in enumerate(ids)]
        v = np.array([rays[s][i] for s,i in enumerate(ids)])
        normal = np.eye(3)-v[:,:,None]*v[:,None,:]
        if np.linalg.cond(normal.sum(0))>500:
            continue
        p = np.linalg.solve(normal.sum(0), np.einsum('sij,sj->i',normal,centers))
        cam_xyz = np.array([c.rotation@(p-c.center) for c in cameras])
        if cam_xyz[:,2].min() <= 0:
            continue
        widths = np.array([r.span*xyz[2]/c.intrinsic[0,0] for r,xyz,c in zip(rs,cam_xyz,cameras)])
        miss = np.linalg.norm(np.cross(p-centers,v),axis=1)/widths
        if miss.max()>.16 or widths.max()>2*widths.min():
            continue
        # Prefer a well-resolved object near the common field of view.
        size = np.mean([r.span/np.hypot(*f.shape[:2]) for r,f in zip(rs,frames)])
        off_axis = np.mean(np.linalg.norm(cam_xyz[:,:2]/cam_xyz[:,2:],axis=1))
        cost = miss.mean()+.12*np.std(np.log(widths))+.16*off_axis-.045*np.log(size)
        proposals3d.append((cost,p,np.median(widths),rs))
    if not proposals3d:
        raise TrackingGap('세 카메라에서 같은 물체를 확인할 수 없습니다.')
    proposals3d.sort(key=lambda item:item[0])
    cost,p,width,regions = proposals3d[0]
    if any(other-cost<.025 and np.linalg.norm(center-p)>width*.6 for other,center,_,_ in proposals3d[1:]):
        raise TrackingGap('여러 물체가 대응됩니다. 측정할 물체 하나를 공통 시야에 놓으세요.')
    return p,width,regions


def refine(frame, region):
    small = cv2.resize(frame,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    plane = cv2.cvtColor(small,cv2.COLOR_BGR2LAB)[:,:,region.channel]
    pos = region.offset//2
    h,w = region.mask.shape
    lo = np.maximum(pos-12,0)
    hi = np.minimum(pos+[w+12,h+12],plane.shape[::-1])
    roi = plane[lo[1]:hi[1],lo[0]:hi[0]]
    gx = cv2.Sobel(roi,cv2.CV_32F,1,0)
    gy = cv2.Sobel(roi,cv2.CV_32F,0,1)
    gradient = np.hypot(gx,gy)
    rough = np.zeros_like(roi,bool)
    x,y = pos-lo
    rough[y:y+h,x:x+w] = region.mask
    fg = np.median(roi[rough])
    best, result = -np.inf, region
    for level in np.linspace(fg,region.level,10)[1:]:
        for mask,offset,center,span in components(roi,level,region.below,rough.sum()*.45):
            x,y = offset
            h,w = mask.shape
            overlap = (mask & rough[y:y+h,x:x+w]).sum()
            iou = overlap/(mask.sum()+rough.sum()-overlap)
            if iou < .55:
                continue
            contours,_ = cv2.findContours(mask.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
            edge = np.concatenate(contours)[:,0]+offset
            strength = gradient[edge[:,1],edge[:,0]]
            score = np.log1p(strength).mean()+.20*iou
            if score > best:
                best = score
                result = Region(mask,(lo+offset)*2,(lo+center)*2,span*2,region.channel,level,region.below)
    return result


def surface(occupied, lower, spacing):
    """One vertex per boundary cell; quads connect cells around sign-changing edges."""
    size = np.array(occupied.shape)-1
    count = np.zeros(size,int)
    offsets = np.zeros((*size,3))
    def values(at):
        return occupied[tuple(slice(a,a+n) for a,n in zip(at,size))]
    for a in np.array(list(product((0,1),repeat=3))):
        for axis in np.flatnonzero(a==0):
            b = a.copy()
            b[axis] = 1
            changed = values(a)!=values(b)
            count += changed
            offsets[changed] += (a+b)/2
    edge = count>0
    indices = np.full(size,-1)
    indices[edge] = np.arange(edge.sum())
    vertices = lower+spacing*(np.argwhere(edge)+offsets[edge]/count[edge,None])
    faces = []
    for axis in range(3):
        coords = np.argwhere(np.diff(occupied,axis=axis))
        j,k = [d for d in range(3) if d!=axis]
        square = np.repeat(coords[:,None,:],4,axis=1)
        square[:,1:3,j] -= 1
        square[:,2:4,k] -= 1
        quads = indices[tuple(square.transpose(2,0,1))]
        reverse = occupied[tuple(coords.T)] != (axis!=1)
        quads[reverse] = quads[reverse,::-1]
        faces.extend(quads)
    return vertices,np.asarray(faces)


def initial_volume(frames, rig):
    """Return occupied grid, grid origin and spacing in metres, object center, and image regions."""
    cameras = calibrated_views(rig)
    distortion = [np.array(d) for d in rig['D']]
    center,span,regions = select_regions(frames,cameras,distortion)
    regions = [refine(f,r) for f,r in zip(frames,regions)]
    spacing = span*1.5/56
    size = np.full(3,56)
    for _ in range(3):
        lower = center-(size-1)*spacing/2
        xyz = lower+np.indices(size).reshape(3,-1).T*spacing
        keep = np.ones(len(xyz),bool)
        for cam,d,r in zip(cameras,distortion,regions):
            local = (xyz[keep]-cam.center)@cam.rotation.T
            if not len(local):
                raise TrackingGap('세 실루엣의 교집합이 비어 있습니다.')
            uv = np.concatenate([cv2.projectPoints(chunk,np.zeros(3),np.zeros(3),cam.intrinsic,d)[0][:,0]
                                 for chunk in np.array_split(local,max(1,(len(local)+16383)//16384))])
            x,y = np.rint((uv-r.offset)/2).astype(int).T
            h,w = r.mask.shape
            keep[keep] = (local[:,2]>0)&(x>=0)&(x<w)&(y>=0)&(y<h)&r.mask[y.clip(0,h-1),x.clip(0,w-1)]
        volume = keep.reshape(size)
        clipped = np.array([np.take(volume,[0,-1],axis=i).any() for i in range(3)])
        if keep.sum()<40:
            raise TrackingGap('복원에 필요한 실루엣 공통 부피가 부족합니다.')
        if not clipped.any():
            break
        size[clipped] += 40
    else:
        raise TrackingGap('현재 카메라 시차로 물체의 깊이 범위를 확정하기 어렵습니다.')
    origin = xyz[keep].mean(0)
    return volume, lower, spacing, origin, regions


def reconstruct(frames, rig):
    volume, lower, spacing, origin, regions = initial_volume(frames,rig)
    vertices,faces = surface(volume,lower,spacing)
    local = np.round((vertices-origin)*1000,2)
    digest = hashlib.sha256(local.tobytes()+faces.tobytes()+origin.tobytes()).hexdigest()[:16]
    shape = dict(id='vision-'+digest,label='영상 복원 물체',calibration_id=rig['calibration_id'],
                 reference_center_mm=(origin*1000).tolist(), vertices_mm=local.tolist(),faces=faces.tolist(),
                 voxel_mm=spacing*1000, volume_mm3=float(volume.sum()*(spacing*1000)**3))
    return shape, regions
