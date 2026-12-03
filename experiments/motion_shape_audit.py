"""Offline timing and moving-silhouette controls for a frozen Studio vision take."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from pose.fusion import Pose, skew
from rig.box_motion import TrackingGap
from rig.common import load_json, write_json
from rig.live_cuboid import calibrated_views
from rig.take_coordinates import QUAT_FIELDS, read_table
from rig.vision_motion import NORMALS, SilhouetteMotion, VisionMotion
from rig.vision_shape import initial_volume, surface
from tools.motion_results import timestamps


def frames(stack,take):
    readers = []
    for slot in (1,2,3):
        cap = cv2.VideoCapture(str(take/f'camera_{slot}.avi'))
        stack.callback(cap.release)
        readers.append(cap)
    return readers


def read(cap,index):
    if int(cap.get(cv2.CAP_PROP_POS_FRAMES))!=index:
        cap.set(cv2.CAP_PROP_POS_FRAMES,index)
    ok,image = cap.read()
    if not ok:
        raise ValueError(f'Cannot decode frame {index}')
    return image


def stats(values):
    a = np.asarray(values)
    if not a.size:
        return dict(n=0)
    return dict(n=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)))


def mesh_volume(vertices,faces):
    triangles = np.array(vertices)[[[f[0],f[i],f[i+1]] for f in faces for i in range(1,len(f)-1)]]
    a,b,c = triangles.transpose(1,0,2)
    return float(abs(np.einsum('ij,ij->i',a,np.cross(b,c)).sum()/6))


def project(tracker,points,pose,s):
    cam = tracker.cameras[s-1]
    xyz = (points@pose.rotation.T+pose.translation-cam.center)@cam.rotation.T
    return cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),cam.intrinsic,tracker.distortion[s-1])[0][:,0]


def compare_static_masks(regions,labels,shape):
    results = []
    automatic, manual = [], []
    for s,region in enumerate(regions,1):
        ref = np.zeros(shape[:2],np.uint8)
        cv2.fillPoly(ref,[np.int32(labels[str(s)]['outline'])],1)
        seg = np.zeros_like(ref)
        x,y = region.offset
        mask = np.repeat(np.repeat(region.mask,2,axis=0),2,axis=1).astype('uint8')
        h,w = mask.shape
        seg[y:y+h,x:x+w] = mask
        ext,_ = cv2.findContours(seg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        seg.fill(0)
        cv2.drawContours(seg,ext,-1,1,-1)
        automatic.append(seg)
        manual.append(ref)
        def border(m):
            return m-cv2.erode(m,np.ones((3,3),'uint8'))
        a,b = border(ref),border(seg)
        dist = np.r_[cv2.distanceTransform(1-a,cv2.DIST_L2,5)[b>0],
                     cv2.distanceTransform(1-b,cv2.DIST_L2,5)[a>0]]
        results.append(dict(iou=float((ref&seg).sum()/(ref|seg).sum()),border_px=stats(dist)))
    return results, automatic, manual


def outer_volume(masks,rig,grid_shape,lower,spacing):
    """Score two sets of filled external contours on exactly the same metric grid."""
    xyz = lower + np.indices(grid_shape).reshape(3,-1).T * spacing
    keep = np.ones(len(xyz),bool)
    for mask,cam,d in zip(masks,calibrated_views(rig),rig['D']):
        camera_xyz = (xyz[keep]-cam.center) @ cam.rotation.T
        uv = cv2.projectPoints(camera_xyz,np.zeros(3),np.zeros(3),cam.intrinsic,np.array(d))[0][:,0]
        x,y = np.rint(uv).astype(int).T
        h,w = mask.shape
        keep[keep] = ((camera_xyz[:,2]>0) & (x>=0) & (x<w) & (y>=0) & (y<h)
                      & (mask[y.clip(0,h-1),x.clip(0,w-1)]>0))
    volume = keep.reshape(grid_shape)
    if any(np.take(volume,[0,-1],axis=i).any() for i in range(3)):
        raise ValueError('External outline control clipped by the test grid')
    v,f = surface(volume,lower,spacing)
    return mesh_volume(v*1000,f)


def static_control(take,annotation):
    rig = load_json(take/'calibration.json')['rig']
    labels = load_json(annotation)
    if labels['take']!=take.name:
        raise ValueError('Reference outlines belong to a different recording')
    ts = [timestamps(take,s) for s in (1,2,3)]
    start = load_json(take/'session.json')['start_monotonic_ns']
    rows = []
    with ExitStack() as stack:
        caps = frames(stack,take)
        for sec in (.4,1.,1.6,2.2,2.8,3.4):
            ids = [np.argmin(abs(t-start-sec*1e9)) for t in ts]
            raw = [read(cap,int(i)) for cap,i in zip(caps,ids)]
            vol,lower,step,_,regions = initial_volume(raw,rig)
            v,f = surface(vol,lower,step)
            metrics,automatic,manual = compare_static_masks(regions,labels,raw[0].shape)
            rows.append(dict(t=sec, volume_mm3=mesh_volume(v*1000,f),
                             span_ms=float(np.ptp([t[i] for t,i in zip(ts,ids)])/1e6),
                             cameras=metrics,outer_auto_mm3=outer_volume(automatic,rig,vol.shape,lower,step),
                             outer_manual_mm3=outer_volume(manual,rig,vol.shape,lower,step)))
    return rows


def iou(a,b):
    a,b = [cv2.convexHull(np.float32(h)).reshape(-1,2) for h in (a,b)]
    area = cv2.intersectConvexConvex(a,b)[0]
    return area/max(1.,cv2.contourArea(a)+cv2.contourArea(b)-area)


def support_error(a,b):
    return float(np.mean(abs((a@NORMALS.T).max(0)-(b@NORMALS.T).max(0))))


def ideal_views(tracker):
    """Known synthetic sphere, analytic silhouette cones, exact poses, no rasterized edges or STEP."""
    radius = .04
    spacing = radius/32
    coords = np.arange(-80,81)*spacing
    centers = np.array([c.center-tracker.start.translation for c in tracker.cameras])
    counts = np.zeros(3,int)
    touches_boundary = False
    viewpoints = [centers @ cv2.Rodrigues(np.deg2rad(np.float64(deg)))[0]
                  for deg in ([0,0,0],[0,45,0],[45,0,0])]
    y,z = np.meshgrid(coords,coords,indexing='ij')
    for x in coords:
        xyz = np.column_stack((np.full(y.size,x), y.ravel(),z.ravel()))
        counts[0] += (np.square(xyz).sum(1)<=radius**2).sum()
        kept = np.ones(len(xyz),bool)
        for k,group in enumerate(viewpoints):
            for eye in group:
                rays = xyz-eye
                hits = np.square(np.cross(rays,eye)).sum(1)<=radius**2*np.square(rays).sum(1)
                kept &= hits & ((rays@(-eye))>0)
            if k==0:
                counts[1] += kept.sum()
                faces = kept.reshape(y.shape)
                touches_boundary |= ((abs(x)==coords[-1] and kept.any()) or
                                     faces[[0,-1],:].any() or faces[:,[0,-1]].any())
        counts[2] += kept.sum()
    if touches_boundary:
        raise ValueError('Synthetic control clipped by its test grid')
    return dict(radius_mm=radius*1000,grid_mm=spacing*1000,
                three_view_error_pct=float(100*(counts[1]/counts[0]-1)),
                nine_view_error_pct=float(100*(counts[2]/counts[0]-1)))


def background_colors(image,hull):
    """Learn only from the narrow ring *outside* the object at initialization."""
    mask = np.zeros(image.shape[:2],np.uint8)
    cv2.fillConvexPoly(mask,np.int32(hull),1)
    outer = cv2.dilate(mask,np.ones((33,33),np.uint8))
    inner = cv2.dilate(mask,np.ones((9,9),np.uint8))
    ring = cv2.cvtColor(image,cv2.COLOR_BGR2LAB)[outer>inner].astype(int)
    bins,n = np.unique(ring//8,axis=0,return_counts=True)
    return 8*bins[n>=.02*n.sum()]+4


def background_votes(image,pixels,palette,tracker,s):
    # Pixels unlike the initial surroundings (including many hand pixels) are unknown.
    lo = np.maximum(np.floor(pixels.min(0)).astype(int)-7,0)
    hi = np.minimum(np.ceil(pixels.max(0)).astype(int)+8,image.shape[1::-1])
    if not len(palette) or np.any(lo>=hi):
        return np.zeros(len(pixels),bool)
    crop = image[lo[1]:hi[1],lo[0]:hi[0]]
    lab = cv2.cvtColor(crop,cv2.COLOR_BGR2LAB).astype(np.int32)
    bg = np.zeros(crop.shape[:2],bool)
    for color in palette:
        bg |= ((lab-color)**2).sum(2)<12**2
    bg &= tracker.foreground(crop,s)==0
    safe = cv2.erode(np.uint8(bg),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)),
                     borderType=cv2.BORDER_CONSTANT,borderValue=0)
    x,y = (np.rint(pixels).astype(int)-lo).T
    h,w = safe.shape
    return (x>=0)&(y>=0)&(x<w)&(y<h)&(safe[y.clip(0,h-1),x.clip(0,w-1)]>0)


def disputed_voxels(votes,background_count,naive):
    # The strict control needs disagreement from two cameras, recurring in one.
    strict = ((votes>0).sum(1)>=2) & (votes.max(1)>=2)
    return {'strict':strict, 'background':background_count>=2, 'naive':naive}


def candidate_shape(base,grid,lower,step,origin,cut):
    occupied = grid.copy()
    occupied[grid] = ~cut
    vertices,faces = surface(occupied,lower,step)
    local = np.round((vertices-origin)*1000,2)
    digest = sha256(local.tobytes()+faces.tobytes()).hexdigest()[:16]
    return dict(base,id='audit-'+digest,vertices_mm=local.tolist(),faces=faces.tolist(),
                volume_mm3=float(occupied.sum()*(step*1000)**3))


def recorded_pose(row):
    q = np.array([row[key] for key in QUAT_FIELDS])
    center = np.array([row[f'center_{axis}_mm'] for axis in 'xyz'])
    if not (np.isfinite(q).all() and np.isfinite(center).all()):
        return None
    q /= np.linalg.norm(q)
    cross = skew(q[1:])
    rotation = np.eye(3) + 2*(q[0]*cross + cross@cross)
    return Pose(rotation,center*.001)


def angle_from_nearest(rotation,previous):
    return min(np.rad2deg(np.linalg.norm(cv2.Rodrigues(rotation @ r.T)[0])) for r in previous)


def paired_shift(tracker,cap,pose,hulls,index,times):
    """Keep the prior and CAM 01 fixed. Predict the unshifted CAM 03 outline."""
    errors, intervals, speeds = [], [], []
    for shift in (-1,0,1):
        hull = hulls[2] if not shift else tracker.observed_outline(read(cap,index+shift),pose,2)
        fit = None if hull is None else tracker.fit(pose,{1:hulls[1],2:hull})
        if fit is None:
            return None
        errors.append(support_error(tracker.projected(fit[0],3)[0],hulls[3]))
        if shift:
            dt = abs(int(times[index+shift]-times[index]))/1e9
            intervals.append(dt)
            speeds.append(support_error(hull,hulls[2])/dt)
    return dict(errors_px=errors,mean_shift_ms=float(np.mean(intervals)*1000),
                cam2_outline_speed_px_s=float(np.mean(speeds)))


def future_tracking(take,table,times,tracker,rig,shapes,split):
    """Clone one measured pose at the split and run each frozen shape on future RGB."""
    trackers = {}
    measured = {name:[] for name in shapes}
    with ExitStack() as stack:
        caps = frames(stack,take)
        for row in table:
            t = float(row['time_s'])
            stamps = {}
            raw = [None]*3
            for s in (1,2,3):
                idx = row[f'camera{s}_frame']
                if np.isfinite(idx):
                    idx = int(idx)
                    raw[s-1] = read(caps[s-1],idx)
                    stamps[s] = int(times[s-1][idx])
            if len(stamps)<2:
                continue
            if t<=split:
                try:
                    tracker.measure(raw,stamps)
                except TrackingGap:
                    pass
                continue
            if not trackers:
                if tracker.last is None:
                    raise ValueError('No pose to initialize the chronological control')
                for name,shape in shapes.items():
                    model = SilhouetteMotion(rig,shape)
                    model.foreground = tracker.foreground
                    model.origin,model.rotation_origin = tracker.origin,tracker.rotation_origin
                    model.last,model.last_stamp = tracker.last,tracker.last_stamp
                    trackers[name] = model
            for name,model in trackers.items():
                try:
                    model.measure(raw,stamps)
                    measured[name].append(t)
                except TrackingGap:
                    pass
    return dict(split_s=split,times_s=table['time_s'][table['time_s']>split].tolist(),measured_s=measured)


def audit(take,output):
    folder = take/'vision'
    setup = load_json(folder/'calibration.json')
    table = read_table(folder)
    times = [timestamps(take,i) for i in (1,2,3)]
    base = load_json(folder/'scene_shape.json')
    fixed = np.array(base['vertices_mm'])*.001
    tests,updates,shift_tests,bundles = [],[],[],[]
    with ExitStack() as stack:
        caps = frames(stack,take)
        initial = [read(cap,setup['reconstruction_frames'][str(i)]) for i,cap in enumerate(caps,1)]
        tracker = VisionMotion(setup['rig'],initial)
        if tracker.shape['id']!=base['id']:
            raise ValueError('Frozen recording and reconstructed reference differ')
        grid,lower,step,origin,_ = initial_volume(initial,setup['rig'])
        points = lower+np.argwhere(grid)*step-origin
        votes = np.zeros((len(points),3),int)
        accepted_rotations = [np.eye(3)]
        palette = {s:background_colors(im,cv2.convexHull(np.float32(tracker.projected(tracker.start,s)[0])))
                   for s,im in enumerate(initial,1)}
        bg_count = np.zeros(len(points),int)
        naive = np.zeros(len(points),bool)
        bg_rotations = [np.eye(3)]
        bg_updates = []
        split = 10.85  # End of the central update window. All subsequent RGB is unseen.
        prefix_shapes = {}
        ideal = ideal_views(tracker)
        for row in table:
            t = float(row['time_s'])
            if t>split and not prefix_shapes:
                prefix_shapes['fixed'] = base
                for name,cut in disputed_voxels(votes,bg_count,naive).items():
                    prefix_shapes[name] = candidate_shape(base,grid,lower,step,origin,cut)
            ids = [row[f'camera{s}_frame'] for s in (1,2,3)]
            ids = {i:int(k) for i,k in enumerate(ids,1) if np.isfinite(k)}
            if len(ids)<2:
                continue
            span_ms = float(np.ptp([times[s-1][k] for s,k in ids.items()])/1e6)
            pose = recorded_pose(row)
            if len(ids)==3:
                bundles.append(dict(t=t,span_ms=span_ms,valid=pose is not None))
            if pose is None:
                continue
            images = {s:read(caps[s-1],k) for s,k in ids.items()}
            hulls = {s:h for s,im in images.items() if (h:=tracker.observed_outline(im,pose,s)) is not None}
            training = 4<=t<17 and not int(t)%2 and .15<t%1<.85
            used = [s for s,h in hulls.items() if int(row['used_camera_mask'])&(1<<(s-1)) and
                    iou(tracker.projected(pose,s)[0],h)>=.84]
            if training and len(used)>=2:
                span = np.ptp([times[s-1][ids[s]] for s in used])*1e-6
                difference = angle_from_nearest(pose.rotation,bg_rotations)
                new_angle = (span<=25 and difference>=5 and (not bg_updates or t-bg_updates[-1]>.2))
                per_frame = np.zeros(len(points),bool)
                for s in used:
                    uv = project(tracker,points,pose,s)
                    # Unguarded silhouette intersection is a deliberate negative control.
                    naive |= (uv@NORMALS.T-(hulls[s]@NORMALS.T).max(0)).max(1)>0
                    if new_angle:
                        per_frame |= background_votes(images[s],uv,palette[s],tracker,s)
                if new_angle:
                    bg_count += per_frame
                    bg_rotations.append(pose.rotation)
                    bg_updates.append(t)
            if len(hulls)!=3:
                continue

            if 0<ids[2]<len(times[1])-1:
                result = paired_shift(tracker,caps[1],pose,hulls,ids[2],times[1])
                if result is not None:
                    shift_tests.append(dict(result,t=t,span_ms=span_ms))

            # Alternate time blocks and leave a buffer at each boundary. The return
            # to rest and all odd-numbered seconds are reserved for scoring.
            if .15<t%1<.85 and (int(t)%2 or t>=17):
                tests.append((t,pose,hulls))
            if not training or span_ms>25 or row['used_camera_mask']!=7:
                continue
            degrees = angle_from_nearest(pose.rotation,accepted_rotations)
            if degrees<5 or min(iou(tracker.projected(pose,s)[0],h) for s,h in hulls.items())<.85:
                continue
            for s,h in hulls.items():
                # Background beyond a 5-pixel guard band is negative evidence;
                # the hull interior and unseen recesses contribute no free-space vote.
                uv = project(tracker,points,pose,s)
                outside = (uv@NORMALS.T-(h@NORMALS.T).max(0)).max(1)>5
                votes[:,s-1] += outside
            accepted_rotations.append(pose.rotation)
            updates.append(dict(t=t,span_ms=span_ms,novelty_deg=float(degrees)))
        models = {'fixed':fixed}
        cuts = disputed_voxels(votes,bg_count,naive)
        for name,cut in cuts.items():
            result_shape = candidate_shape(base,grid,lower,step,origin,cut)
            models[name] = np.array(result_shape['vertices_mm'])*.001
            write_json(output/(name+'_shape.json'),result_shape)
        held = []
        for t,pose,hulls in tests:
            for s,h in hulls.items():
                entry = dict(t=t,slot=s)
                for name,xyz in models.items():
                    uv = project(tracker,xyz,pose,s)
                    entry[name] = dict(px=support_error(uv,h),iou=iou(uv,h))
                held.append(entry)
    future = future_tracking(take,table,times,tracker,setup['rig'],prefix_shapes,split)
    return dict(baseline_id=base['id'],updates=updates,background_updates=bg_updates,heldout=held,ideal=ideal,
                future_tracking=future,
                cuts={name:int(cut.sum()) for name,cut in cuts.items()},
                original_voxels=len(naive),frame_shift=shift_tests,bundles=bundles,
                median_frame_interval_ms=[float(np.median(np.diff(ts))/1e6) for ts in times])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('take',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--static-take',type=Path)
    parser.add_argument('--outlines',type=Path)
    args = parser.parse_args()
    if bool(args.static_take) != bool(args.outlines):
        parser.error('--static-take and --outlines must be supplied together')
    report = audit(args.take,args.output)
    if args.static_take and args.outlines:
        report['static'] = static_control(args.static_take,args.outlines)
    write_json(args.output/'audit.json',report)
    print('updates',len(report['updates']),'held-out camera frames',len(report['heldout']),
          'removed voxels',report['cuts'],'of', report['original_voxels'])
