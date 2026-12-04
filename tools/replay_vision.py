"""Replay calibrated RGB footage with a reconstructed shape or the supplied CAD model."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from rig.box_motion import TrackingGap
from rig.common import load_json, write_json
from rig.live_cuboid import table_heading
from rig.vision_motion import VisionMotion
from rig.take_coordinates import QUAT_FIELDS, camera_quaternion
from capture.replay import timestamps
from tools.motion_results import FIELDS, save


def replay(take, initialize=VisionMotion, variant='vision'):
    setup, session = load_json(take/'calibration.json'), load_json(take/'session.json')
    rig = setup['rig']
    if session['status'] != 'completed' or any(session['cameras'][str(s)]['device']['path'] != rig['devices'][s-1]
            or session['cameras'][str(s)]['actual']['size_px'] != rig['size'] for s in (1,2,3)):
        raise ValueError('A completed take with matching calibrated cameras is required')
    tracker = None
    times = [timestamps(take,s) for s in (1,2,3)]
    fields = (*FIELDS,'camera3_frame',*QUAT_FIELDS,'used_camera_mask','pose_source')
    rows = np.full((len(times[0]),len(fields)),np.nan)
    rows[:,0] = (times[0]-session['start_monotonic_ns'])*1e-9
    last_used = [-1]*3
    with ExitStack() as stack:
        caps = [cv2.VideoCapture(str(take/f'camera_{s}.avi')) for s in (1,2,3)]
        for cap in caps:
            stack.callback(cap.release)
        for i, stamp in enumerate(times[0]):
            indices = [i]
            for ts in times[1:]:
                after = int(ts.searchsorted(stamp))
                indices.append(min((k for k in (after-1,after) if 0<=k<len(ts)),key=lambda k:abs(ts[k]-stamp)))
            candidates = [(s,idx) for s,idx in enumerate(indices) if idx>last_used[s]
                          and abs(times[s][idx]-stamp)<=40_000_000]
            if candidates and np.ptp([times[s][idx] for s,idx in candidates])>40_000_000:
                candidates.remove(max(candidates,key=lambda item:abs(times[item[0]][item[1]]-stamp)))
            rows[i,1] = i
            if len(candidates)<2:
                continue
            frames, stamps = [None]*3, {}
            for s,idx in candidates:
                if int(caps[s].get(cv2.CAP_PROP_POS_FRAMES))!=idx:
                    caps[s].set(cv2.CAP_PROP_POS_FRAMES,idx)
                ok, frames[s] = caps[s].read()
                if not ok:
                    raise OSError(f'Cannot read camera {s+1} frame {idx}')
                stamps[s+1] = times[s][idx]
                rows[i,fields.index(f'camera{s+1}_frame')] = idx
                last_used[s] = idx
            if tracker is None:
                if len(stamps)!=3:
                    continue
                try:
                    tracker = initialize(rig, frames)
                except TrackingGap:
                    continue
                reference_frames = {str(s+1):idx for s,idx in candidates}
            try:
                _,delta,angles = tracker.measure(frames,stamps)
            except TrackingGap:
                continue
            pose = tracker.last
            rows[i,3:len(FIELDS)] = [*delta,*angles,table_heading(tracker.origin.rotation,pose.rotation),
                                      *(pose.translation*1000)]
            rows[i,-6:] = [*camera_quaternion(pose.rotation),sum(1<<(s-1) for s in tracker.used_slots),1]
    if tracker is None or tracker.origin is None:
        raise ValueError('No verified specimen pose in the recording')
    folder = take/variant
    write_json(folder/'scene_shape.json',tracker.shape)
    calibration = dict(meta=setup['meta'],rig=rig,scene_shape_id=tracker.shape['id'],
                       pose_reference=dict(rotation=tracker.origin.rotation.tolist(),delta=[0.,0.,0.]))
    frame_key = 'registration_frames' if tracker.shape.get('source')=='STEP' else 'reconstruction_frames'
    calibration[frame_key] = reference_frames
    write_json(folder/'calibration.json',calibration)
    error = save(folder,rows,(session['stop_monotonic_ns']-session['start_monotonic_ns'])/1e9,fields=fields)
    if error:
        raise RuntimeError(error)
    return int(np.isfinite(rows[:,3]).sum()),len(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('take',type=Path)
    parser.add_argument('--model', choices=('vision','cad'), default='vision')
    args = parser.parse_args()
    if args.model == 'cad':
        from rig.cad_motion import CadMotion
        print('Measured / total:', replay(args.take, CadMotion, 'cad'))
    else:
        print('Measured / total:', replay(args.take))
