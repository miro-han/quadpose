"""Replay a known synthetic motion through the same two-image LSD tracker as BoxStudio."""
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pose.fusion import EDGES, Pose, visible
from rig.box_motion import TrackingGap
from rig.common import load_json
from rig.live_cuboid import CuboidMotion


ROOT = Path(__file__).resolve().parents[1]


def render(tracker, truth, i, rng):
    camera = tracker.views[i]
    w,h = camera.image_size
    frame = np.full((h,w,3),225,np.uint8)
    pixels = tracker.pixels(truth,i)
    for a,b in EDGES[visible(tracker.box,truth,camera)[2]]:
        ends = (pixels[[a,b]] + rng.normal(0,.55,(2,2))) * 16
        first,second = np.int32(np.round(ends))
        cv2.line(frame,first,second,(45,45,45),2,cv2.LINE_AA,shift=4)
    return frame


def main():
    rig = load_json(ROOT/'outputs/pair_calibration/active.json')['rig']
    tracker = CuboidMotion(rig,None)
    rng = np.random.default_rng(7)
    base = cv2.Rodrigues(np.array([.2,.24,.06]))[0]
    start = np.array([-.02,-.015,.62])
    expected, actual, errors = [], [], []
    first_truth = None
    gap_frame = 22
    for j,t in enumerate(np.linspace(0,1,49)):
        offset = np.array([50*t,14*np.sin(np.pi*t),30*t*t])
        angles = np.deg2rad([12*np.sin(np.pi*t),20*t,-15*t])
        rx,ry,rz = [cv2.Rodrigues(axis*a)[0] for axis,a in zip(np.eye(3),angles)]
        truth = Pose(base@rz@ry@rx,start+offset/1000)
        images = [render(tracker,truth,i,rng) for i in range(2)]
        if j==gap_frame:
            images[1][:] = 225
        clicks = tracker.pixels(truth,0)[[0,4,6,2]] if j==0 else None
        expected.append(offset)
        try:
            _,delta,_ = tracker.measure(*images,initial=clicks,edges_only=True)
        except TrackingGap:
            actual.append([np.nan]*3)
            errors.append(np.nan)
            continue
        if j==gap_frame:
            raise AssertionError('Blank view produced a measurement')
        if first_truth is None:
            first_truth = truth
        gt_rel = first_truth.rotation.T@truth.rotation
        est_rel = tracker.origin.rotation.T@tracker.last.rotation
        errors.append(np.rad2deg(np.arccos(np.clip((np.trace(gt_rel.T@est_rel)-1)/2,-1,1))))
        actual.append(delta)
    actual,expected,errors = map(np.asarray,(actual,expected,errors))
    valid = np.isfinite(errors)
    if not valid.any():
        raise RuntimeError('No stereo poses accepted')
    expected -= expected[np.flatnonzero(valid)[0]].copy()
    pos = np.linalg.norm(actual-expected,axis=1)
    pos_rmse = np.sqrt(np.nanmean(pos**2))
    rot_rmse = np.sqrt(np.nanmean(errors**2))
    out = ROOT/'outputs/edge_virtual_check'
    out.mkdir(parents=True,exist_ok=True)
    fig,axes = plt.subplots(3,1,figsize=(8.5,7),sharex=True,layout='constrained',
                            gridspec_kw={'height_ratios':[2,1,1]})
    for i,col in enumerate(('tab:red','tab:green','tab:blue')):
        axes[0].plot(expected[:,i],color=col,alpha=.6,label='XYZ'[i]+' reference')
        axes[0].plot(actual[:,i],'.',color=col,ms=3)
    axes[0].legend(ncol=3)
    axes[0].set_ylabel('Displacement (mm)')
    axes[0].set_title('Solid lines: programmed motion     Dots: stereo edge estimates')
    for ax,values,label in zip(axes[1:],(pos,errors),('Position error (mm)','Rotation error (deg)')):
        ax.plot(values,'o-',ms=2)
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
    for ax in axes:
        ax.axvspan(gap_frame-.48,gap_frame+.48,color='0.75',alpha=.5)
        ax.grid(alpha=.2)
    axes[-1].set_xlabel('Frame (shading marks a blank second camera)')
    fig.savefig(out/'motion.png',dpi=140)
    plt.close(fig)
    print(f'{valid.sum()}/{len(valid)} accepted, blank frame rejected, '
          f'translation RMSE {pos_rmse:.2f} mm, relative rotation RMSE {rot_rmse:.2f} deg')
    print('Missing frames:', np.flatnonzero(~valid).tolist())


if __name__=='__main__':
    main()
