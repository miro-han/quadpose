"""Verified Track B physical keypoint recovery for Studio's STEP CadMotion tracker.

Preserves stock CadMotion (including its 32-deg local gate) on all normal frames.
Only when stock CadMotion raises TrackingGap does this subclass invoke the trained
ResNet-18 physical keypoint detector + multi-view RANSAC PnP + independent CAD
silhouette IoU verification to bridge occlusions or re-acquire after large rotations.
"""
from functools import lru_cache
import logging
from pathlib import Path

import cv2
import numpy as np

from rig.box_motion import TrackingGap
from rig.cad_motion import CadMotion
from rig.rotation_angles import camera1_motion_rpy

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINTS = (
    Path(__file__).resolve().parents[1] / 'models' / 'cad_keypoints_resnet18.pt',
    Path(__file__).resolve().parents[1] / 'outputs' / 'track_b' / 'resnet18_kp.pt',
)


def default_checkpoint():
    for path in DEFAULT_CHECKPOINTS:
        if path.is_file():
            return path
    return None


@lru_cache(maxsize=2)
def _load_model_cached(checkpoint_str):
    import torch
    from learning.detector import ResNetKeypointDetector

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(checkpoint_str, map_location=device, weights_only=True)
    state_dict = {
        k: (v.float() if v.is_floating_point() else v)
        for k, v in ckpt['state_dict'].items()
    }
    model = ResNetKeypointDetector(num_keypoints=ckpt['num_keypoints'], pretrained=False).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, device


class KeypointCadMotion(CadMotion):
    """CadMotion with verified Track B physical keypoint fallback for Studio live & replay."""
    def __init__(self, rig, frames, *, checkpoint=None):
        ckpt = Path(checkpoint) if checkpoint is not None else default_checkpoint()
        if ckpt is None or not ckpt.is_file():
            raise KeypointLoadError('Track B keypoint checkpoint not found.')
        try:
            from learning.keypoints import load_cad_geometry, select_identifiable_keypoints
            self._kp_model, self._kp_device = _load_model_cached(str(ckpt.resolve()))
            geom = load_cad_geometry()
            indices = select_identifiable_keypoints(geom, min_dist_mm=12.0, max_k=20)
            self._kp_xyz = geom['corner_xyz'][indices]
        except Exception as exc:
            raise KeypointLoadError(f'{type(exc).__name__}: {exc}') from exc
        super().__init__(rig, frames)
        self.keypoint_rescues = 0

    def _roi_bbox_from_prior(self, frame, prior, slot):
        try:
            uv = self.projected(prior, slot)[0]
        except TrackingGap:
            return None
        x0, y0 = uv.min(axis=0)
        x1, y1 = uv.max(axis=0)
        h, w = frame.shape[:2]
        if x1 < 0 or y1 < 0 or x0 >= w or y0 >= h or (x1 - x0) < 16 or (y1 - y0) < 16:
            return None
        return (int(max(0, x0)), int(max(0, y0)), int(min(w - 1, x1)), int(min(h - 1, y1)))

    def _verify_and_outlines(self, pose, frames):
        """Independent CAD silhouette verification + contour overlays for Studio."""
        ious = {}
        outlines = {}
        for s, f in enumerate(frames, 1):
            if f is None:
                continue
            obs = self.observe(f, pose, s)
            if obs is None:
                continue
            try:
                iou, rendered, _ = self.render(pose, s, obs)
            except TrackingGap:
                continue
            ious[s] = iou
            curves = cv2.findContours(rendered, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            if curves:
                outlines[s] = max(curves, key=cv2.contourArea)[:, 0] * obs.pixel_size + obs.offset
        verified = tuple(sorted(s for s, iou in ious.items() if iou >= 0.70))
        return verified, outlines

    def measure(self, frames, stamps):
        # 1. Stock CadMotion first (preserves 32-deg local gate & zero overhead on normal frames)
        try:
            return super().measure(frames, stamps)
        except TrackingGap:
            pass

        # 2. Verified Track B keypoint bridging / >32-deg re-acquisition
        from learning.detector import predict_roi_keypoints
        from learning.pose_solver import solve_multiview_keypoints
        from learning.roi import extract_roi_sample

        stamp = max(stamps.values())
        if self.last is None or (self.last_stamp is not None and stamp <= self.last_stamp):
            raise TrackingGap('두 카메라 이상에서 물체의 현재 외곽을 확인할 수 없습니다.')

        active = [s for s in (1, 2, 3) if frames[s - 1] is not None]
        if not active:
            raise TrackingGap('두 카메라 이상에서 물체의 현재 외곽을 확인할 수 없습니다.')

        obs = {}
        for s in active:
            bbox = self._roi_bbox_from_prior(frames[s - 1], self.last, s)
            if bbox is None:
                continue
            crop, meta = extract_roi_sample(frames[s - 1], bbox, pad_scale=1.45)
            uv_p, mask_p, conf_p = predict_roi_keypoints(
                self._kp_model, crop, meta, self._kp_device, vis_thresh=0.40,
            )
            obs[s] = (uv_p, mask_p, conf_p)

        res = solve_multiview_keypoints(
            obs, self._kp_xyz, self.cameras, self.distortion,
            prior_pose=self.last, inlier_px=10.0, min_inliers=5, max_median_err=7.5,
        )
        if res is None:
            raise TrackingGap('물리 특징점 기반 자세 재획득에 실패했습니다.')
        return self._accept_recovery(res, frames, stamp)

    def _accept_recovery(self, res, frames, stamp):
        cand_pose = res['pose']
        used = set(res['used_cams'])
        clean_obs = {s: o for s, frame in enumerate(frames, 1) if frame is not None
                     and (o := self.observe(frame, cand_pose, s)) is not None}
        if clean_obs:
            polished = self.refine_pose(cand_pose, clean_obs)
            if polished is not None and max(polished[1].values()) >= 0.78:
                if polished[0] is not cand_pose:
                    used.update(polished[1])
                cand_pose = polished[0]

        verified, outlines = self._verify_and_outlines(cand_pose, frames)
        if len(verified) < 2:
            raise TrackingGap('특징점 재획득 자세가 독립 실루엣 검증을 통과하지 못했습니다.')

        self.last, self.last_stamp = cand_pose, stamp
        self.used_slots = tuple(sorted(used))
        self.verified_slots = verified
        self.keypoint_slots = res['used_cams']
        if self.origin is None:
            self.origin = self.rotation_origin = cand_pose
        self.keypoint_rescues += 1
        overlays = [
            (np.stack((outlines[s], np.roll(outlines[s], -1, axis=0)), axis=1),
             np.full(len(outlines[s]), s in verified)) if s in outlines else None
            for s in self.used_slots
        ]
        return overlays, (cand_pose.translation - self.origin.translation) * 1000, camera1_motion_rpy(
            self.rotation_origin.rotation, cand_pose.rotation, None,
        )


class KeypointLoadError(RuntimeError):
    """The optional keypoint model or its inputs could not be loaded."""


def create_cad_tracker(rig, frames, *, enable_keypoint_recovery=True, checkpoint=None):
    """Factory used by Studio: returns KeypointCadMotion if weights & PyTorch load cleanly,
    otherwise falls back to stock CadMotion while explicitly logging and recording status
    (no silent fallback).
    """
    if not enable_keypoint_recovery:
        tracker = CadMotion(rig, frames)
        tracker.keypoint_recovery_info = {
            'status': 'disabled',
            'active': False,
            'checkpoint': None,
            'error': None,
        }
        return tracker

    ckpt = Path(checkpoint) if checkpoint is not None else default_checkpoint()
    if ckpt is None or not ckpt.is_file():
        msg = f'Track B checkpoint not found (searched: {[str(p) for p in DEFAULT_CHECKPOINTS]})'
        logger.warning('KeypointCadMotion fallback to stock CadMotion: %s', msg)
        tracker = CadMotion(rig, frames)
        tracker.keypoint_recovery_info = {
            'status': 'fallback_missing_checkpoint',
            'active': False,
            'checkpoint': str(ckpt) if ckpt is not None else None,
            'error': msg,
        }
        return tracker

    try:
        tracker = KeypointCadMotion(rig, frames, checkpoint=ckpt)
        tracker.keypoint_recovery_info = {
            'status': 'active',
            'active': True,
            'checkpoint': str(ckpt),
            'error': None,
        }
        logger.info('KeypointCadMotion active with checkpoint %s', ckpt)
        return tracker
    except KeypointLoadError as exc:
        err = f'{type(exc).__name__}: {exc}'
        logger.warning('KeypointCadMotion load failed (%s); falling back to stock CadMotion.', err)
        tracker = CadMotion(rig, frames)
        tracker.keypoint_recovery_info = {
            'status': 'fallback_load_error',
            'active': False,
            'checkpoint': str(ckpt),
            'error': err,
        }
        return tracker
