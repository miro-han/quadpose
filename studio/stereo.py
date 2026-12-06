"""Calibrate and track a cuboid using Studio's connected camera workers."""
import base64
import hashlib
import json
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from capture.calibration_video import STATIC_BOARD_SKEW_NS, VideoSampler
from capture.edge_preview import EdgePreview
from capture.live_board import calibration_views, inspect_views, synchronized_views, tracking_view_sets
from capture.motion_take import MotionTake
from rig.async_pose.fusion import Result
from rig.box_motion import TrackingGap
from rig.box_pair import MIN_PAIRS, PLAIN_BOARD, pair_info, solve_pair
from rig.cad_keypoint_assist import create_cad_tracker, default_checkpoint as cad_kp_checkpoint
from rig.cad_motion import CadMotion, model as cad_model
from rig.common import load_json, write_json
from rig.live_cuboid import CuboidMotion, table_heading
from rig.face_recognition import front_faces
from rig.frame_flow import CameraFlowStream
from rig.frame_motion import FrameMotion
from rig.tracking_core import measure_candidates, view_stamps
from rig.vision_motion import AppearanceMotion, VisionMotion
from rig.rotation_angles import RotationReadout, camera1_motion_rpy, camera1_rotation_vector
from rig.rotation_history import RotationHistory
from rig.take_coordinates import camera_quaternion, frd_attitude, frd_vector, relative_angles, relative_quaternion
from rig.turn_counter import TurnCounter
from studio.pose_assist import LivePoseAssist
from studio.scene_geometry import camera_layout


MAX_TRAINING_SETS = 24
CALIBRATION_CHECK_HZ = 5
DISPLAY_HOLD_NS = 350_000_000


class StereoSession:
    def __init__(self, workers, directory):
        self.workers = {i: workers[i] for i in (1, 2, 3) if i in workers}
        self.directory = directory
        self.lock = threading.RLock()
        self.measure_gate = threading.Lock()
        self.take = None
        self.closed = threading.Event()
        self.meta = self.rig = self.tracker = self.frozen = None
        self.samples = []
        self.sampler = VideoSampler()
        self.calibration_progress = None
        self.validation_attempt = 0
        self.epoch = 0
        self.phase = 'waiting'
        self.message = '카메라 영상 수신을 기다립니다.'
        self.pose = None
        self.last_position_reading = self.last_rotation_reading = None
        self.scene_reference = None
        self.scene_cameras = []
        self.scene_trail = []
        self.history = deque(maxlen=600)
        self.plot_center = self.plot_attitude = self.previous_quaternion = None
        self.rotation_history = RotationHistory()
        self.first_stamp = None
        self.last_measurement_stamp = 0
        self.assist = None
        self.camera_flow = None
        self.primary_count = self.assist_count = 0
        self.last_primary_stamp = self.last_primary_ready = 0
        self.observation = None
        self.consumed = {}
        self.counter = TurnCounter()
        self.camera_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix='studio-view')
        self.thread = threading.Thread(target=self.run, name='studio-stereo', daemon=True)
        self.thread.start()

    def configure(self):
        if not all(w.snapshot()[0] is not None for w in self.workers.values()):
            return
        _, meta = pair_info(self.workers, tuple(self.workers))
        self.meta = dict(meta, board=PLAIN_BOARD)
        key = hashlib.sha256(json.dumps(self.meta, sort_keys=True).encode()).hexdigest()[:24]
        self.path = self.directory / 'studio' / (key + '.json')
        for path in (self.path, self.directory / 'active.json'):
            if path.is_file():
                saved = load_json(path)
                rig = saved.get('rig') or {}
                if saved.get('meta') == self.meta and all(rig.get(k) == v for k, v in self.meta.items()):
                    self.rig = rig
                    break
        self.reset()

    def reset(self):
        with self.lock:
            if self.camera_flow is not None:
                self.camera_flow.close()
                self.camera_flow = None
            if self.assist:
                self.assist.closed.set()
                self.assist = None
            self.primary_count = self.assist_count = 0
            self.last_primary_stamp = self.last_primary_ready = 0
            self.last_measurement_stamp = 0
            self.readout = RotationReadout()
            self.segment_origin = None
            self.segment_id = 0
            self.epoch += 1
            self.tracker = self.frozen = self.pose = None
            self.last_position_reading = self.last_rotation_reading = None
            self.scene_reference = None
            self.scene_cameras = camera_layout(self.rig)
            self.scene_trail.clear()
            self.history.clear()
            self.plot_center = self.plot_attitude = self.previous_quaternion = None
            self.rotation_history = RotationHistory()
            self.first_stamp = None
            self.observation = None
            self.samples = []
            self.consumed = {}
            self.sampler = VideoSampler()
            self.calibration_progress = None
            self.validation_attempt = 0
            self.counter = TurnCounter()
            if self.rig:
                self.phase, self.message = 'ready', '현재 슬롯과 해상도의 보정값을 확인했습니다.'
            elif self.meta:
                self.phase, self.message = 'needs_calibration', '3차원 측정을 위해 현재 카메라 배치를 보정하세요.'

    def _display_readings(self):
        position = self.last_position_reading
        if self.phase != 'tracking' or position is None:
            return None
        cutoff = (time.perf_counter_ns() - self.first_stamp - DISPLAY_HOLD_NS) / 1e9
        if position['time_s'] <= cutoff:
            return None
        rotation = self.last_rotation_reading
        if rotation is not None and rotation['time_s'] <= cutoff:
            rotation = None
        return dict(center_mm=position['center_mm'], turns=position['turns'], skew_ms=position['skew_ms'],
                    rotation_deg=rotation['rotation_deg'] if rotation else None,
                    quaternion=rotation.get('quaternion') if rotation else None,
                    frd_extrinsic_deg=rotation['frd_extrinsic_deg'] if rotation else None,
                    frd_intrinsic_deg=rotation['frd_intrinsic_deg'] if rotation else None,
                    segment_deg=rotation['segment_deg'] if rotation else None,
                    table_yaw_deg=rotation['table_yaw_deg'] if rotation else None,
                    held_position=self.pose is None, held_rotation=rotation is not None and rotation is not self.pose)

    def status(self):
        with self.lock:
            recovery = getattr(self.tracker, 'keypoint_recovery_info', None)
            return dict(phase=self.phase, message=self.message, samples=len(self.samples),
                        minimum=MIN_PAIRS, calibration_id=(self.rig or {}).get('calibration_id'),
                        continuous_preview=True, pose_frame_slot=1, segment_readout=True,
                        independent_camera_flow=self.camera_flow is not None,
                        vision_available=bool(self.rig and 'third' in self.rig),
                        assist_supported=not isinstance(self.tracker, AppearanceMotion), assist_enabled=self.assist is not None,
                        primary_count=self.primary_count, assist_count=self.assist_count,
                        assist_status=self.assist.status() if self.assist else None,
                        frame_detection=True,
                        tracking_method='cad' if isinstance(self.tracker, CadMotion) else
                                        'vision' if isinstance(self.tracker, VisionMotion) else
                                        'current_frame' if isinstance(self.tracker, FrameMotion) else None,
                        keypoint_recovery_available=recovery['active'] if recovery else
                                                    False if cad_kp_checkpoint() is None else None,
                        keypoint_recovery=recovery,
                        keypoint_rescues=int(getattr(self.tracker, 'keypoint_rescues', 0)),
                        needs_rotation_reference=bool(getattr(self.tracker, 'needs_rotation_reference', False)),
                        can_reset_rotation_reference=self._can_reset_rotation(),
                        calibration_progress=self.calibration_progress,
                        plot_origin_mm=None if self.plot_center is None else self.plot_center.tolist(),
                        slots=list(self.workers), pose=self.pose, readings=self._display_readings(), history=list(self.history))

    def scene(self, trail_id=None, trail_cursor=0, known_calibration=None, known_shape=None, preview_model=None):
        """Small live payload for the 3D viewer, on the measurement clock."""
        with self.lock:
            pose = self.pose
            now = time.perf_counter_ns()
            fresh = (self.phase == 'tracking' and pose is not None and
                     now-self.last_measurement_stamp <= DISPLAY_HOLD_NS)
            session_id = str(self.first_stamp) if self.first_stamp is not None else None
            start = trail_cursor if (trail_id == session_id and isinstance(trail_cursor, int)
                                     and 0 <= trail_cursor <= len(self.scene_trail)) else 0
            calibration_id = (self.rig or {}).get('calibration_id') if self.phase != 'calibrating' else None
            origin = getattr(self.tracker, 'origin', None)
            result = dict(reference=self.scene_reference, trail_id=session_id, trail_from=start,
                          scene_time_s=(now-self.first_stamp)/1e9 if self.first_stamp is not None else 0.,
                          trail=self.scene_trail[start:], calibration_id=calibration_id,
                          tracking_origin_mm=(origin.translation*1000).tolist() if origin is not None else None,
                          pose=dict(t=pose['time_s'], delta=pose['delta_mm'], center_mm=pose['center_mm'],
                                    used_slots=pose['used_slots'], optical_q=pose.get('optical_q'),
                                    rotation=pose['object_to_cam1_rotation']) if fresh else None)
            if not calibration_id or known_calibration != calibration_id:
                result['cameras'] = self.scene_cameras if calibration_id else []
            shape = getattr(self.tracker, 'shape', None)
            if self.phase == 'ready' and preview_model == 'cad' and 'third' in (self.rig or {}):
                shape = cad_model()[0]
            result['shape_id'] = shape['id'] if shape else None
            if shape and known_shape != shape['id']:
                result['shape'] = shape
            return result

    def attach_take(self, recording):
        with self.lock:
            if self.phase == 'ready' and self.rig is not None:
                write_json(recording.folder / 'calibration.json', dict(meta=self.meta, rig=self.rig))
            if self.phase == 'tracking':
                shape = getattr(self.tracker, 'shape', None)
                if shape:
                    write_json(recording.folder/'scene_shape.json', shape)
                write_json(recording.folder / 'calibration.json', dict(meta=self.meta, rig=self.rig,
                           assist_enabled=self.assist is not None, independent_camera_flow=self.camera_flow is not None,
                           keypoint_recovery=getattr(self.tracker, 'keypoint_recovery_info', None),
                           pose_reference=self.scene_reference, scene_shape_id=shape['id'] if shape else None))
                self.take = MotionTake(recording)
                self.take.slots = tuple(self.workers)
                self.history.clear()
                self.plot_center = self.plot_attitude = self.previous_quaternion = None
                self.rotation_history = RotationHistory()
                recording.motion_status = '영상·자세 녹화 중'

    def recording_minimum(self):
        with self.lock:
            return 2 if self.phase == 'tracking' and isinstance(self.tracker, (FrameMotion,AppearanceMotion)) else None

    def detach_take(self):
        with self.measure_gate, self.lock:
            take, self.take = self.take, None
            reference = self.scene_reference
        if take is None:
            return
        take.recording.motion_status = '자세 결과 저장 중'

        def finish():
            try:
                _, _, count = take.finish()
            except Exception as exc:
                take.recording.motion_status = f'자세 결과 저장 실패 · {exc}'
                return
            status = f'자세 {count}회 · CSV와 그래프 저장 완료'
            if take.chart_error:
                status = f'자세 {count}회 · CSV 저장 완료 · 그래프 생성 실패 · {take.chart_error}'
            try:
                # Recording may have started before the first verified orientation.
                if reference is not None:
                    path = take.recording.folder / 'calibration.json'
                    meta = load_json(path)
                    if meta.get('pose_reference') is None:
                        write_json(path, dict(meta, pose_reference=reference))
            except (OSError, ValueError) as exc:
                status += f' · 시작 방향 저장 실패 · {exc}'
            take.recording.motion_status = status

        # Let an in-progress save finish even when Studio exits.
        threading.Thread(target=finish, name='studio-save-motion', daemon=False).start()

    def calibrate(self):
        with self.lock:
            if not self.meta:
                raise ValueError('카메라의 실제 해상도와 수신 상태를 먼저 확인하세요.')
            self.reset()
            self.phase = 'calibrating'
            self.calibration_progress = dict(stage='waiting', skew_ms=None, check_limit_hz=CALIBRATION_CHECK_HZ,
                limit_ms=STATIC_BOARD_SKEW_NS / 1e6, last_validation=None,
                cameras=[dict(slot=i, corners=None) for i in self.workers])
            self.message = '모든 영상에 8×6 교점이 보이게 하고, 각 자세에서 판을 약 1초 멈추세요.'

    def freeze(self, recognize=False):
        with self.lock:
            if not self.meta or self.phase == 'calibrating' or (not self.rig and not recognize):
                raise ValueError('카메라 입력과 보정 상태를 확인하세요.')
            views = synchronized_views(self.workers, {}, time.perf_counter_ns())
            if self.rig and not views:
                raise ValueError('40 ms 이내에 함께 수신한 카메라 영상을 기다립니다.')
            frames = {i: views[i].data[0] if views else w.snapshot()[0] for i,w in self.workers.items()}
            if any(frame is None for frame in frames.values()):
                raise ValueError('모든 카메라의 영상을 기다립니다.')
            def jpeg(frame):
                ok, encoded = cv2.imencode('.jpg', frame)
                if not ok:
                    raise ValueError('인식 영상을 읽을 수 없습니다.')
                return 'data:image/jpeg;base64,' + base64.b64encode(encoded).decode('ascii')
            token = uuid.uuid4().hex
            reply = dict(token=token)
            if recognize:
                faces = {i: front_faces(frame) for i,frame in frames.items()}
                source_slot = next((i for i,points in faces.items() if points), 1)
                verified = False
                if self.rig:
                    # Try the highest-ranked proposal in each view before lower-ranked ones.
                    tracker = CuboidMotion(self.rig, None)
                    for rank in range(3):
                        for i, candidates in faces.items():
                            if rank >= len(candidates):
                                continue
                            try:
                                tracker.measure_views(list(frames.values()), candidates[rank],
                                                      initial_view=i-1, edges_only=True)
                            except (ValueError, cv2.error):
                                continue
                            candidates.insert(0, candidates.pop(rank))
                            source_slot, verified = i, True
                            break
                        if verified:
                            break
                scale = np.array(self.meta['size']) - 1
                reply.update(source_slot=source_slot, verified=verified, sources=[
                    dict(slot=i, image=jpeg(frame), candidates=[(p/scale).tolist() for p in faces[i]])
                    for i,frame in frames.items()])
            else:
                reply['image'] = jpeg(frames[1])
            self.reset()
            self.frozen = (token, views)
            self.phase, self.message = 'selecting', '인식한 상자 앞면을 확인하세요.'
            return reply

    def start_automatic(self, assist=True, model='cuboid'):
        with self.lock:
            if model not in ('cuboid','vision','cad'):
                raise ValueError('알 수 없는 물체 형상입니다.')
            if self.phase == 'tracking' and ((model == 'cuboid' and isinstance(self.tracker, FrameMotion)) or
                                             (model == 'cad' and isinstance(self.tracker, CadMotion)) or
                                             (model == 'vision' and isinstance(self.tracker, VisionMotion))):
                return
            if not self.rig or self.phase not in ('ready', 'selecting'):
                raise ValueError('보정이 완료된 카메라에서 자동 추적을 시작하세요.')
            epoch,rig = self.epoch,self.rig
            if model in ('vision','cad'):
                views = synchronized_views(self.workers, {}, time.perf_counter_ns())
                if set(views) != {1,2,3}:
                    raise ValueError('세 카메라에 물체를 정지시킨 뒤 다시 시작하세요.')
                frames = [views[i].data[0] for i in (1,2,3)]
        # Global CAD registration can span multiple preview polls.
        if model == 'cad':
            tracker = create_cad_tracker(rig, frames)
        elif model == 'vision':
            tracker = VisionMotion(rig,frames)
        else:
            tracker = FrameMotion(rig, camera_pool=self.camera_pool)
        with self.lock:
            if self.epoch != epoch or self.phase not in ('ready','selecting'):
                raise ValueError('카메라 상태가 변경됐습니다. 다시 시작하세요.')
            self.reset()
            self.tracker = tracker
            if isinstance(tracker, FrameMotion) and not self.closed.is_set():
                self.camera_flow = CameraFlowStream(self.workers)
                self.tracker.camera_flow = self.camera_flow.cameras
            if assist and isinstance(tracker, FrameMotion):
                self.assist = LivePoseAssist(self.rig, self.workers, self.closed)
            self.phase, self.message = 'tracking', '현재 영상에서 물체 형상을 확인하는 중'
            kp_info = getattr(tracker, 'keypoint_recovery_info', None)
            if isinstance(tracker, CadMotion) and kp_info:
                if kp_info.get('active'):
                    self.message = 'STEP 추적 중 (물리 특징점 재획득 활성)'
                elif kp_info.get('status', '').startswith('fallback_'):
                    self.message = f"STEP 기본 추적 중 (특징점 재획득 폴백: {kp_info.get('status')})"

    def _can_reset_rotation(self):
        if self.phase != 'tracking' or self.take is not None:
            return False
        if isinstance(self.tracker, FrameMotion) and self.tracker.needs_rotation_reference:
            return True
        return (isinstance(self.tracker, (FrameMotion, AppearanceMotion)) and self.pose is not None and
                self.pose['object_to_cam1_rotation'] is not None and
                time.perf_counter_ns() - self.last_measurement_stamp <= DISPLAY_HOLD_NS)

    def reset_rotation_reference(self):
        with self.measure_gate, self.lock:
            if not self._can_reset_rotation():
                raise ValueError('녹화 전에 현재 물체의 회전 기준을 확인하세요.')
            self.tracker.reset_rotation()
            self.rotation_history.interrupt()
            reference = self.tracker.rotation_origin
            self.plot_attitude = frd_attitude(camera_quaternion(reference.rotation)) if reference else None
            self.previous_quaternion = None
            self.scene_reference = None
            if self.assist:
                self.assist.closed.set()
                self.assist = LivePoseAssist(self.rig, self.workers, self.closed)
            self.readout = RotationReadout()
            self.segment_origin = None
            self.segment_id += 1
            self.pose = None
            self.last_position_reading = self.last_rotation_reading = None
            self.counter = TurnCounter()

    def start_rotation_segment(self):
        with self.lock:
            rotation = (self.pose or {}).get('object_to_cam1_rotation')
            if (self.phase != 'tracking' or rotation is None or
                    time.perf_counter_ns() - self.last_measurement_stamp > 350_000_000):
                raise ValueError('현재 회전이 측정된 시점에서 구간을 시작하세요.')
            self.segment_origin = np.array(rotation)
            self.segment_id += 1
            self.pose['segment_deg'] = [0., 0., 0.]

    def start(self, token, points, use_sam=False, source_slot=1):
        with self.lock:
            if not self.frozen or self.frozen[0] != token or self.phase != 'selecting':
                raise ValueError('면 선택 프레임을 다시 가져오세요.')
            views = self.frozen[1]
            if not self.rig or not views:
                raise ValueError('3차원 추적을 시작하려면 카메라 보정이 필요합니다.')
            if source_slot not in views:
                raise ValueError('촬영된 카메라에서 상자 앞면을 선택하세요.')
            points = np.asarray(points, dtype=np.float32)
            if points.shape != (4, 2) or not np.isfinite(points).all() or np.any((points < 0) | (points > 1)):
                raise ValueError('면 둘레의 서로 다른 네 점을 선택하세요.')
            points *= np.array(self.meta['size']) - 1
            if not cv2.isContourConvex(points) or cv2.contourArea(points) < 16:
                raise ValueError('네 꼭짓점을 면 둘레 순서로 선택하세요.')
            tracker = CuboidMotion(self.rig, EdgePreview() if use_sam else None)
            self.counter = TurnCounter()
            result = tracker.measure_views([v.data[0] for v in views.values()], initial=points,
                                           initial_view=source_slot-1, edges_only=not use_sam)
            self.tracker, self.frozen = tracker, None
            self.consumed = {i: v.data[2] for i, v in views.items()}
            self.phase = 'tracking'
            self.measured(views, result)

    def measured(self, views, result, *, assisted=None, supplied=None):
        overlays, delta, angles = result
        self.observation = (views, overlays)
        self.observation_ready_ns = time.perf_counter_ns()
        first = min(views)
        stamp = assisted.result.stamp if assisted else views[first].data[2]
        pose = assisted.result.pose if assisted else getattr(self.tracker, 'output_pose', None) or self.tracker.last
        source = 'assist' if assisted else 'position_only' if angles is None else 'primary'
        supplied = views if supplied is None else supplied
        keypoints = () if assisted else getattr(self.tracker, 'keypoint_slots', ())
        verified = () if assisted else getattr(self.tracker, 'verified_slots', ())
        diag = None if assisted else getattr(self.tracker, 'last_partial_diagnostics', None)
        partial = diag if diag and diag.applied else None
        age_ms = (self.observation_ready_ns - stamp)/1e6
        self.last_measurement_stamp = stamp
        if self.first_stamp is None:
            self.first_stamp = stamp
        seconds = (stamp - self.first_stamp) / 1e9
        heading = np.nan
        segment = None
        if angles is None:
            self.counter.interrupt()
        else:
            reference = getattr(self.tracker, 'rotation_origin', self.tracker.origin)
            if self.scene_reference is None:
                self.scene_reference = dict(rotation=reference.rotation.tolist(),
                    delta=((reference.translation-self.tracker.origin.translation)*1000).tolist())
            if self.segment_origin is None:
                self.segment_origin = reference.rotation.copy()
            segment = camera1_rotation_vector(self.segment_origin, pose.rotation).tolist()
            heading = table_heading(reference.rotation, pose.rotation)
            self.counter.update(pose.rotation, stamp)
        self.pose = dict(delta_mm=delta.tolist(), center_mm=(pose.translation * 1000).tolist(),
                         object_to_cam1_rotation=None if angles is None else pose.rotation.tolist(),
                         source=source, output_age_ms=age_ms,
                         time_s=seconds, rotation_deg=self.readout.update(angles), segment_deg=segment,
                         measured_rotation_deg=None if angles is None else list(angles),
                         table_yaw_deg=float(heading) if np.isfinite(heading) else None,
                         turns=self.counter.completed, frame=views[first].data[1], frame_slot=first,
                         used_slots=sorted(views), supplied_slots=sorted(supplied),
                         keypoint_slots=list(keypoints), verified_slots=list(verified),
                         partial_slots=[partial.third_cam_idx+1] if partial else [],
                         skew_ms=(max(v.data[2] for v in views.values()) - min(v.data[2] for v in views.values()))/1e6)
        self.last_position_reading = self.pose
        if angles is not None:
            self.last_rotation_reading = self.pose
        if self.history and self.history[-1]['delta'] is None and self.history[-1]['t'] >= seconds:
            self.history.pop()
        center = pose.translation * 1000
        if self.plot_center is None:
            self.plot_center = center
        quaternion = None
        fixed = body = None
        if angles is not None:
            quaternion = camera_quaternion(pose.rotation)
            attitude = frd_attitude(quaternion)
            if self.plot_attitude is None:
                self.plot_attitude = attitude
            self.previous_quaternion = relative_quaternion(self.plot_attitude, attitude, self.previous_quaternion)
            fixed, body = relative_angles(self.plot_attitude, attitude)
        self.pose['optical_q'] = quaternion.tolist() if quaternion is not None else None
        self.pose['quaternion'] = self.previous_quaternion.tolist() if angles is not None else None
        self.pose['frd_extrinsic_deg'] = None if fixed is None else fixed.tolist()
        self.pose['frd_intrinsic_deg'] = None if body is None else body.tolist()
        sample = self.rotation_history.update(self.pose['quaternion'], stamp)
        analysis = sample.fields() if sample else {}
        self.pose.update(analysis)
        self.history.append(dict(t=seconds, delta=self.pose['delta_mm'], rotation=self.pose['rotation_deg'], source=source,
                                 take_delta=frd_vector(center-self.plot_center).tolist(),
                                 quaternion=self.pose['quaternion'], extrinsic=self.pose['frd_extrinsic_deg'], intrinsic=self.pose['frd_intrinsic_deg'],
                                 segment=segment, segment_id=self.segment_id,
                                 heading=self.pose['table_yaw_deg'], used_slots=sorted(views), **analysis))
        # Keep the entire live path beyond the scrolling graphs. One point per
        # 125 ms suffices for the trail; the body uses every fresh measurement.
        if not self.scene_trail or self.scene_trail[-1]['delta'] is None or seconds-self.scene_trail[-1]['t'] >= .125:
            self.scene_trail.append(dict(t=seconds, delta=self.pose['delta_mm']))
        if self.take:
            self.take.add_sample(stamp, {s:v.data[2] for s,v in views.items()}, delta, angles, heading,
                                 pose.translation*1000, segment, self.segment_id, source, age_ms,
                                 assisted.brackets if assisted else None,
                                 quaternion=quaternion, supplied=view_stamps(supplied), verified=verified,
                                 keypoints=keypoints, partial=partial)
        if assisted:
            self.assist_count += 1
            self.message = '보조 융합 · CAM ' + '·'.join(f'{s:02}' for s in sorted(views))
            return
        if angles is not None:
            self.primary_count += 1
        method = '2시점 fallback' if len(views) == 2 and len(self.workers) == 3 else f'{len(views)}시점 추정'
        self.message = method
        if keypoints:
            self.message += f' · 특징점 재획득 · {len(verified)}시점 실루엣 검증'
        if isinstance(self.tracker, FrameMotion):
            source = {'face': '면', 'edges': '선분', 'silhouette': '외곽·모서리',
                      'surface': '표면점·모서리', 'prior_edge': '예측·모서리'}[self.tracker.source]
            cameras = '·'.join(f'{s:02}' for s in sorted(views))
            quantity = '위치·회전' if angles is not None else '위치 · 회전 방향 미확인'
            self.message = f'{method} · CAM {cameras} {source} 일치 · {quantity}'
            if partial:
                self.message += f' · CAM {partial.third_cam_idx+1:02} 부분 관측 보정'
            if fixed is not None and abs(90-abs(fixed[1])) < 8:
                self.message += ' · 피치 수직 부근, 롤·요 분리 정밀도 낮음'

    def publish_assist(self, now):
        # Called under the session lock. The primary tracker retains its own pose and image history.
        if self.assist is None or self.tracker.rotation_origin is None:
            return False
        packet = self.assist.candidate(now, self.last_measurement_stamp)
        if packet is None:
            return False
        pose = packet.result.pose
        angles = camera1_motion_rpy(self.tracker.rotation_origin.rotation, pose.rotation, self.tracker.last_angles)
        delta = (pose.translation - self.tracker.origin.translation)*1000
        self.measured(packet.views, ([None]*len(packet.views), delta, angles), assisted=packet)
        return True

    def _camera_preview(self, previous, *, live_without_tracking=False):
        with self.lock:
            if self.meta is None or (self.phase != 'tracking' and not live_without_tracking):
                return None, (self.epoch, 'idle')
            width, height = self.meta['size']
            now = time.perf_counter_ns()
            if (self.pose is not None and now - self.observation_ready_ns < 350_000_000
                    and now - self.last_measurement_stamp < 1_000_000_000):
                views, overlays = self.observation
                overlay_by_slot = dict(zip(views, overlays))
                snapshots = [worker.snapshot() for worker in self.workers.values()]
                frames = [views[s].data[0] if s in views else
                          snap[0] if now-snap[2] < 350_000_000 else None
                          for s,snap in zip(self.workers, snapshots)]
                overlays = [overlay_by_slot.get(s) for s in self.workers]
                revision = (self.epoch, 'measured', self.last_measurement_stamp,
                            tuple(snap[1] for s,snap in zip(self.workers,snapshots) if s not in views))
            else:
                # The camera workers keep receiving even when a pose cannot be verified.
                snapshots = [worker.snapshot() for worker in self.workers.values()]
                frames = [frame if frame is not None and now - stamp < 2_000_000_000 else None
                          for frame, _, stamp, *_ in snapshots]
                revision = (self.epoch, 'raw', tuple((s[1], s[2]) if f is not None else None
                                                     for s, f in zip(snapshots, frames)))
                overlays = [None] * len(frames)
        if revision == previous:
            return None, revision
        scale = min(1., 360 / width)
        size = (round(width * scale), round(height * scale))
        images = []
        for slot, frame, overlay in zip(self.workers, frames, overlays):
            if frame is None:
                image = np.zeros((size[1], size[0], 3), dtype=np.uint8)
                cv2.putText(image, f'CAM {slot:02} - no signal', (12, size[1] // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (170, 170, 170), 1, cv2.LINE_AA)
            else:
                image = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                if overlay is not None:
                    segments, verified = overlay
                    for (a, b), confirmed in zip(np.int32(np.round(segments * scale)), verified):
                        color = (80, 245, 100) if confirmed else (150, 150, 150)
                        cv2.line(image, a, b, color, 2 if confirmed else 1, cv2.LINE_AA)
            images.append(image)
        return np.hstack(images), revision

    def preview(self):
        return self._camera_preview(None)[0]

    def preview_update(self, previous):
        frame, revision = self._camera_preview(previous, live_without_tracking=True)
        if frame is None and previous != revision:
            frame = np.zeros((200, 720, 3), dtype=np.uint8)
            cv2.putText(frame, 'Waiting for tracking', (30, 108),
                        cv2.FONT_HERSHEY_SIMPLEX, .8, (180, 180, 180), 1, cv2.LINE_AA)
        return frame, revision

    def mark_gap(self, stamp):
        self.rotation_history.interrupt()
        if self.pose and self.first_stamp is not None:
            last_t = self.pose['time_s']
            if self.scene_trail[-1]['t'] < last_t:
                self.scene_trail.append(dict(t=last_t, delta=self.pose['delta_mm']))
            self.scene_trail.append(dict(t=last_t, delta=None))
            stamp = max(stamp, self.last_measurement_stamp + 1)
            self.history.append(dict(t=(stamp - self.first_stamp) / 1e9, delta=None, rotation=None))
        if self.take and (self.pose or not self.take.gaps) and stamp >= self.take.recording.start_ns:
            self.take.gaps.add(stamp)
        self.pose = None

    def run(self):
        try:
            with self.camera_pool:
                self._run()
        finally:
            with self.lock:
                if self.camera_flow is not None:
                    self.camera_flow.close()
                    self.camera_flow = None

    def _run(self):
        last_inspection = 0
        delay = .04
        while not self.closed.wait(delay):
            with self.lock:
                epoch, phase = self.epoch, self.phase
                consumed, tracker = self.consumed.copy(), self.tracker
            delay = .005 if phase == 'tracking' else .04
            try:
                if phase == 'waiting':
                    with self.lock:
                        self.configure()
                    continue
                if phase not in ('calibrating', 'tracking'):
                    continue
                now = time.perf_counter_ns()
                if phase == 'calibrating':
                    # Five checks per second cover a held pose while camera workers keep receiving HD frames.
                    if now - last_inspection < 1_000_000_000 // CALIBRATION_CHECK_HZ:
                        continue
                    views, skew_ms = calibration_views(self.workers, consumed, now)
                elif isinstance(tracker, (FrameMotion,AppearanceMotion)):
                    choices = tracking_view_sets(self.workers, consumed, now, self.last_primary_stamp)
                    views = choices[0] if choices else {}
                else:
                    views = synchronized_views(self.workers, consumed, now)
                if not views:
                    if phase == 'tracking' and isinstance(tracker, FrameMotion):
                        with self.lock:
                            if (self.epoch == epoch and now-self.last_primary_ready >= 66_666_667
                                    and self.publish_assist(now)):
                                continue
                    if phase == 'calibrating' and (skew_ms is not None or
                                                   now - consumed.get(1, 0) > 650_000_000):
                        with self.lock:
                            if self.epoch == epoch:
                                self.calibration_progress = dict(self.calibration_progress,
                                                                 stage='sync', skew_ms=skew_ms)
                                self.message = '모든 카메라에서 함께 사용할 수 있는 새 영상을 기다립니다.'
                    elif phase == 'tracking' and now - max(self.last_measurement_stamp, max(consumed.values(), default=0)) > 650_000_000:
                        with self.lock:
                            if self.epoch == epoch:
                                self.mark_gap(now)
                                self.counter.interrupt()
                                self.message = '측정 보류 · 동기화된 카메라 두 대 이상을 기다립니다.'
                    continue
                stamps = view_stamps(views)
                with self.lock:
                    if self.epoch != epoch or self.closed.is_set():
                        continue
                    self.consumed.update(stamps)
                if phase == 'tracking':
                    # This bundle has been consumed. Look for new camera frames
                    # immediately after processing; idle polling still waits.
                    delay = 0
                    with self.measure_gate:
                        supplied = views
                        frames = [v.data[0] for v in views.values()]
                        if isinstance(tracker, (FrameMotion,AppearanceMotion)):
                            primary = measure_candidates(
                                tracker, self.workers, choices,
                                history_slots=False if isinstance(tracker, AppearanceMotion) else self.workers,
                            )
                            result, views = primary.result, primary.views
                            supplied = primary.candidate
                            with self.lock:
                                if self.epoch == epoch:
                                    self.consumed.update(primary.consumed)
                        else:
                            result = tracker.measure_views(frames, edges_only=tracker.segmenter is None)
                        with self.lock:
                            if self.epoch == epoch:
                                stamp = views[min(views)].data[2]
                                self.last_primary_stamp = stamp
                                if isinstance(tracker, (FrameMotion,AppearanceMotion)) and time.perf_counter_ns()-stamp > 350_000_000:
                                    # Its verified pixels can seed the next bundle. Publish only a
                                    # fresh measurement with edge support from two current views.
                                    if not self.publish_assist(time.perf_counter_ns()):
                                        self.mark_gap(stamp)
                                        self.counter.interrupt()
                                        self.message = '이전 영상에서 검출 · 최신 두 시점에서 다시 확인 중'
                                    continue
                                if result[2] is not None:
                                    self.last_primary_ready = time.perf_counter_ns()
                                    if self.assist:
                                        self.assist.primary(Result(stamp, tracker.last, tuple(sorted(views))))
                                elif self.publish_assist(time.perf_counter_ns()):
                                    continue
                                if stamp > self.last_measurement_stamp:
                                    self.measured(views, result, supplied=supplied)
                else:
                    last_inspection = now
                    self.calibration_step(views, epoch)
            except (ValueError, OSError, RuntimeError, cv2.error, KeyError) as exc:
                with self.lock:
                    if self.epoch == epoch:
                        if isinstance(exc, TrackingGap) and self.publish_assist(time.perf_counter_ns()):
                            continue
                        self.mark_gap(max(self.consumed.values(), default=time.perf_counter_ns()))
                        self.counter.interrupt()
                        self.message = str(exc) if not isinstance(exc, TrackingGap) else '측정 보류 · ' + str(exc)

    def calibration_step(self, views, epoch):
        corners = inspect_views(views, fast=True)
        stamps = [v.data[2] for v in views.values()]
        with self.lock:
            if self.epoch != epoch or self.closed.is_set():
                return
            cameras = [dict(slot=i, corners=0 if p is None else len(p)) for i,p in corners.items()]
            self.calibration_progress = dict(self.calibration_progress, stage='detect', cameras=cameras,
                                             skew_ms=(max(stamps) - min(stamps)) / 1e6)
            missing = [f'CAM {i:02}' for i,p in corners.items() if p is None]
            if missing:
                self.sampler.reset_pose()
                self.message = f'{", ".join(missing)}에 체커보드 내부 교점 8×6개가 모두 보이게 하세요.'
                return
            self.calibration_progress = dict(self.calibration_progress, stage='diversity')
            action, note = self.sampler.select({i: (views[i], p) for i,p in corners.items()},
                                               self.samples, require_stable=True)
            if action != 'accept':
                self.message = note
                return
            self.samples.append(dict(ids=list(range(48)), xy=[corners[i].tolist() for i in self.workers],
                                     auto_order=True))
            self.message = '표본을 추가했습니다. 보드의 위치와 기울기를 바꾸세요.'
            if len(self.samples) < MIN_PAIRS:
                return
            samples = self.samples.copy()
            self.validation_attempt += 1
            self.calibration_progress = dict(self.calibration_progress, stage='solving')
            self.message = '수집한 표본으로 카메라 보정값을 계산하고 검증하고 있습니다.'
        pair = 'CAM 01·02'
        try:
            rig = solve_pair([dict(s, xy=s['xy'][:2]) for s in samples], self.meta,
                             max_train=MAX_TRAINING_SETS)
            if 3 in self.workers:
                pair = 'CAM 01·03'
                third = solve_pair([dict(s, xy=[s['xy'][0], s['xy'][2]]) for s in samples],
                                   self.meta, reference=(rig['K'][0], rig['D'][0]),
                                   max_train=MAX_TRAINING_SETS)
                rig['K'].append(third['K'][1])
                rig['D'].append(third['D'][1])
                rig['third'] = {k: third[k] for k in ('R', 't', 'stereo_rms_px', 'held_out_rms_px')}
        except (ValueError, cv2.error) as exc:
            with self.lock:
                if self.epoch == epoch and not self.closed.is_set():
                    self.message = f'{pair} · {exc}'
                    last = dict(message=self.message, samples=len(samples), attempt=self.validation_attempt)
                    self.calibration_progress = dict(self.calibration_progress, stage='diversity',
                                                     last_validation=last)
            return
        with self.lock:
            if self.epoch == epoch and not self.closed.is_set():
                write_json(self.path, dict(meta=self.meta, rig=rig))
                self.rig = rig
                self.reset()
