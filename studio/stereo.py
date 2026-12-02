"""Live two-view calibration and cuboid tracking on Studio's existing camera workers."""
import base64
import hashlib
import json
import threading
import time
import uuid
from collections import deque

import cv2
import numpy as np

from capture.calibration_video import VideoSampler
from capture.edge_preview import EdgePreview
from capture.live_board import inspect_views, synchronized_views
from capture.motion_take import MotionTake
from rig.box_motion import TrackingGap
from rig.box_pair import MIN_PAIRS, PLAIN_BOARD, pair_info, solve_pair
from rig.common import load_json, write_json
from rig.live_cuboid import CuboidMotion, table_heading
from rig.turn_counter import TurnCounter


class StereoSession:
    def __init__(self, workers, directory):
        self.workers = {i: workers[i] for i in (1, 2)}
        self.directory = directory
        self.lock = threading.RLock()
        self.measure_gate = threading.Lock()
        self.take = None
        self.closed = threading.Event()
        self.meta = self.rig = self.tracker = self.frozen = None
        self.samples = []
        self.sampler = VideoSampler()
        self.epoch = 0
        self.phase = 'waiting'
        self.message = '슬롯 1·2에서 영상을 기다립니다.'
        self.pose = None
        self.history = deque(maxlen=600)
        self.first_stamp = None
        self.observation = None
        self.consumed = {}
        self.counter = TurnCounter()
        self.thread = threading.Thread(target=self.run, name='studio-stereo', daemon=True)
        self.thread.start()

    def configure(self):
        if not all(w.snapshot()[0] is not None for w in self.workers.values()):
            return
        _, meta = pair_info(self.workers)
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
            self.epoch += 1
            self.tracker = self.frozen = self.pose = None
            self.history.clear()
            self.first_stamp = None
            self.observation = None
            self.samples = []
            self.consumed = {}
            self.sampler = VideoSampler()
            self.counter = TurnCounter()
            if self.rig:
                self.phase, self.message = 'ready', '현재 슬롯과 해상도의 보정값을 확인했습니다.'
            elif self.meta:
                self.phase, self.message = 'needs_calibration', '현재 두 장치와 해상도에 맞는 체커보드 보정이 필요합니다.'

    def status(self):
        with self.lock:
            return dict(phase=self.phase, message=self.message, samples=len(self.samples),
                        minimum=MIN_PAIRS, calibration_id=(self.rig or {}).get('calibration_id'),
                        pose=self.pose, history=list(self.history))

    def attach_take(self, recording):
        with self.lock:
            if self.phase == 'tracking':
                write_json(recording.folder / 'calibration.json', dict(meta=self.meta, rig=self.rig))
                self.take = MotionTake(recording)
                recording.motion_status = '영상·자세 녹화 중'

    def detach_take(self):
        with self.measure_gate, self.lock:
            take, self.take = self.take, None
        if take is None:
            return
        take.recording.motion_status = '자세 결과 저장 중'

        def finish():
            try:
                _, _, count = take.finish()
                take.recording.motion_status = f'자세 {count}회 · CSV와 그래프 저장 완료'
            except Exception as exc:
                take.recording.motion_status = f'자세 결과 저장 실패 · {exc}'

        # Let an in-progress save finish even when Studio exits.
        threading.Thread(target=finish, name='studio-save-motion', daemon=False).start()

    def calibrate(self):
        with self.lock:
            if not self.meta:
                raise ValueError('두 카메라의 실제 해상도와 수신 상태를 먼저 확인하세요.')
            self.reset()
            self.phase = 'calibrating'
            self.message = '25 mm · 8×6 교점 보드를 양쪽에 보이고 거리와 기울기를 바꾸세요.'

    def freeze(self):
        with self.lock:
            if not self.rig or self.phase not in ('ready', 'tracking', 'selecting'):
                raise ValueError('현재 장치 쌍을 먼저 보정하세요.')
            views = synchronized_views(self.workers, {}, time.perf_counter_ns())
            if not views:
                raise ValueError('40 ms 이내에 수신한 두 영상을 기다립니다.')
            frame = views[1].data[0]
            ok, encoded = cv2.imencode('.jpg', frame)
            if not ok:
                raise ValueError('선택 프레임을 읽을 수 없습니다.')
            self.reset()
            token = uuid.uuid4().hex
            self.frozen = (token, views)
            self.phase, self.message = 'selecting', '1번 영상에서 앞면 네 꼭짓점을 선택하세요.'
            return dict(token=token, image='data:image/jpeg;base64,' +
                        base64.b64encode(encoded).decode('ascii'))

    def start(self, token, points, use_sam=False):
        with self.lock:
            if not self.frozen or self.frozen[0] != token or self.phase != 'selecting':
                raise ValueError('면 선택 프레임을 다시 가져오세요.')
            views = self.frozen[1]
            points = np.asarray(points, dtype=np.float32)
            if points.shape != (4, 2) or not np.isfinite(points).all() or np.any((points < 0) | (points > 1)):
                raise ValueError('면 둘레의 서로 다른 네 점을 선택하세요.')
            points *= np.array(self.meta['size']) - 1
            if not cv2.isContourConvex(points) or cv2.contourArea(points) < 16:
                raise ValueError('네 꼭짓점을 면 둘레 순서로 선택하세요.')
            tracker = CuboidMotion(self.rig, EdgePreview() if use_sam else None)
            self.counter = TurnCounter()
            result = tracker.measure(views[1].data[0], views[2].data[0], initial=points, edges_only=not use_sam)
            self.tracker, self.frozen = tracker, None
            self.consumed = {i: v.data[2] for i, v in views.items()}
            self.phase = 'tracking'
            self.measured(views, result)

    def measured(self, views, result):
        overlays, delta, angles = result
        self.observation = (views, overlays)
        stamp = views[1].data[2]
        if self.first_stamp is None:
            self.first_stamp = stamp
        seconds = (stamp - self.first_stamp) / 1e9
        heading = table_heading(self.tracker.origin.rotation, self.tracker.last.rotation)
        self.counter.update(self.tracker.last.rotation, stamp)
        self.pose = dict(delta_mm=delta.tolist(), center_mm=(self.tracker.last.translation * 1000).tolist(),
                         time_s=seconds, rotation_deg=list(angles),
                         table_yaw_deg=float(heading) if np.isfinite(heading) else None,
                         turns=self.counter.completed, frame=views[1].data[1],
                         skew_ms=abs(stamp-views[2].data[2])/1e6)
        self.history.append(dict(t=seconds, delta=self.pose['delta_mm']))
        self.message = '두 시점에서 자세를 확인했습니다.'

    def preview(self):
        with self.lock:
            if not self.pose:
                return None
            views, overlays = self.observation
        images = []
        for i, (segments, verified) in enumerate(overlays, 1):
            frame = views[i].data[0]
            scale = min(1., 360 / frame.shape[1])
            image = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            for (a, b), confirmed in zip(np.int32(np.round(segments * scale)), verified):
                color = (80, 245, 100) if confirmed else (150, 150, 150)
                cv2.line(image, a, b, color, 2 if confirmed else 1, cv2.LINE_AA)
            images.append(image)
        return np.hstack(images)

    def preview_update(self, previous):
        with self.lock:
            revision = (self.epoch, self.pose['frame'] if self.pose else None)
            if revision == previous:
                return None, revision
            frame = self.preview()
        if frame is None:
            frame = np.zeros((200, 720, 3), dtype=np.uint8)
            cv2.putText(frame, 'Waiting for a measured pair', (30, 108),
                        cv2.FONT_HERSHEY_SIMPLEX, .8, (180, 180, 180), 1, cv2.LINE_AA)
        return frame, revision

    def mark_gap(self, stamp):
        if self.pose and self.first_stamp is not None:
            self.history.append(dict(t=(stamp - self.first_stamp) / 1e9, delta=None))
        self.pose = None

    def run(self):
        while not self.closed.wait(.04):
            with self.lock:
                epoch, phase = self.epoch, self.phase
                consumed, tracker = self.consumed.copy(), self.tracker
            try:
                if phase == 'waiting':
                    with self.lock:
                        self.configure()
                    continue
                if phase not in ('calibrating', 'tracking'):
                    continue
                now = time.perf_counter_ns()
                skew = 35_000_000 if phase == 'calibrating' else 40_000_000
                views = synchronized_views(self.workers, consumed, now, skew)
                if not views:
                    if phase == 'tracking' and now - consumed.get(1, 0) > 650_000_000:
                        with self.lock:
                            if self.epoch == epoch:
                                self.mark_gap(now)
                                self.counter.interrupt()
                                self.message = '측정 보류 · 40 ms 이내의 새 영상 쌍을 기다립니다.'
                    continue
                stamps = {i: v.data[2] for i, v in views.items()}
                with self.lock:
                    if self.epoch != epoch or self.closed.is_set():
                        continue
                    self.consumed = stamps
                if phase == 'tracking':
                    with self.measure_gate:
                        result = tracker.measure(views[1].data[0], views[2].data[0],
                                                 edges_only=tracker.segmenter is None)
                        with self.lock:
                            if self.epoch == epoch:
                                self.measured(views, result)
                                if self.take:
                                    self.take.add_result(tracker, views, result)
                else:
                    self.calibration_step(views, epoch)
            except (ValueError, OSError, RuntimeError, cv2.error, KeyError) as exc:
                with self.lock:
                    if self.epoch == epoch:
                        self.mark_gap(self.consumed.get(1, time.perf_counter_ns()))
                        self.counter.interrupt()
                        self.message = str(exc) if not isinstance(exc, TrackingGap) else '측정 보류 · ' + str(exc)

    def calibration_step(self, views, epoch):
        corners = inspect_views(views)
        with self.lock:
            if self.epoch != epoch or self.closed.is_set():
                return
            if any(p is None for p in corners.values()):
                self.message = '두 영상 모두에서 체커보드 전체가 보이게 하세요.'
                return
            action, note = self.sampler.select({i: (views[i], p) for i, p in corners.items()}, self.samples)
            if action != 'accept':
                self.message = note
                return
            self.samples.append(dict(ids=list(range(48)), xy=[corners[i].tolist() for i in (1, 2)],
                                     auto_order=True))
            samples = self.samples.copy()
            self.message = '표본을 추가했습니다. 보드의 위치와 기울기를 바꾸세요.'
        if len(samples) >= MIN_PAIRS:
            rig = solve_pair(samples, self.meta)
            with self.lock:
                if self.epoch == epoch and not self.closed.is_set():
                    write_json(self.path, dict(meta=self.meta, rig=rig))
                    self.rig = rig
                    self.reset()
