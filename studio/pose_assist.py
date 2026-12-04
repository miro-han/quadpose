"""Independent camera processing using bounded camera histories, off the primary tracking thread."""
from collections import deque
from dataclasses import dataclass
import multiprocessing
import threading
import time

import cv2
import numpy as np

from capture.live_board import BoardFrame
from experiments.async_pose.pipeline import AsyncPose
from experiments.async_pose.fusion import Result
from rig.pose_handover import PoseHandover

# At 30 Hz this normally selects alternate frames (67 ms between measurements),
# still inside the validated 80 ms interpolation window. Primary reads every frame as before.
MIN_CAMERA_INTERVAL_NS = 45_000_000


@dataclass
class AssistSample:
    result: Result
    views: dict
    brackets: dict


def process_cameras(rig, pixels, shape, pipe):
    """The child owns camera tracking and its OpenCV thread budget. No camera devices are opened here."""
    try:
        cv2.setNumThreads(1)
        engine = AsyncPose(rig, window_ms=115)
        images = np.frombuffer(pixels, dtype=np.uint8).reshape(shape)
        while (events := pipe.recv()) is not None:
            results = []
            for stamp, slot, seq in events:
                image = images[slot-1]
                # Initialization may retain the full image until the first pair arrives.
                engine.observe(slot, seq, image if slot in engine.initialized else image.copy(), stamp)
                result = engine.fusion.poll(time.perf_counter_ns())
                if result is not None:
                    brackets = {}
                    for s in result.slots:
                        history = engine.fusion.history[s]
                        brackets[s] = (max(e.stamp for e in history if e.stamp <= result.stamp),
                                       min(e.stamp for e in history if e.stamp >= result.stamp))
                    results.append((result, brackets))
            pipe.send((results, None))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        pipe.send(([], str(exc) or type(exc).__name__))
    finally:
        pipe.close()


class LivePoseAssist:
    def __init__(self, rig, workers, session_closed):
        self.workers = workers
        self.closed = threading.Event()
        self.session_closed = session_closed
        self.lock = threading.Lock()
        self.gate = PoseHandover(max_age_ns=120_000_000, align_symmetry=True)
        self.latest = None
        self.candidates = self.skipped_frames = 0
        self.error = None
        self.thread = threading.Thread(target=self.run, args=(rig,), name='studio-pose-assist', daemon=True)
        self.thread.start()

    def status(self):
        with self.lock:
            return dict(candidates=self.candidates, agreements=self.gate.agreements,
                        disagreements=self.gate.disagreements, skipped_frames=self.skipped_frames,
                        error=self.error)

    def primary(self, result):
        with self.lock:
            self.gate.observe(result, primary=True)

    def candidate(self, now, last_published):
        with self.lock:
            if self.latest and self.gate.allows(self.latest.result, now, last_published):
                aligned = self.gate._aligned_fusion(self.latest.result)
                return AssistSample(aligned, self.latest.views, self.latest.brackets)
        return None

    def run(self, rig):
        if self.session_closed.is_set() or self.closed.is_set():
            return
        context = multiprocessing.get_context('spawn')
        width, height = rig['size']
        shape = (len(self.workers), height, width, 3)
        pipe, child = context.Pipe()
        process = None
        try:
            pixels = context.RawArray('B', int(np.prod(shape)))
            images = np.frombuffer(pixels, dtype=np.uint8).reshape(shape)
            process = context.Process(target=process_cameras, args=(rig, pixels, shape, child), daemon=True)
            process.start()
            child.close()
            last_seq = {s: -1 for s in self.workers}
            last_stamp = {s: 0 for s in self.workers}
            frames = {s: deque(maxlen=12) for s in self.workers}
            while not self.session_closed.is_set() and not self.closed.wait(.005):
                events = []
                for slot, worker in self.workers.items():
                    history = worker.recent_frames()
                    if (history and history[-1][1] > last_seq[slot] and
                            history[-1][0]-last_stamp[slot] >= MIN_CAMERA_INTERVAL_NS):
                        # Under load process the newest camera image, never build a backlog.
                        events.append((history[-1][0], slot, history[-1]))
                if not events:
                    continue
                batch = []
                skipped = 0
                for stamp, slot, frame in sorted(events):
                    _, seq, _, image = frame
                    if last_seq[slot] >= 0:
                        skipped += max(0, seq-last_seq[slot]-1)
                    last_seq[slot] = seq
                    last_stamp[slot] = stamp
                    frames[slot].append(frame)
                    np.copyto(images[slot-1], image)
                    batch.append((stamp, slot, seq))
                pipe.send(batch)
                while not pipe.poll(.05):
                    if self.closed.is_set() or self.session_closed.is_set():
                        return
                    if not process.is_alive():
                        raise RuntimeError('보조 프로세스가 종료되었습니다.')
                results, error = pipe.recv()
                if error:
                    raise RuntimeError(error)
                with self.lock:
                    self.skipped_frames += skipped
                    for result, brackets in results:
                        packet = self.packet(result, frames, brackets)
                        if packet is not None:
                            self.latest = packet
                            self.candidates += 1
                            self.gate.observe(result, primary=False)
        except Exception as exc:
            # A failed optional worker must not stop primary tracking or authorize an old sample.
            with self.lock:
                self.latest = None
                self.error = str(exc) or type(exc).__name__
        finally:
            if process is not None and process.pid is not None:
                if process.is_alive():
                    try:
                        pipe.send(None)
                    except (OSError, EOFError):
                        pass
                process.join(.8)
                if process.is_alive():
                    process.terminate()
                    process.join()
                process.close()
            child.close()
            pipe.close()

    def packet(self, result, frames, brackets):
        views = {}
        for slot, (before, after) in brackets.items():
            sources = {f[0]: f for f in frames[slot]}
            if before not in sources or after not in sources:
                return None
            stamp, seq, wall, image = sources[min((before, after), key=lambda t: abs(t-result.stamp))]
            worker = self.workers[slot]
            views[slot] = BoardFrame(worker.device, dict(worker.actual), wall, (image, seq, stamp, 0, '', ''))
        return AssistSample(result, views, brackets)
