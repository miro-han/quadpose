"""Replay independent image arrivals and optionally compare the Studio estimator."""
import argparse
import csv
import heapq
import json
from collections import Counter, deque
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from rig.box_motion import TrackingGap
from rig.common import load_json
from rig.frame_motion import FrameMotion
from tools.motion_results import timestamps

from rig.async_pose.fusion import Result, angle
from rig.async_pose.pipeline import AsyncPose


class History:
    def __init__(self):
        self.frames = deque(maxlen=6)
        self.device, self.actual = {}, {}

    def recent_frames(self):
        return self.frames

    def snapshot(self):
        return None, 0, self.frames[-1][0] if self.frames else 0


class StudioControl:
    def __init__(self, rig, slots, window_ms):
        from capture.live_board import tracking_view_sets
        self.select = tracking_view_sets
        self.tracker = FrameMotion(rig)
        self.workers = {s:History() for s in slots}
        self.consumed = {}
        self.last_stamp = 0
        self.positions = 0
        self.window_ns = round(window_ms*1e6)

    def poll(self, tick):
        choices = self.select(self.workers, self.consumed, tick, self.last_stamp, max_skew_ns=self.window_ns)
        for i, views in enumerate(choices):
            stamps = {s:v.data[2] for s,v in views.items()}
            if i == 0:
                self.consumed.update(stamps)
            frames = [views[s].data[0] if s in views else None for s in self.workers]
            try:
                _, _, rotation = self.tracker.measure(
                    frames, stamps, history={s:self.workers[s].recent_frames() for s in views})
            except TrackingGap:
                continue
            slots = self.tracker.used_slots
            self.last_stamp = stamps[min(slots)]
            self.consumed.update(stamps)
            self.positions += 1
            if rotation is not None:
                return Result(self.last_stamp, self.tracker.last, slots)
            break
        return None


def arrivals(folder, slot, times, first, last, stride, phase, stack, anchor, warmup_ns):
    start = int(times.searchsorted(first))
    stop = int(times.searchsorted(last, side='right'))
    switch = min(stop, int(times.searchsorted(first + warmup_ns)))
    sparse = range(switch+phase, stop, stride)
    extra = []
    if anchor is not None:
        idx = anchor['frame']
        if not start <= idx < stop:
            raise ValueError(f'CAM {slot} anchor is outside the replay interval')
        if idx >= switch and idx not in sparse:
            extra.append(idx)
    indices = heapq.merge(range(start, switch), sparse, extra)
    cap = cv2.VideoCapture(str(folder/f'camera_{slot}.avi'))
    stack.callback(cap.release)
    if not cap.isOpened():
        raise OSError(f'cannot open CAM {slot} AVI')
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    position = start
    for i in indices:
        while position < i:
            if not cap.grab():
                raise OSError(f'CAM {slot} AVI ends before frame {i}')
            position += 1
        ok, frame = cap.read()
        if not ok:
            raise OSError(f'cannot read CAM {slot} frame {i}')
        position += 1
        yield int(times[i]), slot, int(i), frame


def stats(values):
    return [round(float(x), 2) for x in np.percentile(values, [50,95])] if values else []


def columns(result, origin):
    if result is None:
        return [''] * 8
    pose = result.pose
    return [(result.stamp-origin)/1e9, '+'.join(map(str,result.slots)), *(pose.translation*1000),
            *np.degrees(cv2.Rodrigues(pose.rotation)[0].ravel())]


def replay(args):
    folder = args.folder
    session = load_json(folder/'session.json')
    calibration = load_json(folder/'calibration.json')
    if session['status'] != 'completed':
        raise ValueError('replay requires a completed recording')
    anchors = {int(k):v for k,v in load_json(args.anchors).items()} if args.anchors else None
    rig = calibration['rig']
    engine = AsyncPose(rig, args.window_ms, anchors)
    slots = list(engine.cameras)
    for s in slots:
        camera = session['cameras'][str(s)]
        if (camera['device']['path'] != calibration['meta']['devices'][s-1]
                or camera['actual']['size_px'] != rig['size']):
            raise ValueError(f'CAM {s} does not match the saved calibration')
    times = {s:timestamps(folder,s) for s in slots}
    for t in times.values():
        if not len(t) or np.any(np.diff(t) <= 0):
            raise ValueError('expected strictly increasing per-camera timestamps')
    origin = session['start_monotonic_ns']
    first = origin + round(args.start * 1e9)
    last = min(origin + round(args.end * 1e9), max(int(t[-1]) for t in times.values()))
    if last <= first:
        raise ValueError('interval is outside the recording')
    control = StudioControl(rig, slots, args.raw_window_ms) if args.baseline else None
    counts = {s:Counter() for s in slots}
    outputs, pairs = Counter(ticks=0, fusion=0, studio_rotation=0, both=0), Counter()
    latency, timing, distance, rotation = [], [], [], []
    miss_run = longest = 0
    step = round(1e9/args.hz)
    with ExitStack() as stack:
        writer = None
        if args.csv:
            writer = csv.writer(stack.enter_context(args.csv.open('x', newline='', encoding='utf8')))
            fields = ['time_s','slots','x_mm','y_mm','z_mm','rx_deg','ry_deg','rz_deg']
            writer.writerow(['tick_s']+[p+'_'+f for p in ('fusion','studio') for f in fields]+['pose_frame_slot'])
        streams = [arrivals(folder,s,times[s],first,last,args.stride,args.phase[s-1],stack,
                            (anchors or {}).get(s), round(args.warmup*1e9)) for s in slots]
        events = heapq.merge(*streams, key=lambda e:e[:2])
        event = next(events, None)
        for tick in range(first + step, last+1, step):
            while event is not None and event[0] <= tick:
                stamp,s,index,frame = event
                seconds = (stamp-origin)/1e9
                if not any(s == d and begin <= seconds < end for d,begin,end in args.drop):
                    if control:
                        control.workers[s].frames.append((stamp,index,0,frame))
                    counts[s]['frames'] += 1
                    start = perf_counter()
                    estimate = engine.observe(s,index,frame,stamp)
                    timing.append((perf_counter()-start)*1000)
                    if estimate:
                        counts[s][estimate.method] += 1
                event = next(events, None)
            result = engine.fusion.poll(tick)
            studio = control.poll(tick) if control else None
            outputs['ticks'] += 1
            if result:
                outputs['fusion'] += 1
                pairs['+'.join(map(str,result.slots))] += 1
                latency.append((tick-result.stamp)/1e6)
                miss_run = 0
            else:
                miss_run += 1
                longest = max(longest, miss_run)
            if studio:
                outputs['studio_rotation'] += 1
            if result and studio:
                outputs['both'] += 1
                if abs(studio.stamp-result.stamp) <= 25_000_000:
                    distance.append(1000*np.linalg.norm(result.pose.translation-studio.pose.translation))
                    rotation.append(angle(result.pose.rotation,studio.pose.rotation))
            if writer:
                writer.writerow([(tick-origin)/1e9]+columns(result,origin)+columns(studio,origin)+[1])
    return dict(pose_frame_slot=1, outputs=dict(outputs), camera=counts, fusion_slots=dict(pairs),
                initial_pair=engine.seed_slots, initialized=sorted(engine.initialized),
                studio_positions=control.positions if control else None, longest_empty_ticks=longest,
                output_age_ms_p50_p95=stats(latency), camera_compute_ms_p50_p95=stats(timing),
                comparisons_within_25ms=len(distance), difference_mm_p50_p95=stats(distance),
                difference_deg_p50_p95=stats(rotation))


def drop_interval(spec):
    try:
        s, a, b = spec.split(':')
        slot, begin, end = int(s), float(a), float(b)
        if slot not in (1,2,3) or not 0 <= begin < end:
            raise ValueError
        return slot, begin, end
    except ValueError:
        raise argparse.ArgumentTypeError('use SLOT:START_SECONDS:END_SECONDS') from None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--start', type=float, default=0)
    parser.add_argument('--end', type=float, required=True)
    parser.add_argument('--stride', type=int, default=1, help='keep every Nth image of each individual camera')
    parser.add_argument('--phase', type=int, nargs=3, default=(0,0,0), help='subsampling offsets per slot')
    parser.add_argument('--warmup', type=float, default=0, help='seconds of full-rate input before subsampling')
    parser.add_argument('--hz', type=float, default=15, help='poll rate for both estimators')
    parser.add_argument('--window-ms', type=float, default=80)
    parser.add_argument('--drop', action='append', type=drop_interval, default=[])
    parser.add_argument('--anchors', type=Path, help='independently labelled per-camera reference frames')
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--raw-window-ms', type=float, default=40, help='raw image skew limit for baseline')
    parser.add_argument('--csv', type=Path, help='new path for per-tick poses')
    args = parser.parse_args()
    if not (0 <= args.start < args.end and 0 <= args.warmup and 0 < args.hz <= 1000 and args.stride >= 1
            and 0 < args.raw_window_ms <= 350 and all(0 <= phase < args.stride for phase in args.phase)):
        parser.error('check interval, stride, poll rate and per-camera phase')
    cv2.setNumThreads(2)
    cv2.setRNGSeed(7)
    print(json.dumps(replay(args), indent=2))
