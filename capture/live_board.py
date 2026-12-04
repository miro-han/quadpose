"""Select synchronized camera frames and inspect calibration boards."""
import time
from itertools import combinations, product
from pathlib import Path
from dataclasses import dataclass

import cv2

from capture.calibration_video import CALIBRATION_SKEW_NS, STATIC_BOARD_SKEW_NS
from rig.box_pair import checker_corners


@dataclass(eq=False)
class BoardFrame:
    device: dict
    actual: dict
    last_wall_ns: int
    data: tuple

    def snapshot(self):
        return self.data


def inspect_views(views, *, fast=False):
    return {slot: checker_corners(view.data[0], fast=fast) for slot, view in views.items()}


def store_pair_images(directory, frames, sample):
    folder = Path(directory) / 'captures' / str(time.time_ns())
    folder.mkdir(parents=True)
    sample['images'] = []
    for i, frame in enumerate(frames, 1):
        path = folder / f'camera_{i}.png'
        ok, encoded = cv2.imencode('.png', frame)
        if not ok:
            raise ValueError('보정판 PNG 저장 실패')
        path.write_bytes(encoded.tobytes())
        sample['images'].append(str(path.relative_to(directory)))


def black_frame(frame):
    pixels = frame[::16, ::16]
    return pixels.max() < 12


def _select_views(workers, consumed, now, target_skew_ns, limit_ns, *, subset=False, oldest_before=None):
    slots = sorted(workers)
    if not subset and slots not in ([1,2], [1,2,3]):
        return {}, None
    fresh = [[f for f in workers[i].recent_frames()
              if f[0]>consumed.get(i,0) and 0<=now-f[0]<350_000_000
              and not black_frame(f[3])] for i in slots]
    best = None
    best_key = None
    min_skew = None
    for frames in product(*fresh):
        stamps = [f[0] for f in frames]
        if oldest_before is not None and min(stamps) > oldest_before:
            continue
        skew = max(stamps) - min(stamps)
        min_skew = skew if min_skew is None else min(min_skew, skew)
        if skew > limit_ns:
            continue
        # Prefer the latest tight tuple. Among relaxed candidates choose minimum skew first.
        key = (0, -min(stamps), skew) if skew <= target_skew_ns else (1, skew, -min(stamps))
        if best_key is None or key < best_key:
            best_key, best = key, frames
    if best is None:
        return {}, min_skew/1e6 if min_skew is not None else None
    views = {i:BoardFrame(workers[i].device,dict(workers[i].actual),wall,(frame,seq,stamp,0,'연결됨',''))
             for i,(stamp,seq,wall,frame) in zip(slots,best)}
    stamps = [f[0] for f in best]
    return views, (max(stamps)-min(stamps))/1e6


def synchronized_views(workers, consumed, now, max_skew_ns=40_000_000):
    return _select_views(workers, consumed, now, max_skew_ns, max_skew_ns)[0]


def tracking_view_sets(workers, consumed, now, last_stamp=0, *, max_skew_ns=40_000_000):
    # All participating timestamps move forward, including across a change
    # of the reference camera. Allow the third camera one sync window to arrive.
    after = {slot: max(consumed.get(slot, 0), last_stamp) for slot in workers}
    target = min(40_000_000, max_skew_ns)
    full, _ = _select_views(workers, after, now, target, max_skew_ns)
    if full:
        return [full]
    pairs = []
    for ids in combinations(sorted(workers), 2):
        remaining = [w.snapshot()[2] for s,w in workers.items() if s not in ids]
        cutoff = now-40_000_000 if any(now-t <= 80_000_000 for t in remaining) else None
        pair, _ = _select_views({i: workers[i] for i in ids}, after, now,
                                target, max_skew_ns, subset=True, oldest_before=cutoff)
        if pair:
            stamps = [v.data[2] for v in pair.values()]
            pairs.append((min(stamps), max(stamps)-min(stamps), pair))
    return [p for _,_,p in sorted(pairs, key=lambda item: (-item[0], item[1]))]


def calibration_views(workers, consumed, now):
    """Candidate samples; VideoSampler must establish a stationary board before acceptance."""
    return _select_views(workers, consumed, now, CALIBRATION_SKEW_NS, STATIC_BOARD_SKEW_NS)
