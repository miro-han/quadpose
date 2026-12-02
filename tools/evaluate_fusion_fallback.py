"""Evaluate primary-first handover on paired CAM 01 replay CSVs, without using future poses online."""
import argparse
from bisect import bisect_left
from contextlib import ExitStack
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from rig.rotation_angles import camera1_rotation_vector
from tools.compare_fusion_rotation import read_pose


def difference(first, second):
    return (float(np.linalg.norm(camera1_rotation_vector(first[1], second[1]))),
            float(np.linalg.norm(first[2] - second[2])))


def historical_reference(stamp, stamps, primary):
    """Offline cross-check only. Require primary poses within 200 ms on both sides."""
    index = bisect_left(stamps, stamp)
    if index < len(stamps) and stamps[index] == stamp:
        return primary[index]
    if index == 0 or index == len(stamps):
        return None
    a, b = primary[index - 1:index + 1]
    if stamp - a[0] > .2 or b[0] - stamp > .2:
        return None
    weight = (stamp - a[0]) / (b[0] - a[0])
    rotation = cv2.Rodrigues(a[1].T @ b[1])[0]
    return stamp, a[1] @ cv2.Rodrigues(weight * rotation)[0], (1-weight)*a[2] + weight*b[2]


def evaluate(path, max_age_ms=80):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = []
        for row in csv.DictReader(stream):
            if int(row['pose_frame_slot']) != 1:
                raise ValueError('Expected CAM 01 poses')
            rows.append((float(row['tick_s']), read_pose(row, 'studio'), read_pose(row, 'fusion')))
    primary = [s for _, s, _ in rows if s is not None]
    stamps = [s[0] for s in primary]
    if any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError('Primary timestamps must increase')
    counts = dict(ticks=len(rows), primary=len(primary), fusion=0, both=0, fusion_only=0,
                  gated_additions=0, skipped_return=0, near_pairs=0, agree=0)
    last_agreement = last_output = -np.inf
    max_empty = [0, 0]
    empty = [0, 0]
    paired_errors, additions = [], []
    for tick, s, f in rows:
        if f is not None:
            counts['fusion'] += 1
        if s is not None and f is not None:
            counts['both'] += 1
            if abs(s[0] - f[0]) <= .025:
                counts['near_pairs'] += 1
                error = difference(s, f)
                paired_errors.append(error)
                if error[0] <= 5 and error[1] <= 5:
                    last_agreement = min(s[0], f[0])
                    counts['agree'] += 1
                else:
                    last_agreement = -np.inf
        output = None
        if s is not None:
            if s[0] > last_output:
                output = s
            else:
                counts['skipped_return'] += 1
        elif f is not None:
            counts['fusion_only'] += 1
            eligible = (f[0] > last_output and 0 <= tick-f[0] <= max_age_ms/1000
                        and 0 <= f[0]-last_agreement <= .5)
            if eligible:
                counts['gated_additions'] += 1
                output = f
            reference = historical_reference(f[0], stamps, primary)
            additions.append(dict(tick=tick, time=f[0], gated=eligible,
                                  error=difference(reference, f) if reference is not None else None))
        if output is not None:
            last_output = output[0]
        for i, pose in enumerate((s, output)):
            empty[i] = empty[i]+1 if pose is None else 0
            max_empty[i] = max(max_empty[i], empty[i])
    counts['max_empty_ticks_primary_gated'] = max_empty
    return counts, paired_errors, additions


def check_unused_views(path, take):
    """Check the fused box outline on a camera omitted from that fusion output."""
    from pose.fusion import Pose
    from rig.frame_detector import FrameDetector, SCALE, protrudes_into_background
    from rig.silhouette_pose import observed_edges
    from tools.motion_results import timestamps

    calibration = json.loads((take/'calibration.json').read_text(encoding='utf-8-sig'))
    session = json.loads((take/'session.json').read_text(encoding='utf-8-sig'))
    detector = FrameDetector(calibration['rig'])
    origin = session['start_monotonic_ns']
    times = {s: (timestamps(take, s)-origin)/1e9 for s in range(1, len(detector.cameras)+1)}
    checks = {}
    with ExitStack() as stack:
        captures = {}
        stream = stack.enter_context(path.open(encoding='utf-8-sig', newline=''))
        for row in csv.DictReader(stream):
            if row['studio_time_s'] or not row['fusion_time_s']:
                continue
            seconds, rotation, center = read_pose(row, 'fusion')
            pose = Pose(rotation, center/1000)
            slots = set(map(int, row['fusion_slots'].split('+')))
            for slot in times.keys() - slots:
                stamps = times[slot]
                j = int(stamps.searchsorted(seconds))
                index = min(range(max(0, j-1), min(len(stamps), j+1)), key=lambda i: abs(stamps[i]-seconds))
                if abs(stamps[index]-seconds) > .025:
                    continue
                if slot not in captures:
                    captures[slot] = cv2.VideoCapture(str(take/f'camera_{slot}.avi'))
                    stack.callback(captures[slot].release)
                cap = captures[slot]
                if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = cap.read()
                if not ok:
                    raise OSError(f'Cannot read CAM {slot} frame {index}')
                gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None,
                                  fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
                gradients = (cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1),
                             cv2.Canny(gray, 25, 65))
                _, _, _, supported = observed_edges(detector, pose, slot-1, gradients, SCALE)
                pixels = detector.geometry.pixels(pose, slot-1)
                checks[float(row['tick_s'])] = bool(supported and not protrudes_into_background(gray, pixels))
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='+', type=Path)
    parser.add_argument('--max-age-ms', type=float, default=80)
    parser.add_argument('--take', type=Path, help='recording corresponding to the supplied CSVs, for held-out image checks')
    args = parser.parse_args()
    for path in args.csv:
        counts, pairs, additions = evaluate(path, args.max_age_ms)
        counts['paired_p95_deg_mm'] = np.percentile(pairs, 95, axis=0).tolist() if pairs else None
        checked = [a['error'] for a in additions if a['gated'] and a['error'] is not None]
        counts['bracketed_additions'] = len(checked)
        counts['bracketed_within_5deg_5mm'] = sum(a <= 5 and b <= 5 for a, b in checked)
        if args.take:
            support = check_unused_views(path, args.take)
            counts['unused_view_tested_passed'] = [len(support), sum(support.values())]
            gated = [support[a['tick']] for a in additions if a['gated'] and a['tick'] in support]
            counts['gated_unused_view_tested_passed'] = [len(gated), sum(gated)]
        print(json.dumps(dict(file=path.name, **counts)))
