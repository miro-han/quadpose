"""Compare the CAM 01 orientations exported by experiments.async_pose.replay --baseline."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from rig.rotation_angles import camera1_rotation_vector


def read_pose(row, source):
    stamp = row[source + '_time_s']
    if not stamp:
        return None
    vector = [float(row[f'{source}_r{axis}_deg']) for axis in 'xyz']
    rotation = cv2.Rodrigues(np.deg2rad(vector))[0]
    center = np.array([float(row[f'{source}_{axis}_mm']) for axis in 'xyz'])
    return float(stamp), rotation, center


def mean_rotation(rotations):
    u, _, vt = np.linalg.svd(np.sum(rotations, axis=0))
    u[:, -1] *= np.linalg.det(u @ vt)
    return u @ vt


def percentiles(values):
    return np.percentile(values, [50, 95]).round(3).tolist()


def compare(path, reference, target):
    pairs = []
    ticks = studio_count = fusion_count = both = 0
    last_fusion = None
    with path.open(newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            if int(row['pose_frame_slot']) != 1:
                raise ValueError('Expected CAM 01 coordinates')
            ticks += 1
            studio, fusion = (read_pose(row, source) for source in ('studio', 'fusion'))
            if studio is not None:
                studio_count += 1
            if fusion is not None:
                fusion_count += 1
                last_fusion = fusion[0]
            if studio is not None and fusion is not None:
                both += 1
                if abs(studio[0] - fusion[0]) <= .025:
                    pairs.append((studio, fusion))
    result = dict(ticks=ticks, studio=studio_count, fusion=fusion_count, both=both,
                  paired_within_25ms=len(pairs), last_fusion_s=last_fusion)
    if not pairs:
        return result
    result['rotation_difference_deg_p50_p95'] = percentiles([
        np.linalg.norm(camera1_rotation_vector(a[1], b[1])) for a, b in pairs])
    result['center_difference_mm_p50_p95'] = percentiles([
        np.linalg.norm(a[2] - b[2]) for a, b in pairs])
    stationary = [(a, b) for a, b in pairs if all(reference[0] <= pose[0] <= reference[1] for pose in (a, b))]
    result['paired_reference_samples'] = len(stationary)
    if not stationary:
        return result
    origins = [mean_rotation([pose[1] for pose in side]) for side in zip(*stationary)]
    deltas = [(a[1] @ origins[0].T, b[1] @ origins[1].T) for a, b in pairs]
    result['segment_difference_deg_p50_p95'] = percentiles([
        np.linalg.norm(camera1_rotation_vector(a, b)) for a, b in deltas])
    index = min(range(len(pairs)), key=lambda i: max(abs(pose[0] - target) for pose in pairs[i]))
    result['nearest_pair_times_s'] = [pose[0] for pose in pairs[index]]
    result['nearest_segment_xyz_deg'] = [camera1_rotation_vector(origin, pose[1]).round(3).tolist()
                                         for origin, pose in zip(origins, pairs[index])]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--reference', required=True, nargs=2, type=float, metavar=('START_S', 'END_S'))
    parser.add_argument('--at', required=True, type=float, help='find the paired estimates nearest this time in seconds')
    args = parser.parse_args()
    if args.reference[1] <= args.reference[0]:
        parser.error('reference interval must have positive duration')
    print(json.dumps(compare(args.csv, args.reference, args.at), indent=2))
