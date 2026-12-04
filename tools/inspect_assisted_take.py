"""Summarize the source, age and longest rotation gap in a completed Studio take."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def summarize(folder):
    session = json.loads((folder/'session.json').read_text(encoding='utf-8-sig'))
    if session['status'] != 'completed':
        raise ValueError('녹화 저장 완료 후 실행하세요.')
    calibration = json.loads((folder/'calibration.json').read_text(encoding='utf-8-sig'))
    duration = (session['stop_monotonic_ns']-session['start_monotonic_ns'])/1e9
    times = {1:[], 2:[], 3:[]}
    ages = {1:[], 2:[], 3:[]}
    with (folder/'motion_pose.csv').open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if 'pose_source' not in (reader.fieldnames or []):
            raise ValueError('측정 경로를 기록한 통합 Studio 녹화를 선택하세요.')
        for row in reader:
            source = float(row['pose_source'])
            if source in times:
                times[source].append(float(row['time_s']))
                age = float(row['output_age_ms'])
                if np.isfinite(age):
                    ages[source].append(age)
    def longest_gap(measured):
        return round(float(np.diff([0., *sorted(measured), duration]).max()), 3)
    return dict(take=folder.name, assist_enabled=calibration.get('assist_enabled'), duration_s=round(duration,3),
                primary=len(times[1]), assist=len(times[2]), position_only=len(times[3]),
                longest_rotation_gap_s=dict(primary=longest_gap(times[1]), published=longest_gap(times[1]+times[2])),
                age_p50_p95_ms={name:np.percentile(ages[s],[50,95]).round(1).tolist() if ages[s] else []
                                for s,name in [(1,'primary'),(2,'assist')]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(json.dumps(summarize(parser.parse_args().folder), ensure_ascii=False, indent=2))
