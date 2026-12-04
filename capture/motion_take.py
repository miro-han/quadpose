"""Join poses measured during a take to the raw frames the recorder actually saved."""
import numpy as np

from capture.replay import timestamps
from tools.motion_results import FIELDS, save
from rig.live_cuboid import table_heading
from rig.take_coordinates import QUAT_FIELDS, camera_quaternion


class MotionTake:
    def __init__(self, recording):
        self.recording = recording
        self.samples = {}
        self.chart_error = None
        self.slots = tuple(sorted(recording.counts))

    def measure(self, tracker, views, initial, edges_only):
        left,right = views[1].data,views[2].data
        result = tracker.measure(left[0],right[0],initial,edges_only=edges_only)
        self.add_result(tracker, views, result)
        return result

    def add_result(self, tracker, views, result, segment=None, segment_id=None):
        _,delta,angles = result
        reference = getattr(tracker, 'rotation_origin', tracker.origin)
        heading = table_heading(reference.rotation, tracker.last.rotation) if angles is not None else np.nan
        stamps = {i: v.data[2] for i, v in views.items()}
        self.add_sample(stamps[min(stamps)], stamps, delta, angles, heading, tracker.last.translation * 1000,
                        segment, segment_id, 'primary' if angles is not None else 'position_only',
                        quaternion=camera_quaternion(tracker.last.rotation) if angles is not None else None)

    def add_sample(self, stamp, stamps, delta, angles, heading, center, segment, segment_id,
                   source, age_ms=None, brackets=None, quaternion=None):
        self.samples[stamp] = (stamps, delta, angles if angles is not None else (np.nan,)*3,
                               heading, center, segment, segment_id, source, age_ms, brackets or {}, quaternion)

    def finish(self):
        rec = self.recording
        rec.done.wait()
        if rec.error:
            raise OSError(rec.error)
        times = {s: timestamps(rec.folder,s) for s in self.slots}
        lookup = {s: {t:i for i,t in enumerate(ts)} for s,ts in times.items()}
        fields = (*FIELDS, *(('camera3_frame',) if 3 in times else ()),
                  'segment_x_deg', 'segment_y_deg', 'segment_z_deg', 'segment_id', 'pose_source',
                  'output_age_ms', *(f'camera{s}_{side}_frame' for s in times for side in ('before','after')),
                  *QUAT_FIELDS, 'used_camera_mask')
        segment_col = fields.index('segment_x_deg')
        columns = {s:fields.index(f'camera{s}_frame') for s in times}
        rows, pair_times = {}, []
        for stamp, (sources, delta, angles, heading, center, segment, segment_id, source, age, brackets, quaternion) in self.samples.items():
            if (not all(t in lookup[s] for s,t in sources.items()) or
                    not all(t in lookup[s] for s,pair in brackets.items() for t in pair)):
                continue
            row = np.full(len(fields),np.nan)
            row[3:len(FIELDS)] = (*delta,*angles,heading,*center)
            if quaternion is not None:
                start = fields.index(QUAT_FIELDS[0])
                row[start:start+4] = quaternion
            if segment is not None:
                row[segment_col:segment_col+4] = (*segment, segment_id)
            row[fields.index('pose_source')] = {'primary':1, 'assist':2, 'position_only':3}[source]
            if age is not None:
                row[fields.index('output_age_ms')] = age
            for s,t in sources.items():
                row[columns[s]] = lookup[s][t]
                before, after = brackets.get(s, (t,t))
                j = fields.index(f'camera{s}_before_frame')
                row[j:j+2] = lookup[s][before], lookup[s][after]
            row[-1] = sum(1 << (s-1) for s in sources)
            rows[stamp] = row
            if sources.get(1) != stamp:
                pair_times.append(stamp)
        # Keep unmeasured CAM 01 ticks as gaps, without introducing a false
        # gap next to a genuine 02+03 event. All raw clocks remain in their CSVs.
        pairs = np.array(sorted(pair_times),dtype=np.int64)
        for i,stamp in enumerate(times[1]):
            if stamp in rows:
                continue
            j = pairs.searchsorted(stamp)
            if any(abs(stamp-pairs[k]) <= 40_000_000 for k in (j-1,j) if 0 <= k < len(pairs)):
                continue
            row = np.full(len(fields),np.nan)
            row[1], row[-1] = i, 0
            rows[stamp] = row
        stamps = sorted(rows)
        data = np.array([rows[t] for t in stamps]).reshape(-1,len(fields))
        data[:,0] = (np.asarray(stamps)-rec.start_ns)/1e9
        duration = (rec.stop_ns-rec.start_ns)/1e9
        self.chart_error = save(rec.folder,data,duration,fields=fields)
        return rec.folder,duration,int(np.isfinite(data[:,3]).sum())
