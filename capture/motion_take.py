"""Join poses measured during a take to the raw frames the recorder actually saved."""
import numpy as np

from tools.motion_results import FIELDS, save, timestamps
from rig.live_cuboid import table_heading


class MotionTake:
    def __init__(self, recording):
        self.recording = recording
        self.samples = {}

    def measure(self, tracker, views, initial, edges_only):
        left,right = views[1].data,views[2].data
        result = tracker.measure(left[0],right[0],initial,edges_only=edges_only)
        self.add_result(tracker, views, result)
        return result

    def add_result(self, tracker, views, result):
        left,right = views[1].data,views[2].data
        _,delta,angles = result
        heading = table_heading(tracker.origin.rotation,tracker.last.rotation)
        self.samples[left[2]] = (right[2],delta,angles,heading,tracker.last.translation * 1000)

    def finish(self):
        rec = self.recording
        rec.done.wait()
        if rec.error:
            raise OSError(rec.error)
        left = timestamps(rec.folder,1)
        right = {t:i for i,t in enumerate(timestamps(rec.folder,2))}
        data = np.full((len(left),len(FIELDS)),np.nan)
        data[:,0] = (left-rec.start_ns)/1e9
        data[:,1] = np.arange(len(left))
        for i,stamp in enumerate(left):
            sample = self.samples.get(stamp)
            if sample is not None and sample[0] in right:
                data[i,2:] = (right[sample[0]],*sample[1],*sample[2],sample[3],*sample[4])
        duration = (rec.stop_ns-rec.start_ns)/1e9
        save(rec.folder,data,duration)
        return rec.folder,duration,int(np.isfinite(data[:,3]).sum())
