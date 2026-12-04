"""Primary measurements shared by live and recorded camera arrivals."""
from dataclasses import dataclass

from capture.live_board import BoardFrame
from rig.box_motion import TrackingGap


def view_stamps(views):
    return {slot: view.data[2] for slot, view in views.items()}


@dataclass(frozen=True)
class PrimaryMeasurement:
    result: tuple
    views: dict[int, BoardFrame]
    consumed: dict[int, int]
    candidate: dict[int, BoardFrame]

    @property
    def stamp(self):
        return self.views[min(self.views)].data[2]

    @property
    def has_rotation(self):
        return self.result[2] is not None


def measure_candidates(tracker, workers, candidates, *, history_slots=None):
    """Try bundles in order. The caller reserves the first bundle before measurement.

    By default pass histories from each candidate only. Appearance trackers
    pass False because they do not consume camera flow histories.
    """
    last_gap = TrackingGap('사용할 수 있는 자세 관측이 없습니다.')
    for candidate in candidates:
        frames = [candidate[s].data[0] if s in candidate else None for s in workers]
        stamps = view_stamps(candidate)
        try:
            if history_slots is False:
                result = tracker.measure(frames, stamps)
            else:
                history = {s: workers[s].recent_frames()
                           for s in (candidate if history_slots is None else history_slots)}
                result = tracker.measure(frames, stamps, history=history)
        except TrackingGap as gap:
            last_gap = gap
            continue
        return PrimaryMeasurement(result, {s: candidate[s] for s in tracker.used_slots}, stamps, candidate)
    raise last_gap
