"""Select distinct observations from one two-camera recording session."""
import csv
from contextlib import ExitStack

import cv2
import numpy as np

from rig.box_pair import checker_corners, grid_distance, solve_pair


CALIBRATION_SKEW_NS = 35_000_000
STATIC_BOARD_SKEW_NS = 120_000_000
BOARD_HOLD_NS = 350_000_000
MAX_HOLD_GAP_NS = 1_000_000_000


def solve_recorded(samples, meta, directory, recording=None):
    """Use stored host timestamps, including those from held sequential poses."""
    if recording and not recording.done.wait(30):
        raise ValueError('녹화 파일 마무리가 지연됐습니다. 저장 후 다시 계산하세요.')
    sources, prepared = {}, []
    counts = dict(video_frames=0, saved_frame_fallbacks=0)
    with ExitStack() as resources:
        for sample in samples:
            if 'video_session' not in sample:
                prepared.append(sample)
                continue
            xy = []
            for slot,stamp in enumerate(sample['host_monotonic_ns'],1):
                folder = directory / sample['video_session']
                key = folder,slot
                if key not in sources:
                    index = {}
                    csv_path = folder / f'camera_{slot}_timestamps.csv'
                    if csv_path.is_file():
                        with csv_path.open(encoding='utf8',newline='') as stream:
                            index = {int(row['host_monotonic_ns']):int(row['video_frame_index'])
                                     for row in csv.DictReader(stream)}
                    cap = cv2.VideoCapture(str(folder / f'camera_{slot}.avi'))
                    resources.callback(cap.release)
                    sources[key] = cap,index
                cap,index = sources[key]
                points = None
                if stamp in index and cap.set(cv2.CAP_PROP_POS_FRAMES,index[stamp]):
                    ok,frame = cap.read()
                    if ok:
                        points = checker_corners(frame,exhaustive=True)
                if points is None:
                    # A full writer queue can drop a frame. The selected lossless PNG
                    # is from that exact observation, including its original timestamp.
                    path = directory / sample['images'][slot-1]
                    frame = cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
                    points = checker_corners(frame) if frame is not None else None
                    if points is None:
                        raise ValueError(f'{slot}번 선택 프레임의 교점을 복원할 수 없습니다.')
                    counts['saved_frame_fallbacks'] += 1
                else:
                    counts['video_frames'] += 1
                xy.append(points.tolist())
            prepared.append(dict(sample,xy=xy))
    rig = solve_pair(prepared,meta)
    rig['calibration_sources'] = counts
    return rig


class VideoSampler:
    def __init__(self):
        self.anchor = {}
        self.first = self.second = None
        self.last_accept_ns = 0
        self.hold_stamps = {}
        self.hold_count = 0

    def reset_pose(self):
        self.anchor.clear()
        self.hold_stamps.clear()
        self.hold_count = 0
        self.first = self.second = None

    def stable(self, slot, stamp, corners):
        old = self.anchor.get(slot)
        if old is None or grid_distance(old[1],corners)>2.5:
            self.anchor[slot] = stamp,corners
            return False
        return stamp-old[0]>=350_000_000

    def held_in_all_views(self, validated):
        stamps = {slot: view.data[2] for slot,(view,_) in validated.items()}
        if self.hold_stamps == stamps:
            return False
        continuous = self.hold_stamps.keys() == stamps.keys() and all(
            0 < stamp-self.hold_stamps[slot] <= MAX_HOLD_GAP_NS for slot,stamp in stamps.items())
        if not continuous or any(grid_distance(self.anchor[i][1],pts)>2.5 for i,(_,pts) in validated.items()):
            self.anchor = {i: (stamps[i], pts.copy()) for i,(_,pts) in validated.items()}
            self.hold_count = 0
        self.hold_stamps = stamps
        self.hold_count += 1
        # Every camera must cover the same stationary interval despite its exposure phase.
        common_hold_ns = min(stamps.values()) - max(stamp for stamp,_ in self.anchor.values())
        return self.hold_count >= 3 and common_hold_ns >= BOARD_HOLD_NS

    def select(self, validated, samples, require_stable=False):
        slots = set(validated)
        single = len(slots)==1
        if require_stable and slots not in ({1,2}, {1,2,3}):
            self.reset_pose()
            return 'wait','모든 카메라에 체커보드 전체가 보이도록 놓으세요.'
        for i,(view,pts) in validated.items():
            x,y,w,h = cv2.boundingRect(np.float32(pts))
            crop = view.data[0][y:y+h,x:x+w]
            if not crop.size or cv2.Laplacian(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),cv2.CV_32F).var()<20:
                if require_stable:
                    self.reset_pose()
                else:
                    self.anchor.pop(i,None)
                return 'wait',f'CAM {i:02}에서 보정판이 흐립니다. 판을 멈추고 초점을 확인하세요.'
            if single and not self.stable(i,view.data[2],pts):
                return 'wait','같은 자세를 유지하세요. 두 카메라를 차례로 확인합니다.'
        if slots in ({1,2}, {1,2,3}):
            left,right = validated[1],validated[2]
            stamps = [v.data[2] for v,_ in validated.values()]
            limit = STATIC_BOARD_SKEW_NS if require_stable else CALIBRATION_SKEW_NS
            if max(stamps)-min(stamps)>limit:
                if require_stable:
                    self.reset_pose()
                return 'wait','같은 시각의 카메라 영상을 기다립니다.'
            if require_stable and not self.held_in_all_views(validated):
                return 'wait','보정판을 현재 위치에서 약 1초간 고정하세요.'
        elif slots=={1} and self.second is not None:
            left,right = self.first,self.second
            if grid_distance(left[1],validated[1][1])>3:
                self.reset_pose()
                return 'wait','전환 중 판이 움직였습니다. 같은 위치에서 다시 멈춰 주세요.'
        elif slots=={2} and self.first is not None:
            self.second = validated[2]
            self.anchor.clear()
            return 'switch1','판 고정 · 1번에서 위치를 마지막으로 확인합니다.'
        elif slots=={1}:
            left,right = validated[1],None
        else:
            return 'wait','두 카메라를 확인하는 중입니다.'
        stamp, pts = left[0].data[2],left[1]
        width = np.linalg.norm(np.ptp(pts,axis=0))
        if stamp-self.last_accept_ns<500_000_000 or any(
                grid_distance(s['xy'][0],pts)<max(10,.055*width) for s in samples):
            return 'wait','이미 담은 자세입니다. 판을 상하좌우로 옮기거나 기울이세요.'
        if right is None:
            self.first = left
            self.anchor.clear()
            return 'switch2','판 고정 · 2번 카메라 촬영 중입니다.'
        self.last_accept_ns = stamp
        self.reset_pose()
        return 'accept',validated if not single else {1:left,2:right}
