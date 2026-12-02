"""Metric stereo calibration for stationary pairs and appearance-guided box transfer."""
import uuid
import cv2
import numpy as np


BOX_M = np.array([.100, .100, .050])
MIN_PAIRS = 12
PLAIN_BOARD = dict(kind='checkerboard', inner_cols=8, inner_rows=6, square_m=.025)


def board():
    return cv2.aruco.CharucoBoard((7, 5), .025, .018,
                                 cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))


def pair_info(workers):
    if not {1, 2}.issubset(workers):
        raise ValueError('1번과 2번 카메라를 모두 선택하세요.')
    frames, devices, sizes = [], [], []
    for slot in (1, 2):
        worker = workers[slot]
        image = worker.snapshot()[0]
        if image is None:
            raise ValueError(f'{slot}번 영상 수신 실패')
        frames.append(image)
        devices.append(worker.device['path'])
        sizes.append([image.shape[1], image.shape[0]])
    if sizes[0] != sizes[1] or devices[0] == devices[1]:
        raise ValueError('서로 다른 두 카메라와 동일한 촬영 해상도가 필요합니다.')
    return frames, dict(devices=devices, size=sizes[0])


def checker_corners(frame, exhaustive=False):
    cols, rows = PLAIN_BOARD['inner_cols'], PLAIN_BOARD['inner_rows']
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ok, corners, meta = cv2.findChessboardCornersSBWithMeta(
        gray, (cols, rows), cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_LARGER)
    if ok and meta.shape == (rows, cols):
        return corners.reshape(-1, 2)
    if ok and meta.shape == (cols, rows):
        return corners.reshape(cols, rows, 2).transpose(1, 0, 2).reshape(-1, 2)
    if exhaustive:
        ok, corners = cv2.findChessboardCornersSB(gray,(cols,rows),cv2.CALIB_CB_EXHAUSTIVE)
        if ok:
            return corners.reshape(-1,2)
    return None


def detect_pair(frames, pattern=None):
    if pattern == PLAIN_BOARD:
        cols, rows = pattern['inner_cols'], pattern['inner_rows']
        views = []
        for i, frame in enumerate(frames, 1):
            corners = checker_corners(frame)
            if corners is None:
                raise ValueError(f'{i}번에서 8×6 교점을 찾지 못했습니다. 판 전체를 선명하게 보여 주세요.')
            views.append(corners.reshape(-1, 2).tolist())
        return dict(ids=list(range(rows*cols)), xy=views)
    if pattern is not None:
        raise ValueError('지원하지 않는 보정판입니다.')
    detector = cv2.aruco.CharucoDetector(board())
    views = []
    for i, frame in enumerate(frames, 1):
        corners, ids, _, _ = detector.detectBoard(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if ids is None or len(ids) < 10:
            raise ValueError(f'{i}번에서 보정판 교점이 부족합니다. 인쇄면을 크게 보여 주세요.')
        views.append(dict(zip(ids.ravel().tolist(), corners.reshape(-1, 2).tolist())))
    ids = sorted(views[0].keys() & views[1].keys())
    if len(ids) < 10:
        raise ValueError('두 화면에 같은 교점 10개 이상이 보이게 하세요.')
    return dict(ids=ids, xy=[[v[i] for i in ids] for v in views])


def plain_grid(pixels):
    return np.asarray(pixels).reshape(PLAIN_BOARD['inner_rows'], PLAIN_BOARD['inner_cols'], 2)


def align_plain_target(pixels, corner):
    # With unequal side lengths, one common endpoint determines both axis directions.
    row, col = corner
    grid = plain_grid(pixels)
    if row == -1:
        grid = grid[::-1]
    if col == -1:
        grid = grid[:, ::-1]
    return grid.reshape(-1, 2).tolist()


def grid_orders(pixels):
    grid = plain_grid(pixels)
    return np.ascontiguousarray([g.reshape(-1,2) for g in
                                (grid, grid[::-1], grid[:,::-1], grid[::-1,::-1])], dtype=np.float32)


def grid_distance(first, second):
    return float(np.sqrt(np.min(np.mean(np.sum((grid_orders(first)-second)**2, axis=2), axis=1))))


def orient_training_pairs(samples, xyz, cameras):
    # A plain grid has four index conventions. Only the physical correspondence
    # yields one fixed camera-to-camera transform across diverse board poses.
    k1,d1 = cameras[0]
    k2,d2 = cameras[1]
    scenes, choices, hypotheses = [], [], []
    for sample in samples:
        first,second = np.float32(sample['xy'])
        ok,rv,tv = cv2.solvePnP(xyz,first,k1,d1)
        if not ok:
            raise ValueError('1번 영상의 판 자세를 확인할 수 없습니다.')
        r1 = cv2.Rodrigues(rv)[0]
        scenes.append(xyz @ r1.T + tv.ravel())
        alternatives = grid_orders(second) if sample.get('auto_order') else second[None]
        choices.append(alternatives)
        for pattern in alternatives:
            ok,rv2,t2 = cv2.solvePnP(xyz,pattern,k2,d2)
            if ok:
                r = cv2.Rodrigues(rv2)[0] @ r1.T
                hypotheses.append((cv2.Rodrigues(r)[0], t2-r@tv))
    best_score, indices = float('inf'), None
    for rv,t in hypotheses:
        errors, selected = [], []
        for world, options in zip(scenes, choices):
            uv = cv2.projectPoints(world,rv,t,k2,d2)[0].reshape(-1,2)
            rms = np.sqrt(np.mean(np.sum((options-uv)**2,axis=2),axis=1))
            errors.append(np.min(rms))
            selected.append(np.argmin(rms))
        score = np.median(errors)
        if score < best_score:
            best_score, indices = score, selected
    if indices is None:
        raise ValueError('공통 교점 방향을 추정할 수 없습니다.')
    return [options[i] for options,i in zip(choices,indices)]


def solve_pair(samples, meta):
    if len(samples) < MIN_PAIRS:
        raise ValueError(f'현재 {len(samples)}쌍 / 최소 {MIN_PAIRS}쌍. 판 위치와 기울기를 바꿔 더 찍으세요.')
    # Reserve every sixth pair for a cross-camera check outside the fit.
    train = [s for i, s in enumerate(samples) if i % 6 != 5]
    held = [s for i, s in enumerate(samples) if i % 6 == 5]
    if meta.get('board') == PLAIN_BOARD:
        cols, rows = PLAIN_BOARD['inner_cols'], PLAIN_BOARD['inner_rows']
        xyz = np.zeros((cols*rows, 3), np.float32)
        xyz[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2) * PLAIN_BOARD['square_m']
    elif meta.get('board') is None:
        xyz = board().getChessboardCorners()
    else:
        raise ValueError('지원하지 않는 보정판입니다.')
    world = [xyz[s['ids']] for s in train]
    size = tuple(meta['size'])
    cameras, images = [], []
    for cam in (0, 1):
        points = [np.float32(s['xy'][cam]) for s in train]
        rms, K, D, rotations, _ = cv2.calibrateCamera(world, points, size, None, None)
        span = np.ptp([p.mean(0) for p in points], axis=0) / size
        normals = np.array([cv2.Rodrigues(r)[0][:, 2] for r in rotations])
        tilt = np.degrees(np.arccos(np.clip(np.abs(normals @ normals.T).min(), 0, 1)))
        if np.min(span) < .10 or tilt < 15:
            raise ValueError(f'{cam+1}번 기준으로 판을 화면 상하좌우와 다른 기울기에서 더 촬영하세요.')
        if (not np.isfinite(rms) or rms > 1.5 or not np.isfinite(D).all()
                or not (.2*size[0] < K[0,0] < 5*size[0] and .2*size[1] < K[1,1] < 5*size[1])
                or not (0 < K[0,2] < size[0] and 0 < K[1,2] < size[1])):
            raise ValueError(f'{cam+1}번 내부 보정이 불안정합니다. 흐린 표본을 확인하세요.')
        cameras.append((K, D))
        images.append(points)
    flags = cv2.CALIB_FIX_INTRINSIC
    if any(s.get('auto_order') for s in train):
        images[1] = orient_training_pairs(train,xyz,cameras)
        flags = cv2.CALIB_USE_INTRINSIC_GUESS
    rms, k1, d1, k2, d2, R, t, _, _ = cv2.stereoCalibrate(
        world, *images, *cameras[0], *cameras[1], size, flags=flags)
    for k,d in ((k1,d1),(k2,d2)):
        if (not np.isfinite(k).all() or not np.isfinite(d).all() or
                not (.2*size[0]<k[0,0]<5*size[0] and .2*size[1]<k[1,1]<5*size[1]
                     and 0<k[0,2]<size[0] and 0<k[1,2]<size[1])):
            raise ValueError('보정값이 불안정합니다. 화면 전체에 걸쳐 다른 자세를 추가하세요.')
    if not np.isfinite(rms) or rms > 2 or np.linalg.norm(t) < .03:
        raise ValueError('두 카메라 사이 보정이 불안정합니다. 쌍을 찍는 동안 판을 고정하세요.')
    errors = []
    for s in held:
        obj = xyz[s['ids']]
        ok, rv, tv = cv2.solvePnP(obj, np.float32(s['xy'][0]), k1, d1)
        if not ok:
            raise ValueError('독립 검사용 보드 자세를 계산할 수 없습니다.')
        rr = R @ cv2.Rodrigues(rv)[0]
        projected = cv2.projectPoints(obj, cv2.Rodrigues(rr)[0], R @ tv + t, k2, d2)[0].reshape(-1,2)
        if s.get('auto_order'):
            errors.append(grid_distance(s['xy'][1], projected))
        else:
            errors.append(float(np.sqrt(np.mean(np.sum((projected-s['xy'][1])**2, axis=1)))))
    if not np.isfinite(errors).all() or max(errors) > 3:
        raise ValueError(f'독립 검증 오차 {max(errors):.1f} px. 보정판 고정과 촬영 범위를 확인하세요.')
    return dict(**meta, calibration_id=uuid.uuid4().hex, K=[k1.tolist(), k2.tolist()],
                D=[d1.ravel().tolist(), d2.ravel().tolist()], R=R.tolist(), t=t.ravel().tolist(),
                stereo_rms_px=float(rms), held_out_rms_px=errors, box_size_m=BOX_M.tolist())


def candidate_region(frames, source_mask, rig):
    """Match green components along the epipolar line and test their metric extents."""
    h, w = source_mask.shape
    ys, xs = np.nonzero(source_mask)
    if len(xs) < 30:
        raise ValueError('1번 SAM 마스크가 너무 작습니다.')
    hsv = [cv2.cvtColor(f, cv2.COLOR_BGR2HSV) for f in frames]
    samples = hsv[0][ys, xs]
    green = samples[(samples[:,0] >= 28) & (samples[:,0] <= 95) & (samples[:,1] >= 35)]
    if len(green) < max(20, .08*len(xs)):
        raise ValueError('1번 선택에 녹색 표면이 충분하지 않습니다.')
    hue = float(np.median(green[:,0]))
    color = cv2.inRange(hsv[1], (max(25, hue-17), 30, 25), (min(98, hue+17), 255, 255))
    color = cv2.morphologyEx(color, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
    K = [np.array(k) for k in rig['K']]
    D = [np.array(d) for d in rig['D']]
    R, t = np.array(rig['R']), np.array(rig['t'])
    p1 = np.array([xs.mean(), ys.mean()])
    def ray(p, i):
        return cv2.undistortPoints(np.asarray(p,np.float64).reshape(1,1,2), K[i], D[i]).ravel()
    a = ray(p1, 0)
    line = np.cross(t, R @ np.r_[a,1.])
    line /= max(np.linalg.norm(line[:2]), 1e-12)
    _, _, stats, centers = cv2.connectedComponentsWithStats(color)
    matches = []
    for (x,y,bw,bh,area), center in zip(stats[1:], centers[1:]):
        if area < 45 or min(bw,bh) < 5:
            continue
        b = ray(center, 1)
        epi = abs(line @ np.r_[b,1.]) * np.mean([K[1][0,0], K[1][1,1]])
        gate = max(4., .30*np.hypot(bw,bh))
        if epi > gate:
            continue
        X = cv2.triangulatePoints(np.eye(3,4), np.column_stack((R,t)), a[:,None], b[:,None]).ravel()
        if abs(X[3]) < 1e-9:
            continue
        point = X[:3]/X[3]
        other = R@point+t
        if min(point[2],other[2]) <= 0:
            continue
        span1 = np.hypot(np.ptp(xs)/K[0][0,0], np.ptp(ys)/K[0][1,1]) * point[2]
        span2 = np.hypot(bw/K[1][0,0], bh/K[1][1,1]) * other[2]
        diameter = np.linalg.norm(BOX_M)
        # Image bounding-box diagonals approximate scale; allow partial occlusion and perspective.
        if not (.35*diameter < span1 < 1.7*diameter and .15*diameter < span2 < 1.7*diameter):
            continue
        score = epi/gate + .30*abs(np.log(span2/span1))
        pad = max(4, round(.12*max(bw,bh)))
        rect = (max(0,x-pad)/w, max(0,y-pad)/h, min(w,x+bw+pad)/w, min(h,y+bh+pad)/h)
        matches.append((score, rect, (x,y,bw,bh)))
    matches.sort(key=lambda m:m[0])
    if not matches or (len(matches)>1 and matches[1][0]-matches[0][0]<.22):
        raise ValueError('2번 대상 후보가 없거나 모호합니다. 녹색 면과 가림을 확인하세요.')
    _, region, (x,y,bw,bh) = matches[0]
    component = np.zeros_like(color)
    component[y:y+bh,x:x+bw] = color[y:y+bh,x:x+bw]
    return region, component


def transfer(filters, frames, region, rig):
    # Use calibrated, full-resolution pixels for geometry; the preview renderer scales only afterwards.
    h,w = frames[0].shape[:2]
    mask = filters.segment(frames[0], np.asarray(region)*[w-1,h-1,w-1,h-1])
    target, component = candidate_region(frames, mask, rig)
    mask2 = filters.segment(frames[1], np.asarray(target)*[w-1,h-1,w-1,h-1]).astype(bool)
    overlap = np.count_nonzero(mask2 & (component>0))
    if overlap < .35*np.count_nonzero(component) or overlap < .12*np.count_nonzero(mask2):
        raise ValueError('2번 SAM 마스크와 녹색 후보가 일치하지 않습니다.')
    return tuple(float(v) for v in target)
