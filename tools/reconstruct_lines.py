"""Reconstruct a static object's co-visible edges from a recorded three-camera take."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import tempfile

import cv2
import numpy as np

from perception.edges.check_segments import extract
from rig.common import load_json, write_json
from rig.line_map import line_support, project, reconstruct
from rig.line_pose import check_pose
from rig.live_cuboid import calibrated_views
from tools.motion_results import timestamps


class CameraRecording:
    def __init__(self, take, slot, session, rig, camera, polygon, stack):
        device = session['cameras'][str(slot)]
        if (device['device']['path'] != rig['devices'][slot-1]
                or device['actual']['size_px'] != rig['size']):
            raise ValueError(f'CAM {slot}: device or image size differs from calibration')
        self.camera = camera
        self.times = (timestamps(take, slot)-session['start_monotonic_ns']) / 1e9
        if not len(self.times) or np.any(np.diff(self.times) <= 0):
            raise ValueError(f'CAM {slot}: missing or unordered timestamps')
        self.cap = cv2.VideoCapture(str(take/f'camera_{slot}.avi'))
        stack.callback(self.cap.release)
        if not self.cap.isOpened():
            raise OSError(f'Cannot open CAM {slot} video')
        size = tuple(rig['size'])
        k, distortion = camera.intrinsic, np.array(rig['D'][slot-1])
        poly = np.asarray(polygon, dtype=float)
        if (poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3 or not np.isfinite(poly).all()
                or (poly < 0).any() or (poly >= size).any()):
            raise ValueError(f'CAM {slot}: expected a polygon in raw full-resolution pixels')
        self.polygon = np.int32(np.rint(cv2.undistortPoints(poly[:, None], k, distortion, P=k)[:, 0]))
        x, y, w, h = cv2.boundingRect(self.polygon)
        if cv2.contourArea(self.polygon) < 64:
            raise ValueError(f'CAM {slot}: region has insufficient area')
        self.offset = np.array([max(0, x-10), max(0, y-10)])
        x0, y0 = self.offset
        x1, y1 = min(size[0], x+w+10), min(size[1], y+h+10)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f'CAM {slot}: region outside undistorted image')
        # Remap only the requested region but retain full sensor pixel coordinates.
        mx, my = cv2.initUndistortRectifyMap(k, distortion, None, k, size, cv2.CV_32FC1)
        self.maps = mx[y0:y1, x0:x1].copy(), my[y0:y1, x0:x1].copy()
        self.mask = np.zeros(self.maps[0].shape, np.uint8)
        cv2.fillPoly(self.mask, [self.polygon-self.offset.astype(np.int32)], 1)
        self.detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        self.contrast = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4,4))
        self.shadow_lut = np.uint8(np.sqrt(np.arange(256)/255.)*255)

    def index_at(self, time_s):
        return int(np.argmin(np.abs(self.times-time_s)))

    def frame(self, index):
        if int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) != index:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.cap.read()
        if not ok:
            raise OSError(f'Cannot read CAM {self.camera.name}, frame {index}')
        return cv2.remap(frame, *self.maps, cv2.INTER_LINEAR)

    def observations(self, frame):
        gray = self.contrast.apply(cv2.LUT(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), self.shadow_lut))
        h, w = gray.shape
        _, rows = extract(gray, self.detector, (0,0,w-1,h-1), 12., .25)
        lines = []
        for row in rows:
            if not row['candidate']:
                continue
            segment = np.asarray(row['endpoints_px']).reshape(2,2)
            xy = np.rint(np.linspace(*segment, 15)).astype(int)
            if self.mask[xy[:,1], xy[:,0]].mean() >= .9:
                lines.append(segment + self.offset)
        points = cv2.goodFeaturesToTrack(gray, 160, .006, 5, mask=self.mask)
        if points is not None:
            cv2.cornerSubPix(gray, points, (3,3), (-1,-1),
                             (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, .04))
        corners = np.empty((0,2)) if points is None else points.reshape(-1,2)+self.offset
        return np.asarray(lines).reshape(-1,2,2), corners


def repeat_matches(reference, current):
    """One-to-one association of independently reconstructed finite 3D segments."""
    costs = []
    for i, seed in enumerate(reference):
        a, b = np.asarray(seed['endpoints_cam1_m'])
        direction = (b-a)/np.linalg.norm(b-a)
        for j, candidate in enumerate(current):
            p, q = np.asarray(candidate['endpoints_cam1_m'])
            unit = (q-p)/np.linalg.norm(q-p)
            angle = float(np.rad2deg(np.arccos(np.clip(abs(direction @ unit), 0, 1))))
            interval = np.sort((np.array([p,q])-a) @ direction)
            overlap = min(np.linalg.norm(b-a), interval[1])-max(0., interval[0])
            if angle > 6 or overlap < .5*min(np.linalg.norm(b-a), np.linalg.norm(q-p)):
                continue
            offset = 1000*max(np.linalg.norm(np.cross((p+q)/2-a, direction)),
                              np.linalg.norm(np.cross((a+b)/2-p, unit)))
            if offset <= 3:
                costs.append((offset + angle/3, i, j, float(offset), angle))
    pairs, used = {}, set()
    for _, i, j, offset, angle in sorted(costs):
        if i not in pairs and j not in used:
            pairs[i] = dict(index=j, offset_mm=offset, angle_deg=angle)
            used.add(j)
    return pairs


def point_matches(reference, current):
    candidates = []
    for i, a in enumerate(reference):
        for j, b in enumerate(current):
            distance = np.linalg.norm(np.subtract(a['point_cam1_m'], b['point_cam1_m']))*1000
            if distance <= 3:
                candidates.append((distance, i, j))
    pairs, used = {}, set()
    for distance, i, j in sorted(candidates):
        if i not in pairs and j not in used:
            pairs[i] = dict(index=j, offset_mm=float(distance))
            used.add(j)
    return pairs


def static_consensus(groups, match):
    # A later clean view may see a landmark missed by the first frame. Keep a
    # representative measurement and provenance, without stretching its extent.
    seeds, histories = [], []
    for n, group in enumerate(groups):
        found = match(seeds, group)
        used = set()
        for i, observation in found.items():
            histories[i].append(dict(sample=n, **observation))
            used.add(observation['index'])
        for idx, observation in enumerate(group):
            if idx not in used:
                seeds.append(dict(observation, sample=n, index=idx))
                histories.append([])
    required = max(2, int(np.ceil(len(groups)/2)))
    kept = []
    for seed, repeats in zip(seeds, histories):
        if 1+len(repeats) >= required:
            kept.append(dict(seed, id=len(kept)+1, repeats=repeats))
    return kept


def overlay(views, frames, edges, points, time_s):
    panels = []
    for slot, (view, frame) in enumerate(zip(views, frames), 1):
        img = frame.copy()
        for point in points:
            uv = project(view.camera, np.asarray([point['point_cam1_m']]))[0]
            cv2.circle(img, np.int32(np.rint(uv-view.offset)), 2, (245,160,60), 1, cv2.LINE_AA)
        for edge in edges:
            xy = project(view.camera, np.asarray(edge['endpoints_cam1_m'])) - view.offset
            a, b = np.int32(np.rint(xy))
            cv2.line(img, a, b, (20,220,130), 1, cv2.LINE_AA)
            cv2.putText(img, str(edge['id']), (a+b)//2, cv2.FONT_HERSHEY_SIMPLEX,
                        .36, (25,180,255), 1, cv2.LINE_AA)
        panel = np.full((280,360,3), 30, np.uint8)
        scale = min(350/img.shape[1], 245/img.shape[0])
        resized = cv2.resize(img, None, fx=scale, fy=scale)
        h, w = resized.shape[:2]
        panel[28:28+h,(360-w)//2:(360-w)//2+w] = resized
        cv2.putText(panel, f'CAM {slot:02}    {time_s:.2f} s', (8,19), cv2.FONT_HERSHEY_SIMPLEX,
                    .48, (240,240,240), 1, cv2.LINE_AA)
        panels.append(panel)
    return np.hstack(panels)


def write_ply(path, points, edges):
    vertices = [p['point_cam1_m'] for p in points]
    links = []
    for edge in edges:
        first = len(vertices)
        vertices.extend(edge['endpoints_cam1_m'])
        links.append((first, first+1))
    with path.open('w', encoding='ascii') as stream:
        stream.write('ply\nformat ascii 1.0\ncomment CAM 01 optical coordinates in metres\n')
        stream.write(f'element vertex {len(vertices)}\nproperty double x\nproperty double y\nproperty double z\n')
        stream.write(f'element edge {len(links)}\nproperty int vertex1\nproperty int vertex2\nend_header\n')
        for x,y,z in vertices:
            stream.write(f'{x:.9f} {y:.9f} {z:.9f}\n')
        for a,b in links:
            stream.write(f'{a} {b}\n')


def check_manual_points(path, take, rig, cameras, mapped):
    annotations = load_json(path)
    if annotations['take'] != take.name:
        raise ValueError('Manual check points belong to a different take')
    labels = annotations['raw_pixels_by_camera_1_2_3']
    raw = np.asarray(list(labels.values()), dtype=float)
    if raw.shape != (len(labels),3,2) or not len(raw) or not np.isfinite(raw).all():
        raise ValueError('Expected one finite raw pixel per camera for every check point')
    projections = [np.column_stack((cam.rotation, -cam.rotation @ cam.center)) for cam in cameras]
    normalized = [cv2.undistortPoints(np.ascontiguousarray(raw[:,k,None]), cam.intrinsic,
                                     np.asarray(rig['D'][k]))[:,0] for k,cam in enumerate(cameras)]
    checks = {}
    for c, cam in enumerate(cameras):
        a,b = [i for i in range(3) if i != c]
        h = cv2.triangulatePoints(projections[a], projections[b], normalized[a].T, normalized[b].T)
        xyz = (h[:3]/h[3]).T
        uv = cv2.projectPoints(xyz, cv2.Rodrigues(cam.rotation)[0], -cam.rotation @ cam.center,
                               cam.intrinsic, np.asarray(rig['D'][c]))[0][:,0]
        checks[str(c+1)] = np.linalg.norm(uv-raw[:,c], axis=1).tolist()
    # A map point must project near the same manual label on all three cameras.
    distances = []
    if mapped:
        xyz = np.array([p['point_cam1_m'] for p in mapped])
        for k, cam in enumerate(cameras):
            uv = cv2.projectPoints(xyz, cv2.Rodrigues(cam.rotation)[0], -cam.rotation @ cam.center,
                                   cam.intrinsic, np.asarray(rig['D'][k]))[0][:,0]
            distances.append(np.linalg.norm(raw[:,k,None]-uv, axis=2))
    return dict(labels=list(labels), held_out_raw_errors_px=checks,
                closest_map_point_worst_view_px=np.max(distances, axis=0).min(axis=1).tolist() if distances else [])


def run(take, regions, output, times=None, check_points=None):
    session, rig = load_json(take/'session.json'), load_json(take/'calibration.json')['rig']
    if session['status'] != 'completed' or 'third' not in rig:
        raise ValueError('A completed three-camera take with its calibration is required')
    cameras = calibrated_views(rig)
    polygons = load_json(regions)
    with ExitStack() as stack:
        views = [CameraRecording(take, i, session, rig, cam, polygons[str(i)], stack)
                 for i, cam in enumerate(cameras, 1)]
        if any(len(v.times) < 15 for v in views):
            raise ValueError('Record at least 15 frames per camera for independent static samples')
        start, end = max(v.times[2] for v in views), min(v.times[-3] for v in views)
        if times is None:
            # Prefer six groups, but allow a short clip to supply fewer
            # disjoint windows at the camera with the lowest actual rate.
            for count in range(6, 2, -1):
                times = np.linspace(start, end, count)
                if all(np.all(np.diff([v.index_at(t) for t in times]) >= 5) for v in views):
                    break
        times = np.asarray(times, dtype=float)
        if (len(times) < 3 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
                or times[0] < start or times[-1] > end):
            raise ValueError('Choose at least three increasing times within the shared static interval')
        groups, results, point_groups = [], [], []
        for t in times:
            indices = [v.index_at(t) for v in views]
            if groups and any(a-b < 5 for a,b in zip(indices, groups[-1]['frames'])):
                raise ValueError('Five-frame static sampling windows must be disjoint on every camera')
            stamps = [float(v.times[i]) for v,i in zip(views,indices)]
            images = [np.median([v.frame(n) for n in range(i-2,i+3)], axis=0).astype(np.uint8)
                      for v,i in zip(views,indices)]
            lines, corners = zip(*(v.observations(img) for v,img in zip(views,images)))
            edges, points = reconstruct(cameras, lines, corners)
            results.append(edges)
            point_groups.append(points)
            groups.append(dict(time_s=float(t), frames=indices, camera_times_s=stamps,
                               skew_ms=float(np.ptp(stamps)*1000), candidate_counts=list(map(len,lines)),
                               lines_2d_px=[a.tolist() for a in lines], corners_2d_px=[a.tolist() for a in corners],
                               reconstructed=len(edges), junctions=len(points)))
        kept = static_consensus(results[:-1], repeat_matches)
        points = static_consensus(point_groups[:-1], point_matches)
        if not kept:
            raise ValueError('No three-view edge repeated across the static interval')
        for edge in kept:
            xyz = np.asarray(edge['endpoints_cam1_m'])
            edge['test_errors_px'] = [min((err for _,err in line_support(project(cam, xyz), obs)), default=None)
                                      for cam,obs in zip(cameras, lines)]
        for point in points:
            xyz = np.asarray([point['point_cam1_m']])
            point['test_nearest_corner_px'] = [
                float(np.linalg.norm(obs-project(cam, xyz), axis=1).min()) if len(obs) else None
                for cam,obs in zip(cameras, corners)]
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            folder = Path(tmp)
            fps = 10.
            video = cv2.VideoWriter(str(folder/'overlay.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                    fps, (1080,280))
            if not video.isOpened():
                raise OSError('Cannot open output video')
            try:
                for n in range(1+int(np.floor((times[-1]-times[0])*fps))):
                    t = times[0]+n/fps
                    panel = overlay(views, [v.frame(v.index_at(t)) for v in views], kept, points, t)
                    if n == 0:
                        (folder/'overlay.jpg').write_bytes(cv2.imencode('.jpg', panel)[1].tobytes())
                    video.write(panel)
            finally:
                video.release()
            report = dict(take=take.name, calibration_id=rig['calibration_id'], camera_slots=[1,2,3],
                          frame='CAM 01 optical: x right, y down, z forward', units='metres',
                          regions_raw_px=polygons, observation_space='undistorted pixels with original K',
                          test_sample=len(groups)-1, median_window_frames=5, samples=groups, edges=kept,
                          junctions=points, test_pose=check_pose(cameras, points, kept, corners, lines))
            if check_points:
                report['manual_check'] = check_manual_points(check_points, take, rig, cameras, points)
            write_json(folder/'line_map.json', report)
            write_ply(folder/'wireframe.ply', points, kept)
            for name in ('overlay.jpg','overlay.mp4','wireframe.ply','line_map.json'):
                (folder/name).replace(output/name)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('take', type=Path)
    parser.add_argument('--regions', type=Path, required=True, help='JSON of raw pixel polygons keyed by camera slot')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--times', type=float, nargs='+', help='Stationary sample times in seconds')
    parser.add_argument('--check-points', type=Path, help='Optional manual observations for independent evaluation')
    args = parser.parse_args()
    report = run(args.take, args.regions, args.output, args.times, args.check_points)
    print(f"{len(report['edges'])} edges, {len(report['junctions'])} junctions, "
          f"{len(report['samples'])-1} map groups + 1 test group: {args.output}")
