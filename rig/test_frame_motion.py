import unittest
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import monotonic, sleep
from unittest.mock import patch

import cv2
import numpy as np

from pose.fusion import EDGES, SIGNS, Pose, visible
from rig.box_motion import TrackingGap
from rig.frame_detector import FrameDetector, SCALE, protrudes_into_background
from rig.frame_flow import CameraFlow, CameraFlowStream, CornerTracks, tracking_gray
from rig.frame_motion import FrameMotion, SYMMETRIES
from rig.silhouette_pose import observed_edges


class CameraFlowTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.frame = rng.integers(0, 255, (150,200,3), dtype=np.uint8)
        self.gray = tracking_gray(self.frame)
        xy = np.float32([[25,25], [60,25], [25,65], [60,65], [42,50]])
        self.start = 1_000_000_000
        self.seed = CornerTracks(np.zeros((len(xy),3)), xy, np.ones(len(xy), bool),
                                 self.gray, self.start, self.start)

    def test_camera_keeps_exact_observations_during_a_blocked_pose_then_requires_reverification(self):
        class Worker:
            def __init__(self):
                self.lock = Lock()
                self.frames = deque(maxlen=6)

            def recent_frames(self):
                with self.lock:
                    return tuple(self.frames)

        worker = Worker()
        stream = CameraFlowStream({2:worker})
        self.addCleanup(stream.close)
        flow = stream.cameras[1]
        flow.seed(self.seed)
        # No backend measure/at call during the entire 1.6 s of camera time.
        for step in range(1,17):
            stamp = self.start + step*100_000_000
            frame = np.roll(self.frame, step, axis=1)
            with worker.lock:
                worker.frames.append((stamp, step, 0, frame))
            deadline = monotonic()+2
            while monotonic() < deadline:
                with flow.lock:
                    if flow.processed == stamp:
                        break
                sleep(.002)
            else:
                self.fail('Camera flow stalled while the pose backend was idle')
        past = self.start+1_300_000_000
        track = flow.at(past, tracking_gray(np.roll(self.frame, 13, axis=1)), ())
        self.assertEqual((track.stamp, track.measured), (past, self.start))
        np.testing.assert_allclose(track.points-self.seed.points, np.tile([13*SCALE,0], (5,1)), atol=.9)
        self.assertIsNone(flow.at(past+1, self.gray, ()))
        flow.reset()
        self.assertIsNone(flow.at(stamp, self.gray, ()))

    def test_late_seed_replaces_only_its_descendants_and_expires_after_a_camera_outage(self):
        flow = CameraFlow()
        for step in range(5):
            flow.observe(self.start+step*50_000_000, self.frame)
        flow.seed(self.seed)
        end = self.start+200_000_000
        first = flow.at(end, self.gray, ())
        self.assertEqual(first.measured, self.start)
        middle = self.start+100_000_000
        updated = CornerTracks(self.seed.local+1, self.seed.points, self.seed.surface,
                               self.gray, middle, middle)
        flow.seed(updated)
        flow.seed(self.seed)
        self.assertEqual(flow.at(self.start+50_000_000, self.gray, ()).measured, self.start)
        self.assertEqual(flow.at(end, self.gray, ()).measured, middle)
        np.testing.assert_equal(flow.at(end, self.gray, ()).local, updated.local)
        self.assertIsNone(flow.at(end+700_000_000, self.gray, ()))


class FrameMotionTests(unittest.TestCase):
    def setUp(self):
        k = np.float64([[760,0,400], [0,760,300], [0,0,1]])
        self.motion = FrameMotion(dict(size=[800,600], K=[k]*3, D=[np.zeros(5)]*3,
                                       R=np.eye(3), t=[-.12,0,0],
                                       third=dict(R=np.eye(3), t=[.10,-.035,0])))
        self.rotation = cv2.Rodrigues(np.float64([.2,.24,.06]))[0]
        self.center = np.float64([-.02,-.015,.62])

    def render(self, center, rotation):
        geometry = self.motion.detector.geometry
        frames = []
        pose = Pose(rotation, center)
        for i, camera in enumerate(geometry.views):
            frame = np.full((600,800,3), 225, np.uint8)
            pixels = geometry.pixels(pose, i)
            for a,b in EDGES[visible(geometry.box,pose,camera)[2]]:
                p,q = np.int32(np.round(pixels[[a,b]]*16))
                cv2.line(frame,p,q,(45,45,45),2,cv2.LINE_AA,shift=4)
            frames.append(frame)
        return frames

    def test_current_images_recover_position_after_occlusion_and_large_displacement(self):
        frames = self.render(self.center, self.rotation)
        _, delta, angles = self.motion.measure(frames, 1_000_000_000)
        np.testing.assert_allclose(delta, 0)
        np.testing.assert_allclose(angles, 0, atol=.001)
        movement = np.float64([.095,.025,0])
        frames = self.render(self.center+movement, self.rotation)
        with self.assertRaises(TrackingGap):
            self.motion.measure([frames[0], None, np.zeros_like(frames[2])], 2_000_000_000)
        # With unidentifiable surface texture a long gap can recover location only.
        with patch.object(self.motion, 'appearance_orientation', return_value=None):
            _, delta, angles = self.motion.measure(frames, 4_000_000_000)
        np.testing.assert_allclose(delta, movement*1000, atol=5)
        self.assertIsNone(angles)
        self.assertTrue(self.motion.needs_rotation_reference)
        self.motion.reset_rotation()
        _, new_delta, angles = self.motion.measure(frames, 4_150_000_000)
        np.testing.assert_allclose(new_delta, delta, atol=2)
        np.testing.assert_allclose(angles, 0, atol=.001)

    def test_relative_rotation_uses_corresponding_image_corners(self):
        self.motion.measure(self.render(self.center, self.rotation), 1_000_000_000)
        turned = self.rotation @ cv2.Rodrigues(np.array([0.,.055,0.]))[0]
        _, _, angles = self.motion.measure(self.render(self.center, turned), 1_120_000_000)
        self.assertIsNotNone(angles)
        self.assertGreater(np.linalg.norm(angles), 1)
        self.assertLess(np.linalg.norm(angles), 8)

    def render_textured(self, rotation, center):
        geo = self.motion.detector.geometry
        half = self.motion.detector.sizes/2
        images = []
        pose = Pose(rotation, center)
        for i,cam in enumerate(geo.views):
            frame = np.full((600,800,3), 220, np.uint8)
            uv = geo.pixels(pose,i)
            eye = rotation.T @ (cam.center-center)
            for axis in range(3):
                side = np.sign(eye[axis])
                if abs(eye[axis]) <= half[axis]:
                    continue
                corners = uv[SIGNS[:,axis] == side]
                cv2.fillConvexPoly(frame, cv2.convexHull(np.int32(np.rint(corners))), (18+axis*14,)*3)
                points = []
                for a in (-.55,0,.55):
                    for b in (-.6,-.1,.45):
                        local = np.roll([side,a,b],axis)*half
                        points.append(rotation@local+center)
                pixels = cv2.projectPoints(np.array(points),cv2.Rodrigues(cam.rotation)[0],
                                           -cam.rotation@cam.center,cam.intrinsic,geo.dist[i])[0]
                for pixel in pixels.reshape(-1,2):
                    cv2.circle(frame,tuple(np.int32(pixel.round())),2,(78,)*3,-1)
            images.append(frame)
        return images

    def test_camera_yaw_then_camera_roll_keeps_physical_axes_across_a_solver_pause(self):
        self.motion.camera_flow = {i:CameraFlow() for i in range(3)}
        for k in range(61):
            yaw = cv2.Rodrigues(np.array([0., 0., np.deg2rad(3*min(k,30))]))[0]
            roll = cv2.Rodrigues(np.array([np.deg2rad(3*max(0,k-30)), 0., 0.]))[0]
            expected = roll @ yaw
            frames = self.render_textured(expected @ self.rotation, self.center)
            stamp = 1_000_000_000+k*33_333_333
            for i, flow in self.motion.camera_flow.items():
                flow.observe(stamp, frames[i])
            if 32 <= k <= 36:
                continue  # Five camera frames arrive during a blocked 3D fit.
            if 45 <= k <= 48:
                frames[2] = None
            with self.subTest(frame=k):
                _, _, angles = self.motion.measure(frames, stamp)
                self.assertIsNotNone(angles)
                measured = self.motion.last.rotation @ self.motion.rotation_origin.rotation.T
                error = np.arccos(np.clip((np.trace(measured @ expected.T)-1)/2, -1, 1))
                self.assertLess(np.rad2deg(error), 6)

    def test_tilted_textured_box_remains_measurable_without_a_closed_outline(self):
        from rig.surface_pose import surface_fit
        self.motion.measure(self.render_textured(self.rotation, self.center), 1_000_000_000)
        initial = self.motion.rotation_origin.rotation
        with patch.object(self.motion.detector, 'detect', side_effect=TrackingGap('no closed outline')):
            for step in range(1,10):
                turn = cv2.Rodrigues(np.float64([np.deg2rad(3*step),0,0]))[0]
                movement = np.array([.0008*step,0,0])
                frames = self.render_textured(turn @ self.rotation, self.center+movement)
                _, delta, angles = self.motion.measure(frames, 1_000_000_000+step*50_000_000)
                self.assertEqual(self.motion.source, 'surface')
                self.assertIsNotNone(angles)
                error = self.motion.last.rotation.T @ turn @ initial
                self.assertLess(np.rad2deg(np.arccos(np.clip((np.trace(error)-1)/2,-1,1))), 6)
                np.testing.assert_allclose(angles, [3*step,0,0], atol=6)
                np.testing.assert_allclose(delta, movement*1000, atol=4)
        # Matches on the previous frames alone cannot authorize a new pose
        # when the current images contain no cuboid edges.
        blank = np.full_like(frames[0], 55)
        prepared = {i:self.motion.detector.prepare(blank) for i in self.motion.anchors}
        stamps = {i:t.stamp for i,t in self.motion.anchors.items()}
        self.assertIsNone(surface_fit(self.motion.detector,self.motion.pairs,prepared,self.motion.anchors,stamps))

    def test_offscreen_edges_do_not_project_an_empty_array(self):
        detector = self.motion.detector
        frame = self.render(self.center, self.rotation)[0]
        _, gray, canny, _ = detector.prepare(frame)
        gradient = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1), canny
        outside = Pose(self.rotation, self.center + [5., 0., 0.])
        with patch.object(cv2, 'projectPoints', side_effect=AssertionError('offscreen projection')):
            error, jac, (segments, mask), ok = observed_edges(detector, outside, 0, gradient, SCALE)
        self.assertEqual((error.shape, jac.shape, segments.shape, mask.shape), ((0,), (0,6), (0,2,2), (0,)))
        self.assertFalse(ok)
        self.assertTrue(observed_edges(detector, Pose(self.rotation, self.center), 0, gradient, SCALE)[3])

    def test_full_search_waits_only_for_recent_surface_tracks_in_two_views(self):
        frames = self.render_textured(self.rotation, self.center)
        self.motion.camera_flow = {i:CameraFlow() for i in range(3)}
        start = 1_000_000_000
        self.motion.measure(frames, start)
        with patch.object(FrameDetector, 'detect', side_effect=TrackingGap('occluded')) as detect, \
             patch('rig.frame_motion.surface_fit', return_value=None):
            for elapsed, full_search in ((450_000_000, False), (900_000_000, False), (1_300_000_000, True)):
                stamp = start + elapsed
                detect.reset_mock()
                with self.assertRaises(TrackingGap):
                    self.motion.measure(frames, stamp)
                stages = {call.kwargs['stage'] for call in detect.call_args_list}
                self.assertIn('outline', stages)
                self.assertEqual('extended' in stages, full_search)
                self.assertEqual('lines' in stages, full_search)
                self.assertEqual(self.motion.last_label[1], start)

    def test_coloured_occluder_touching_black_box_keeps_its_outline(self):
        image = np.full((400,500,3), 215, np.uint8)
        cv2.rectangle(image, (180,120), (280,220), (22,22,22), -1)
        cv2.rectangle(image, (198,65), (245,120), (16,22,47), -1)
        _, _, _, contours = FrameDetector.prepare(image)
        _, hull, _ = min(contours, key=lambda c: np.linalg.norm(c[0]-[230,170]))
        np.testing.assert_allclose(cv2.boundingRect(hull), [180,120,101,101], atol=3)

    def test_background_connected_to_exterior_vetoes_a_protruding_fit(self):
        gray = np.full((220,260), 180, np.uint8)
        gray[40:141,60:161] = 20
        # A bright label entirely inside the target is not exterior background.
        gray[75:115,85:125] = 190
        outline = np.float32([[60,40],[160,40],[160,140],[60,140]])
        sensor = (outline+.5)/SCALE-.5
        self.assertFalse(protrudes_into_background(gray, sensor))
        self.assertTrue(protrudes_into_background(gray, sensor+[28/SCALE,0]))

    def test_one_view_can_label_only_a_recent_small_uncontested_rotation(self):
        pose = Pose(self.rotation, self.center)
        identity = next(i for i,(s,_) in enumerate(SYMMETRIES) if np.allclose(s,np.eye(3)))
        vote = np.full(8, 55.)
        vote[identity] = 1
        self.motion.last_label = pose.rotation, 1_000_000_000
        self.assertIsNotNone(self.motion.match_orientation(pose, [vote], 1_100_000_000))
        self.assertIsNone(self.motion.match_orientation(pose, [vote], 1_400_000_000))
        self.assertIsNone(self.motion.match_orientation(pose, [vote,np.roll(vote,1)], 1_100_000_000))
        turned = Pose(self.rotation @ cv2.Rodrigues(np.float64([0,.7,0]))[0], self.center)
        self.assertIsNone(self.motion.match_orientation(turned, [vote], 1_100_000_000))

    def test_single_view_vote_cannot_extend_last_verified_time_or_seed_other_cameras(self):
        frames = self.render(self.center, self.rotation)
        start = 1_000_000_000
        self.motion.measure(frames, start)
        anchored = self.motion.last
        identity = next(i for i,(s,_) in enumerate(SYMMETRIES) if np.allclose(s,np.eye(3)))
        vote = np.full(8, 55.)
        vote[identity] = 1.
        def same_shape(frames, prepared, stamps):
            return tuple(prepared), (anchored, [None]*3, [v[1] for v in prepared.values()], 'silhouette')
        with patch.object(self.motion, 'detect_views', same_shape), \
             patch.object(self.motion, 'flow_costs', return_value=[vote]), \
             patch.object(self.motion, 'appearance_orientation', return_value=None):
            self.assertIsNotNone(self.motion.measure(frames, start+100_000_000)[2])
            self.assertEqual(self.motion.last_label[1], start)
            self.assertTrue(all(t.measured == start for t in self.motion.anchors.values()))
            self.assertIsNone(self.motion.measure(frames, start+300_000_000)[2])

    def test_long_flow_rejects_symmetric_shapes_and_requires_two_material_votes(self):
        pose = Pose(self.rotation, self.center)
        stamp = 3_000_000_000
        symmetry = cv2.Rodrigues(np.array([0.,0.,np.pi/2]))[0]
        candidate = Pose(pose.rotation @ symmetry, pose.translation)
        local = np.float64([[-.03,-.03,-.025], [-.03,.03,-.025], [.03,-.03,-.025],
                            [.03,.03,-.025], [.015,.018,-.025]])
        for i, cam in enumerate(self.motion.detector.cameras):
            uv = cv2.projectPoints(local, cv2.Rodrigues(cam.rotation @ pose.rotation)[0],
                                   cam.rotation @ (pose.translation-cam.center), cam.intrinsic,
                                   self.motion.detector.geometry.dist[i])[0].reshape(-1,2)
            self.motion.anchors[i] = CornerTracks(local, np.float32((uv+.5)*SCALE-.5),
                    np.ones(len(local), bool), None, stamp, stamp-1_600_000_000)
        ids, stamps = (0,1,2), dict.fromkeys(range(3), stamp)
        def relabel():
            costs = self.motion.flow_costs(candidate, ids, stamps, material_only=True)
            return self.motion.match_orientation(candidate, costs, stamp, allow_single=False)
        self.assertEqual(self.motion.flow_costs(candidate, ids, stamps), [])
        np.testing.assert_allclose(relabel().rotation, pose.rotation, atol=1e-8)
        self.motion.anchors[0].surface[:] = False
        np.testing.assert_allclose(relabel().rotation, pose.rotation, atol=1e-8)
        self.motion.anchors[2].surface[:] = False
        self.assertIsNone(relabel())

    def test_stationary_pixels_reject_a_false_two_view_pose(self):
        frames = self.render(self.center, self.rotation)
        self.motion.measure(frames, 1_000_000_000)
        wrong = Pose(self.rotation, self.center + [.035, .025, -.02])
        detector = self.motion.pairs[0,2]
        def wrong_fit(frames, prepared, **kwargs):
            overlays = [(np.zeros((4,2,2)),np.ones(4,bool))] * 2
            return wrong, overlays, [v[1] for v in prepared], 'edges'
        with patch.object(detector, 'detect', side_effect=wrong_fit), self.assertRaises(TrackingGap):
            self.motion.measure([frames[0],None,frames[2]], 1_065_000_000)
        _, delta, angles = self.motion.measure(frames, 1_100_000_000)
        np.testing.assert_allclose(delta, 0, atol=1)
        self.assertIsNotNone(angles)

    def test_observed_pixels_bridge_a_gap_in_geometry_without_emitting_a_pose(self):
        frames = self.render(self.center, self.rotation)
        self.motion.measure(frames, 1_000_000_000)
        moved = self.render(self.center+[.004,0,0], self.rotation)
        history = {i:[(1_300_000_000,1,0,f), (1_600_000_000,2,0,f)]
                   for i,f in enumerate(frames,1)}
        with patch.object(self.motion, 'detect_views', side_effect=TrackingGap('hidden')):
            with self.assertRaises(TrackingGap):
                self.motion.measure(frames, 1_720_000_000, history=history)
        with patch.object(self.motion, 'appearance_orientation', return_value=None):
            _, delta, angles = self.motion.measure(moved, 1_830_000_000)
        np.testing.assert_allclose(delta, [4,0,0], atol=3)
        self.assertIsNotNone(angles)

    def test_solid_rotating_box_with_broken_internal_edges(self):
        def frames(r):
            images = []
            geometry = self.motion.detector.geometry
            for i in range(3):
                frame = np.full((600,800,3), 225, np.uint8)
                points = geometry.pixels(Pose(r, self.center), i)
                hull = cv2.convexHull(np.int32(points.round()))
                cv2.fillConvexPoly(frame, hull, (18,18,18))
                images.append(frame)
            return images

        for i in range(6):
            r = cv2.Rodrigues(np.array([0., np.deg2rad(4*i), 0.]))[0] @ self.rotation
            views = frames(r)
            _, delta, angles = self.motion.measure(views, 1_000_000_000+i*90_000_000)
            self.assertEqual(self.motion.source, 'silhouette')
            np.testing.assert_allclose(delta, 0, atol=4)
        self.assertIsNotNone(angles)
        self.assertAlmostEqual(np.linalg.norm(angles), 20, delta=4)
        # A stream with background edges but no box must be excluded from the fit.
        views[2].fill(225)
        cv2.line(views[2], (20,50), (780,500), (0,0,0), 3)
        self.motion.measure(views, 1_550_000_000)
        self.assertEqual(self.motion.used_slots, (1,2))

    def test_diagonal_solid_outline_survives_beside_a_slender_diagonal_object(self):
        frame = np.full((480,640,3), 215, np.uint8)
        for center, size in (((195,240), (130,95)), ((460,240), (150,20))):
            corners = cv2.boxPoints((center, size, 43))
            cv2.fillConvexPoly(frame, np.int32(corners.round()), (12,12,12), cv2.LINE_AA)
        _, _, _, outlines = FrameDetector.prepare(frame)
        self.assertEqual(len(outlines), 1)
        center, hull, _ = outlines[0]
        np.testing.assert_allclose(center, [195,240], atol=3)
        self.assertGreater(cv2.contourArea(hull), .9*130*95)

    def test_each_pair_preserves_the_world_origin_and_returns_to_three(self):
        pool = ThreadPoolExecutor(max_workers=3)
        self.addCleanup(pool.shutdown)
        self.motion.camera_pool = pool
        frames = self.render(self.center, self.rotation)
        self.motion.measure(frames, 1_000_000_000)
        movement = np.array([.012, .003, -.005])
        moved = self.render(self.center+movement, self.rotation)
        for step, absent in enumerate((0,2,1,None),1):
            with self.subTest(absent=absent):
                views = [None if i==absent else f for i,f in enumerate(moved)]
                _, delta, _ = self.motion.measure(views, 1_000_000_000+step*100_000_000)
                self.assertEqual(self.motion.used_slots, tuple(i+1 for i in range(3) if i!=absent))
                np.testing.assert_allclose(delta, movement*1000, atol=4)

    def test_batched_outline_fits_keep_each_seeds_independent_solution(self):
        from rig.silhouette_pose import DIRECTIONS, fit_outlines, fit_outline_seeds
        detector = self.motion.detector
        truth = Pose(self.rotation, self.center)
        views = [(i, (detector.geometry.pixels(truth, i) @ DIRECTIONS).max(axis=0))
                 for i in range(len(detector.cameras))]
        seeds = [Pose(np.eye(3), self.center + [.01, .005, -.02]), truth,
                 Pose(self.rotation, self.center + [-.02, .01, .035])]
        for references in (views, views[1:]):
            fitted = fit_outline_seeds(detector, seeds, references)
            for seed, result in zip(seeds, fitted, strict=True):
                single = fit_outlines(detector, seed, references)
                np.testing.assert_allclose(result.rotation, single.rotation, atol=1e-10)
                np.testing.assert_allclose(result.translation, single.translation, atol=1e-10)

    def test_only_one_closed_outline_can_seed_three_view_detection(self):
        from rig.silhouette_pose import silhouettes
        frames = self.render(self.center, self.rotation)
        face = self.motion.detector.geometry.pixels(Pose(self.rotation,self.center), 0)
        cv2.fillConvexPoly(frames[0], cv2.convexHull(np.int32(face.round())), (18,18,18))
        contour = silhouettes(cv2.cvtColor(frames[0],cv2.COLOR_BGR2GRAY))
        with patch('rig.silhouette_pose.silhouettes', side_effect=[contour, [], []]):
            self.motion.measure(frames, 1_000_000_000)
        self.assertEqual(self.motion.source, 'silhouette')
        np.testing.assert_allclose(self.motion.last.translation, self.center, atol=.005)
