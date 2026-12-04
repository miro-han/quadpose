import unittest

import cv2
import numpy as np

from pose.fusion import Camera
from rig.line_map import line_support, project, reconstruct
from rig.line_pose import check_pose
from rig.take_coordinates import camera_quaternion, frd_attitude, frd_vector
from tools.reconstruct_lines import static_consensus, point_matches


class ThreeViewLineTests(unittest.TestCase):
    def setUp(self):
        k = np.array([[900.,0,640.], [0,900.,360.], [0,0,1.]])
        self.cams = [Camera(str(i), k, np.eye(3), np.array(center))
                     for i,center in enumerate([[0.,0,0], [.23,0,0], [-.06,.18,.01]])]

    def test_truncated_segments_reconstruct_only_common_metric_extent(self):
        a, span = np.array([.016,-.018,.81]), np.array([.032,.09,.023])
        ranges = ((.05,.88), (.18,.95), (.08,.8))
        lines = [project(cam, a+np.array(ab)[:,None]*span)[None] for cam,ab in zip(self.cams,ranges)]
        corners = [project(cam, (a+.5*span)[None]) for cam in self.cams]
        edges, _ = reconstruct(self.cams, lines, corners)
        self.assertEqual(len(edges), 1)
        xyz = np.array(edges[0]['endpoints_cam1_m'])
        np.testing.assert_allclose(xyz[np.argsort(xyz[:,1])], a+np.array([.18,.8])[:,None]*span, atol=1e-9)
        self.assertLess(edges[0]['held_out_rms_px'], 1e-8)
        self.assertEqual(reconstruct(self.cams, [*lines[:2],np.empty((0,2,2))], corners)[0], [])
        false_corners = [corners[0], corners[1], corners[2]+[15,10]]
        self.assertEqual(reconstruct(self.cams, lines, false_corners)[0], [])

    def test_parallel_interpretation_planes_and_disjoint_segments(self):
        edge = np.array([[-.04,0.,.8],[.04,0.,.8]])
        cams = [Camera(c.name,c.intrinsic,c.rotation,np.array([x,0.,0.]))
                for c,x in zip(self.cams,[0,.1,.2])]
        lines = [project(c,edge)[None] for c in cams]
        corners = [project(c,edge.mean(axis=0)[None]) for c in cams]
        self.assertEqual(reconstruct(cams, lines, corners)[0], [])
        self.assertEqual(line_support(np.array([[0.,0],[20,0]]), np.array([[[22.,0],[45,0]]])), [])

    def test_static_repeat_requires_separate_samples_and_keeps_provenance(self):
        def point(x):
            return dict(point_cam1_m=[x,0.,1.])
        out = static_consensus([[point(0),point(.1)], [point(.1005)], [point(.101)]], point_matches)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]['sample'], 0)
        self.assertEqual([m['sample'] for m in out[0]['repeats']], [1,2])

    def test_small_known_rigid_motion_and_unobservable_collinear_points(self):
        xyz = np.array([[x,y,z] for x in [-.06,.06] for y in [-.045,.045] for z in [.83,.88]])
        origin = np.median(xyz,axis=0)
        rotation = cv2.Rodrigues(np.deg2rad(np.array([1.1,-1.7,.8])))[0]
        delta = np.array([.001,-.0007,.002])
        moved = (xyz-origin)@rotation.T+origin+delta
        points = [dict(point_cam1_m=row) for row in xyz]
        ends = [[0,2],[1,5],[3,7]]
        edges = [dict(endpoints_cam1_m=xyz[ab]) for ab in ends]
        uv = [project(c,moved) for c in self.cams]
        obs = [x[ends] for x in uv]
        value = check_pose(self.cams, points, edges, uv, obs)
        self.assertIsNotNone(value)
        np.testing.assert_allclose(value['delta_frd_mm'], frd_vector(delta*1000), atol=.012)
        np.testing.assert_allclose(value['rotation_frd_wxyz'], frd_attitude(camera_quaternion(rotation)), atol=.0003)
        collinear = np.array([[.012*i,0,.8] for i in range(7)])
        self.assertIsNone(check_pose(self.cams, [dict(point_cam1_m=x) for x in collinear], [],
                                     [project(c,collinear) for c in self.cams], [[]]*3))
