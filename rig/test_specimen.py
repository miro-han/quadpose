import unittest
from collections import Counter
from unittest.mock import patch

import cv2
import numpy as np

from pose.fusion import Pose
from rig.box_motion import TrackingGap
from rig.specimen import SpecimenMotion, specimen


class SpecimenTests(unittest.TestCase):
    def setUp(self):
        k = [[850.,0.,640.], [0.,850.,360.], [0.,0.,1.]]
        self.rig = dict(calibration_id=specimen()['calibration_id'], K=[k]*3, D=[[0.]*5]*3,
                        R=np.eye(3), t=[-.18,0.,0.], size=[1280,720],
                        third=dict(R=np.eye(3), t=[0.,-.14,0.]))

    def test_measured_mesh_is_a_closed_surface_with_a_through_hole(self):
        shape = specimen()
        vertices, faces = np.array(shape['vertices_mm']), np.array(shape['faces'])
        edges = Counter(tuple(sorted((a,b))) for face in faces for a,b in zip(face,np.roll(face,1)))
        self.assertEqual(set(edges.values()), {2})
        self.assertEqual(len(vertices)-len(edges)+len(faces), 0)
        self.assertEqual(set(faces.ravel()), set(range(len(vertices))))
        with self.assertRaises(ValueError):
            SpecimenMotion(dict(self.rig, calibration_id='unrelated'))

    def test_recovers_known_compound_rotation_from_projected_silhouettes(self):
        tracker = SpecimenMotion(self.rig)
        rotation = cv2.Rodrigues(np.deg2rad([3.,-5.,2.]))[0]
        expected = Pose(rotation, tracker.start.translation + [.005,-.004,.002])
        hulls = {s:cv2.convexHull(np.float32(tracker.projected(expected,s)[0])).reshape(-1,2) for s in (1,2,3)}
        pose, scores, _ = tracker.fit(tracker.start,hulls)
        np.testing.assert_allclose(pose.translation, expected.translation, atol=.0001)
        np.testing.assert_allclose(pose.rotation, expected.rotation, atol=.002)
        self.assertGreater(min(scores.values()), .99)

    def test_recovery_checks_displaced_pose_before_static_origin_and_keeps_gaps(self):
        tracker = SpecimenMotion(self.rig)
        displaced = Pose(np.eye(3), tracker.start.translation + [0.,-.12,0.])
        tracker.origin = tracker.rotation_origin = tracker.start
        tracker.last, tracker.last_stamp = displaced, 1
        with patch.object(tracker, 'match', return_value=None) as match, self.assertRaises(TrackingGap):
            tracker.measure([None]*3, {1:1_000_000_001})
        self.assertIs(match.call_args_list[0].args[1], displaced)
        self.assertIs(match.call_args_list[1].args[1], tracker.start)
        self.assertEqual(tracker.last_stamp, 1)
