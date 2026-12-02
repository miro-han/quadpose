import unittest

import numpy as np

from experiments.async_pose.fusion import Result
from pose.fusion import Pose
from rig.pose_handover import PoseHandover
from rig.rotation_angles import rpy_matrix


class PoseHandoverTests(unittest.TestCase):
    def test_changed_axis_with_same_primary_endpoint_revokes_permission(self):
        gate = PoseHandover()
        pose = Pose(np.eye(3), np.array([0., 0., .7]))
        primary = Result(100_000_000, pose, (1,2))
        gate.observe(primary, primary=True)
        gate.observe(Result(102_000_000, pose, (2,3)), primary=False)
        flipped = Result(112_000_000, Pose(rpy_matrix([0,180,0]), pose.translation), (2,3))
        gate.observe(flipped, primary=False)
        self.assertFalse(gate.allows(flipped, 115_000_000, 100_000_000))
        self.assertEqual(gate.disagreements, 1)

    def test_asynchronous_arrival_age_axis_and_monotonicity(self):
        gate = PoseHandover()
        def sample(ms, roll=0, x=0, slots=(2, 3)):
            return Result(ms*1_000_000, Pose(rpy_matrix([roll,0,0]), np.array([x,0.,.8])), slots)
        gate.observe(sample(100), primary=True)
        gate.observe(sample(130), primary=False)
        self.assertFalse(gate.allows(sample(145), 150_000_000, 0))
        gate.observe(sample(135), primary=True)
        self.assertTrue(gate.allows(sample(145), 150_000_000, 140_000_000))
        self.assertFalse(gate.allows(sample(145), 226_000_000, 0))
        self.assertFalse(gate.allows(sample(145), 150_000_000, 145_000_000))
        self.assertFalse(gate.allows(sample(145, slots=(2,)), 150_000_000, 0))
        self.assertFalse(gate.allows(sample(631), 650_000_000, 0))
        gate.observe(sample(200, 179), primary=False)
        gate.observe(sample(202), primary=True)
        self.assertFalse(gate.allows(sample(210), 215_000_000, 0))
        gate.observe(sample(300), primary=True)
        gate.observe(sample(304, x=.006), primary=False)
        self.assertEqual(gate.disagreements, 2)
