"""Projection and calibration checks for the camera pairs used in rig calibration."""
import unittest

import cv2
import numpy as np

from rig.box_pair import PLAIN_BOARD, align_plain_target, board, solve_pair


class PairTests(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[800.,0,640],[0,795,360],[0,0,1]])
        self.R = cv2.Rodrigues(np.array([.01,.20,0.]))[0]
        self.t = np.array([-.18, .005, .01])
        self.rig = dict(K=[self.K.tolist()]*2, D=[[0.]*5]*2, R=self.R.tolist(), t=self.t.tolist())

    def test_board_ids_and_heldout_geometry(self):
        xyz = board().getChessboardCorners()
        rng = np.random.default_rng(837)
        samples = []
        for _ in range(18):
            rv = rng.uniform(-.5,.5,3)
            tv = rng.uniform([-.23,-.16,.63],[.14,.13,.94])
            r2 = self.R @ cv2.Rodrigues(rv)[0]
            pixels = [cv2.projectPoints(xyz,r,t,self.K,None)[0].reshape(-1,2).tolist()
                      for r,t in [(rv,tv),(cv2.Rodrigues(r2)[0],self.R@tv+self.t)]]
            samples.append(dict(ids=list(range(24)),xy=pixels))
        meta=dict(devices=['a','b'],size=[1280,720])
        fitted=solve_pair(samples,meta)
        np.testing.assert_allclose(fitted['t'],self.t,atol=.001)
        self.assertLess(max(fitted['held_out_rms_px']),.1)
        bad=[dict(s) for s in samples]
        bad[5]['xy']=[samples[5]['xy'][0],(np.array(samples[5]['xy'][1])+15).tolist()]
        with self.assertRaises(ValueError):
            solve_pair(bad,meta)

    def test_plain_pair_orientation_and_metric_scale(self):
        xyz = np.float32([[x*.025, y*.025, 0] for y in range(6) for x in range(8)])
        rng = np.random.default_rng(18)
        samples = []
        for _ in range(18):
            rv = rng.uniform(-.5, .5, 3)
            tv = rng.uniform([-.23,-.16,.63],[.14,.13,.94])
            r2 = cv2.Rodrigues(self.R @ cv2.Rodrigues(rv)[0])[0]
            xy = [cv2.projectPoints(xyz,r,t,self.K,None)[0].reshape(-1,2).tolist()
                  for r,t in [(rv,tv),(r2,self.R @ tv + self.t)]]
            samples.append(dict(ids=list(range(48)), xy=xy))
        fitted = solve_pair(samples, dict(size=[1280,720], devices=['a','b'], board=PLAIN_BOARD))
        np.testing.assert_allclose(fitted['t'], self.t, atol=.001)
        self.assertLess(max(fitted['held_out_rms_px']), .1)

    def test_long_capture_checks_all_holdouts_after_bounding_training(self):
        xyz = np.float32([[x*.025, y*.025, 0] for y in range(6) for x in range(8)])
        rng = np.random.default_rng(22)
        samples = []
        for i in range(99):
            rv = rng.uniform(-.5, .5, 3)
            tv = rng.uniform([-.23,-.16,.63],[.14,.13,.94])
            r2 = cv2.Rodrigues(self.R @ cv2.Rodrigues(rv)[0])[0]
            xy = [cv2.projectPoints(xyz, r, t, self.K, None)[0].reshape(-1, 2)
                  for r, t in [(rv, tv), (r2, self.R @ tv + self.t)]]
            xy[1] = align_plain_target(xy[1], (-(i % 2), -((i // 2) % 2)))
            samples.append(dict(ids=list(range(48)), xy=xy, auto_order=True))
        # The first 24 training poses alone cannot calibrate either camera.
        # Newly observed poses later in the capture must enter the selection.
        samples[:30] = [samples[0]] * 30
        meta = dict(size=[1280, 720], devices=['a', 'b'], board=PLAIN_BOARD)
        fitted = solve_pair(samples, meta, max_train=24)
        self.assertEqual(fitted['training_count'], 24)
        self.assertEqual(fitted['held_out_count'], 16)
        self.assertEqual(len(fitted['held_out_rms_px']), 16)
        np.testing.assert_allclose(fitted['t'], self.t, atol=.001)
        self.assertLess(max(fitted['held_out_rms_px']), .1)
        samples[95]['xy'][1] = np.array(samples[95]['xy'][1]) + [12, 0]
        with self.assertRaisesRegex(ValueError, r'12\.0 px .*표본 96'):
            solve_pair(samples, meta, max_train=24)
