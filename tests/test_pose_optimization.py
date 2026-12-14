import unittest
import numpy as np
import torch
from transparent3d.geometry import orbit_pose, validate_pose
from transparent3d.pose_optimization import PoseCorrections


class PoseCorrectionTests(unittest.TestCase):
    def test_se3_anchor_bounds_and_nonzero_finite_gradient_at_initialisation(self):
        poses=np.array([orbit_pose(a) for a in (0.,1.,2.)])
        model=PoseCorrections(poses,'cpu')
        np.testing.assert_allclose(model.pose(1).detach(),poses[1],atol=1e-7)
        loss=model.pose(1)[:3,3].sum()+model.regularizer();loss.backward()
        self.assertTrue(torch.isfinite(model.offsets.grad).all())
        self.assertGreater(float(model.offsets.grad[1].abs().sum()),0)
        self.assertEqual(float(model.offsets.grad[0].abs().sum()),0)
        with torch.no_grad():model.offsets.fill_(100)
        rotation,shift=model.deltas()
        self.assertLessEqual(float(shift.detach().abs().max()),.03000001)
        np.testing.assert_allclose(model.pose(0).detach(),poses[0],atol=1e-7)
        validate_pose(model.pose(1).detach().numpy())
        self.assertGreater(float(model.regularizer().detach()),0)
