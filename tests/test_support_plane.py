import unittest
import numpy as np
import torch
from transparent3d.support_plane import fit_plane
from transparent3d.pose_optimization import PoseCorrections
from transparent3d.geometry import orbit_pose


class SupportPlaneTests(unittest.TestCase):
    def test_plane_estimates_height_and_direction_with_background_outliers(self):
        rng=np.random.default_rng(42);n=np.array([0.,-.8,-.6]);d=.4
        x=rng.uniform(-.4,.4,1600);y=rng.uniform(-.2,.3,1600)
        z=(-d-n[1]*y)/n[2]+rng.normal(0,.0005,len(x))
        points=np.c_[x,y,z];points[:300]=rng.uniform(-1,1,(300,3))
        p=fit_plane(points,n)
        np.testing.assert_allclose(p['normal_camera'],n,atol=.001)
        self.assertAlmostEqual(p['camera_height_m'],d,places=3)
        self.assertLess(p['rms_mm'],1.)

    def test_joint_correction_cannot_violate_observed_table_plane(self):
        poses=np.array([orbit_pose(a) for a in [0.,1.]])
        model=PoseCorrections(poses,'cpu',lock_support_plane=True)
        with torch.no_grad():model.offsets[1].fill_(2.)
        pose=model.pose(1).detach().numpy();old=poses[1]
        np.testing.assert_allclose(pose[:3,2],old[:3,2],atol=1e-7)
        camera=-pose[:3,:3].T@pose[:3,3];original=-old[:3,:3].T@old[:3,3]
        self.assertAlmostEqual(camera[2],original[2],places=6)
