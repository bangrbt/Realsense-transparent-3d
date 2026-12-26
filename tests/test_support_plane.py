import unittest
from unittest.mock import patch
import numpy as np
import torch
from transparent3d.support_plane import fit_plane,depth_support_plane
from transparent3d.pose_optimization import PoseCorrections
from transparent3d.geometry import orbit_pose


class SupportPlaneTests(unittest.TestCase):
    def support_fixture(self):
        K=np.array([[400.,0,240],[0,400.,180],[0,0,1.]])
        pose=orbit_pose(.4,.5,.45,0);height,width=360,480
        yy,xx=np.indices((height,width));rays=np.stack(((xx-240)/400,(yy-180)/400,np.ones_like(xx)),-1)@pose[:3,:3]
        center=-pose[:3,:3].T@pose[:3,3];valid=rays[:,:,2]<-.01
        t=-center[2]/np.where(valid,rays[:,:,2],-1.)
        points=center+rays*t[:,:,None]
        outer=np.linalg.norm(points[:,:,:2],axis=-1)>.24
        t[outer]=(-.06-center[2])/np.where(valid,rays[:,:,2],-1.)[outer]
        depth=np.where(valid& (t>0)&(t<1.5),np.rint(t*1000),0).astype('uint16')
        from transparent3d.geometry import workspace_roi
        mask=workspace_roi(depth.shape,pose,K,.06,.16)
        depth[mask>0]=0
        return K,pose,depth,mask

    def test_local_support_uses_origin_region_and_reserved_sensor_pixels(self):
        K,pose,depth,mask=self.support_fixture();before=depth.copy()
        result=depth_support_plane(depth,mask,K,np.zeros(5),.001,pose,support_radius_m=.05)
        expected=-pose[:3,2]@pose[:3,3]
        self.assertAlmostEqual(result['camera_height_m'],expected,places=3)
        self.assertGreater(result['reserved_inlier_fraction'],.95)
        self.assertGreaterEqual(result['reserved_points'],60)
        self.assertFalse(result['object_labels_used'])
        np.testing.assert_array_equal(before,depth)

    def test_local_support_rejects_fit_that_disagrees_with_reserved_depth(self):
        K,pose,depth,mask=self.support_fixture()
        fake=dict(normal_camera=pose[:3,2].tolist(),camera_height_m=float(-pose[:3,2]@pose[:3,3]+.012))
        with patch('transparent3d.support_plane.fit_plane',return_value=fake):
            with self.assertRaisesRegex(ValueError,'giữ lại'):
                depth_support_plane(depth,mask,K,np.zeros(5),.001,pose,support_radius_m=.05)

    def test_local_support_does_not_treat_missing_depth_as_observations(self):
        K,pose,depth,mask=self.support_fixture()
        with self.assertRaises(ValueError):depth_support_plane(np.zeros_like(depth),mask,K,np.zeros(5),.001,pose,support_radius_m=.05)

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
