import unittest
import cv2
import numpy as np
from transparent3d.geometric_features import camera_plane,plane_homography,depth_anomaly,homography_residual,feature_maps


class GeometricFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.K=np.array([[120.,0,64],[0,120.,48],[0,0,1.]])
        self.pose=np.diag([1.,-1.,-1.,1.]);self.pose[2,3]=1.

    def test_plane_sign_depth_holes_and_elevated_object(self):
        depth=np.ones((96,128),np.float32);depth[30:50,50:70]=.8;depth[35:40,55:60]=0
        maps=depth_anomaly(depth,self.K,self.pose)
        np.testing.assert_allclose(maps['plane_depth_m'],1)
        self.assertAlmostEqual(float(maps['signed_plane_diff'][30,50]),-.2,places=5)
        self.assertEqual(maps['signed_plane_diff'][36,56],0)
        self.assertEqual(maps['hole_flag'][36,56],1)
        n,d=camera_plane(self.pose);np.testing.assert_allclose(n,[0,0,-1]);self.assertEqual(d,1)

    def test_warp_direction_and_illumination_invariance(self):
        rng=np.random.default_rng(17)
        image=cv2.GaussianBlur(rng.integers(30,190,(96,128,3),dtype=np.uint8),(3,3),0)
        neighbors=[]
        for shift in (.025,.05,.075):
            pose=self.pose.copy();pose[0,3]=-shift
            H=plane_homography(self.K,self.K,self.pose,pose)
            np.testing.assert_allclose(H[:2,2],[-120*shift,0],atol=1e-8)
            other=cv2.warpPerspective(image,H,(128,96))
            other=np.clip(other.astype(float)*1.1+8,0,255).astype(np.uint8)
            neighbors.append(dict(image=other,pose=pose))
        residual,confidence=homography_residual(image,self.K,self.pose,neighbors)
        self.assertLess(float(np.median(residual[15:80,20:105])),.03)
        self.assertGreater(float(confidence[15:80,20:105].mean()),.2)

    def test_textureless_and_missing_views_have_low_confidence(self):
        image=np.full((96,128,3),100,np.uint8);pose=self.pose.copy();pose[0,3]=-.05
        residual,confidence=homography_residual(image,self.K,self.pose,[dict(image=image,pose=pose)])
        self.assertEqual(float(confidence.max()),0)
        features,maps=feature_maps(image,np.zeros((96,128),np.float32),self.K,self.pose)
        self.assertEqual(features.shape,(7,96,128));self.assertTrue(np.isfinite(features).all())
        self.assertEqual(float(maps['confidence'].max()),0)

    def test_singular_plane_and_behind_camera(self):
        pose=self.pose.copy();pose[2,3]=0
        with self.assertRaises(ValueError):plane_homography(self.K,self.K,pose,self.pose)
        pose=np.eye(4);pose[2,3]=-1
        maps=depth_anomaly(np.ones((96,128),np.float32),self.K,pose)
        self.assertFalse(maps['plane_valid'].any())


if __name__=='__main__':unittest.main()
