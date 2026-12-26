"""Reference lifetime, metric landmark identity and observable ROI drift guards."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import numpy as np

from transparent3d.calibration import unproject
from transparent3d.geometry import orbit_pose
from transparent3d.tracking import BackgroundTracker, Keyframe, solve_background_pose, pose_distance
from transparent3d.tracking_reference import (inherit_landmarks, prune_reference,
    reference_order, roi_pose_disagreement, ReferenceIndex)


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_tracking import textured_table
        cls.render=staticmethod(textured_table)
        cls.K=np.array([[400.,0,240],[0,400.,180],[0,0,1.]])
        rng=np.random.default_rng(17)
        cls.texture=cv2.GaussianBlur(rng.integers(0,256,(1000,1000,3),dtype='uint8'),(3,3),.6)
        cls.pose=orbit_pose(.4,.5,.45,0)
        cls.image,cls.depth=cls.render(cls.pose,cls.K,cls.texture)

    def tracker(self):
        t=BackgroundTracker(self.K,np.zeros(5),.001,.06,.15,online_options={})
        t.initialise(self.image,self.depth,self.pose)
        return t

    def test_known_landmarks_keep_exact_xyz_instead_of_accumulating_depth_noise(self):
        rng=np.random.default_rng(4);world=rng.uniform(-.1,.1,(80,3));pixels=rng.uniform(0,300,(80,2))
        measured=world+rng.normal(0,.003,world.shape)
        fixed,keep,inherited=inherit_landmarks(measured,pixels,world,pixels)
        np.testing.assert_array_equal(fixed,world)
        self.assertTrue(keep.all());self.assertTrue(inherited.all())

    def test_conflicting_old_landmark_is_dropped_and_not_recreated(self):
        world=np.array([[0.,0.,0.],[.1,0,0]]);pixels=np.array([[10.,10.],[30.,30.]])
        measured=world.copy();measured[0,0]+=.04
        fixed,keep,inherited=inherit_landmarks(measured,pixels,world,pixels)
        np.testing.assert_array_equal(keep,[False,True])
        np.testing.assert_array_equal(inherited,[False,True])
        np.testing.assert_array_equal(fixed[1],world[1])

    def test_frozen_map_cannot_add_new_xyz_from_the_object_pass(self):
        old=np.array([[0.,0.,0.]]);pixels=np.array([[10.,10.],[30.,30.]])
        _,keep,_=inherit_landmarks(np.array([[.001,0,0],[.1,0,0]]),pixels,old,pixels[:1],allow_new=False)
        np.testing.assert_array_equal(keep,[True,False])

    def test_reference_pruning_preserves_frozen_bank_and_origin(self):
        keys=[SimpleNamespace(pose=orbit_pose(a)) for a in np.linspace(0,2*np.pi,16,endpoint=False)]
        frozen=keys[:14];last=keys[-1]
        prune_reference(keys,15,fixed_count=14)
        self.assertEqual(len(keys),15)
        self.assertTrue(all(a is b for a,b in zip(keys[:14],frozen)))
        self.assertIs(keys[-1],last)

    def test_nearby_old_view_is_considered_after_more_than_twelve_keyframes(self):
        keys=[SimpleNamespace(pose=orbit_pose(a)) for a in np.linspace(0,2*np.pi,30,endpoint=False)]
        indices=reference_order(keys,keys[6].pose,nearby=3,recent=2)
        self.assertIn(6,indices);self.assertIn(0,indices);self.assertIn(29,indices)

    def test_descriptor_retrieval_can_find_an_old_nonlocal_reference(self):
        rng=np.random.default_rng(27);keys=[]
        for _ in range(18):keys.append(SimpleNamespace(descriptors=rng.integers(0,256,(90,32),dtype='uint8')))
        index=ReferenceIndex();found=index.rank(keys,keys[5].descriptors.copy())
        self.assertEqual(found[0],5)
        # Changing the bank invalidates owners; returned indices stay valid.
        self.assertTrue(all(i<len(keys)-1 for i in index.rank(keys[:-1],keys[5].descriptors.copy())))

    def test_xy_slide_can_pass_support_plane_but_must_fail_roi_agreement(self):
        t=self.tracker();bad=self.pose.copy();bad[:3,3]-=self.pose[:3,:3]@np.array([.018,0,0])
        self.assertTrue(t.metric_guard.verify_support(bad,self.depth)['support_plane_consistency_ok'])
        self.assertGreater(roi_pose_disagreement(self.pose,bad,self.K,.06,.15),6.)
        t.add_keyframe(self.image,self.depth,self.pose)
        world=t.keyframes[0].world;uv=cv2.projectPoints(world,cv2.Rodrigues(self.pose[:3,:3])[0],self.pose[:3,3],self.K,None)[0].reshape(-1,2)
        quality=dict(inliers=len(world),background_hull_fraction=.5,reprojection_rms_px=.1)
        candidates=[(self.pose.copy(),dict(quality),world,uv),(bad,dict(quality),world,uv)]
        before=t.last_pose.copy();count=len(t.keyframes)
        with patch.object(t,'checked_candidate',side_effect=candidates):
            with self.assertRaisesRegex(ValueError,'ROI'):t.track(self.image,self.depth)
        np.testing.assert_array_equal(t.last_pose,before)
        self.assertEqual(len(t.keyframes),count);self.assertIsNone(t.flow.gray)

    def test_pause_stops_map_growth_without_resetting_world(self):
        t=self.tracker();world=t.keyframes[0].world.copy();t.set_learning_enabled(False)
        t.add_keyframe(self.image,self.depth,self.pose)
        self.assertEqual(len(t.keyframes),1)
        pose,_=t.track(self.image,self.depth)
        self.assertLess(pose_distance(pose,self.pose)[0],.002)
        np.testing.assert_array_equal(t.keyframes[0].world,world)

    def test_empty_to_object_locks_all_background_anchors_and_landmarks(self):
        t=self.tracker();t.set_phase('empty')
        for angle in [.44,.48,.52,.56,.60,.64]:
            pose=orbit_pose(angle,.5,.45,0);image,depth=self.render(pose,self.K,self.texture)
            t.track(image,depth)
        t.set_phase('object');fixed=t.fixed_background_count
        original=[k.world.copy() for k in t.keyframes]
        self.assertGreaterEqual(fixed,3)
        for angle in [.68,.72,.76]:
            truth=orbit_pose(angle,.5,.45,0);image,depth=self.render(truth,self.K,self.texture)
            pose,q=t.track(image,depth)
            self.assertLess(pose_distance(pose,truth)[0],.01)
            self.assertEqual(q['frozen_background_keyframes'],fixed)
        for i,w in enumerate(original):np.testing.assert_array_equal(t.keyframes[i].world,w)
        self.assertTrue(all(k.inherited_points==len(k.world) for k in t.keyframes[fixed:]))

    def test_direct_object_capture_does_not_regress_to_a_small_fifo_map(self):
        t=self.tracker();t.set_phase('object');origin=t.keyframes[0].world.copy()
        for angle in np.linspace(.4,.4+2*np.pi,49)[1:]:
            truth=orbit_pose(angle,.5,.45,0);image,depth=self.render(truth,self.K,self.texture)
            pose,_=t.track(image,depth)
            self.assertLess(pose_distance(pose,truth)[0],.02)
        self.assertGreater(len(t.keyframes),12)
        self.assertEqual(t.fixed_background_count,1)
        np.testing.assert_array_equal(t.keyframes[0].world,origin)

    def test_inverse_brown_depth_and_pnp_agree_with_realsense_calibration(self):
        try:import pyrealsense2 as rs
        except ImportError:self.skipTest('RealSense SDK not installed')
        K=np.array([[633.,0,640.],[0,632.,360.],[0,0,1.]])
        coeffs=[-.0555,.0654,-.000316,.000338,-.0205]
        intr=rs.intrinsics();intr.width=1280;intr.height=720;intr.fx=633.;intr.fy=632.;intr.ppx=640.;intr.ppy=360.;intr.coeffs=coeffs;intr.model=rs.distortion.inverse_brown_conrady
        yy,xx=np.mgrid[100:650:65,100:1200:95];pixels=np.c_[xx.ravel(),yy.ravel()].astype(float)
        z=np.linspace(.5,.9,len(pixels))
        camera=np.array([rs.rs2_deproject_pixel_to_point(intr,list(p),float(d)) for p,d in zip(pixels,z)])
        actual=unproject(pixels,z,K,coeffs,'inverse_brown_conrady')
        np.testing.assert_allclose(actual,camera,atol=3e-6)
        world=(camera-self.pose[:3,3])@self.pose[:3,:3]
        pose,q=solve_background_pose(world,pixels,K,np.array(coeffs),(720,1280),distortion_model='inverse_brown_conrady')
        np.testing.assert_allclose(pose,self.pose,atol=2e-5)
        self.assertLess(q['reprojection_rms_px'],.001)


if __name__=='__main__':unittest.main()
