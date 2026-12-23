"""Metric background/plane drift rejection and bounded unconfirmed LK tracking."""
import time,unittest
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from transparent3d.calibration import unproject
from transparent3d.geometry import orbit_pose,workspace_roi
from transparent3d.tracking import BackgroundTracker
from transparent3d.tracking_guard import BackgroundMetricGuard,PoseVerificationError


class TrackingGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_tracking import textured_table
        rng=np.random.default_rng(43)
        cls.texture=cv2.GaussianBlur(rng.integers(0,256,(1000,1000,3),dtype='uint8'),(3,3),.6)
        cls.K=np.array([[400.,0,240],[0,400.,180],[0,0,1.]])
        cls.pose=orbit_pose(.4,.5,.45,0);cls.image,cls.depth=textured_table(cls.pose,cls.K,cls.texture)

    def tracker(self,**options):
        tracker=BackgroundTracker(self.K,np.zeros(5),.001,.06,.15,online_options=dict(enabled=True,**options))
        tracker.initialise(self.image,self.depth,self.pose)
        return tracker

    def points(self,tracker):
        world=tracker.keyframes[0].world
        uv=cv2.projectPoints(world,cv2.Rodrigues(self.pose[:3,:3])[0],self.pose[:3,3],self.K,np.zeros(5))[0].reshape(-1,2)
        return world,uv

    def test_correct_metric_pose_passes_with_quantized_depth_noise(self):
        tracker=self.tracker();world,uv=self.points(tracker)
        noise=np.random.default_rng(2).integers(-1,2,self.depth.shape)
        depth=(self.depth.astype(int)+noise).astype('uint16')
        report=tracker.metric_guard.verify(self.pose,world,uv,depth)
        self.assertTrue(report['metric_depth_consistency_ok']);self.assertTrue(report['support_plane_consistency_ok'])
        self.assertLess(report['metric_depth_median_mm'],2.)

    def test_wrong_depth_pose_rejected_even_with_perfect_image_correspondences(self):
        tracker=self.tracker();world,uv=self.points(tracker)
        # Uniformly scale camera-space structure: image projections stay identical.
        bad=self.pose.copy();bad[:3,3]*=1.2
        scaled=world*1.2
        reprojected=cv2.projectPoints(scaled,cv2.Rodrigues(bad[:3,:3])[0],bad[:3,3],self.K,np.zeros(5))[0].reshape(-1,2)
        np.testing.assert_allclose(reprojected,uv,atol=1e-8)
        with self.assertRaises(PoseVerificationError) as ctx:tracker.metric_guard.verify(bad,scaled,uv,self.depth)
        self.assertFalse(ctx.exception.metrics['metric_depth_consistency_ok'])

    def test_fixed_plane_catches_self_consistent_but_contaminated_new_landmarks(self):
        tracker=self.tracker();_,uv=self.points(tracker);bad=self.pose.copy();bad[:3,3]+=self.pose[:3,2]*.04
        z,valid=tracker.metric_guard.sample(self.depth,uv);uv=uv[valid]
        observed=unproject(uv,z[valid],self.K,np.zeros(5))
        contaminated=(observed-bad[:3,3])@bad[:3,:3]
        before=tracker.metric_guard.support.copy()
        with self.assertRaises(PoseVerificationError) as ctx:tracker.metric_guard.verify(bad,contaminated,uv,self.depth)
        self.assertFalse(ctx.exception.metrics['support_plane_consistency_ok'])
        self.assertGreater(ctx.exception.metrics['support_plane_median_mm'],30.)
        np.testing.assert_array_equal(before,tracker.metric_guard.support)

    def test_glass_depth_holes_inside_excluded_volume_do_not_drive_guard(self):
        tracker=self.tracker();world,uv=self.points(tracker)
        depth=self.depth.copy();roi=workspace_roi(depth.shape,self.pose,self.K,.06*1.25,.15*1.1);depth[roi>0]=0
        before=depth.copy();report=tracker.metric_guard.verify(self.pose,world,uv,depth)
        self.assertTrue(report['metric_depth_consistency_ok']);np.testing.assert_array_equal(depth,before)

    def test_missing_background_depth_never_becomes_a_pass(self):
        tracker=self.tracker();world,uv=self.points(tracker)
        with self.assertRaises(ValueError):tracker.metric_guard.verify(self.pose,world,uv,np.zeros_like(self.depth))
        with self.assertRaises(ValueError):tracker.metric_guard.verify_support(self.pose,np.zeros_like(self.depth))

    def test_bounded_rgbd_refinement_recovers_a_small_pose_error(self):
        tracker=self.tracker();world,uv=self.points(tracker)
        bad=self.pose.copy();bad[:3,3]+=self.pose[:3,2]*.015
        corrected,report=tracker.metric_guard.refine(bad,world,uv,self.depth)
        np.testing.assert_allclose(corrected,self.pose,atol=.002)
        self.assertTrue(report['metric_pose_refined']);self.assertTrue(report['support_plane_consistency_ok'])

    def test_metric_refinement_cannot_snap_a_large_drift_back_or_reanchor_world(self):
        tracker=self.tracker();world,uv=self.points(tracker)
        bad=self.pose.copy();bad[:3,3]+=self.pose[:3,2]*.10
        with self.assertRaisesRegex(ValueError,'safe bound'):tracker.metric_guard.refine(bad,world,uv,self.depth)

    def test_lk_cannot_continue_indefinitely_without_descriptor_confirmation(self):
        tracker=self.tracker(orb_interval=2,max_unverified_frames=4,max_unverified_s=20.)
        tracker.track(self.image,self.depth);origin=tracker.keyframes[0].world.copy();count=len(tracker.keyframes)
        class NoMatches:
            def knnMatch(self,*args,**kwargs):return []
            def match(self,*args,**kwargs):return []
        tracker.matcher=NoMatches()
        for _ in range(3):tracker.track(self.image,self.depth)
        last=tracker.last_pose.copy()
        with self.assertRaisesRegex(ValueError,'ORB xác nhận'):tracker.track(self.image,self.depth)
        self.assertIsNone(tracker.flow.gray);self.assertEqual(len(tracker.keyframes),count)
        np.testing.assert_array_equal(tracker.keyframes[0].world,origin);np.testing.assert_array_equal(tracker.last_pose,last)

    def test_unverified_wall_time_is_bounded_even_when_processing_is_slow(self):
        tracker=self.tracker();tracker.last_descriptor_time=time.monotonic()-2.
        with self.assertRaisesRegex(ValueError,'ORB xác nhận'):
            tracker.accept_temporal(None,None,None,8)

    def test_live_full_orbit_retains_the_original_support_reference(self):
        from test_tracking import textured_table
        from transparent3d.tracking import pose_distance
        tracker=self.tracker();support=tracker.metric_guard.support.copy()
        for angle in np.linspace(.4,.4+2*np.pi,49)[1:]:
            truth=orbit_pose(angle,.5,.45,0);image,depth=textured_table(truth,self.K,self.texture)
            pose,report=tracker.track(image,depth)
            self.assertTrue(report['metric_depth_consistency_ok']);self.assertTrue(report['support_plane_consistency_ok'])
            distance,angle_error=pose_distance(pose,truth)
            self.assertLess(distance,.02);self.assertLess(angle_error,2.)
        np.testing.assert_array_equal(tracker.metric_guard.support,support)

    def test_guard_rejection_blocks_manual_save_coverage_and_world_trajectory(self):
        from transparent3d.scan_runtime import ScanEngine
        from transparent3d.config import load_config
        from test_live_scan import frame,intrinsics
        class Tracker:
            def track(self,*args):
                raise PoseVerificationError('Pose trôi khỏi mặt đỡ ban đầu',dict(support_plane_consistency_ok=False))
        class Writer:
            def __init__(self):self.jobs=[]
            def submit(self,job):self.jobs.append(job);return True
        with TemporaryDirectory() as d:
            engine=ScanEngine(load_config(),d);engine.intr=intrinsics();engine.tracker=Tracker()
            engine.phase='object';engine.manual='manual';engine.writer=Writer();engine.process_frame(frame())
            self.assertFalse(engine.pending);self.assertIsNone(engine.current_pose)
            self.assertEqual(len(engine.model.trajectory),0);self.assertEqual(len(engine.coverage.accepted),0)
            self.assertFalse(any(job['type']=='save' for job in engine.writer.jobs))
            self.assertIn('mặt đỡ',engine.last_packet['capture_reason'])
            self.assertFalse(engine.last_packet['pose_quality']['support_plane_consistency_ok'])


if __name__=='__main__':unittest.main()
