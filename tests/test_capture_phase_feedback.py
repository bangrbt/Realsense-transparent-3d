"""Phase capture responsiveness, real pixel coordinates and honest workspace box."""
import copy,time
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import torch
import cv2
import numpy as np
from transparent3d.acquisition import frame_quality,CapturePolicy
from transparent3d.capture_feedback import workspace_box,BOX_EDGES,live_capture_options
from transparent3d.config import load_config
from transparent3d.geometry import orbit_pose,workspace_roi
from transparent3d.live_scan import assess_frame,Coverage
from transparent3d.scan_runtime import ScanEngine


class PhaseCaptureTests(unittest.TestCase):
    def test_integer_qc_preserves_native_laplacian_metric(self):
        rng=np.random.default_rng(17);image=rng.integers(0,256,(360,640,3),dtype='uint8')
        region=np.zeros((360,640),'uint8');region[80:280,190:430]=255
        reference=cv2.Laplacian(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),cv2.CV_64F)
        q=frame_quality(image,region,sharpness_region=region==0)
        self.assertAlmostEqual(q['global_laplacian_variance'],reference.var(),places=8)
        self.assertAlmostEqual(q['roi_laplacian_variance'],reference[region>0].var(),places=8)
        self.assertAlmostEqual(q['capture_sharpness'],reference[region==0].var(),places=8)

    def test_background_uses_background_texture_while_object_keeps_roi_qc(self):
        from test_live_scan import intrinsics
        intr=intrinsics();pose=orbit_pose(0,.7,.5,0);K=np.array([[150.,0,80],[0,150.,60],[0,0,1.]])
        roi=workspace_roi((120,160),pose,K,.04,.1)
        rng=np.random.default_rng(4);image=rng.integers(40,215,(120,160,3),dtype='uint8')
        # Extend the smooth patch beyond the ROI to avoid an artificial sharp border.
        smooth=cv2.dilate(roi,np.ones((9,9),'uint8'))>0;image[smooth]=110
        f=dict(color=image,depth=np.full((120,160),700,'uint16'))
        args=(f,pose,intr,dict(inliers=100,reprojection_rms_px=.2),.04,.1,dict(min_sharpness=20))
        empty=assess_frame(*args,phase='empty');obj=assess_frame(*args,phase='object')
        self.assertTrue(empty[0],empty[2]);self.assertFalse(obj[0])
        self.assertEqual(empty[1]['sharpness_source'],'opaque_background_outside_workspace')
        self.assertEqual(obj[1]['roi_laplacian_variance'],0.)

    def test_handheld_accepts_sharp_slow_motion_without_a_long_stop(self):
        config=load_config('configs/glass01_pilot.yaml');options=live_capture_options(config);policy=CapturePolicy(options)
        q=dict(global_laplacian_variance=100.,roi_laplacian_variance=100.,workspace_visible=True)
        image=np.zeros((10,10,3),'uint8');accepted_at=None
        for i in range(6):
            t=i/15;pose=orbit_pose(np.radians(8*t),.5,.4,0)
            ready,_=policy.consider(image,pose,t,[],.15,quality=q)
            if ready:accepted_at=t;break
        self.assertIsNotNone(accepted_at);self.assertLessEqual(accepted_at,.2)
        policy.saved(accepted_at);self.assertIsNotNone(policy.stable_since)
        strict=CapturePolicy(config['capture']);self.assertEqual(strict.options['max_angular_speed_deg_s'],3)
        strict.consider(image,orbit_pose(0,.5,.4,0),0,[],.15,quality=q)
        self.assertFalse(strict.consider(image,orbit_pose(np.radians(8/15),.5,.4,0),1/15,[],.15,quality=q)[0])

    def test_handheld_does_not_accept_blur_or_bad_pose(self):
        opts=live_capture_options(load_config());policy=CapturePolicy(opts);pose=orbit_pose(0)
        blurred=dict(global_laplacian_variance=0.,roi_laplacian_variance=0.,workspace_visible=True)
        image=np.zeros((10,10,3),'uint8');policy.consider(image,pose,0,[],.15,quality=blurred)
        self.assertFalse(policy.consider(image,pose,1,[],.15,quality=blurred)[0])
        self.assertFalse(policy.consider(image,None,2,[],.15,quality=blurred)[0])

    def test_live_cached_sector_selection_does_not_recompute_saved_pose_plans(self):
        options=live_capture_options(load_config());options.update(prefer_coverage_cells=True,min_angle_deg=0)
        coverage=Coverage(.15,options);pose=orbit_pose(0,.5,.4,0);coverage.commit('first',pose)
        quality=dict(global_laplacian_variance=100,workspace_visible=True);image=np.zeros((10,10,3),'uint8')
        policy=CapturePolicy(options);policy.consider(image,pose,0,[pose],.15,quality=quality,coverage=coverage)
        coverage.plan()
        with patch('transparent3d.quality.capture_plan',side_effect=AssertionError('Cached live plan required')):
            ready,reason=policy.consider(image,pose,1,[pose],.15,quality=quality,coverage=coverage)
        self.assertFalse(ready);self.assertIn('đã lưu',reason)

    def test_box_has_eight_projected_corners_and_no_fake_lost_pose(self):
        from test_live_scan import intrinsics
        intr=intrinsics();pose=orbit_pose(0,.7,.5,0);points=workspace_box(pose,intr,.04,.1)
        self.assertEqual(points.shape,(8,2));self.assertEqual(len(BOX_EDGES),12);self.assertTrue(np.isfinite(points).all())
        self.assertIsNone(workspace_box(None,intr,.04,.1))
        invalid=np.eye(4);invalid[2,3]=-.1;self.assertIsNone(workspace_box(invalid,intr,.04,.1))

    def test_tracking_channel_is_updated_even_when_geometry_is_throttled(self):
        from test_live_scan import frame,intrinsics
        with TemporaryDirectory() as d:
            e=ScanEngine(load_config(),d);e.intr=intrinsics();e.radius=.04;e.height=.1
            class Tracker:
                def track(self,*args):return orbit_pose(0,.7,.5,0),dict(inliers=80,reprojection_rms_px=.2)
            e.tracker=Tracker();e.next_visualization=time.monotonic()+100
            class Visualization:
                def __init__(self):
                    from transparent3d.scan_runtime import Latest
                    self.input=Latest()
            e.visualizer=Visualization();e.process_frame(frame())
            _,result=e.tracking_output.get();self.assertIsNotNone(result);self.assertIsNotNone(result['pose'])
            self.assertIsNone(e.last_packet)

    def test_manual_while_writing_is_reported_instead_of_silently_ignored(self):
        from test_live_scan import frame,intrinsics
        with TemporaryDirectory() as d:
            e=ScanEngine(load_config(),d);e.intr=intrinsics();e.pending=True;e.manual='manual';e.process_frame(frame())
            event=e.events.get_nowait();self.assertEqual(event['type'],'capture_busy')


class PhaseCaptureWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app=QApplication.instance() or QApplication([])
    def packet(self):
        from test_live_scan import frame,intrinsics
        f=frame();pose=orbit_pose(0,.7,.5,0);coverage=Coverage(.1).snapshot(pose)
        return dict(frame=f,intrinsics=intrinsics(),pose=pose,pose_quality=dict(inliers=80,reprojection_rms_px=.2),
            coverage=coverage,radius=.04,height=.1,roi=None,reasons=[],capture_state='ready',capture_reason='Sẵn sàng',phase='object')
    def test_box_drawn_on_matching_rgb_and_raw_is_unchanged(self):
        from transparent3d.studio import ImageCanvas
        from transparent3d.scan_widgets import ScanTab
        p=self.packet();raw=p['frame']['color'];before=raw.copy();tab=ScanTab(ImageCanvas())
        with patch('transparent3d.scan_widgets.workspace_box',wraps=workspace_box) as box:
            tab.show_rgbd(p['frame'],p['intrinsics'],p)
            self.assertEqual(box.call_count,1)
        self.assertTrue(np.any(tab.rgb.image!=raw));np.testing.assert_array_equal(raw,before)
        tab.close()
    def test_stale_or_lost_pose_never_draws_current_box(self):
        from transparent3d.studio import ImageCanvas
        from transparent3d.scan_widgets import ScanTab
        p=self.packet();tab=ScanTab(ImageCanvas());stale=copy.copy(p);stale['frame']=dict(p['frame'],frame_number=99)
        with patch('transparent3d.scan_widgets.workspace_box',side_effect=AssertionError('Do not use stale pose')):
            tab.show_rgbd(p['frame'],p['intrinsics'],stale)
        tab.set_tracking(dict(p,pose=None,capture_reason='Mất tracking'))
        self.assertIn('Mất tracking',tab.capture_status.text());tab.close()
