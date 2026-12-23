"""Capture performance architecture and real geometric guards, no hardware required."""
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from transparent3d.tracking import BackgroundTracker,pose_distance
from transparent3d.tracking_flow import BackgroundFlow
from transparent3d.geometry import orbit_pose,project
from transparent3d.scan_runtime import PreviewWorker,Latest,ScanEngine
from transparent3d.config import load_config
from transparent3d.live_scan import Coverage,assess_frame


class CaptureLatencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_tracking import textured_table
        rng=np.random.default_rng(17);cls.texture=cv2.GaussianBlur(rng.integers(0,256,(1000,1000,3),dtype='uint8'),(3,3),.6)
        cls.K=np.array([[400.,0,240],[0,400.,180],[0,0,1.]])
        cls.frames=[]
        for i in range(20):
            p=orbit_pose(.4+i*.008,.5,.45,0);a,d=textured_table(p,cls.K,cls.texture);cls.frames.append((a,d,p))

    def tracker(self,**options):
        t=BackgroundTracker(self.K,np.zeros(5),.001,.06,.15,online_options=dict(enabled=True,**options))
        t.initialise(*self.frames[0][:2],self.frames[0][2]);return t

    def test_temporal_flow_avoids_repeated_orb_and_keeps_metric_pose(self):
        t=self.tracker();_,quality=t.track(*self.frames[1][:2]);self.assertEqual(quality['tracking_frontend'],'ORB_relocalization')
        with patch.object(t,'features',side_effect=AssertionError('No ORB for this adjacent frame')):
            pose,q=t.track(*self.frames[2][:2])
        self.assertEqual(q['tracking_frontend'],'LK_forward_backward_PnP')
        metres,degrees=pose_distance(pose,self.frames[2][2]);self.assertLess(metres,.01);self.assertLess(degrees,1.)
        self.assertFalse(q['anchor_checked']);self.assertNotIn('loop_consistency_ok',q)
        uv,_=project(t.flow.world,pose,self.K)
        from transparent3d.geometry import workspace_roi
        excluded=workspace_roi(self.frames[2][0].shape[:2],pose,self.K,t.radius*1.25,t.height*1.1)
        xy=np.rint(uv).astype(int);self.assertFalse(excluded[xy[:,1],xy[:,0]].any())

    def test_periodic_orb_checks_and_loss_recovery_do_not_reset_world(self):
        t=self.tracker(orb_interval=4);methods=[]
        for f in self.frames[1:9]:
            _,q=t.track(*f[:2]);methods.append(q['tracking_frontend'])
        self.assertGreaterEqual(methods.count('ORB_relocalization'),3)
        with self.assertRaises(ValueError):t.track(np.zeros_like(self.frames[0][0]),self.frames[0][1])
        self.assertIsNone(t.flow.gray)
        pose,q=t.track(*self.frames[0][:2]);self.assertEqual(q['tracking_frontend'],'ORB_relocalization')
        self.assertLess(pose_distance(pose,self.frames[0][2])[0],.01)

    def test_resized_features_stay_in_original_pixel_coordinates(self):
        t=self.tracker(max_size=320)
        pose,q=t.track(*self.frames[1][:2]);self.assertGreater(q['inliers'],24)
        self.assertLess(pose_distance(pose,self.frames[1][2])[0],.015)

    def test_bad_motion_cannot_be_accepted_via_flow(self):
        t=self.tracker();t.track(*self.frames[1][:2])
        f=self.frames[2];bad=orbit_pose(2.,1.,.7,0)
        fake=(bad,dict(inliers=100,background_hull_fraction=.5),np.zeros((40,3)),np.zeros((40,2)))
        with patch.object(t,'solve_candidate',return_value=fake):
            with self.assertRaises(ValueError):t.track(*f[:2])
        self.assertIsNone(t.flow.gray)

    def test_coverage_cached_until_saved_evidence_changes(self):
        from transparent3d import live_scan
        cov=Coverage(.15);pose=self.frames[0][2]
        with patch('transparent3d.live_scan.capture_plan',wraps=live_scan.capture_plan) as builder:
            for _ in range(15):cov.observe(pose,True);cov.snapshot(pose)
            self.assertEqual(builder.call_count,1)
            cov.commit('a',pose);cov.snapshot(pose);self.assertEqual(builder.call_count,2)
            cov.flag('a');cov.snapshot(pose);self.assertEqual(builder.call_count,3)

    def test_visualization_can_block_without_blocking_pose_processing(self):
        with TemporaryDirectory() as d:
            engine=ScanEngine(load_config(),d);image,depth,pose=self.frames[0]
            engine.intr=dict(width=480,height=360,fx=400.,fy=400.,cx=240.,cy=180.,depth_scale=.001,coeffs=[0.]*5)
            class Tracker:
                def track(self,*args):return pose,dict(inliers=80,reprojection_rms_px=.2)
            engine.tracker=Tracker();engine.visualizer=PreviewWorker(engine.output,lambda p:None)
            frame=dict(color=image,depth=depth,host_timestamp_unix=time.time(),frame_number=1)
            with patch('transparent3d.scan_runtime.rgbd_cloud',side_effect=AssertionError('Projection must be outside tracking')):
                for _ in range(5):engine.process_frame(frame)
            self.assertEqual(engine.processed,5);self.assertIsNotNone(engine.current_pose)
            self.assertIsNone(engine.last_packet);self.assertIsNotNone(engine.visualizer.input.get()[1])

    def test_preview_worker_outputs_geometry_and_stops_cleanly(self):
        from test_live_scan import frame,intrinsics
        output=Latest();completed=[];worker=PreviewWorker(output,completed.append,max_points=500)
        packet=dict(frame=frame(),intrinsics=intrinsics(),reasons=[],latency_ms=None)
        worker.start();worker.input.put((packet,[],('map',0),1000))
        _,result=output.get(0,3);worker.stop_event.set();worker.join(3)
        self.assertIsNotNone(result);self.assertLessEqual(len(result['current_cloud'][0]),500)
        self.assertFalse(worker.is_alive());self.assertTrue(completed)

    def test_qc_can_be_reused_without_recomputing_laplacian(self):
        from transparent3d.acquisition import CapturePolicy
        image,depth,pose=self.frames[0];policy=CapturePolicy(dict(min_sharpness=0))
        quality=dict(global_laplacian_variance=100.,workspace_visible=True)
        policy.consider(image,pose,1.,[],.15,quality=quality)
        with patch('transparent3d.acquisition.frame_quality',side_effect=AssertionError('Reuse same-frame QC')):
            policy.consider(image,pose,2.,[],.15,quality=quality)

    def test_before_origin_never_runs_capture_qc_or_claims_ready(self):
        from test_live_scan import frame,intrinsics
        with TemporaryDirectory() as d:
            engine=ScanEngine(load_config(),d);engine.intr=intrinsics()
            with patch('transparent3d.scan_runtime.assess_frame',side_effect=AssertionError('No capture QC needed before origin')):
                engine.process_frame(frame())
            self.assertFalse(engine.last_packet['quality']['capture_ready'])
            self.assertIsNone(engine.last_packet['pose']);self.assertFalse(engine.pending)
            self.assertGreater(len(engine.last_packet['current_cloud'][0]),0)

    def test_fast_rgb_preview_preserves_origin_pixel_coordinates(self):
        import torch
        from PySide6.QtWidgets import QApplication
        from PySide6.QtCore import QPointF
        from transparent3d.studio import ImageCanvas
        app=QApplication.instance() or QApplication([]);canvas=ImageCanvas();canvas.preview_limit=640;canvas.resize(640,360)
        source=np.zeros((720,1280,3),'uint8');canvas.set_image(source)
        self.assertEqual(canvas.image.shape,source.shape);self.assertEqual(canvas.preview_rgb.shape[:2],(360,640))
        class Event:
            def position(self):return QPointF(320,180)
        self.assertEqual(canvas.point(Event()),(640,360));canvas.close()

    def test_fast_depth_display_keeps_native_raw_and_hidden_depth_is_not_colorized(self):
        import torch
        from PySide6.QtWidgets import QApplication
        from transparent3d.scan_widgets import DepthCanvas,ScanTab
        from transparent3d.studio import ImageCanvas
        app=QApplication.instance() or QApplication([]);canvas=DepthCanvas();raw=np.full((720,1280),750,'uint16')
        canvas.set_depth(raw,.001);self.assertIs(canvas.depth,raw);self.assertEqual(canvas.image.shape[:2],(360,640))
        tab=ScanTab(ImageCanvas());tab.display.setCurrentIndex(1)
        with patch.object(tab.depth,'set_depth',side_effect=AssertionError('Skip hidden depth visualization')):
            tab.show_rgbd(dict(color=np.zeros((720,1280,3),'uint8'),depth=raw,frame_number=1),dict(depth_scale=.001))
        self.assertTrue((raw==750).all());tab.close();canvas.close()
