"""Synthetic geometry contracts; never describe these fixtures as real capture."""
from pathlib import Path
from tempfile import TemporaryDirectory
from queue import SimpleQueue
import copy
import time
import unittest
from unittest.mock import patch
import torch  # Before Qt on Python 3.10.
import cv2
import numpy as np
from transparent3d.live_scan import (rgbd_cloud,camera_to_world,camera_center,frustum,PreviewMap,
    Coverage,PILOT_PLAN,assess_frame,ReplaySource,Guidance)
from transparent3d.geometry import orbit_pose
from transparent3d.scene import write_json,write_image
from transparent3d.config import load_config
from transparent3d.scan_runtime import Latest,SessionRecorder,DurableWriter,ScanEngine,Acquisition


def intrinsics():return dict(width=160,height=120,fx=150.,fy=150.,cx=80.,cy=60.,depth_scale=.001,depth_alignment='color',coeffs=[0.]*5)


def frame(number=1):
    rng=np.random.default_rng(number)
    return dict(color=rng.integers(60,210,(120,160,3),dtype='uint8'),depth=np.full((120,160),700,'uint16'),
        frame_number=number,rgb_timestamp_ms=number*33.,depth_timestamp_ms=number*33.+1,
        rgb_timestamp_domain='hardware',depth_timestamp_domain='hardware',host_timestamp_unix=time.time(),tracking_status='tracked')


def replay_fixture(root,with_pose=True):
    intr=intrinsics();write_json(root/'intrinsics.json',intr);write_json(root/'workspace.json',dict(radius_m=.04,height_m=.1))
    rows=[]
    for i in range(4):
        f=frame(i+1);name=str(i);write_image(root/'color'/(name+'.png'),f['color']);write_image(root/'depth_raw'/(name+'.png'),f['depth'])
        row=dict(stem=name,pose_valid=with_pose,pose_source='rgbd_background_estimated',pose_quality=dict(inliers=80,reprojection_rms_px=.3),
            T_cam_from_world=orbit_pose(i*np.pi/2,.7,.5,0.).tolist(),**{k:v for k,v in f.items() if k not in ('color','depth')})
        rows.append(row)
    write_json(root/'frames.json',rows);return rows


class LiveScanTests(unittest.TestCase):
    def test_projection_units_distortion_and_invalid_depth_preserve_inputs(self):
        intr=dict(width=3,height=3,fx=100.,fy=100.,cx=1.,cy=1.,depth_scale=.001,depth_alignment='color',coeffs=[0.]*5)
        depth=np.full((3,3),1000,'uint16');image=np.arange(27,dtype='uint8').reshape(3,3,3);before=depth.copy()
        p,c=rgbd_cloud(image,depth,intr,step=1)
        np.testing.assert_allclose(p[4],[0,0,1]);np.testing.assert_allclose(p[0],[-.01,-.01,1],atol=1e-8)
        np.testing.assert_array_equal(c,image.reshape(-1,3));np.testing.assert_array_equal(depth,before)
        depth[0,0]=0;depth[0,1]=65000;self.assertEqual(len(rgbd_cloud(image,depth,intr,step=1)[0]),7)
        intr['coeffs']=[.1,-.01,0,0,0];p,_=rgbd_cloud(image,depth,intr,step=1)
        uv=cv2.projectPoints(p,np.zeros(3),np.zeros(3),np.array([[100.,0,1],[0,100.,1],[0,0,1.]]),np.array(intr['coeffs']))[0].reshape(-1,2)
        np.testing.assert_allclose(uv[0],[2,0],atol=1e-5)
        intr['depth_alignment']='native'
        with self.assertRaisesRegex(ValueError,'Native depth'):rgbd_cloud(image,depth,intr)

    def test_camera_to_world_is_inverse_of_recorded_world_to_camera(self):
        pose=orbit_pose(.8,.7,.5,.1);world=np.array([[0,.1,.2],[.05,0,0]])
        camera=world@pose[:3,:3].T+pose[:3,3]
        np.testing.assert_allclose(camera_to_world(camera,pose),world,atol=1e-12)
        np.testing.assert_allclose(camera_center(pose),camera_to_world(np.zeros((1,3)),pose)[0])

    def test_frustum_uses_true_intrinsics_and_pose(self):
        intr=intrinsics();p,e=frustum(intr,length=.1)
        uv=cv2.projectPoints(p[1:],np.zeros(3),np.zeros(3),np.array([[150.,0,80],[0,150.,60],[0,0,1.]]),np.zeros(5))[0].reshape(-1,2)
        np.testing.assert_allclose(uv,[[0,0],[159,0],[159,119],[0,119]],atol=1e-5)
        pose=orbit_pose(.3);world,_=frustum(intr,pose,length=.1)
        np.testing.assert_allclose(world,camera_to_world(p,pose),atol=1e-7);self.assertEqual(len(e),8)

    def test_tracking_lost_keeps_map_and_breaks_trajectory_on_relocalization(self):
        m=PreviewMap();pose=orbit_pose(0);p=np.array([[0,0,1]],'f');c=np.zeros((1,3),'uint8')
        m.track(pose,'one');m.commit('0',p,c,pose,'one');before=m.cloud()[0].copy()
        m.track(None,'one');self.assertFalse(m.commit('bad',p,c,None,'one'))
        np.testing.assert_array_equal(before,m.cloud()[0]);m.track(orbit_pose(.1),'one')
        self.assertNotEqual(m.trajectory[0][1],m.trajectory[-1][1])
        m.track(orbit_pose(.2),'different-world');self.assertEqual(len(m.clouds),0);self.assertEqual(len(m.trajectory),1)

    def test_pose_revision_rebuilds_map_instead_of_using_old_transforms(self):
        m=PreviewMap();pose=orbit_pose(0);p=np.array([[.1,.2,.7]],'f');c=np.zeros((1,3),'uint8')
        m.track(pose,'w');m.commit('a',p,c,pose,'w');new=orbit_pose(.8)
        m.update_poses({'a':new},'w');np.testing.assert_allclose(m.cloud()[0],camera_to_world(p,new),atol=1e-6)
        self.assertFalse(m.trajectory)
        with self.assertRaises(ValueError):m.update_poses({},'foreign')

    def test_map_and_trajectory_have_explicit_memory_bounds(self):
        m=PreviewMap(max_keyframes=3,max_points=9,max_trajectory=5)
        for i in range(20):
            pose=orbit_pose(i*.2);m.track(pose,'w');m.commit(str(i),np.random.default_rng(i).random((50,3)),np.zeros((50,3),'uint8'),pose,'w')
        self.assertEqual(len(m.clouds),3);self.assertEqual(len(m.trajectory),5);self.assertLessEqual(len(m.cloud()[0]),9)
        m.clear_visualization();self.assertEqual(len(m.clouds),0)

    def test_coverage_wraparound_duplicate_names_and_stationary_frames(self):
        cov=Coverage(.1,PILOT_PLAN)
        a=orbit_pose(np.radians(359),.5,.5*np.tan(np.radians(37.5)),0)
        b=orbit_pose(np.radians(1),.5,.5*np.tan(np.radians(37.5)),0)
        for _ in range(100):cov.observe(a,True)
        self.assertEqual(cov.snapshot(a)['plan']['covered_cells'],0)
        cov.commit('a',a);cov.commit('b',b)
        self.assertEqual(cov.snapshot(b)['plan']['covered_cells'],1)
        self.assertFalse(cov.commit('a',orbit_pose(1)))
        self.assertEqual(cov.snapshot()['plan']['target_cells'],52)
        self.assertIsNone(cov.snapshot()['verified_object_surface_coverage'])

    def test_coverage_elevation_and_low_quality_never_count_as_good(self):
        cov=Coverage(.1,PILOT_PLAN)
        for i,(el,n) in enumerate(zip((15,37.5,62.5,80),(16,16,16,4))):
            for j in range(n):cov.commit(f'{i}-{j}',orbit_pose(j*2*np.pi/n,.5,.5*np.tan(np.radians(el)),0))
        self.assertEqual(cov.snapshot()['plan']['covered_cells'],52)
        bad=Coverage(.1,PILOT_PLAN);bad.commit('bad',orbit_pose(0,.5,.35,0),False)
        self.assertEqual(bad.snapshot()['plan']['covered_cells'],0);self.assertEqual(bad.snapshot()['needs_recapture'],1)

    def test_quality_rejects_blur_sync_and_invalid_pose_before_capture(self):
        f=frame();pose=orbit_pose(0,.7,.5,0);q=dict(inliers=70,reprojection_rms_px=.4)
        good,_,_,_=assess_frame(f,pose,intrinsics(),q,.04,.1,{})
        self.assertTrue(good)
        blurred=dict(f,color=np.full_like(f['color'],100));self.assertFalse(assess_frame(blurred,pose,intrinsics(),q,.04,.1,{})[0])
        self.assertFalse(assess_frame(f,None,intrinsics(),q,.04,.1,{})[0])
        f['depth_timestamp_ms']+=100;self.assertFalse(assess_frame(f,pose,intrinsics(),q,.04,.1,{})[0])

    def test_latest_preview_replacement_does_not_lose_accepted_writer_jobs(self):
        with TemporaryDirectory() as d:
            root=Path(d);acks=SimpleQueue();cfg=load_config();pose=orbit_pose(0,.7,.5,0)
            recorder=SessionRecorder(root,intrinsics(),cfg,'world',None,.04,.1);writer=DurableWriter(recorder,acks)
            f=frame();job=dict(type='save',phase='object',frame=f,pose=pose,pose_quality={},quality={},roi=np.full((120,160),255,'uint8'),azimuth=0.,elevation=37.,cell=(1,0),mode='manual')
            self.assertTrue(writer.submit(job));latest=Latest()
            for i in range(1000):latest.put(i)
            writer.start();writer.jobs.put(None);writer.join(5)
            self.assertFalse(writer.is_alive());ack=acks.get();self.assertTrue(ack['ok'])
            self.assertEqual(latest.get()[1],999);self.assertEqual(len(recorder.records['object']),1)
            np.testing.assert_array_equal(cv2.imread(str(root/'depth_raw/0000.png'),-1),f['depth'])
            with self.assertRaises(ValueError):SessionRecorder(root,intrinsics(),cfg,'new-world',None,.04,.1).save(job)

    def test_writer_backpressure_is_explicit_and_never_replaces_keyframes(self):
        with TemporaryDirectory() as d:
            writer=DurableWriter(SessionRecorder(d,intrinsics(),load_config(),'w',None,.04,.1),SimpleQueue())
            for i in range(8):self.assertTrue(writer.submit(dict(type='save',token=i)))
            self.assertFalse(writer.submit(dict(type='save',token=8)))
            self.assertEqual([writer.jobs.get()['token'] for _ in range(8)],list(range(8)))

    def test_pause_resume_keeps_tracking_but_blocks_writes(self):
        with TemporaryDirectory() as d:
            engine=ScanEngine(load_config(),d);engine.intr=intrinsics();engine.radius=.04;engine.height=.1
            class Tracker:
                def track(self,*args):return orbit_pose(0,.7,.5,0),dict(inliers=70,reprojection_rms_px=.4)
            engine.tracker=Tracker();engine.phase='object';engine.paused=True;engine.manual='manual'
            class Writer:
                def __init__(self):self.jobs=[];self.observation_drops=0
                def submit(self,job):self.jobs.append(job);return True
            engine.writer=Writer();engine.process_frame(frame())
            self.assertFalse(any(j['type']=='save' for j in engine.writer.jobs));self.assertTrue(engine.model.trajectory)
            engine.command('resume');engine.handle_commands();engine.manual='manual';engine.process_frame(frame(2))
            self.assertTrue(any(j['type']=='save' for j in engine.writer.jobs));self.assertTrue(engine.pending)

    def test_camera_disconnect_releases_camera_without_faking_pose(self):
        class Camera:
            stopped=False
            def start(self):return intrinsics()
            def read(self):raise RuntimeError('USB disconnected')
            def stop(self):self.stopped=True
        with TemporaryDirectory() as d:
            camera=Camera();engine=ScanEngine(load_config(),d,camera=camera);engine.start();engine.join(4)
            if engine.is_alive():engine.stop()
            self.assertFalse(engine.is_alive());self.assertTrue(camera.stopped)
            events=[]
            while not engine.events.empty():events.append(engine.events.get())
            self.assertTrue(any(e['type']=='disconnected' for e in events));self.assertFalse(engine.model.trajectory)

    def test_replay_missing_pose_still_has_rgb_depth_without_world_cloud(self):
        with TemporaryDirectory() as d:
            root=Path(d);replay_fixture(root,False);source=ReplaySource(root)
            f,p,_,_=source.read(0);self.assertIsNone(p);self.assertIsNotNone(f['depth'])
            engine=ScanEngine(load_config(),root,replay=root);engine.start()
            _,packet=engine.output.get(0,3);engine.stop()
            self.assertIsNotNone(packet);self.assertIsNone(packet['pose']);self.assertEqual(len(packet['environment'][0]),0)
            self.assertGreater(len(packet['current_cloud'][0]),0)

    def test_replay_seek_rebuilds_only_prefix_and_preserves_source_bytes(self):
        with TemporaryDirectory() as d:
            root=Path(d);replay_fixture(root);before={p:p.read_bytes() for p in root.rglob('*') if p.is_file()}
            engine=ScanEngine(load_config(),root,replay=root);engine.replay=ReplaySource(root);engine.intr=engine.replay.intr
            engine.radius=.04;engine.height=.1;engine.seek(3);self.assertEqual(len(engine.model.clouds),4)
            engine.seek(1);self.assertEqual(len(engine.model.clouds),2);self.assertEqual(engine.index,1)
            self.assertTrue(all(p.read_bytes()==value for p,value in before.items()))

    def test_guidance_prioritizes_tracking_errors_and_does_not_invent_a_direction(self):
        cov=Coverage(.1);g=Guidance();text,target=g.suggest(cov.snapshot(),None,['Mất tracking'],now=10.)
        self.assertEqual(text,'Mất tracking');self.assertIsNone(target)


class ScanWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app=QApplication.instance() or QApplication([])
    def test_orbit_zoom_and_view_are_not_reset_by_new_frames(self):
        from transparent3d.scan_widgets import Scan3DCanvas
        with TemporaryDirectory() as d:
            root=Path(d);replay_fixture(root);engine=ScanEngine(load_config(),root,replay=root)
            engine.replay=ReplaySource(root);engine.intr=engine.replay.intr;engine.radius=.04;engine.height=.1;engine.seek(0)
            widget=Scan3DCanvas();widget.set_packet(engine.last_packet);widget.yaw=1.1;widget.zoom=2.
            widget.set_packet(engine.last_packet);self.assertEqual(widget.yaw,1.1);self.assertEqual(widget.zoom,2.)
            widget.freeze=True;packet=widget.packet;widget.set_packet(dict(packet,phase='changed'));self.assertIs(widget.packet,packet)
            widget.resize(600,450);widget.show();self.app.processEvents();self.assertFalse(widget.grab().isNull());widget.close()
    def test_studio_replay_tabs_seek_and_shutdown_without_hardware(self):
        from PySide6.QtTest import QTest
        from transparent3d.studio import Studio
        with TemporaryDirectory() as d:
            root=Path(d);replay_fixture(root);cfg=load_config();cfg['segmentation']['automatic_checkpoint']=None
            window=Studio(cfg);window.show();window.start_scan_replay(root)
            deadline=time.monotonic()+4
            while window.scan_tab.packet is None and time.monotonic()<deadline:QTest.qWait(30)
            self.assertIsNotNone(window.scan_tab.packet);self.assertEqual(window.tabs.count(),3)
            for i in (1,2,0):window.tabs.setCurrentIndex(i);self.app.processEvents()
            window.scan_action('seek',2)
            deadline=time.monotonic()+4
            while window.scan_tab.timeline.value()!=2 and time.monotonic()<deadline:QTest.qWait(30)
            self.assertEqual(window.scan_tab.timeline.value(),2)
            window.close();deadline=time.monotonic()+5
            while window.scan_engine is not None and time.monotonic()<deadline:QTest.qWait(30)
            self.assertIsNone(window.scan_engine);window.deleteLater();self.app.processEvents()

    def test_origin_and_phase_commands_reuse_background_tracker_in_worker(self):
        with TemporaryDirectory() as d:
            root=Path(d);engine=ScanEngine(load_config(),root);engine.intr=intrinsics();f=frame()
            pose=orbit_pose(0,.7,.5,0)
            with patch('transparent3d.calibration.table_frame',return_value=(pose,{})),patch('transparent3d.tracking.BackgroundTracker') as tracker:
                engine.command('origin',frame=f,pixel=(80,60),radius=.04,height=.1);engine.handle_commands()
                tracker.return_value.initialise.assert_called_once()
                self.assertIs(engine.tracker,tracker.return_value)
                engine.command('phase',phase='empty');engine.handle_commands()
                self.assertEqual(engine.phase,'empty');self.assertIsNotNone(engine.writer)
                engine.writer.jobs.put(None);engine.writer.join(3)

    def test_finish_drains_writer_and_exports_capture_report_without_changing_raw(self):
        with TemporaryDirectory() as d:
            root=Path(d);source=root/'scan';cfg=load_config();pose=orbit_pose(0,.7,.5,0)
            recorder=SessionRecorder(source,intrinsics(),cfg,'world',None,.04,.1);acks=SimpleQueue();writer=DurableWriter(recorder,acks)
            f=frame();roi=np.zeros((120,160),'uint8');roi[40:80,60:100]=255
            writer.submit(dict(type='save',phase='object',frame=f,pose=pose,pose_quality={},quality={},roi=roi,azimuth=0.,elevation=37.,cell=(1,0),mode='manual'))
            summary=dict(coverage=Coverage(.1).snapshot(),trajectory=[],rejected={})
            writer.submit(dict(type='finish',summary=summary))
            with patch('transparent3d.config.ROOT',root):
                writer.start();writer.jobs.put(None);writer.join(5)
            self.assertFalse(writer.is_alive());results=[]
            while not acks.empty():results.append(acks.get())
            self.assertTrue(all(a['ok'] for a in results),results)
            output=Path(next(a['result']['report_path'] for a in results if a['type']=='finish'))
            self.assertTrue((output/'object/capture_report.json').is_file());self.assertTrue((output/'trajectory_coverage.png').is_file())
            np.testing.assert_array_equal(cv2.imread(str(source/'depth_raw/0000.png'),-1),f['depth'])

    def test_operator_review_removes_only_its_evidence_from_angular_coverage(self):
        cov=Coverage(.1,PILOT_PLAN);pose=orbit_pose(0,.5,.35,0)
        cov.commit('a',pose);self.assertEqual(cov.snapshot()['plan']['covered_cells'],1)
        self.assertTrue(cov.flag('a'));self.assertEqual(cov.snapshot()['plan']['covered_cells'],0)
        self.assertEqual(cov.snapshot()['needs_recapture'],1)
        cov.commit('b',pose);self.assertEqual(cov.snapshot()['plan']['covered_cells'],1)

    def test_unsupported_distortion_is_reported_instead_of_misprojected(self):
        intr=intrinsics();intr['distortion_model']='ftheta';f=frame()
        with self.assertRaisesRegex(ValueError,'Unsupported projection'):rgbd_cloud(f['color'],f['depth'],intr)

    def test_first_live_frame_waiting_across_startup_receives_calibration(self):
        class Camera:
            count=0;stopped=False
            def start(self):time.sleep(.06);return intrinsics()
            def read(self):
                time.sleep(.015);self.count+=1;return frame(self.count)
            def stop(self):self.stopped=True
        with TemporaryDirectory() as d:
            camera=Camera();engine=ScanEngine(load_config(),d,camera=camera);engine.start()
            _,packet=engine.output.get(0,3);engine.stop()
            self.assertIsNotNone(packet)
            self.assertEqual(packet['intrinsics']['fx'],150.)
            self.assertIsNone(packet['pose']);self.assertTrue(camera.stopped)
            self.assertGreater(len(packet['current_cloud'][0]),0)

    def test_inverse_brown_live_calibration_matches_realsense_sdk(self):
        import pyrealsense2 as rs
        intr=intrinsics();intr.update(distortion_model='inverse_brown_conrady',coeffs=[-.055,.065,-.0003,.0003,-.02])
        f=frame();points,_=rgbd_cloud(f['color'],f['depth'],intr,step=40)
        calibration=rs.intrinsics();calibration.width=160;calibration.height=120;calibration.fx=150.;calibration.fy=150.;calibration.ppx=80.;calibration.ppy=60.;calibration.coeffs=intr['coeffs'];calibration.model=rs.distortion.inverse_brown_conrady
        expected=np.array([rs.rs2_deproject_pixel_to_point(calibration,[float(x),float(y)],.7) for y in range(0,120,40) for x in range(0,160,40)])
        np.testing.assert_allclose(points,expected,atol=1e-7)
        from transparent3d.live_scan import sampled_rays
        before=sampled_rays.cache_info().hits;rgbd_cloud(f['color'],f['depth'],intr,step=40)
        self.assertGreater(sampled_rays.cache_info().hits,before)

    def test_observing_anchor_and_largest_gap_are_measured_not_frame_count(self):
        cov=Coverage(.1,PILOT_PLAN);pose=orbit_pose(np.radians(90),.5,.35,0)
        cov.observe(pose,True);snapshot=cov.snapshot(pose)
        self.assertAlmostEqual(snapshot['plan']['anchor_world_azimuth_deg'],90.)
        self.assertIsNone(snapshot['max_azimuth_gap_deg']);cov.commit('a',pose)
        self.assertAlmostEqual(cov.snapshot()['max_azimuth_gap_deg'],360.)
        cov.commit('b',orbit_pose(np.radians(270),.5,.35,0))
        self.assertAlmostEqual(cov.snapshot()['max_azimuth_gap_deg'],180.)
