"""Capture and manual annotation contracts; camera connection remains explicit."""
import gc
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt, QPoint
from PySide6.QtTest import QTest

from transparent3d.config import load_config
from transparent3d.studio import Studio, ImageCanvas
from transparent3d.scene import read_json, write_json


class StudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = TemporaryDirectory(); self.root = Path(self.temp.name)
        config=load_config();config['segmentation']['automatic_checkpoint']=None
        self.window = Studio(config); self.window.path.setText(str(self.root))

    def tearDown(self):
        self.window.close(); self.window.deleteLater(); self.app.processEvents(); gc.collect(); self.temp.cleanup()

    def test_empty_capture_and_reconstruction_never_start_a_worker(self):
        self.window.capture(); self.assertEqual(self.window.records, [])
        self.window.run_reconstruction(); self.assertIsNone(self.window.worker)
        self.assertTrue(self.window.run_button.isEnabled())

    def test_gui_does_not_load_a_checkpoint_implicitly(self):
        self.assertEqual(self.window.checkpoint.text(), '')
        self.assertIsNone(self.window.camera)
        self.assertFalse(self.window.timer.isActive())
        self.assertFalse(self.window.manual_debug.isChecked())
        self.assertTrue(self.window.save_button.isHidden())
        self.window.manual_debug.setChecked(True)
        self.assertFalse(self.window.save_button.isHidden())
        self.window.manual_debug.setChecked(False)
        self.assertEqual(self.window.annotation.mode,'view')

    def test_segmentation_qc_inherits_explicit_handheld_pose_selection(self):
        # Annotation may run load_scene for QC when a previous mesh exists.
        # Its pose policy must match reconstruction's selected source.
        self.window.pose_mode.setCurrentIndex(0)
        self.assertTrue(self.window.annotation_config()['allow_estimated_poses'])
        self.window.pose_mode.setCurrentIndex(1)
        self.assertFalse(self.window.annotation_config()['allow_estimated_poses'])

    def test_completed_segmentation_preserves_qc_warning_and_finishes_progress(self):
        self.window.label_name=None
        report=dict(predicted=50,reviewed_preserved=0,needs_review=0,failed={},cancelled=False,
                    warnings=['Mesh cũ chưa khớp mask.'])
        self.window.segmentation_completed(report)
        self.assertEqual(self.window.progress.value(),100)
        self.assertIn('50 mask tự động',self.window.info.text())
        self.assertIn('Mesh cũ chưa khớp mask.',self.window.info.text())

    def test_segmentation_completion_does_not_present_previous_mesh_as_new_reconstruction(self):
        (self.root/'reconstruction').mkdir();(self.root/'reconstruction/mesh.ply').write_text('previous result')
        self.window.label_name=None
        self.window.segmentation_completed(dict(predicted=104,reviewed_preserved=0,needs_review=0,failed={},cancelled=False))
        self.assertIn('100% là tiến trình',self.window.info.text())
        self.assertIn('chưa được dựng lại',self.window.info.text())

    def test_explicit_session_default_selects_validated_own_scene_model_without_layout_changes(self):
        import hashlib
        from unittest.mock import patch
        from transparent3d.segmentation import resolve_mask_checkpoint
        self.prepare_annotation_session();model=self.root/'transparent3d_scene.pt';model.write_bytes(b'own checkpoint fixture')
        write_json(self.root/'segmentation_model.json',dict(format='transparent3d-scene-mask-v1',checkpoint=model.name,
            sha256=hashlib.sha256(model.read_bytes()).hexdigest(),default_for_session=True))
        with patch('transparent3d.studio.QFileDialog.getExistingDirectory',return_value=str(self.root)):
            self.window.open_session()
        self.assertTrue(self.window.scene_model.isChecked())
        self.assertEqual(resolve_mask_checkpoint(self.root,None,self.window.annotation_config()['segmentation']),str(model))
        self.assertEqual(self.window.tabs.count(),3)
        self.assertIn('mạng riêng',self.window.info.text())

    def test_connection_reports_the_selected_usb_mode(self):
        from unittest.mock import patch
        with patch('transparent3d.studio.RealSenseCamera') as camera:
            camera.return_value.start.return_value = dict(usb='2.1', width=640, height=480, fps=15)
            self.window.connect_camera()
        self.assertTrue(self.window.timer.isActive())
        self.assertIn('USB 2.1 · 640×480 · 15 fps', self.window.info.text())
        self.assertEqual(self.window.tabs.count(), 3)

    def test_unsupported_camera_mode_leaves_capture_disconnected(self):
        from unittest.mock import patch
        with patch('transparent3d.studio.RealSenseCamera') as camera:
            camera.return_value.start.side_effect = RuntimeError('USB không hỗ trợ cặp RGB-D')
            self.window.connect_camera()
        self.assertIsNone(self.window.camera)
        self.assertFalse(self.window.timer.isActive())
        self.assertIn('không hỗ trợ', self.window.info.text())

    def test_open_calibrated_public_scene_displays_workspace_above_live_defaults(self):
        from unittest.mock import patch
        self.prepare_annotation_session()
        write_json(self.root/'workspace.json',{'radius_m':.32,'height_m':.6})
        with patch('transparent3d.studio.QFileDialog.getExistingDirectory',return_value=str(self.root)):
            self.window.open_session()
        self.assertAlmostEqual(self.window.radius.value(),32.)
        self.assertAlmostEqual(self.window.height.value(),60.)
        self.assertEqual(self.window.tabs.count(),3)

    def test_reopening_refined_handheld_poses_keeps_the_handheld_policy(self):
        from unittest.mock import patch
        self.prepare_annotation_session()
        records=read_json(self.root/'frames.json')
        for row in records:row['pose_source']='rgbd_background_pose_graph_estimated'
        write_json(self.root/'frames.json',records)
        with patch('transparent3d.studio.QFileDialog.getExistingDirectory',return_value=str(self.root)):
            self.window.open_session()
        self.assertEqual(self.window.pose_mode.currentIndex(),0)
        self.assertTrue(self.window.annotation_config()['allow_estimated_poses'])
        self.assertTrue(self.window.robot_calibration.isHidden())
        self.assertEqual(self.window.tabs.count(),3)

    def test_new_session_does_not_delete_prior_data_or_keep_old_pose_records(self):
        (self.root/'saved.txt').write_text('keep')
        self.window.records = [{'stem': '0000'}]; self.window.path.setReadOnly(True)
        self.window.session_directory = self.root
        self.window.new_session()
        self.assertEqual(self.window.records, [])
        self.assertFalse(self.window.path.isReadOnly())
        self.assertIsNone(self.window.session_directory)
        self.assertEqual((self.root/'saved.txt').read_text(), 'keep')

    def test_new_session_clears_scene_specific_checkpoint_but_preserves_generic_model(self):
        path=self.root/'own.pt'
        torch.save({'data_origin':'scene_specific_own_labels'},path);self.window.checkpoint.setText(str(path))
        self.window.auto_capture_armed=True;self.window.new_session()
        self.assertEqual(self.window.checkpoint.text(),'');self.assertFalse(self.window.auto_capture_armed)
        torch.save({'data_origin':'explicit_public_training_ground_truth'},path);self.window.checkpoint.setText(str(path))
        self.window.new_session();self.assertEqual(self.window.checkpoint.text(),str(path))

    def test_foreground_and_background_brush_use_image_coordinates(self):
        canvas = ImageCanvas(); canvas.resize(400, 300)
        canvas.set_image(np.zeros((60, 80, 3), np.uint8)); canvas.mode = 'fg'
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(200, 150))
        self.assertEqual(canvas.mask[30, 40], 255)
        canvas.mode = 'bg'; QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(200, 150))
        self.assertEqual(canvas.mask[30, 40], 0)
        canvas.deleteLater()

    def test_saved_annotation_is_explicitly_reviewed_for_our_training_data(self):
        self.window.label_name = '0000'
        image = np.zeros((40, 50, 3), np.uint8); mask = np.zeros((40, 50), np.uint8); mask[8:30, 12:35] = 255
        self.window.annotation.set_image(image, mask); self.window.label_edited = True
        self.window.save_label()
        record = read_json(self.root/'labels.json')['0000']
        self.assertEqual(record['source'], 'manual'); self.assertTrue(record['human_reviewed'])
        self.assertFalse(record['pretrained_weights_used']); self.assertTrue((self.root/record['path']).is_file())

    def test_reviewed_pretrained_prediction_keeps_assistance_origin_when_saved_again(self):
        self.window.label_name='0000'
        image=np.zeros((40,50,3),np.uint8);mask=np.zeros((40,50),np.uint8);mask[8:30,12:35]=255
        self.window.annotation.set_image(image,mask)
        write_json(self.root/'predictions.json',{'0000':{'method':'grounded_sam2','pretrained_weights_used':True,
            'model_signature':'asset-key','models':{'segmenter':{'revision':'pinned'}},'context_sha256':'context'}})
        self.window.save_label()
        first=read_json(self.root/'labels.json')['0000']
        self.assertTrue(first['human_reviewed']);self.assertTrue(first['pretrained_weights_used'])
        self.assertEqual(first['annotation_assistance']['model_signature'],'asset-key')
        self.window.label_edited=True;self.window.save_label()
        second=read_json(self.root/'labels.json')['0000']
        self.assertEqual(second['annotation_assistance'],first['annotation_assistance'])

    def test_foundation_worker_uses_images_without_requiring_pose_refinement(self):
        from unittest.mock import patch
        from tests.test_foundation_segmentation import FakeFoundation
        self.prepare_annotation_session()
        self.window.config['segmentation'].update(backend='grounded_sam2',foundation={'text_prompt':'glass.'})
        with patch('transparent3d.foundation_segmentation.FoundationSegmenter',FakeFoundation),patch(
                'transparent3d.pose_refinement.prepare_scene_poses',side_effect=AssertionError('2D needs no BA')):
            self.window.segment_all();self.wait_for_segmentation()
        self.assertIn('Grounding DINO + SAM 2.1',self.window.annotation_status.text())
        self.assertEqual(self.window.tabs.count(),3)
        self.assertIsNotNone(self.window.annotation.mask)

    def test_browsing_saved_rgbd_masks_never_builds_a_model_in_the_gui_thread(self):
        from unittest.mock import patch
        from test_annotations import annotation_fixture
        from transparent3d.annotations import predict_session
        import cv2
        annotation_fixture(self.root);predict_session(self.root,self.window.config)
        with patch('transparent3d.automatic_rgbd.build_selector',side_effect=AssertionError('GUI must not fit a selector')):
            self.window.select_view('0')
        self.assertIsNotNone(self.window.annotation.mask)
        self.assertIn('Mask đã lưu',self.window.annotation_status.text())
        image=cv2.imread(str(self.root/'color/0.png'));image[0,0]=[4,8,12];cv2.imwrite(str(self.root/'color/0.png'),image)
        self.window.select_view('0');self.assertIsNone(self.window.annotation.mask)

    def test_capture_without_fiducials_keeps_estimated_pose_and_same_view_background_only(self):
        import time
        from transparent3d.geometry import orbit_pose
        self.window.intrinsics = {'fx':180.,'fy':180.,'cx':80.,'cy':60.,'width':160,'height':120}
        self.window.pose = orbit_pose(0)
        self.window.pose_report = {'inliers':80,'reprojection_rms_px':.4}
        self.window.frame = {'color':np.full((120,160,3),130,np.uint8),
                             'depth':np.full((120,160),600,np.uint16),
                             'frame_number':1,'host_timestamp_unix':time.time()}
        self.window.background = self.window.frame['color'].copy()
        self.window.background_pose = orbit_pose(1.)
        self.window.capture()
        self.assertEqual(len(self.window.records),1)
        self.assertTrue(self.window.auto_capture_armed)
        self.assertEqual(self.window.records[0]['pose_source'],'rgbd_background_estimated')
        self.assertFalse(self.window.records[0]['background_same_view'])
        self.assertFalse((self.root/'background.png').exists())
        self.assertFalse((self.root/'background/0000.png').exists())
        self.assertTrue((self.root/'capture_quality.json').is_file())
        self.window.frame['frame_number'] = 2
        self.window.frame['host_timestamp_unix'] = time.time()-5
        self.window.pose = orbit_pose(1.)
        self.window.capture()
        self.assertEqual(len(self.window.records),1)
        self.window.auto_capture_armed=False
        self.window.frame['host_timestamp_unix']=time.time();self.window.frame['frame_number']=3
        self.window.capture()
        self.assertEqual(len(self.window.records),2)
        self.assertFalse(self.window.auto_capture_armed)  # Space does not undo a later pause.

    def test_tracking_failure_clears_pose_and_never_saves_previous_frame_pose(self):
        import time
        from transparent3d.geometry import orbit_pose
        class Camera:
            def read(self):
                return {'color':np.zeros((120,160,3),np.uint8),'depth':np.zeros((120,160),np.uint16),
                        'frame_number':1,'host_timestamp_unix':time.time()}
            def stop(self): pass
        class Tracker:
            def track(self,*args): raise ValueError('tracking lost')
        self.window.camera = Camera(); self.window.tracker = Tracker()
        self.window.pose = orbit_pose(0)
        self.window.capture_policy.stable_since=time.time()-10
        self.window.update_frame(); self.window.capture()
        self.assertIsNone(self.window.pose)
        self.assertIsNone(self.window.capture_policy.stable_since)
        self.assertEqual(self.window.records,[])

    def wait_for_segmentation(self):
        import time
        deadline=time.monotonic()+20
        while time.monotonic()<deadline:
            QTest.qWait(10)
            if not self.window.segmentation_worker.isRunning() and self.window.batch_button.isEnabled(): return
        self.fail('Segmentation worker did not finish and restore controls')

    def prepare_annotation_session(self):
        from test_annotations import annotation_fixture
        self.window.records=annotation_fixture(self.root)
        self.window.intrinsics=read_json(self.root/'intrinsics.json')
        self.window.frames.addItems([r['stem'] for r in self.window.records]);self.window.frames.setCurrentRow(1)
        self.window.device.setCurrentText('cpu')

    def test_batch_worker_displays_persisted_masks_and_restores_controls(self):
        self.prepare_annotation_session()
        self.window.segment_all();self.assertFalse(self.window.run_button.isEnabled())
        self.wait_for_segmentation()
        self.assertTrue(self.window.run_button.isEnabled());self.assertTrue(self.window.save_button.isEnabled())
        self.assertIsNotNone(self.window.annotation.mask);self.assertTrue(self.window.annotation.mask.any())
        self.assertIn('chưa kiểm tra',self.window.annotation_status.text())
        self.assertFalse((self.root/'labels.json').exists())
        self.window.save_label()
        self.assertTrue(read_json(self.root/'labels.json')['1']['human_reviewed'])
        self.window.select_view('2');self.assertIsNotNone(self.window.annotation.mask)

    def test_failed_segmentation_restores_buttons_without_claiming_labels(self):
        self.prepare_annotation_session();self.window.checkpoint.setText(str(self.root/'missing.pt'))
        self.window.segment_all();self.wait_for_segmentation()
        self.assertTrue(self.window.run_button.isEnabled());self.assertTrue(self.window.batch_button.isEnabled())
        self.assertIn('missing.pt',self.window.info.text())
        self.assertFalse((self.root/'labels.json').exists())


    def test_direct_reconstruction_persists_masks_before_optimizing(self):
        from unittest.mock import patch
        from transparent3d.studio import ReconstructionThread
        self.prepare_annotation_session()
        worker=ReconstructionThread(self.root,self.window.config,'cpu',self.root/'result',None)
        completed=[];errors=[];progress=[]
        worker.completed.connect(completed.append);worker.failed.connect(errors.append)
        worker.status.connect(lambda value,text:progress.append(value))
        def fit(scene,config,device,directory,progress,cancelled):
            self.assertTrue((self.root/'predictions.json').exists())
            self.assertTrue(all(v.provenance['source']=='automatic_prediction' for v in scene.views))
            progress(1,1,.9)
            return object(),{'done':True}
        with patch('transparent3d.reconstruction.reconstruct',side_effect=fit): worker.run()
        self.assertFalse(errors);self.assertEqual(len(completed),1)
        self.assertEqual(progress[-1],99)
        self.assertFalse((self.root/'labels.json').exists())

    def test_segmentation_corrects_camera_poses_before_building_shared_masks(self):
        from unittest.mock import patch
        from transparent3d.studio import SegmentationThread
        self.prepare_annotation_session();order=[];pose_file=self.root/'corrected.json'
        worker=SegmentationThread(self.root,self.window.config,'cpu',None)
        errors=[];done=[];worker.failed.connect(errors.append);worker.completed.connect(done.append)
        def prepare(*args,**kwargs):
            order.append('pose');return pose_file,{'accepted':True}
        def predict(*args,**kwargs):
            self.assertEqual(order,['pose']);self.assertEqual(kwargs['pose_file'],pose_file)
            order.append('mask');return {'predicted':0,'reviewed_preserved':0,'needs_review':0,'failed':{},'cancelled':False}
        with patch('transparent3d.pose_refinement.prepare_scene_poses',side_effect=prepare),patch('transparent3d.studio.predict_session',side_effect=predict):
            worker.run()
        self.assertFalse(errors);self.assertEqual(len(done),1);self.assertEqual(order,['pose','mask'])


    def test_scene_learning_needs_reviewed_targets_and_never_trains_predictions(self):
        self.prepare_annotation_session();self.window.train_from_labels()
        self.assertIsNone(self.window.training_worker)
        self.assertIn('6 nhãn',self.window.info.text())
        self.assertTrue(self.window.run_button.isEnabled())

    def test_open_session_loads_its_saved_mesh_and_clears_mesh_from_another_session(self):
        from unittest.mock import patch
        import open3d as o3d
        from test_annotations import annotation_fixture
        annotation_fixture(self.root)
        folder=self.root/'reconstruction';folder.mkdir()
        o3d.io.write_triangle_mesh(str(folder/'mesh.ply'),o3d.geometry.TriangleMesh.create_box(.04,.04,.1))
        write_json(folder/'report.json',dict(iterations=300,quality=dict(status='needs_review',reasons=['Thiếu góc phía sau vật.'])))
        with patch('transparent3d.studio.QFileDialog.getExistingDirectory',return_value=str(self.root)):
            self.window.open_session()
            self.assertIsNotNone(self.window.mesh_view.vertices)
            self.assertIn('Thiếu góc phía sau vật.',self.window.info.text())
            self.assertIn('300 bước',self.window.info.text())
            (folder/'mesh.ply').unlink()
            self.window.open_session()
            self.assertIsNone(self.window.mesh_view.vertices)



if __name__ == '__main__': unittest.main()
