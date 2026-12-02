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
        self.window = Studio(load_config()); self.window.path.setText(str(self.root))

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

    def test_new_session_does_not_delete_prior_data_or_keep_old_pose_records(self):
        (self.root/'saved.txt').write_text('keep')
        self.window.records = [{'stem': '0000'}]; self.window.path.setReadOnly(True)
        self.window.session_directory = self.root
        self.window.new_session()
        self.assertEqual(self.window.records, [])
        self.assertFalse(self.window.path.isReadOnly())
        self.assertIsNone(self.window.session_directory)
        self.assertEqual((self.root/'saved.txt').read_text(), 'keep')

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
        self.window.update_frame(); self.window.capture()
        self.assertIsNone(self.window.pose)
        self.assertEqual(self.window.records,[])


if __name__ == '__main__': unittest.main()
