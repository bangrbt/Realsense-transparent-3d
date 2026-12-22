import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
import open3d as o3d
from transparent3d.control_sdf import sensors_only,configuration,fit,EXPECTED
from transparent3d.config import FitConfig
from transparent3d.isolation_3d import CONFIG
from transparent3d.diagnose_control_masks import mask_statistics,sample_votes
from transparent3d.scene import View,write_json


class ControlSDFTests(unittest.TestCase):
    def test_guard_rejects_targets_and_surface_reads(self):
        with sensors_only():
            for path in ('session/labels/000001.png','GT_diagnostic_masks/1.png','session/reference.png'):
                with self.assertRaises(AssertionError):cv2.imread(path,0)
            with self.assertRaises(AssertionError):o3d.io.read_triangle_mesh('reference.ply')

    def test_configuration_matches_locked_settings(self):
        expected=FitConfig.from_dict(CONFIG)
        source=dict(configuration=CONFIG,poses_sha256=EXPECTED,intrinsics_sha256=EXPECTED,workspace_sha256=EXPECTED)
        with patch('transparent3d.control_sdf.sha',return_value=EXPECTED), \
             patch('transparent3d.control_sdf.read_json',side_effect=[source,dict(settings=expected.to_dict())]):
            cfg=configuration()
        self.assertEqual((cfg.grid_resolution,cfg.fine_grid_resolution,cfg.iterations,cfg.hull_initialization_steps,cfg.seed),(32,48,600,200,17))
        self.assertFalse(cfg.refine_calibrated_contours)
        self.assertFalse(cfg.auto_bounds)

    def test_mask_holes_and_empty_area(self):
        mask=np.zeros((100,80),'uint8');mask[10:90,20:60]=255;mask[30:70,30:50]=0
        row=mask_statistics(mask)
        self.assertEqual(row['area_px'],2400)
        self.assertEqual(row['enclosed_holes_px'],800)
        self.assertGreater(row['mid_convex_gap_fraction'],.25)
        self.assertEqual(mask_statistics(mask*0)['area_px'],0)

    def test_signed_votes_and_out_of_image_abstention(self):
        mask=np.zeros((64,64),'uint8');mask[10:54,10:54]=255
        view=View('v',None,mask,np.eye(4),{})
        K=np.array([[100.,0,32],[0,100.,32],[0,0,1]])
        value=sample_votes(np.array([[0,0,1],[.29,0,1],[5,0,1]]),view,K)
        self.assertLess(value[0],0);self.assertGreater(value[1],0);self.assertTrue(np.isnan(value[2]))

    def test_fit_refuses_changed_protocol_before_reconstructing(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);write_json(root/'protocol.json',dict(source_protocol_sha256='changed',settings={}))
            with patch('transparent3d.control_sdf.configuration',return_value=FitConfig.from_dict(CONFIG)), \
                 patch('transparent3d.control_sdf.sha',return_value='actual'), \
                 patch('transparent3d.control_sdf.reconstruct') as rebuild:
                with self.assertRaises(ValueError):fit(root,'cpu',['control'])
                rebuild.assert_not_called()
