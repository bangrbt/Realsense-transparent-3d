import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from transparent3d.predicted_contours import contour_pair,run
from transparent3d.scene import read_json


class PredictedContourTests(unittest.TestCase):
    def test_empty_predictions_do_not_create_or_repair_a_hull(self):
        data=SimpleNamespace(views=[],radius=.06,height=.12,K=np.eye(3))
        def empty(axes,*args):return np.ones(tuple(map(len,axes)),dtype='f')
        with patch('transparent3d.predicted_contours.geometry_view_split',return_value=([],[])), \
             patch('transparent3d.predicted_contours.consensus',side_effect=empty), \
             patch('open3d.io.read_triangle_mesh',side_effect=AssertionError('Reference read')):
            with self.assertRaisesRegex(ValueError,'No mask-supported coarse hull'):contour_pair(data)

    def test_failed_branch_is_recorded_and_remaining_branches_run(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/'new'
            with patch('transparent3d.predicted_contours.CHECKPOINTS',{}), \
                 patch('transparent3d.predicted_contours.sources',return_value={'one':None,'two':None}), \
                 patch('transparent3d.predicted_contours.predicted_scene',return_value=(None,{'f':'hash'})), \
                 patch('transparent3d.predicted_contours.contour_pair',side_effect=ValueError('No mask-supported coarse hull')) as fit:
                run(out)
            self.assertEqual(fit.call_count,2)
            for branch in ('one','two'):
                self.assertEqual(read_json(out/branch/'field.json')['error'],'No mask-supported coarse hull')
                self.assertFalse(list((out/branch).glob('*.ply')))
