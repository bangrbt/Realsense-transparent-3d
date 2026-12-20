"""Cached benchmark predictions must remain distinct from ground truth."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from scripts.run_public_benchmark import prepare_selection,selection_fingerprint,mask_input_config
from transparent3d.config import load_config
from transparent3d.scene import write_json


class PublicBenchmarkTests(unittest.TestCase):
    def test_prepared_mask_reuse_can_change_only_geometry_compute_not_donors_or_segmentation(self):
        import copy
        cfg=load_config();other=copy.deepcopy(cfg)
        other['reconstruction'].update(grid_resolution=24,image_size=96,iterations=300)
        self.assertEqual(mask_input_config(cfg),mask_input_config(other))
        other['reconstruction']['holdout_stride']=7
        self.assertNotEqual(mask_input_config(cfg),mask_input_config(other))
        other=copy.deepcopy(cfg);other['segmentation']['closing_size']=9
        self.assertNotEqual(mask_input_config(cfg),mask_input_config(other))
        other=copy.deepcopy(cfg);other['workspace']['height_m']=.4
        self.assertNotEqual(mask_input_config(cfg),mask_input_config(other))
        other=copy.deepcopy(cfg);other['auto_qc']['enabled']=False
        self.assertNotEqual(mask_input_config(cfg),mask_input_config(other))

    def test_reuse_checks_raw_inputs_mask_bytes_and_provenance_without_fitting(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);source=root/'source';out=root/'out';cfg=load_config()
            for name in ['color','depth_raw']:(source/name).mkdir(parents=True)
            (out/'segmentation/masks').mkdir(parents=True)
            write_json(source/'frames.json',[{'stem':'0'}]);write_json(source/'intrinsics.json',{})
            write_json(source/'workspace.json',cfg['workspace'])
            image=np.zeros((30,40,3),np.uint8);depth=np.ones((30,40),np.uint16)*600
            cv2.imwrite(str(source/'color/0.png'),image);cv2.imwrite(str(source/'depth_raw/0.png'),depth)
            mask=np.zeros((30,40),np.uint8);mask[5:25,10:30]=255
            cv2.imwrite(str(out/'segmentation/masks/0.png'),mask)
            write_json(out/'prepared_selection.json',{'input_fingerprint':selection_fingerprint(source,cfg),
                'device':'cpu','masks':{'0':hashlib.sha256(mask.tobytes()).hexdigest()}})
            metadata={'0':{'manual_labels_used':False,'pretrained_weights_used':False,'source':'automatic_prediction'}}
            write_json(out/'segmentation/predictions.json',metadata)
            with patch('scripts.run_public_benchmark.build_selector',side_effect=AssertionError('Do not refit cache')):
                result,_,device=prepare_selection(source,out,cfg,'cuda')
                np.testing.assert_array_equal(result['0'],mask);self.assertEqual(device,'cpu')
                # Changing GT does not affect automatic-selection inputs.
                write_json(source/'labels.json',{'not_used':'evaluation_only'})
                prepare_selection(source,out,cfg,'cuda')
                cv2.imwrite(str(source/'depth_raw/0.png'),depth+1)
                with self.assertRaises(ValueError):prepare_selection(source,out,cfg,'cuda')
                cv2.imwrite(str(source/'depth_raw/0.png'),depth)
                mask[0,0]=255;cv2.imwrite(str(out/'segmentation/masks/0.png'),mask)
                with self.assertRaises(ValueError):prepare_selection(source,out,cfg,'cuda')
                mask[0,0]=0;cv2.imwrite(str(out/'segmentation/masks/0.png'),mask)
                metadata['0']['source']='dataset_ground_truth';write_json(out/'segmentation/predictions.json',metadata)
                with self.assertRaises(ValueError):prepare_selection(source,out,cfg,'cuda')
