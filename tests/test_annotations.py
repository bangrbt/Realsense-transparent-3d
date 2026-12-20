"""Batch annotation persistence, cache validity and review provenance."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from transparent3d.annotations import AnnotationSession, cached_prediction, predict_session
from transparent3d.config import load_config
from transparent3d.geometry import orbit_pose
from transparent3d.scene import read_json,write_json,load_scene


def annotation_fixture(root):
    for folder in ('color','roi','background'): (root/folder).mkdir(parents=True,exist_ok=True)
    records=[]
    for index,angle in enumerate((0.,2.1,4.2)):
        name=str(index); image=np.full((120,160,3),100,np.uint8)
        image[40:85,65:95]=[180,200,220]
        roi=np.zeros((120,160),np.uint8);roi[25:105,45:115]=255
        cv2.imwrite(str(root/'color'/f'{name}.png'),image);cv2.imwrite(str(root/'roi'/f'{name}.png'),roi)
        cv2.imwrite(str(root/'background'/f'{name}.png'),np.full_like(image,100))
        records.append({'stem':name,'pose_valid':True,'pose_source':'calibrated','T_cam_from_world':orbit_pose(angle).tolist()})
    write_json(root/'frames.json',records)
    write_json(root/'intrinsics.json',{'fx':150.,'fy':150.,'cx':80.,'cy':60.,'coeffs':[0.]*5})
    write_json(root/'workspace.json',{'radius_m':.06,'height_m':.15})
    return records


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.root=Path(self.temp.name)
        self.records=annotation_fixture(self.root);self.config=load_config()
        self.config['segmentation']['automatic_checkpoint']=None # Exercise the legacy classical/cache contract.
    def tearDown(self): self.temp.cleanup()

    def test_batch_preserves_reviewed_labels_and_never_promotes_predictions_to_training_labels(self):
        (self.root/'labels').mkdir()
        label=np.zeros((120,160),np.uint8);label[42:83,66:94]=255
        cv2.imwrite(str(self.root/'labels/0.png'),label)
        write_json(self.root/'labels.json',{'0':{'source':'manual','human_reviewed':True,'path':'labels/0.png'}})
        original=(self.root/'labels.json').read_bytes();pixels=(self.root/'labels/0.png').read_bytes()
        report=predict_session(self.root,self.config)
        self.assertEqual(report['reviewed_preserved'],1);self.assertEqual(report['predicted'],2)
        self.assertFalse(report['failed'])
        self.assertEqual((self.root/'labels.json').read_bytes(),original)
        self.assertEqual((self.root/'labels/0.png').read_bytes(),pixels)
        predictions=read_json(self.root/'predictions.json')
        self.assertEqual(set(predictions),{'1','2'})
        self.assertTrue(all(v['human_reviewed'] is False and v['source']=='automatic_prediction' for v in predictions.values()))
        with patch('transparent3d.scene.classical_segment',side_effect=AssertionError('should reuse persisted masks')):
            scene=load_scene(self.root,self.config)
        self.assertEqual(scene.views[0].provenance['method'],'user_reviewed_manual_label')
        self.assertFalse(scene.views[1].provenance['human_reviewed'])
        with patch('transparent3d.annotations.classical_segment',side_effect=AssertionError('cache should be valid')):
            self.assertEqual(predict_session(self.root,self.config)['predicted'],2)

    def test_cache_invalidates_on_pixels_roi_options_and_mask_changes(self):
        session=AnnotationSession(self.root,self.config)
        mask,metadata=session.predict(self.records[0]);rgb,roi,bg=session.inputs(self.records[0])
        self.assertIsNotNone(cached_prediction(self.root,'0',session.context(rgb,roi,bg)))
        changed=rgb.copy();changed[0,0,0]+=1
        self.assertIsNone(cached_prediction(self.root,'0',session.context(changed,roi,bg)))
        changed_roi=roi.copy();changed_roi[25,45]=0
        self.assertIsNone(cached_prediction(self.root,'0',session.context(rgb,changed_roi,bg)))
        other=load_config();other['segmentation']['canny_low']+=1
        other['segmentation']['automatic_checkpoint']=None
        alternative=AnnotationSession(self.root,other)
        self.assertIsNone(cached_prediction(self.root,'0',alternative.context(rgb,roi,bg)))
        mask[0,0]=255;cv2.imwrite(str(self.root/metadata['path']),mask)
        self.assertIsNone(cached_prediction(self.root,'0',session.context(rgb,roi,bg)))

    def test_cancel_keeps_finished_predictions_and_skips_missing_images(self):
        count=[]
        report=predict_session(self.root,self.config,progress=lambda *args:count.append(args),cancelled=lambda:bool(count))
        self.assertTrue(report['cancelled']);self.assertEqual(report['predicted'],1)
        self.assertEqual(len(read_json(self.root/'predictions.json')),1)
        (self.root/'color/1.png').unlink()
        report=predict_session(self.root,self.config)
        self.assertIn('1',report['failed']);self.assertEqual(report['predicted'],2)


if __name__=='__main__': unittest.main()
