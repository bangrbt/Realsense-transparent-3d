import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import cv2
import numpy as np
import torch
from transparent3d.geometry import orbit_pose
from transparent3d.scene import write_json
from transparent3d.public_scene_adaptation import angular_split,load_examples
from transparent3d.networks import Transparent3DMaskNet
from transparent3d.segmentation import LearnedSegmenter
from transparent3d.mask_features import CANONICAL
from transparent3d.zero_label import session_features


class PublicSceneAdaptationTests(unittest.TestCase):
    def test_azimuth_holdout_groups_corresponding_sectors_across_all_heights(self):
        records=[]
        for ring,height in enumerate([.16,.24,.32,.4]):
            for i,a in enumerate(np.linspace(0,2*np.pi,26,endpoint=False)):
                records.append(dict(stem=f'{ring}_{i}',T_cam_from_world=orbit_pose(a+.01,elevation=height).tolist()))
        parts,bins=angular_split(records)
        groups={key:set(rows) for key,rows in parts.items()}
        self.assertFalse(groups['train']&groups['validation'] or groups['train']&groups['test'] or groups['validation']&groups['test'])
        self.assertEqual(set().union(*groups.values()),{r['stem'] for r in records})
        for i in range(26):
            roles=[next(k for k,v in groups.items() if f'{ring}_{i}' in v) for ring in range(4)]
            self.assertEqual(len(set(roles)),1)
        self.assertTrue(all(5<=bins[name]<=9 for name in parts['test']))

    def test_publisher_labels_are_never_relabelled_as_human_reviewed(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('color','roi','labels'):(root/name).mkdir()
            image=np.full((80,100,3),120,np.uint8);roi=np.zeros((80,100),np.uint8);roi[10:70,20:80]=255
            mask=np.zeros_like(roi);mask[25:55,40:60]=255
            for folder,array in [('color',image),('roi',roi),('labels',mask)]:cv2.imwrite(str(root/folder/'0.png'),array)
            labels={'0':dict(source='dataset_ground_truth',dataset_id='btoge',human_reviewed=False,path='labels/0.png')}
            self.assertEqual(len(load_examples(root,['0'],labels)),1)
            labels['0']['source']='automatic_prediction'
            with self.assertRaises(ValueError):load_examples(root,['0'],labels)
            labels['0']['source']='dataset_ground_truth';labels['0']['human_reviewed']=True
            with self.assertRaises(ValueError):load_examples(root,['0'],labels)

    def test_RGB_only_checkpoint_ignores_depth_channels_and_never_exports_untrained_normals(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'transparent3d_own.pt';model=Transparent3DMaskNet(7,True,context=True)
            torch.save(dict(format=model.format_name,state_dict=model.state_dict(),pretrained_weights_used=False,
                image_size=64,preprocessing=CANONICAL,geometric_schema='rgb_only_v1',normal_supervision_available=False),path)
            predictor=LearnedSegmenter(path,'cpu');image=np.random.default_rng(31).integers(0,255,(80,100,3),dtype=np.uint8)
            roi=np.full((80,100),255,np.uint8)
            first,_=predictor.segment(image,roi)
            maps=np.random.default_rng(41).random((7,80,100),dtype=np.float32)
            second,_=predictor.segment(image,roi,geometric=maps)
            np.testing.assert_array_equal(first,second);self.assertNotIn('normal',predictor.auxiliary)
            self.assertIn('boundary',predictor.auxiliary)

    def test_RGB_only_session_features_do_not_read_depth_or_other_views(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'color').mkdir();(root/'depth_raw').mkdir()
            image=np.full((64,80,3),100,np.uint8);cv2.imwrite(str(root/'color/0.png'),image)
            (root/'depth_raw/0.png').write_bytes(b'not a depth image')
            write_json(root/'intrinsics.json',dict(fx=120,fy=120,cx=40,cy=32))
            original=cv2.imread
            def read(path,*args):
                self.assertIn('color/0.png',str(path));return original(path,*args)
            with patch('cv2.imread',side_effect=read):
                features,maps=session_features(root,dict(stem='0'),records=[dict(stem='bad')],geometric_schema='rgb_only_v1')
            self.assertEqual(features.shape,(7,64,80));self.assertFalse(features[4:].any());self.assertFalse(maps['confidence'].any())


if __name__=='__main__':unittest.main()
