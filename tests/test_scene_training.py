"""Only reviewed targets, augmentation alignment, model provenance and rejection."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import torch
from transparent3d.config import load_config
from transparent3d.networks import Transparent3DMaskNet
from transparent3d.scene import write_json,read_json
from transparent3d.scene_training import reviewed_examples,augmented_example,train_scene_mask,infer_topology_prior
from transparent3d.segmentation import resolve_mask_checkpoint,clean_scene_mask


class SceneTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.root=Path(self.temp.name)
        for name in ('color','labels','roi'): (self.root/name).mkdir()
        labels={}
        for index in range(6):
            name=str(index);image=np.full((96,128,3),70+index,np.uint8)
            image[28:70,48:82]=[15,30,220]
            mask=np.zeros((96,128),np.uint8);mask[28:70,48:82]=255
            roi=np.zeros_like(mask);roi[14:85,32:100]=255
            cv2.imwrite(str(self.root/'color'/f'{name}.png'),image)
            cv2.imwrite(str(self.root/'labels'/f'{name}.png'),mask)
            cv2.imwrite(str(self.root/'roi'/f'{name}.png'),roi)
            labels[name]={'source':'manual','human_reviewed':True,'path':f'labels/{name}.png'}
        write_json(self.root/'labels.json',labels)
    def tearDown(self): self.temp.cleanup()

    def test_only_reviewed_unique_images_enter_scene_training(self):
        labels=read_json(self.root/'labels.json');labels['0']['source']='automatic_prediction';labels['1']['human_reviewed']=False
        write_json(self.root/'labels.json',labels)
        self.assertEqual([e['name'] for e in reviewed_examples(self.root)],['2','3','4','5'])
        with self.assertRaises(ValueError): train_scene_mask(self.root,'cpu',steps=50,image_size=64,batch_size=2)

    def test_reviewed_assisted_label_keeps_its_origin_for_own_training(self):
        labels=read_json(self.root/'labels.json')
        labels['0'].update(pretrained_weights_used=True,annotation_assistance={'method':'grounded_sam2','model_signature':'pinned'})
        write_json(self.root/'labels.json',labels)
        examples=reviewed_examples(self.root)
        self.assertTrue(examples[0]['annotation_pretrained_assistance'])
        self.assertEqual(examples[0]['annotation_assistance']['model_signature'],'pinned')
        self.assertFalse(examples[1]['annotation_pretrained_assistance'])

    def test_augmentations_transform_image_and_mask_together(self):
        example=reviewed_examples(self.root)[0]
        x,y=augmented_example(example,64,np.random.default_rng(8))
        foreground=(x[0]>.5)&(x[0]>x[1]*2)
        truth=y[0]>0
        # Bilinear RGB and nearest-neighbour labels differ at the one-pixel boundary.
        core=cv2.erode(np.uint8(truth),np.ones((3,3),np.uint8))>0
        envelope=cv2.dilate(np.uint8(truth),np.ones((3,3),np.uint8))>0
        self.assertGreater(float(foreground[core].mean()),.98)
        self.assertLess(float((foreground&~envelope).sum()/max(1,foreground.sum())),.01)
        self.assertEqual(x.shape,(5,64,64))

    def test_rejected_candidate_cannot_replace_active_model_and_split_is_explicit(self):
        folder=self.root/'segmentation_model';folder.mkdir();active=folder/'transparent3d_mask_scene.pt';active.write_bytes(b'keep-active-model')
        manifest={'format':'transparent3d-scene-mask-v1','checkpoint':'segmentation_model/transparent3d_mask_scene.pt','sha256':hashlib.sha256(active.read_bytes()).hexdigest()}
        write_json(self.root/'segmentation_model.json',manifest)
        original=(self.root/'segmentation_model.json').read_bytes()
        def bad_validation(model,examples,*args):
            return [{'name':e['name'],'iou':.1,'precision':.1,'recall':.5} for e in examples]
        with patch('transparent3d.scene_training.validate_model',side_effect=bad_validation):
            report=train_scene_mask(self.root,'cpu',steps=50,image_size=64,batch_size=2)
        self.assertFalse(report['registered']);self.assertFalse(set(report['training_views'])&set(report['validation_views']))
        self.assertEqual(active.read_bytes(),b'keep-active-model');self.assertEqual((self.root/'segmentation_model.json').read_bytes(),original)
        self.assertTrue((folder/'transparent3d_mask_candidate.pt').is_file());self.assertTrue(report['trained_from_random_init'])

    def test_topology_cleanup_is_only_enabled_by_reviewed_scene_shapes(self):
        mask=np.zeros((100,100),np.uint8);mask[15:85,25:75]=255;mask[40:45,45:50]=0;mask[5:7,5:7]=255
        self.assertEqual(clean_scene_mask(mask).tolist(),mask.tolist())
        cleaned=clean_scene_mask(mask,'single_solid')
        self.assertTrue(cleaned[40:45,45:50].all());self.assertFalse(cleaned[5:7,5:7].any())
        examples=reviewed_examples(self.root)
        self.assertEqual(infer_topology_prior(examples),'single_solid')
        examples[0]['mask'][40:55,55:70]=0
        self.assertEqual(infer_topology_prior(examples),'preserve_all')

    def test_registered_model_hash_is_required_and_can_be_disabled(self):
        path=self.root/'own.pt';torch.save({'format':Transparent3DMaskNet.format_name,'state_dict':Transparent3DMaskNet().state_dict()},path)
        write_json(self.root/'segmentation_model.json',{'format':'transparent3d-scene-mask-v1','checkpoint':'own.pt','sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        self.assertEqual(resolve_mask_checkpoint(self.root,None,{}),str(path))
        self.assertIsNone(resolve_mask_checkpoint(self.root,None,{'use_scene_model':False}))
        path.write_bytes(b'changed')
        with self.assertRaises(ValueError): resolve_mask_checkpoint(self.root,None,{})


if __name__=='__main__':unittest.main()
