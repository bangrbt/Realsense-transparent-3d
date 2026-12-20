from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import unittest
import cv2
import numpy as np
import torch
from transparent3d.zero_label import generate_dataset,train_multitask,reference_mask,import_blender_dataset,pose_confidence
from transparent3d.auto_labels import label_scene
from transparent3d.networks import Transparent3DMaskNet
from transparent3d.scene import read_json,write_json
from transparent3d.cli import parser


class ZeroLabelToolsTests(unittest.TestCase):
    def test_pseudo_label_provenance_scene_split_and_finetuning_preserve_scan(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);generate_dataset(root/'data',scenes=2,views=3,size=32)
            scene=root/'data/scenes/0000'
            before={str(p.relative_to(scene)):hashlib.sha256(p.read_bytes()).hexdigest() for p in scene.rglob('*') if p.is_file()}
            report=label_scene(scene,root/'pseudo',mesh_path=scene/'reference.ply')
            self.assertEqual(len(report['created']),3);self.assertFalse(report['independent_ground_truth'])
            with self.assertRaises(ValueError):label_scene(scene,root/'pseudo',partition='validation',mesh_path=scene/'reference.ply')
            second=root/'data/scenes/0001'
            label_scene(second,root/'pseudo',partition='validation',mesh_path=second/'reference.ply')
            after={str(p.relative_to(scene)):hashlib.sha256(p.read_bytes()).hexdigest() for p in scene.rglob('*') if p.is_file()}
            self.assertEqual(before,after)
            manifest=read_json(root/'pseudo/dataset.json')
            row=manifest['samples'][manifest['split']['train'][0]]
            self.assertIn('image_sha256',row['provenance']);self.assertFalse(row['human_reviewed'])
            with np.load(root/'pseudo'/row['path']) as sample:
                self.assertLessEqual(float(sample['normal_valid'].max()),.201)
            model=Transparent3DMaskNet(7,True);initial=root/'transparent3d_initial.pt'
            torch.save(dict(format=model.format_name,state_dict=model.state_dict(),pretrained_weights_used=False),initial)
            out=root/'transparent3d_finetuned.pt'
            result=train_multitask(root/'pseudo',out,epochs=1,batch_size=2,init_checkpoint=initial,image_size=48)
            self.assertEqual(result['image_size'],48);self.assertIn('sha256',result['initialization'])
            state=torch.load(out,weights_only=True)
            self.assertFalse(state['trained_from_random_init']);self.assertFalse(state['pretrained_weights_used'])

    def test_handheld_reference_homography_uses_opaque_background(self):
        rng=np.random.default_rng(17)
        empty=cv2.GaussianBlur(rng.integers(0,256,(240,320,3),dtype=np.uint8),(3,3),.6)
        H=np.float64([[1,0,-4],[0,1,2],[0,0,1]])
        current=cv2.warpPerspective(empty,H,(320,240));current[95:140,140:180]=230
        roi=np.zeros((240,320),np.uint8);roi[80:160,125:200]=255
        mask,confidence,report=reference_mask(current,empty,roi,handheld=True)
        self.assertGreater(report['matches'],20)
        np.testing.assert_allclose(np.asarray(report['homography'])[:2,2],[-4,2],atol=1)
        self.assertTrue(mask[115,160]);self.assertFalse(mask[25,25]);self.assertGreater(float(confidence[roi>0].mean()),.5)

    def test_blender_import_contract_without_blender_runtime(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);source=generate_dataset(root/'render',scenes=2,views=3,size=32)
            objects=[]
            for i in range(2):
                scene=root/'render'/f'scenes/{i:04d}';(scene/'targets').mkdir()
                objects.append(dict(path=f'scenes/{i:04d}',scene_id=i,ior=1.5,shape='cup'))
                for r in read_json(scene/'frames.json'):
                    sample=source['samples'][f"{i:04d}_{r['stem']}"]
                    z=cv2.imread(str(scene/'depth_raw'/f"{r['stem']}.png"),-1).astype(np.float32)*.001
                    with np.load(root/'render'/sample['path']) as data:
                        np.savez_compressed(scene/'targets'/f"{r['stem']}.npz",mask=data['mask'],normal=data['normal'],normal_valid=data['normal_valid'],depth_measured_m=z)
            write_json(root/'render/blender_manifest.json',{'scenes':objects})
            report=import_blender_dataset(root/'render',root/'imported')
            self.assertEqual(report['samples'],6);self.assertFalse(report['manual_labels_used'])

    def test_cli_contract_and_suspect_pose_confidence(self):
        args=parser().parse_args(['train-multitask','data','--out','transparent3d_mask.pt',
            '--init-checkpoint','transparent3d_initial.pt','--image-size','192'])
        self.assertEqual(args.image_size,192)
        self.assertEqual(pose_confidence({'loop_consistency_ok':False}),0)
        self.assertEqual(pose_confidence({'reprojection_rms_px':8}),0)
        self.assertLess(pose_confidence({'low_background_overlap_warning':True}),.5)

    def test_automated_defaults_never_invoke_grabcut(self):
        from unittest.mock import patch
        from transparent3d.automatic_rgbd import refine_rgb
        from transparent3d.segmentation import classical_segment
        image=np.full((64,64,3),100,np.uint8);image[20:44,20:44]=220
        mask=np.zeros((64,64),np.uint8);mask[20:44,20:44]=255
        roi=np.full_like(mask,255)
        with patch('cv2.grabCut',side_effect=AssertionError('GrabCut is opt-in only')):
            selected,report=refine_rgb(image,mask,roi)
            classical_segment(image,roi,{})
        np.testing.assert_array_equal(selected,mask);self.assertFalse(report['grabcut_used'])

    def test_default_model_selection_requires_validation_and_matching_bytes(self):
        from transparent3d.segmentation import resolve_mask_checkpoint
        with TemporaryDirectory() as folder:
            root=Path(folder);checkpoint=root/'transparent3d_mask.pt'
            model=Transparent3DMaskNet(7,True)
            torch.save(dict(format=model.format_name,state_dict=model.state_dict(),pretrained_weights_used=False),checkpoint)
            options=dict(automatic_checkpoint=str(checkpoint),automatic_model_min_iou=.8,use_scene_model=False)
            report=dict(best_validation_iou=.7,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            write_json(checkpoint.with_suffix('.json'),report)
            self.assertIsNone(resolve_mask_checkpoint(root,None,options))
            report['best_validation_iou']=.9;write_json(checkpoint.with_suffix('.json'),report)
            self.assertIsNone(resolve_mask_checkpoint(root,None,options)) # same-scene/synthetic score cannot register a general model
            report.update(public_validation_iou=.9,test_used_for_model_selection=False,
                          protocol=dict(object_ids=dict(train=[1,2],validation=[3],test=[4])))
            write_json(checkpoint.with_suffix('.json'),report)
            self.assertEqual(resolve_mask_checkpoint(root,None,options),str(checkpoint))
            report['protocol']['object_ids']['validation']=[2];write_json(checkpoint.with_suffix('.json'),report)
            self.assertIsNone(resolve_mask_checkpoint(root,None,options))
            report['protocol']['object_ids']['validation']=[3];write_json(checkpoint.with_suffix('.json'),report)
            checkpoint.write_bytes(b'changed')
            self.assertIsNone(resolve_mask_checkpoint(root,None,options))


if __name__=='__main__':unittest.main()
