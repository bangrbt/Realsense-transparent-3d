import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np
import torch
from transparent3d.mask_features import CANONICAL,LEGACY,prepare_mask_features
from transparent3d.mask_refinement import split_real,crop_bounds,synthetic_example,augmented
from transparent3d.networks import Transparent3DMaskNet,mask_model_from_state
from transparent3d.zero_label import multitask_loss


class MaskRefinementTests(unittest.TestCase):
    def test_model_pixel_features_are_independent_of_camera_resolution(self):
        rng=np.random.default_rng(73);small=rng.integers(0,256,(64,64,3),dtype=np.uint8)
        large=cv2.resize(small,(128,128),interpolation=cv2.INTER_NEAREST)
        geo=np.zeros((7,64,64),np.float32);geo[4]=.3;geo[5]=1;geo[6]=-.15
        large_geo=np.repeat(np.repeat(geo,2,1),2,2)
        expected=prepare_mask_features(small,geo,64)
        actual=prepare_mask_features(large,large_geo,64)
        np.testing.assert_allclose(actual,expected,atol=1e-6)
        np.testing.assert_allclose(actual[6],-.5)

    def test_legacy_features_are_not_silently_reinterpreted(self):
        rng=np.random.default_rng(17);image=rng.integers(0,256,(50,70,3),dtype=np.uint8)
        maps=rng.random((7,50,70),dtype=np.float32);bounds=(5,8,65,45)
        old=np.stack([cv2.resize(c[8:45,5:65],(32,32)) for c in maps])
        np.testing.assert_array_equal(prepare_mask_features(image,maps,32,bounds,LEGACY),old)
        with self.assertRaises(ValueError):prepare_mask_features(image,maps,32,version='unknown')

    def test_context_model_roundtrip_and_finite_multitask_gradients(self):
        model=Transparent3DMaskNet(7,True,context=True);outputs=model(torch.rand(2,7,64,64))
        target=dict(mask=torch.ones(2,1,64,64),boundary=torch.zeros(2,1,64,64),
            normal=torch.zeros(2,3,64,64),normal_valid=torch.zeros(2,1,64,64))
        loss=multitask_loss(outputs,target)['total'];loss.backward()
        self.assertTrue(torch.isfinite(model.context_scale.grad))
        torch.testing.assert_close(outputs['normal'].norm(dim=1),torch.ones(2,64,64),atol=1e-5,rtol=1e-5)
        restored=mask_model_from_state(dict(format=model.format_name,state_dict=model.state_dict(),pretrained_weights_used=False))
        self.assertTrue(restored.has_context)
        for name,value in model.state_dict().items():torch.testing.assert_close(value,restored.state_dict()[name])

    def test_context_checkpoint_inference_uses_canonical_pixels_and_saved_roi(self):
        from transparent3d.segmentation import LearnedSegmenter,roi_bounds
        with TemporaryDirectory() as tmp:
            model=Transparent3DMaskNet(7,True,context=True).eval();path=Path(tmp)/'transparent3d_test.pt'
            torch.save(dict(format=model.format_name,state_dict=model.state_dict(),pretrained_weights_used=False,
                            image_size=64,preprocessing=CANONICAL),path)
            image=np.random.default_rng(7).integers(0,256,(90,110,3),dtype=np.uint8)
            roi=np.zeros((90,110),np.uint8);roi[20:70,30:80]=255
            maps=np.zeros((7,90,110),np.float32);maps[6]=-.12
            x0,y0,x1,y1=roi_bounds(roi)
            values=prepare_mask_features(image,maps,64,(x0,y0,x1,y1))
            with torch.inference_mode():prob=model(torch.tensor(values[None]))['mask'].sigmoid()[0,0].numpy()
            expected=np.zeros_like(roi);expected[y0:y1,x0:x1]=np.uint8(cv2.resize(prob,(x1-x0,y1-y0))>=.5)*255
            expected[roi==0]=0
            predictor=LearnedSegmenter(path,'cpu');actual,origin=predictor.segment(image,roi,geometric=maps)
            np.testing.assert_array_equal(actual,expected)
            self.assertEqual(origin['preprocessing'],CANONICAL)
            self.assertEqual(predictor.auxiliary['normal'].shape,(3,90,110))

    def test_legacy_feature_trainer_rejects_canonical_checkpoint(self):
        from transparent3d.zero_label import generate_dataset,train_multitask
        with TemporaryDirectory() as tmp:
            root=Path(tmp);generate_dataset(root/'data',scenes=2,views=3,size=32)
            path=root/'transparent3d_initial.pt'
            torch.save(dict(preprocessing=CANONICAL),path)
            with self.assertRaisesRegex(ValueError,'refine_masknet'):
                train_multitask(root/'data',root/'transparent3d_bad.pt',epochs=1,init_checkpoint=path)
            self.assertFalse((root/'transparent3d_bad.pt').exists())

    def test_real_blocks_are_disjoint_and_eval_roi_does_not_read_labels(self):
        rows=[dict(name=str(i)) for i in range(50)];parts=split_real(rows)
        sets={k:{row['name'] for row in v} for k,v in parts.items()}
        self.assertEqual([len(parts[k]) for k in ('train','validation','test')],[30,10,10])
        self.assertFalse(sets['train']&sets['validation'] or sets['train']&sets['test'] or sets['validation']&sets['test'])
        roi=np.zeros((100,120),np.uint8);roi[20:80,30:90]=255
        row=dict(mask=np.zeros_like(roi),roi=roi)
        before=crop_bounds(row);row['mask'][:]=255
        self.assertEqual(crop_bounds(row),before)

    def test_corrected_search_roi_preserves_capture_and_new_projection(self):
        from transparent3d.mask_regions import corrected_search_roi
        from transparent3d.geometry import orbit_pose,workspace_roi
        K=np.array([[220.,0,120.],[0,220.,90.],[0,0,1.]])
        pose=orbit_pose(0.);capture=workspace_roi((180,240),pose,K,.06,.15)
        original=capture.copy();shifted=pose.copy();shifted[0,3]+=.06
        geometric=workspace_roi(capture.shape,shifted,K,.06,.15)
        safe=corrected_search_roi(capture.shape,shifted,K,.06,.15,capture)
        self.assertTrue((safe[capture>0]>0).all());self.assertTrue((safe[geometric>0]>0).all())
        self.assertGreater(np.count_nonzero(safe),np.count_nonzero(capture|geometric))
        np.testing.assert_array_equal(capture,original)

    def test_fusion_averages_probabilities_and_preserves_auxiliary_batch(self):
        from transparent3d.mask_inference import run_mask_model
        class Toy(torch.nn.Module):
            def forward(self,x):
                logits=x[:,4:5]*4-1
                return dict(mask=logits,boundary=logits,normal=x[:,:3])
        values=torch.ones(2,7,8,8);values[1,4]=.5
        probability,heads=run_mask_model(Toy(),values,'mean_rgb_rgbd')
        expected=(torch.sigmoid(values[:,4:5]*4-1)+torch.sigmoid(torch.full_like(values[:,4:5],-1)))*.5
        torch.testing.assert_close(probability,expected)
        self.assertEqual(heads['boundary'].shape,(2,1,8,8))
        self.assertEqual(heads['normal'].shape,(2,3,8,8))
        with self.assertRaises(ValueError):run_mask_model(Toy(),values,'unknown')

    def test_annotation_corrected_roi_retains_capture_and_respects_user_box(self):
        from tests.test_annotations import annotation_fixture
        from transparent3d.annotations import AnnotationSession
        from transparent3d.scene import write_json
        from transparent3d.config import load_config
        with TemporaryDirectory() as tmp:
            root=Path(tmp);records=annotation_fixture(root)
            records[0]['T_cam_from_world'][0][3]+=.015
            write_json(root/'corrected.json',records)
            config=load_config();config['segmentation'].update(automatic_checkpoint=None,automatic_rgbd=False,projected_background=False)
            session=AnnotationSession(root,config,pose_file=root/'corrected.json')
            _,roi,_=session.inputs(records[0]);capture=cv2.imread(str(root/'roi/0.png'),0)
            self.assertTrue((roi[capture>0]>0).all())
            records[0]['user_box_xywh']=[50,30,50,65]
            _,bounded,_=session.inputs(records[0])
            self.assertFalse(bounded[:30].any() or bounded[:,100:].any() or bounded[:,:50].any())

    def test_procedural_augmentations_are_finite_reproducible_and_normal_safe(self):
        first=synthetic_example(73,64);second=synthetic_example(73,64)
        np.testing.assert_array_equal(first['image'],second['image'])
        x,target=augmented(first,64,np.random.default_rng(73))
        self.assertEqual(x.shape,(7,64,64));self.assertTrue(np.isfinite(x).all())
        self.assertFalse(target['normal_valid'].any())
        out=Transparent3DMaskNet(7,True)(torch.tensor(x[None]))
        target={k:torch.tensor(v[None]) for k,v in target.items()}
        self.assertTrue(torch.isfinite(multitask_loss(out,target)['total']))


if __name__=='__main__':unittest.main()
