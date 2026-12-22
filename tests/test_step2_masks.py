import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch
from transparent3d.step2_masks import context,correction,synthetic
from transparent3d.real_masks import native
from transparent3d.networks import Transparent3DMaskNet


class Step2Tests(unittest.TestCase):
    def test_context_prior_distance_and_padding(self):
        image=np.zeros((90,100,3),'uint8');p=np.zeros((90,100),'f');p[20:70,30:70]=.9
        a,prior=context(image,p,0,0)
        self.assertEqual(a.shape,(7,144,144))
        np.testing.assert_array_equal(a[4],prior[0])
        self.assertGreater(a[5,40,40],0);self.assertLess(a[5,1,1],0)
        self.assertTrue(np.isfinite(a).all())
    def test_context_native_and_backward(self):
        net=Transparent3DMaskNet(7,True,True,True)
        net.global_context=True;net.residual_bound=4.
        image=np.zeros((145,147,3),'uint8');p=np.full((145,147),.7,'f')
        a,prior=context(image,p,1,1)
        out=net(torch.from_numpy(a[None]))
        value=correction(out['mask'],torch.from_numpy(prior[None])).mean()
        value.backward()
        self.assertTrue(torch.isfinite(net.head.weight.grad).all())
        pred,_=native(net,image,np.ones_like(p,'uint8'),p)
        self.assertEqual(pred.shape,(5,145,147))
        self.assertTrue(np.isfinite(pred).all())
    def test_synthetic_reproducible_and_opaque_background(self):
        m=np.zeros((144,144),'uint8');m[30:120,40:100]=1
        pair=np.full((144,144,3),120,'uint8'),m
        a=synthetic(pair,np.random.default_rng(17))
        b=synthetic(pair,np.random.default_rng(17))
        for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
        self.assertTrue(a[1].any());self.assertTrue((a[1]==0).any())


    def test_checkpoint_schema_restores_context_and_bound(self):
        from transparent3d.segmentation import LearnedSegmenter
        from transparent3d.step2_masks import SCHEMA
        with TemporaryDirectory() as folder:
            net=Transparent3DMaskNet(7,True,True,True)
            state=dict(format=net.format_name,state_dict=net.state_dict(),pretrained_weights_used=False)
            path=Path(folder)/'transparent3d_step2.pt'
            torch.save(dict(**state,native_stage=state,native_policy=SCHEMA,image_size=48,
                       geometric_schema='rgb_only_v1',normal_supervision_available=False,residual_bound=4.),path)
            predictor=LearnedSegmenter(path,'cpu')
            self.assertTrue(predictor.native.global_context)
            self.assertEqual(predictor.native.residual_bound,4.)
            image=np.zeros((80,90,3),'uint8');roi=np.ones((80,90),'uint8')*255
            mask,info=predictor.segment(image,roi)
            self.assertEqual(mask.shape,roi.shape)
            self.assertEqual(info['inference_fusion'],SCHEMA)
            self.assertNotIn('normal',predictor.auxiliary)
