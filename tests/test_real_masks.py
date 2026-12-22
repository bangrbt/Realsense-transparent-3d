"""Real-data protocol fixtures. No local experiment, hidden weights or device needed."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import torch

from transparent3d.edge_model import features
from transparent3d.networks import Transparent3DMaskNet
from transparent3d.real_masks import inputs, correct, safe_vote, SCHEMA, tiles
from transparent3d.real_protocol import ROLES, validate
from transparent3d.segmentation import LearnedSegmenter
from transparent3d.train_real_edges import dataset, example, patch


class RealMaskTests(unittest.TestCase):
    def test_lock_rejects_object_frame_and_regression_leakage(self):
        data = dict(roles=ROLES,sets={k:dict(ids=[k],images={'im':k}) for r in ROLES.values() for k in r})
        validate(data)
        for column in ('ids','images'):
            bad = copy.deepcopy(data)
            bad['sets']['scene2'][column] = data['sets']['scene1'][column]
            with self.assertRaises(ValueError):
                validate(bad)
        bad = copy.deepcopy(data)
        bad['roles']['train'].append('canister')
        with self.assertRaises(ValueError):
            validate(bad)
        for role in ('test','regression','scene5','canister'):
            with self.assertRaises(ValueError):
                dataset(role)

    def test_shared_normalization_and_patch_coordinates(self):
        rng = np.random.default_rng(24)
        for h,w in ((144,144),(321,495)):
            im = rng.integers(0,256,(h,w,3),dtype='uint8')
            maps = rng.normal(size=(7,h,w)).astype('f')
            for side in (None,192):
                x = inputs(im,side)
                np.testing.assert_array_equal(x[:4],features(im,maps,side)[:4])
                self.assertFalse(x[4:].any())
            image,mask = example((im,np.ones((h,w),'uint8')),rng)
            values,label,prior = patch(image,mask,np.full((192,192),.6,'f'),rng)
            self.assertEqual(values.shape,(7,144,144))
            self.assertTrue(label[0].all())
            np.testing.assert_allclose(prior,.6,atol=1e-6)
            covered = np.zeros((h,w),bool)
            for x,y in tiles((h,w),[(0,0,w,h)]):
                covered[y:y+144,x:x+144] = True
            self.assertTrue(covered.all())

    def test_vote_abstains_without_confidence_and_never_clips(self):
        mask = np.zeros((128,128),bool)
        mask[10:110,20:120] = True
        mask[1:10,30:32] = True
        mask[31:33,50:52] = False
        p = np.where(mask,.95,.43)
        b = np.zeros_like(p)
        support = mask.copy()
        support[31:33,50:52] = True
        support[1:10] = False
        result = safe_vote(mask,p,b,support)
        self.assertTrue(result[31:33,50:52].all())
        self.assertTrue(result[mask].all())
        for prob,boundary,hull in ((p,b,None),(p,b,~support),(p*.7,b,support),
                                   (p,b+1,support),(p,b,mask)):
            np.testing.assert_array_equal(safe_vote(mask,prob,boundary,hull),mask)

    def test_correction_is_bounded_and_finite(self):
        p = torch.tensor([0.,.01,.5,.99,1.])
        values = torch.tensor([8.,5.,.5,-4.,-8.],requires_grad=True)
        logits = correct(values,p)
        self.assertTrue(torch.isfinite(logits).all())
        self.assertLessEqual(float((logits-torch.logit(p,eps=.001)).abs().max().detach()),1.50001)
        logits.sum().backward()
        self.assertTrue(torch.isfinite(values.grad).all())

    def test_checkpoint_ignores_all_auxiliary_input_and_matches_odd_roi(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'transparent3d_rgb.pt'
            net = Transparent3DMaskNet(7,True,True,True)
            with torch.no_grad():
                net.head.weight.zero_()
                net.head.bias.fill_(1.)
            state = dict(format=net.format_name,state_dict=net.state_dict(),pretrained_weights_used=False)
            torch.save(dict(**state,native_stage=state,image_size=48,geometric_schema='rgb_only_v1',
                            native_policy=SCHEMA,normal_supervision_available=False),path)
            model = LearnedSegmenter(path,'cpu')
            roi = np.zeros((73,155),'uint8')
            roi[8:70,10:149] = 255
            im = np.zeros((*roi.shape,3),'uint8')
            a,meta = model.segment(im,roi)
            b,_ = model.segment(im,roi,geometric=np.full((7,*roi.shape),np.nan,'f'))
            np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(a,roi)
            self.assertNotIn('normal',model.auxiliary)
            self.assertEqual(meta['inference_fusion'],SCHEMA)
