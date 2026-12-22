from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import cv2
import numpy as np
import torch
from transparent3d.table_dataset import evidence,session,export,load_samples,box_mask
from transparent3d.scene import write_json,read_json,write_image
from transparent3d.train_real_edges import target
from transparent3d.edge_model import tta
from transparent3d.capture_table_pair import DepthControls


def fixture(seed=9):
    rng=np.random.default_rng(seed)
    yy,xx=np.indices((260,360))
    board=((xx//15+yy//15)%2)*100+40
    empty=np.uint8(np.clip(board[:,:,None]+rng.integers(0,90,(260,360,3)),0,255))
    H=np.float64([[1,-.004,5],[.004,1,-3],[0,0,1]])
    image=cv2.warpPerspective(empty,H,(360,260),borderMode=cv2.BORDER_REFLECT)
    glass=np.zeros((260,360),np.uint8);cv2.ellipse(glass,(180,135),(38,70),0,0,360,1,-1)
    body=cv2.remap(image,(xx+8*np.sin(yy/17)).astype('f'),(yy+3*np.sin(xx/13)).astype('f'),
                   cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    image[glass>0]=np.uint8(.65*body[glass>0]+.35*235)
    bottom=(glass>0)&(yy>186)
    image[bottom]=245
    roi=box_mask(glass.shape,[125,50,112,170])
    return image,empty,roi,bottom,glass


class TableDatasetTests(unittest.TestCase):
    def test_shift_pattern_and_opaque_bottom(self):
        image,empty,roi,bottom,glass=fixture()
        mask,conf,qc=evidence(image,empty,roi,np.full(roi.shape,255,np.uint8))
        self.assertTrue(qc['qc_accepted'])
        self.assertLess(qc['registration_rms_px'],1.5)
        self.assertGreater((mask[bottom]>0).mean(),.9)
        self.assertGreater((mask[glass>0]>0).mean(),.8)
        self.assertFalse(mask[roi==0].any())
        self.assertFalse(conf[(roi>0)&(mask==0)].any())

    def test_blank_and_unregistered_are_rejected(self):
        image,empty,roi,_,_=fixture()
        with self.assertRaises(ValueError):evidence(empty*0,empty*0,roi,np.full(roi.shape,255,np.uint8))
        with self.assertRaises(ValueError):evidence(image,np.roll(empty,140,axis=0),roi,np.full(roi.shape,255,np.uint8))

    def test_session_dataset_roundtrip_and_blind_exclusion(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);outputs=[]
            for i,role in enumerate(('train','val','blind')):
                image,empty,roi,bottom,glass=fixture(i+9)
                for kind,im in [('object',image),('empty',empty)]:
                    p=root/f'{i}_{kind}'
                    write_image(p/'color/a.png',im);write_image(p/'roi/a.png',roi)
                    write_json(p/'frames.json',[dict(stem='a',pose_valid=False)])
                    write_json(p/'intrinsics.json',dict(width=360,height=260,fx=300,fy=300,cx=180,cy=130))
                out=root/f'labels{i}';outputs.append(out)
                report=session(root/f'{i}_object',root/f'{i}_empty',out,f'physical{i}',role,[0,0,360,260])
                self.assertEqual(report['accepted'],1,read_json(out/'session.json'))
                self.assertTrue((out/'color/a.png').exists())
                self.assertFalse((out/'color').is_symlink())
                self.assertFalse(read_json(out/'labels.json')['a']['human_reviewed'])
            export(outputs,root/'dataset')
            path=root/'dataset/dataset.json'
            with patch('torch.load',side_effect=AssertionError('No network used')):
                train=load_samples(path,'train')
            self.assertEqual(len(train),1)
            self.assertTrue((train[0][1]<0).any())
            loss_target=target(train[0][1])
            self.assertFalse(loss_target[-1][train[0][1]<0].any())
            self.assertFalse(loss_target[0][train[0][1]<0].any())
            with self.assertRaises(ValueError):load_samples(path,'blind')
            data=read_json(outputs[-1]/'session.json');data['object_id']='physical0'
            write_json(outputs[-1]/'session.json',data)
            with self.assertRaises(ValueError):export(outputs,root/'bad')
            saved=read_json(path);key=saved['split']['val'][0]
            saved['samples'][key]['object_id']='physical0';write_json(path,saved)
            with self.assertRaises(ValueError):load_samples(path,'train')

    def test_tta_default_and_legacy_call_counts(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.a=torch.nn.Parameter(torch.tensor(1.));self.shapes=[]
            def forward(self,x):
                self.shapes.append(x.shape)
                return dict(mask=x[:,:1]*self.a,boundary=x[:,:1],normal=torch.nn.functional.normalize(x[:,:3],dim=1))
        net=Model();x=np.random.default_rng(2).random((7,32,48)).astype('f')
        a=tta(net,x)
        self.assertEqual(len(net.shapes),1);self.assertEqual(net.shapes[0][0],2)
        net.shapes=[];b=tta(net,x,1.25,mode='legacy_multiscale')
        self.assertEqual(len(net.shapes),2)
        self.assertEqual(a.shape,b.shape)
        with self.assertRaises(ValueError):tta(net,x,mode='bad')

    def test_depth_controls_readback_and_restore(self):
        from types import SimpleNamespace
        names=['enable_auto_exposure','exposure','gain','emitter_enabled','laser_power']
        options=SimpleNamespace(**{n:n for n in names})
        class Sensor:
            values=dict(zip(names,[1.,100.,16.,0.,150.]))
            def supports(self,n):return n in self.values
            def is_option_read_only(self,n):return False
            def get_option(self,n):return self.values[n]
            def set_option(self,n,v):self.values[n]=v
        sensor=Sensor();initial=dict(sensor.values)
        controls=DepthControls(sensor,options);report=controls.lock(1)
        self.assertEqual(report['emitter_readback'],1.)
        self.assertEqual(sensor.values['enable_auto_exposure'],0)
        controls.restore();self.assertEqual(sensor.values,initial)

    def test_unknown_pixels_do_not_affect_metrics(self):
        from transparent3d.mask_benchmark import metrics
        gt=np.zeros((40,40),np.uint8);gt[10:30,10:30]=1
        pred=gt.copy();pred[18:22,18:22]=0
        valid=np.ones_like(gt,bool);valid[18:22,18:22]=False
        self.assertEqual(metrics(pred,gt,valid=valid)['iou'],1.)
        self.assertLess(metrics(pred,gt)['iou'],1.)
        with self.assertRaises(ValueError):metrics(pred,gt,valid=np.zeros_like(valid))

    def test_fixed_camera_strict_path(self):
        _,empty,roi,bottom,gt=fixture()
        image=empty.copy();image[gt>0]=230
        mask,conf,info=evidence(image,empty,roi,np.full(roi.shape,255,np.uint8),False)
        self.assertTrue((mask[bottom]>0).all())
        self.assertTrue(info['qc_accepted'])

    def test_ablation_checkpoint_disables_residual_without_nan(self):
        from transparent3d.real_masks import correct
        a=torch.randn(1,1,4,4,requires_grad=True);p=torch.full_like(a,.7)
        out=correct(a,p,0.)
        torch.testing.assert_close(out,p.logit())
        out.sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all())
