"""Self-contained two-stage, multi-view and Tab 2 contracts."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from transparent3d.annotations import predict_session
from transparent3d.config import load_config
from transparent3d.edge_consensus import Hull, combine, instances, quality, snap
from transparent3d.edge_data import lock, protocol, render, sensor
from transparent3d.edge_model import boxes, loss, supervision
from transparent3d.geometry import orbit_pose
from transparent3d.mask_benchmark import metrics, summarize
from transparent3d.networks import Transparent3DMaskNet
from transparent3d.scene import load_scene, read_json, write_image, write_json
from transparent3d.segmentation import LearnedSegmenter
from transparent3d.zero_label import reference_mask


class EdgeTests(unittest.TestCase):
    def test_forward_loss_and_gradient_on_odd_native_shape(self):
        net = Transparent3DMaskNet(7,True,True,True)
        inputs = torch.randn(2,7,53,89)
        pred = net(inputs)
        self.assertEqual(pred['mask'].shape,(2,1,53,89))
        self.assertEqual(pred['boundary'].shape,(2,1,53,89))
        self.assertEqual(pred['normal'].shape,(2,3,53,89))
        mask = np.zeros((53,89),np.uint8)
        normal = np.zeros((3,53,89),np.float32)
        blank = supervision(mask,normal)
        mask[7:40,25:60] = 1
        mask[1:10,35:37] = 1
        normal[2] = -mask.astype('f')
        labels = supervision(mask,normal)
        self.assertGreater(labels[2,3,35],labels[2,25,35])
        v = loss(pred,torch.from_numpy(np.stack([blank,labels])))
        self.assertTrue(torch.isfinite(v))
        v.backward()
        for head in (net.head,net.boundary_head,net.normal_head):
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(head.weight.grad.abs().sum(),0)
        self.assertTrue(torch.isfinite(loss(pred,torch.zeros(2,7,53,89))))

    def test_splits_are_locked_and_sensor_needs_no_targets(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            spec = protocol(counts=(2,1,1),views=6,size=80)
            write_json(root/'split.json',spec)
            lock(root)
            row = spec['sessions'][0]
            image,z,P,K,glass,opaque,n = render(row,1,6,80)
            self.assertFalse((glass & opaque).any())
            self.assertTrue(glass.any() and opaque.any())
            np.testing.assert_allclose(np.linalg.norm(n[:,glass],axis=0),1,atol=.005)
            path = root/'frame.npz'
            np.savez(path,image=image,maps=np.zeros((3,80,80),'f'),pose=P,K=K)
            self.assertNotIn('truth',sensor(path))
            spec['sessions'][-1]['object_id'] = row['object_id']
            write_json(root/'split.json',spec)
            with self.assertRaises(ValueError):
                lock(root)

    def test_calibrated_hull_skips_bad_donors_and_splits_touching_detections(self):
        K = np.array([[180,0,80],[0,180,60],[0,0,1.]],float)
        objects = np.array([[-.045,0,.05],[.045,0,.05]])
        views = []
        for i,a in enumerate(np.arange(10)*np.pi/5):
            P = orbit_pose(a,.4,.18,.05)
            uv = (objects@P[:3,:3].T+P[:3,3])@K.T
            p = np.zeros((120,160),'f')
            for x,y in np.rint(uv[:,:2]/uv[:,2:]).astype(int):
                cv2.circle(p,(x,y),11,1,-1)
            views.append(dict(name=str(i),K=K,pose=P,p=p,weight=.8))
        views.append(dict(views[0],name='bad',weight=0.,p=np.zeros_like(p)))
        hull = Hull(views,[[-.1,-.1,0],[.1,.1,.1]],60)
        self.assertNotIn('bad',hull.donors)
        self.assertEqual(len(hull.centers),2)
        seeds,support = hull.query(views[2])
        self.assertTrue(support.any())
        p[35:85,45:115] = 1
        self.assertEqual(len(boxes(p,seeds)),2)
        self.assertEqual(instances(p,seeds).max(),2)
        for intensity in [64,255]:
            self.assertEqual(quality(np.full((120,160,3),intensity,np.uint8),p),0)
        self.assertEqual(quality(np.zeros((120,160,3),np.uint8),p,qc=.1),0)

    def test_no_snap_to_interior_and_preserve_spout(self):
        image = np.zeros((80,80,3),np.uint8)
        image[:,::2] = 255
        p = np.zeros((80,80),'f')
        p[20:70,10:70] = .9
        p[2:20,37:39] = .87
        p[40:48,40:48] = .46
        high = np.ones_like(p)
        low = np.zeros_like(p)
        self.assertTrue(np.array_equal(snap(image,p,low),p>=.5))
        self.assertFalse(snap(image,p,high)[40:48,40:48].any())
        support = np.zeros_like(p)
        support[20:70,10:70] = 1
        result = combine(p>=.5,support,p,low)
        self.assertTrue(result[2:20,37:39].all() and result[40:48,40:48].all())
        self.assertFalse(combine(p>=.5,support,p,high)[40:48,40:48].any())
        self.assertEqual(metrics(result,result)['bf2'],1.)
        self.assertEqual(summarize([dict(iou=0.)]+[dict(iou=1.)]*39)['worst5'],.5)

    def test_reference_confidence_and_unobservable_handheld(self):
        rng = np.random.default_rng(1)
        empty = rng.integers(0,255,(320,400,3),dtype=np.uint8)
        roi = np.zeros(empty.shape[:2],np.uint8)
        roi[110:210,140:260] = 255
        for handheld in (False,True):
            obj = np.roll(empty,4,axis=1) if handheld else empty.copy()
            obj[126:186,168:246] = 128
            m,c,meta = reference_mask(obj,empty,roi,handheld)
            self.assertGreater(m[130:180,180:240].mean(),200)
            self.assertFalse(m[(roi==0)|(c<=.5)].any())
            self.assertFalse(meta['independent_ground_truth'])
        with self.assertRaises(ValueError):
            reference_mask(empty*0,empty*0,roi,True)

    def test_frozen_tta_roundtrip_and_pair_cli(self):
        from transparent3d.table_pair import subtract
        from transparent3d.mask_features import CANONICAL
        with TemporaryDirectory() as folder:
            root = Path(folder)
            model = Transparent3DMaskNet(7,True,True)
            path = root/'transparent3d_legacy.pt'
            torch.save(dict(format=model.format_name,state_dict=model.state_dict(),pretrained_weights_used=False,
                            image_size=48,preprocessing=CANONICAL,geometric_schema='rgbd_reprojection_v1',
                            normal_supervision_available=False,frozen_tta_weight=.5),path)
            predictor = LearnedSegmenter(path,'cpu')
            image = np.zeros((80,100,3),np.uint8)
            write_image(root/'empty.png',image)
            image[24:54,30:75] = 200
            write_image(root/'item.png',image)
            subtract(root/'item.png',root/'empty.png',root/'result')
            self.assertTrue(cv2.imread(str(root/'result/mask.png'),0)[35,50])
            self.assertTrue((root/'result/confidence.png').is_file())
            with self.assertRaises(ValueError):
                subtract(root/'item.png',root/'empty.png',root/'bad',handheld=True)
            roi = np.full((80,100),255,np.uint8)
            mask,meta = predictor.segment(image,roi,geometric=np.zeros((7,80,100),'f'))
            self.assertEqual(mask.shape,roi.shape)
            self.assertEqual(meta['inference_fusion'],'frozen_multiscale_flip')
            self.assertNotIn('normal',predictor.auxiliary)

    def test_weighted_distance_field_downweights_unreliable_view(self):
        from transparent3d.contour_field import consensus
        from transparent3d.scene import View
        P = np.eye(4)
        P[2,3] = 1
        K = np.array([[100.,0,20],[0,100.,20],[0,0,1.]])
        mask = np.zeros((40,40),np.uint8)
        mask[10:30,10:30] = 1
        views = [View(str(i),None,mask if i<3 else 1-mask,P,{}) for i in range(4)]
        axes = [np.zeros(1,'f')]*3
        self.assertLess(consensus(axes,views,K,weights=[1,1,1,.01]).item(),0)
        with self.assertRaises(ValueError):
            consensus(axes,views,K,weights=[1,np.nan,1,1])

    def test_tab2_checkpoint_cache_and_reconstruction(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            model = Transparent3DMaskNet(7,True,True,True)
            with torch.no_grad():
                model.head.weight.zero_()
                model.head.bias.fill_(1.)
            state = dict(format=model.format_name,state_dict=model.state_dict(),pretrained_weights_used=False)
            path = root/'transparent3d_fixture.pt'
            torch.save(dict(**state,image_size=48,native_stage=state),path)
            predictor = LearnedSegmenter(path,'cpu')
            self.assertIsNotNone(predictor.native)
            records = []
            rng = np.random.default_rng(2)
            roi = np.zeros((72,96),np.uint8)
            roi[8:60,12:81] = 255
            for i in range(5):
                name = str(i)
                write_image(root/'color'/f'{i}.png',rng.integers(0,230,(72,96,3),dtype=np.uint8))
                write_image(root/'roi'/f'{i}.png',roi)
                records.append(dict(stem=name,pose_valid=True,pose_source='calibrated',
                                    geometry_holdout=i==4,T_cam_from_world=orbit_pose(i).tolist()))
            write_json(root/'frames.json',records)
            write_json(root/'intrinsics.json',dict(fx=110.,fy=110.,cx=48.,cy=36.,width=96,height=72))
            write_json(root/'workspace.json',dict(radius_m=.08,height_m=.14))
            config = load_config()
            with patch('cv2.grabCut',side_effect=AssertionError('automatic path')):
                report = predict_session(root,config,path)
                self.assertEqual(report['predicted'],5,report)
                with patch.object(LearnedSegmenter,'segment',side_effect=AssertionError('cache miss')):
                    scene = load_scene(root,config,checkpoint=path)
            self.assertEqual(len(scene.views),5)
            self.assertTrue(all(v.normal.shape==(3,72,96) and v.boundary.shape==(1,72,96) for v in scene.views))
            entry = read_json(root/'predictions.json')['0']
            self.assertEqual(entry['inference_fusion'],'native_two_stage_flip')
            with np.load(root/entry['auxiliary_path']) as aux:
                self.assertEqual(aux['instances'].shape,roi.shape)
            self.assertFalse((root/'labels.json').exists())
