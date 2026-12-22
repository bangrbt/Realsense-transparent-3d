import copy
import tempfile
import unittest
from pathlib import Path
import zipfile
from unittest.mock import patch
import numpy as np
import cv2
import torch
from transparent3d.multi_id_data import IDS,EXPECTED,SCHEMA,sample,validate,Cohort,ingest
from transparent3d.scene import write_json
from transparent3d.train_multi_id import train,aggregate_validation,crop_window
from transparent3d.real_masks import proposal,inputs


class MultiIdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();root=Path(cls.temp.name);cls.root=root
        try:
            ok=cv2.imwrite(str(root/'codec.exr'),np.ones((32,48),'f'))
            if not ok:raise RuntimeError('EXR unavailable')
        except (cv2.error,RuntimeError):
            cls.temp.cleanup();raise unittest.SkipTest('OpenCV EXR codec unavailable')
        rng=np.random.default_rng(23);rows={};split={k:[] for k in IDS}
        def make(oid,role,group,kind,index,seq=None):
            folder=root/oid/(seq or 'views');folder.mkdir(parents=True,exist_ok=True)
            rgb=folder/f'{index:06d}_L.png';mask=folder/f'{index:06d}_mask.png'
            depth=folder/(f'{index:06d}_Dt.exr' if kind=='KeyPose' else f'{index:06d}_raw.png')
            image=rng.integers(0,255,(32,48,3),'uint8')
            target=np.zeros((32,48),'uint8');target[10:25,15:28]=255
            cv2.imwrite(str(rgb),image);cv2.imwrite(str(mask),target)
            cv2.imwrite(str(depth),np.ones((32,48),'f') if kind=='KeyPose' else np.ones((32,48),'uint16')*500)
            key=str(len(rows))
            ids=[oid] if kind!='KeyPose' else ['KeyPose/'+oid]
            rows[key]=sample(ids,role,group,rgb,mask,depth,kind);split[role].append(key)
        for role,ids in IDS.items():
            for oid in ids:
                for i,seq in enumerate(sorted(EXPECTED)):make(oid,role,'KeyPose/'+oid,'KeyPose',i,seq)
        for name,role,count,oid in [('scene1','train',20,'TransCG/0'),('scene3','train',20,'TransCG/59'),
            ('scene4','train',30,'TransCG/58'),('scene2','val',20,'TransCG/4'),
            ('own','train',50,'D455/confirmed_bottle_20261202')]:
            for i in range(count):make(oid,role,'D455/confirmed_bottle_20261202' if name=='own' else 'TransCG/'+name,
                                       'D455' if name=='own' else 'TransCG',i)
        cls.spec=dict(format=SCHEMA,ready=True,required_ids=IDS,samples=rows,split=split,
            validation_groups=['TransCG/scene2','KeyPose/cup_1','KeyPose/mug_4'])
        cls.manifest=root/'manifest.json';write_json(cls.manifest,cls.spec)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_complete_lazy_cohort_and_blind_target_guard(self):
        validate(self.spec)
        ds=Cohort(self.manifest,'train')
        image,target=ds[0]
        self.assertEqual(target.shape,image.shape[:2])
        self.assertFalse(inputs(image)[4:].any())
        with self.assertRaises(ValueError):Cohort(self.manifest,'blind')

    def test_cross_split_duplicates_opaque_depth_and_hash_change(self):
        key=self.spec['split']['val'][0]
        bad=copy.deepcopy(self.spec);bad['samples'][key]['object_ids']=['KeyPose/bottle_1']
        with self.assertRaises(ValueError):validate(bad)
        bad=copy.deepcopy(self.spec);first=bad['split']['train'][0]
        bad['samples'][key]['hashes']['rgb']=bad['samples'][first]['hashes']['rgb']
        with self.assertRaises(ValueError):validate(bad)
        bad=copy.deepcopy(self.spec);bad['samples'][first]['paths']['depth']=bad['samples'][first]['paths']['depth'].replace('_Dt','_Do')
        with self.assertRaises(ValueError):validate(bad)
        bad=copy.deepcopy(self.spec);bad['samples'][first]['hashes']['mask']='0'*64
        path=self.root/'changed.json';write_json(path,bad)
        with self.assertRaises(ValueError):Cohort(path,'train')[0]

    def test_partial_manifest_cannot_train_or_create_outputs(self):
        bad=copy.deepcopy(self.spec);bad['ready']=False
        path=self.root/'partial.json';write_json(path,bad)
        out=self.root/'must_not_exist'
        with self.assertRaises(ValueError):train(path,out,steps=1,device='cpu')
        self.assertFalse(out.exists())

    def test_archive_allowlist_and_duplicate_members(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);archive=root/'data.zip'
            row=self.spec['samples'][self.spec['split']['train'][0]]
            with zipfile.ZipFile(archive,'w') as z:
                for key in ('rgb','depth','mask'):
                    p=Path(row['paths'][key]);z.write(p,'keypose/data/bottle_1/texture_0_pose_0/'+p.name)
                for suffix in ('000000_Do.exr','000000_L.pbtxt','weights.pt','shape.obj'):
                    z.writestr('keypose/data/bottle_1/texture_0_pose_0/'+suffix,b'not imported')
            result=ingest(root/'ingested',archives=[archive])
            self.assertEqual(result['kept'],3)
            self.assertFalse(list((root/'ingested').rglob('*_Do.exr')))
            self.assertFalse(list((root/'ingested').rglob('*.pt')))
            with zipfile.ZipFile(root/'unsafe.zip','w') as z:z.writestr('../escape.png',b'bad')
            with self.assertRaises(ValueError):ingest(root/'unsafe',archives=[root/'unsafe.zip'])

    def test_equal_group_validation_ignores_frame_count(self):
        def rows(score,n):return [dict(iou=score,bf2=score,bf4=score)]*n
        d=aggregate_validation(dict(scene2=rows(.1,100),cup1=rows(.9,2),mug4=rows(.5,1)),['scene2','cup1','mug4'])
        self.assertAlmostEqual(d['equal_group_score'],.5)

    def test_native_window_preprocessing_has_no_target_dependency(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.a=torch.nn.Parameter(torch.tensor(0.))
                self.coarse_window=512;self.tta_mode='none';self.calls=0
            def forward(self,x):
                if x[:,4:].any():raise AssertionError('Physical cues leaked')
                self.calls+=1
                normal=torch.zeros((len(x),3,*x.shape[-2:]));normal[:,2]=1
                return dict(mask=x[:,:1]*0,boundary=x[:,:1]*0,normal=normal)
        net=Model();image=np.zeros((720,1280,3),'uint8')
        roi=np.ones((720,1280),'uint8')
        p=proposal(net,image,roi,192)
        self.assertEqual(p.shape,roi.shape);self.assertGreater(net.calls,1)
        self.assertGreaterEqual(38*192/512,14)
        im,m=crop_window(image,roi,np.random.default_rng(2),512)
        self.assertEqual(im.shape[:2],(512,512));self.assertEqual(m.shape,im.shape[:2])

    def test_fixture_training_backward_and_checkpoint_compatibility(self):
        from transparent3d.segmentation import LearnedSegmenter
        from transparent3d.real_protocol import ORIGINAL,BASE
        from transparent3d.multi_id_data import sha
        def fixture_sha(path):
            if Path(path)==ORIGINAL:return '697316946b45f40a41f32b2eecd800b8621189e2c29acde488c6c6dd7e92a19c'
            if Path(path)==BASE/'data/split.json':return 'a'*64
            return sha(path)
        image=np.zeros((192,192,3),'uint8');mask=np.zeros((192,192),'uint8');mask[40:160,70:130]=1
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'fixture_training'
            with patch('transparent3d.train_multi_id.sessions',return_value=[[None]]), \
                 patch('transparent3d.train_multi_id.sensor',return_value={'image':image}), \
                 patch('transparent3d.train_multi_id.targets',return_value={'truth':mask}), \
                 patch('transparent3d.train_multi_id.sha',side_effect=fixture_sha), \
                 patch('transparent3d.train_multi_id.validation',return_value={'equal_group_score':.3}):
                train(self.manifest,out,steps=1,device='cpu')
            net=LearnedSegmenter(out/'transparent3d_multi_id.pt','cpu')
            self.assertEqual(net.model.coarse_window,512)
            self.assertEqual(net.tta_mode,'hflip')
            self.assertEqual(net.geometric_schema,'rgb_only_v1')
            self.assertTrue(all(torch.isfinite(v).all() for v in net.model.state_dict().values()))

    def test_handoff_ready_and_execute_stage_order_without_real_training(self):
        from transparent3d.pipeline_handoff import preflight
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            dependencies=root/'local_dependencies'
            for name in ('data/split.json','default.pt','frames.json','intrinsics.json','workspace.json','reference.ply'):
                path=dependencies/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'fixture-only')
            row=self.spec['samples'][self.spec['split']['train'][0]]
            with patch('transparent3d.pipeline_handoff.available',return_value=100*2**30), \
                 patch('transparent3d.pipeline_handoff.prepare',return_value=copy.deepcopy(self.spec)), \
                 patch('transparent3d.real_protocol.BASE',dependencies), \
                 patch('transparent3d.real_protocol.ORIGINAL',dependencies/'default.pt'), \
                 patch('transparent3d.real_protocol.CAN',dependencies), \
                 patch('transparent3d.real_protocol.files',return_value=[('fixture',Path(row['paths']['rgb']),Path(row['paths']['mask']))]):
                self.assertTrue(preflight(self.root,root/'ready_only')['ready'])
                self.assertFalse((root/'ready_only').exists())
                order=[]
                with patch('transparent3d.train_multi_id.train',side_effect=lambda *a,**k:order.append('train')), \
                     patch('transparent3d.eval_multi_id.infer',side_effect=lambda *a,**k:order.append('infer')), \
                     patch('transparent3d.downstream_multi_id.fit',side_effect=lambda *a,**k:order.append('fit3d')), \
                     patch('transparent3d.eval_multi_id.score',side_effect=lambda *a,**k:order.append('score2d')), \
                     patch('transparent3d.downstream_multi_id.score',side_effect=lambda *a,**k:order.append('score3d')):
                    preflight(self.root,root/'execute',execute=True,steps=1,device='cpu')
                self.assertEqual(order,['train','infer','fit3d','score2d','score3d'])
