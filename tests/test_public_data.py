"""Public data are not pretrained models or silently promoted predictions."""
import io
import re
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import cv2
import numpy as np
import open3d as o3d
from transparent3d.public_data import HTTPRangeFile,extract_members
from transparent3d.training import build_training_dataset,SegmentationData
from transparent3d.dataset_import import import_transcg
from transparent3d.scene import read_json,write_json,load_scene
from transparent3d.config import load_config
from transparent3d.geometry import orbit_pose


class PublicDataTests(unittest.TestCase):
    def test_prefetch_keeps_cursor_and_checks_budget_before_parallel_requests(self):
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,'w') as archive:
            archive.writestr('data/rgb.png',b'rgb'*500)
            archive.writestr('data/depth.png',b'depth'*500)
            archive.writestr('unselected.bin',b'x'*20000)
        data=buffer.getvalue();requests=[]
        class Response(io.BytesIO):status=206
        def fetch(request,timeout):
            start,end=map(int,re.findall(r'\d+',request.get_header('Range')))
            requests.append((start,end));r=Response(data[start:end+1])
            r.headers={'Content-Range':f'bytes {start}-{end}/{len(data)}'};return r
        with TemporaryDirectory() as folder,patch('urllib.request.urlopen',side_effect=fetch):
            reader=HTTPRangeFile('https://data.example/d.zip',budget=100000,block_size=256)
            with zipfile.ZipFile(reader) as archive:
                reader.budget=reader.transferred+1;count=len(requests)
                with self.assertRaises(ValueError):reader.prefetch_members(archive,['data/rgb.png'],folder)
                self.assertEqual(len(requests),count)
                reader.budget=100000;position=reader.tell()
                reader.prefetch_members(archive,['data/rgb.png','data/depth.png'],folder,workers=3)
                self.assertEqual(reader.tell(),position);count=len(requests)
                extract_members(archive,['data/rgb.png','data/depth.png'],folder)
                self.assertEqual(len(requests),count)
                self.assertEqual((Path(folder)/'data/depth.png').read_bytes(),b'depth'*500)

    def test_http_zip_reads_only_ranges_and_enforces_transfer_budget(self):
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,'w') as archive:
            archive.writestr('data/mask.png',b'small-data');archive.writestr('large.bin',b'x'*8192)
        data=buffer.getvalue();requests=[]
        class Response(io.BytesIO):
            status=206
        def fetch(request,timeout):
            start,end=map(int,re.findall(r'\d+',request.get_header('Range')))
            requests.append((start,end));response=Response(data[start:end+1])
            response.headers={'Content-Range':f'bytes {start}-{end}/{len(data)}'};return response
        with patch('urllib.request.urlopen',side_effect=fetch):
            reader=HTTPRangeFile('https://data.example/d.zip',budget=2048,block_size=256)
            with zipfile.ZipFile(reader) as archive:
                self.assertEqual(archive.read('data/mask.png'),b'small-data')
            self.assertLess(reader.transferred,len(data));self.assertTrue(requests)
            with self.assertRaises(ValueError):reader._fetch(0,2048)
        class WholeResponse(io.BytesIO):
            status=200;headers={}
            def read(self,*args):raise AssertionError('Must reject BEFORE reading full archive')
        with patch('urllib.request.urlopen',return_value=WholeResponse(data)):
            with self.assertRaises(ValueError):HTTPRangeFile('https://data.example/d.zip')

    def test_extract_rejects_traversal_checkpoints_and_changed_existing_data(self):
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,'w') as archive:
            for name in ['../escape.png','model.pt','data/mask.png']:archive.writestr(name,b'pixels')
        with TemporaryDirectory() as folder,zipfile.ZipFile(buffer) as archive:
            for name in ['../escape.png','model.pt']:
                with self.assertRaises(ValueError):extract_members(archive,[name],folder)
            report=extract_members(archive,['data/mask.png'],folder)
            self.assertEqual(report,extract_members(archive,['data/mask.png'],folder))
            (Path(folder)/'data/mask.png').write_bytes(b'changed')
            with self.assertRaises(ValueError):extract_members(archive,['data/mask.png'],folder)

    def make_labels(self,root,name,partition,obj,color):
        scene=root/name;(scene/'color').mkdir(parents=True);(scene/'labels').mkdir()
        cv2.imwrite(str(scene/'color/0.png'),np.full((40,40,3),color,np.uint8))
        mask=np.zeros((40,40),np.uint8);mask[10:30,10:30]=255
        cv2.imwrite(str(scene/'labels/0.png'),mask)
        write_json(scene/'labels.json',{'0':{'source':'dataset_ground_truth','dataset_id':'transcg',
            'official_partition':partition,'official_annotation':True,'human_reviewed':False,'path':'labels/0.png'}})
        write_json(scene/'dataset_provenance.json',{'dataset_id':'transcg','official_partition':partition,'object_ids':[obj]})
        return scene

    def test_publisher_ground_truth_keeps_its_origin_and_blocks_test_training(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);a=self.make_labels(root,'a','train',1,90);b=self.make_labels(root,'b','test',2,130)
            build_training_dataset([a],[b],root/'dataset')
            labels=read_json(root/'dataset/labels.json');annotation=labels['train_00_0']
            self.assertEqual(annotation['source'],'dataset_ground_truth');self.assertFalse(annotation['human_reviewed'])
            x,y=SegmentationData(32,directory=root/'dataset',names=['train_00_0'],partition='train')[0]
            self.assertEqual(x.shape,(5,32,32));self.assertGreater(float(y.sum()),0)
            with self.assertRaises(ValueError):build_training_dataset([b],[a],root/'leaked')
            with self.assertRaises(ValueError):SegmentationData(32,directory=b,partition='train')
            p=read_json(b/'dataset_provenance.json');p['object_ids']=[1];write_json(b/'dataset_provenance.json',p)
            with self.assertRaises(ValueError):build_training_dataset([a],[b],root/'same_object')

    def test_transcg_import_preserves_metric_pose_and_raw_depth_separately_from_gt(self):
        from tests.test_scan_pipeline import floor_image
        with TemporaryDirectory() as folder:
            root=Path(folder);source=root/'source';scene=source/'scene6';scene.mkdir(parents=True)
            (source/'camera_intrinsics').mkdir();(source/'models').mkdir()
            K=np.array([[180.,0,80],[0,180.,60],[0,0,1.]])
            np.save(source/'camera_intrinsics/1-camIntrinsics-D435.npy',K)
            write_json(scene/'metadata.json',{'model_list':[1,2,3],'split':'train'})
            poses=[]
            for index,angle in enumerate([0.,.3,.6]):
                pose=orbit_pose(angle,.6,.6,.05);poses.append(pose);view=scene/str(index);(view/'corrected_pose').mkdir(parents=True)
                image,depth=floor_image(pose,K,(120,160));mask=np.zeros((120,160),np.uint8);mask[52:68,65:95]=255
                for name,pixels in [('rgb1.png',image),('depth1.png',np.uint16(depth*1000)),
                                    ('depth1-gt.png',np.uint16(depth*800)),('depth1-gt-mask.png',mask)]:cv2.imwrite(str(view/name),pixels)
                for obj in [1,2,3]:
                    world=np.eye(4);world[0,3]=(obj-2)*.06;np.save(view/f'corrected_pose/{obj}.npy',pose@world)
            for obj in [1,2,3]:o3d.io.write_triangle_mesh(str(source/f'models/{obj}-box.ply'),o3d.geometry.TriangleMesh.create_box(.02,.02,.1))
            output=root/'imported';report=import_transcg(source,6,output)
            self.assertEqual(report['frames'],3)
            frames=read_json(output/'frames.json');first=np.array(frames[0]['T_cam_from_world'])
            for index,frame in enumerate(frames):
                relative=np.array(frame['T_cam_from_world'])@np.linalg.inv(first)
                np.testing.assert_allclose(relative,poses[index]@np.linalg.inv(poses[0]),atol=1e-6)
            raw=cv2.imread(str(output/'depth_raw/0000.png'),-1)*.001;gt=np.load(output/'ground_truth_depth_m/0000.npy')
            self.assertGreater(float(np.mean(raw-gt)),.05)
            self.assertFalse(read_json(output/'labels.json')['0000']['human_reviewed'])
            # Only explicit calibrated publisher masks may be partial. Raw depth
            # remains the sensor measurement even when GT depth is present.
            for frame in frames:
                path=output/'labels'/f'{frame["stem"]}.png';mask=cv2.imread(str(path),0);mask[0,80]=255;cv2.imwrite(str(path),mask)
            cfg=load_config();cfg['reconstruction']['depth_weight']=.05
            loaded=load_scene(output,cfg,masks_dir=output/'labels')
            self.assertTrue(all(v.provenance.get('partial_image_silhouette') for v in loaded.views))
            np.testing.assert_allclose(loaded.views[0].depth_m,raw,atol=1e-6)
            # An explicitly calibrated partial camera also observes a partial
            # AUTOMATIC silhouette; the permission does not depend on GT input.
            from types import SimpleNamespace
            from unittest.mock import Mock
            stub=output/'transparent3d_stub.pt';stub.write_bytes(b'unit-test-only')
            fake=SimpleNamespace(model=SimpleNamespace(input_channels=5),auxiliary={},
                segment=Mock(return_value=(mask,{'method':'own_test_predictor'})))
            with patch('transparent3d.scene.LearnedSegmenter',return_value=fake):
                inferred=load_scene(output,cfg,checkpoint=stub)
            self.assertTrue(all(v.provenance.get('partial_image_silhouette') for v in inferred.views))
            for frame in frames:frame['allow_partial_silhouette']=False
            write_json(output/'frames.json',frames)
            with self.assertRaises(ValueError):load_scene(output,cfg,masks_dir=output/'labels')
            with self.assertRaises(ValueError):import_transcg(source,6,output)
            # Changing scoring masks cannot alter the support plane, camera
            # transforms, or which camera views are admitted by the importer.
            for path in scene.glob('*/depth1-gt-mask.png'):
                cv2.imwrite(str(path),np.full((120,160),255,np.uint8))
            second=root/'imported_changed_gt';again=import_transcg(source,6,second)
            self.assertIn('publisher masks not used',again['support_plane_source'])
            reread=read_json(second/'frames.json')
            self.assertEqual([r['stem'] for r in reread],[r['stem'] for r in frames])
            for a,b in zip(frames,reread):np.testing.assert_allclose(a['T_cam_from_world'],b['T_cam_from_world'])
