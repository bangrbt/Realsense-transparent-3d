"""Coordinate fidelity, deployment scale and geometry observation boundaries."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transparent3d.geotrans_crop import crop_bounds,native_probability,prepare_features,infer_native_crop_adapter,predict_crop_pack
from transparent3d.geotrans_adapter import GeoTransAdapter,load_adapter,FORMAT,infer_adapter
from transparent3d.geotrans_surface import native_field,regularized_surface,quadric_surface
from transparent3d.scene import write_json
from transparent3d.geometry import orbit_pose


class NativeCropTests(unittest.TestCase):
    def test_revoked_annotation_adapter_cannot_load_even_with_research_opt_in(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/'adapter.pt'
            write_json(path.with_suffix('.pt.revoked.json'),dict(revoked=True,reason='owner says labels unreviewed'))
            with self.assertRaisesRegex(ValueError,'thu hồi'):
                load_adapter(path,'unused','cpu',allow_unvalidated=True)

    def test_scene_and_explicit_masknet_cannot_bypass_review_revocation(self):
        from transparent3d.segmentation import resolve_mask_checkpoint
        import hashlib
        with TemporaryDirectory() as folder:
            root=Path(folder);path=root/'scene.pt';path.write_bytes(b'preserved weights')
            write_json(path.with_suffix('.pt.revoked.json'),dict(revoked=True,reason='labels not reviewed'))
            write_json(root/'segmentation_model.json',dict(format='transparent3d-scene-mask-v1',
                checkpoint=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            with self.assertRaisesRegex(ValueError,'thu hồi'):
                resolve_mask_checkpoint(root,None,dict(use_scene_model=True))
            with self.assertRaisesRegex(ValueError,'thu hồi'):
                resolve_mask_checkpoint(root,path,{})
            self.assertIsNone(resolve_mask_checkpoint(root,None,dict(use_scene_model=False,backend='geotrans_sam2')))
    def test_cached_fpn_inference_activates_sam_device_before_decode(self):
        calls=[]
        base=SimpleNamespace(sam='sam',activate=lambda stage:calls.append(stage))
        def decode(sam,values,rgb,fpn,shape,training):
            self.assertEqual(calls,['segmenter'])
            self.assertEqual(values['_candidate_indices'],[2])
            self.assertEqual(shape,(384,384));self.assertFalse(training)
            return torch.ones(1,1,4,4),{}
        adapter=SimpleNamespace(cue_size=384,decode=decode)
        pack=dict(fpn=[torch.zeros(1)],input_boxes=torch.zeros(1,1,4),candidate=2,
            rgb=torch.zeros(1,3,4,4),bounds=[1,2,5,6],full_shape=(8,9))
        p=predict_crop_pack(base,adapter,pack,'cpu')
        self.assertGreater(p[3,2],.5);self.assertEqual(p[0,0],0)

    def test_native_crop_offset_and_no_background_fill(self):
        self.assertEqual(crop_bounds([10,20,30,60],(80,100),padding=.25),(5,10,35,70))
        z=torch.full((1,1,12,10),9.);z[:,:,4:8,3:7]=-9
        p=native_probability(z,[5,10,15,22],(30,40))
        self.assertEqual(p.shape,(30,40));self.assertEqual(p[:10].sum(),0)
        self.assertGreater(p[11,6],.99);self.assertLess(p[16,10],.01)
        self.assertEqual(p[:,15:].sum(),0)

    def test_box_validation_and_boundary_clipping(self):
        self.assertEqual(crop_bounds([-1,-2,20,25],(30,40)),(0,0,27,30))
        for box in ([0,0,0,4],[0,0,float('nan'),4],[0,0,1,1]):
            with self.assertRaises(ValueError):crop_bounds(box,(30,40))

    def test_test_images_and_labels_are_not_read_into_feature_cache(self):
        fake=SimpleNamespace(sam=nn.Linear(1,1),detector=nn.Linear(1,1),key='frozen',load=lambda:None)
        with TemporaryDirectory() as folder:
            root=Path(folder)
            write_json(root/'protocol.json',dict(rows=[dict(name='test',split='test',image='/missing',label='/missing')]))
            with patch('transparent3d.geotrans_crop.FoundationSegmenter',return_value=fake),patch('cv2.imread',side_effect=AssertionError('test read')):
                prepare_features(root,{'segmentation':{'foundation':{}}},'cpu')
            self.assertFalse((root/'features/test.pt').exists())

    def test_single_object_policy_is_explicit_and_multibody_preserved(self):
        adapter=SimpleNamespace(cue_size=384);base=SimpleNamespace(device='cpu')
        image=np.zeros((30,40,3),np.uint8);roi=np.full((30,40),255,np.uint8)
        instances=[dict(box_xyxy=[0,0,10,10],detector_score=.2),dict(box_xyxy=[20,0,30,10],detector_score=.8)]
        def encode(base,image,box,size):
            return dict(bounds=box,baseline_logits=torch.ones(10,10),candidate=1)
        def predict(base,adapter,pack,device):return native_probability(torch.ones(10,10),pack['bounds'],(30,40))
        with patch('transparent3d.geotrans_crop.encode_crop',side_effect=encode),patch('transparent3d.geotrans_crop.predict_crop_pack',side_effect=predict):
            both,_,_=infer_native_crop_adapter(base,adapter,image,roi,instances)
            one,_,info=infer_native_crop_adapter(base,adapter,image,roi,instances,single_object=True)
        self.assertGreater(both[5,5],.5);self.assertEqual(one[5,5],0);self.assertGreater(one[5,25],.5)
        self.assertEqual(info['trained_raster'],[384,384])

    def test_old_checkpoint_architecture_still_loads_with_same_weights(self):
        model=GeoTransAdapter()
        with TemporaryDirectory() as folder:
            path=Path(folder)/'old.pt'
            torch.save(dict(format=FORMAT,base_signature='a',trained_steps=1,contains_external_backbone_weights=False,
                architecture=dict(width=8,cue_size=256,abr_tile_size=128),state_dict=model.state_dict(),
                validation={'registered_for_inference':True},protocol={}),path)
            loaded,_=load_adapter(path,'a')
        self.assertFalse(loaded.boundary_active);self.assertEqual(loaded.max_logit_residual,2.)
        for k,v in model.state_dict().items():torch.testing.assert_close(loaded.state_dict()[k],v)

    def test_crop_adapter_cannot_silently_run_at_full_image_scale(self):
        with self.assertRaisesRegex(ValueError,'Native-crop'):
            infer_adapter(None,SimpleNamespace(input_mode='native_object_crop'),None,None)

    def test_surface_regularization_never_fills_missing_boundaries_or_reads_heldout(self):
        import open3d as o3d
        mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.array([[0,0,0],[.001,0,0],[.001,.001,0],[0,.001,0]])),
            o3d.utility.Vector3iVector(np.array([[0,1,2],[0,2,3]])))
        train=object();held=object();scene=SimpleNamespace(views=[train,held],K=np.eye(3))
        def score(candidate,donors,K,cancelled):
            self.assertEqual(donors,[train]);return .95
        with TemporaryDirectory() as folder,patch('transparent3d.geotrans_surface.geometry_view_split',return_value=([0],[1])),patch('transparent3d.geotrans_surface.score',side_effect=score):
            selected,info=regularized_surface(scene,mesh,SimpleNamespace(holdout_stride=5),Path(folder)/'polish')
        self.assertFalse(info['accepted']);self.assertIs(selected,mesh)
        for trial in info['trials']:
            self.assertFalse(trial['boundary_filling']);self.assertFalse(trial['connectivity_changed']);self.assertFalse(trial['heldout_masks_used'])

    def test_quadric_candidate_preserves_closed_surface_with_bounded_sampled_error(self):
        import open3d as o3d
        mesh=o3d.geometry.TriangleMesh.create_sphere(radius=.01,resolution=10)
        train=object();held=object();scene=SimpleNamespace(views=[train,held],K=np.eye(3))
        def score(candidate,donors,K,cancelled):
            self.assertEqual(donors,[train]);return .95
        with TemporaryDirectory() as folder,patch('transparent3d.geotrans_surface.geometry_view_split',return_value=([0],[1])),patch('transparent3d.geotrans_surface.score',side_effect=score):
            selected,info=quadric_surface(scene,mesh,SimpleNamespace(holdout_stride=5),Path(folder)/'quadric')
        self.assertTrue(info['accepted']);self.assertTrue(selected.is_watertight());self.assertFalse(selected.is_self_intersecting())
        self.assertLess(len(selected.triangles),len(mesh.triangles))
        self.assertLessEqual(info['maximum_symmetric_sampled_surface_distance_world_units'],.0005)
        self.assertFalse(info['reference_used']);self.assertFalse(info['distance_is_exact_Hausdorff'])

    def test_native_field_large_projection_and_unknown_abstention(self):
        K=np.array([[40.,0,32.],[0,40.,32.],[0,0,1.]])
        yy,xx=np.indices((64,64));mask=np.uint8((xx-32)**2+(yy-32)**2<14**2)
        views=[SimpleNamespace(mask=mask,pose=np.eye(4),valid_mask=None) for _ in range(8)]
        axes=[np.linspace(-.6,.6,101),np.linspace(-.6,.6,101),np.linspace(.9,1.1,5)]
        field,count=native_field(axes,views,K)
        self.assertLess(field[50,50,2],0);self.assertGreater(field[5,50,2],0)
        self.assertEqual(int(count[50,50,2]),8)
        for v in views[:4]:v.valid_mask=np.zeros_like(mask)
        field,count=native_field(axes,views,K)
        self.assertTrue(np.isnan(field).all());self.assertEqual(int(count[50,50,2]),4)

    def test_native_sector_consensus_resists_one_correlated_bad_direction(self):
        K=np.array([[90.,0,32.],[0,90.,32.],[0,0,1.]])
        yy,xx=np.indices((64,64));center=np.array([0.,0.,.1]);radius=.04;views=[]
        camera_rays=np.stack(((xx-32)/90.,(yy-32)/90.,np.ones_like(xx)),-1)
        for i,angle in enumerate(np.linspace(0,2*np.pi,16,endpoint=False)):
            pose=orbit_pose(angle,radius=.4,elevation=.35,target_z=.1)
            directions=camera_rays@pose[:3,:3];origin=-pose[:3,:3].T@pose[:3,3]
            oc=origin-center;a=(directions*directions).sum(-1);b=(directions*oc).sum(-1)
            mask=np.uint8((b*b-a*(oc@oc-radius**2)>=0)&(b<0))
            if i in (0,1):mask=np.roll(mask,12,axis=1)
            views.append(SimpleNamespace(mask=mask,pose=pose,valid_mask=None))
        axes=[np.linspace(-.07,.07,11),np.linspace(-.07,.07,11),np.linspace(.03,.17,11)]
        field,_=native_field(axes,views,K,mode='sector_agreement')
        self.assertLess(field[5,5,5],0)
        self.assertGreater(field[0,5,5],0)


if __name__=='__main__':unittest.main()
