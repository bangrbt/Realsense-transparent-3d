import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import cv2
import numpy as np
import torch
from transparent3d.material_features import rgbd_residual,material_feature_maps
from transparent3d.geometric_features import homography_residual
from transparent3d.material_training import check_split_sources,negative_crop,clutter_example,hard_negative_loss


class MaterialPipelineTests(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(19);image=rng.integers(15,240,(96,128,3),dtype=np.uint8)
        K=np.array([[100.,0,64],[0,100.,48],[0,0,1.]])
        pose=np.diag([1.,-1.,-1.,1.]);pose[2,3]=.8
        other=pose.copy();other[0,3]=.03
        donor=cv2.warpAffine(image,np.array([[1.,0,6.],[0,1,0.]]),(128,96))
        depth=np.full((96,128),.5,np.float32)
        return image,depth,K,pose,dict(image=donor,depth_m=depth.copy(),pose=other,K=K)

    def test_measured_depth_explains_opaque_parallax_that_table_warp_cannot(self):
        image,depth,K,pose,other=self.fixture()
        residual,confidence=rgbd_residual(image,depth,K,pose,[other])
        table,_=homography_residual(image,K,pose,[other])
        region=np.s_[15:80,15:105]
        self.assertLess(float(residual[region].mean()),.02)
        self.assertGreater(float(table[region].mean()),float(residual[region].mean())+.15)
        self.assertGreater(float(confidence[region].mean()),.1)

    def test_occluded_points_are_unknown_not_transparency_labels(self):
        image,depth,K,pose,other=self.fixture();other['depth_m'][:]=.2
        residual,confidence=rgbd_residual(image,depth,K,pose,[other])
        self.assertFalse(confidence.any());self.assertFalse(residual.any())

    def test_missing_depth_drops_geometry_without_fake_holes(self):
        image,_,K,pose,_=self.fixture()
        features,maps=material_feature_maps(image,None,K,pose)
        self.assertFalse(features[4:].any());self.assertFalse(maps['confidence'].any())
        self.assertTrue(np.isfinite(features).all());self.assertEqual(features.shape,(7,96,128))

    def test_scene_and_object_split_blocks_leakage_before_loading_pixels(self):
        with TemporaryDirectory() as tmp:
            roots=[]
            for i,part in enumerate(['train','train','test']):
                root=Path(tmp)/str(i);folder=root/'transcg'/f'scene{i}';folder.mkdir(parents=True)
                (folder/'metadata.json').write_text(json.dumps(dict(split=part,model_list=[i])))
                roots.append(root)
            result=check_split_sources([roots[0]],[roots[1]],[roots[2]])
            self.assertEqual(result['object_ids']['test'],[2])
            with self.assertRaises(ValueError):check_split_sources([roots[2]],[roots[1]],[roots[0]])
            with self.assertRaises(ValueError):check_split_sources([roots[0]],[roots[0]],[roots[2]])

    def test_negative_crop_never_contains_positive_supervision(self):
        rng=np.random.default_rng(3);image=rng.integers(0,255,(120,160,3),dtype=np.uint8)
        mask=np.zeros((120,160),np.uint8);mask[45:75,65:95]=255
        row=dict(image=image,mask=mask,geometric=np.zeros((7,120,160),np.float32))
        patch=negative_crop(row,rng)
        self.assertIsNotNone(patch);self.assertFalse(patch['mask'].any())
        self.assertTrue(mask[50,70]);self.assertGreater(float(patch['image'].std()),15)

    def test_hard_negative_loss_penalizes_opaque_false_positives_and_handles_no_background(self):
        logits=torch.full((1,1,8,8),3.,requires_grad=True)
        target=dict(mask=torch.zeros_like(logits),mask_valid=torch.ones_like(logits))
        loss=hard_negative_loss(logits,target);loss.backward()
        self.assertGreater(float(loss),2.);self.assertTrue(torch.isfinite(logits.grad).all());self.assertGreater(float(logits.grad.sum()),0)
        target['mask'][:]=1
        self.assertEqual(float(hard_negative_loss(logits,target)),0.)

    def test_procedural_clutter_is_reproducible_and_has_no_invented_normals(self):
        a=clutter_example(2,64);b=clutter_example(2,64)
        np.testing.assert_array_equal(a['mask'],b['mask']);np.testing.assert_array_equal(a['image'],b['image'])
        self.assertFalse(a['normal_valid'].any());self.assertTrue(np.isfinite(a['geometric']).all())

    def test_incomplete_camera_arc_requires_explicit_diagnostic_mode(self):
        from transparent3d.geometry import orbit_pose
        from transparent3d.quality import reconstruction_preflight
        poses=[orbit_pose(a) for a in np.linspace(-1.2,1.2,20)]
        with self.assertRaisesRegex(ValueError,'Thiếu góc nhìn'):reconstruction_preflight(poses)
        diagnostic=reconstruction_preflight(poses,allow_incomplete=True)
        self.assertEqual(diagnostic['mode'],'partial_coverage_diagnostic')
        self.assertFalse(diagnostic['minimum_azimuth_coverage_passed'])
        good=reconstruction_preflight([orbit_pose(a) for a in np.linspace(0,2*np.pi,12,endpoint=False)])
        self.assertTrue(good['minimum_azimuth_coverage_passed'])

    def test_geometry_only_data_cannot_silently_become_rgb_input(self):
        from tests.test_annotations import annotation_fixture
        from transparent3d.scene import read_json,write_json,load_scene
        from transparent3d.annotations import AnnotationSession
        from transparent3d.config import load_config
        with TemporaryDirectory() as tmp:
            root=Path(tmp);annotation_fixture(root);intr=read_json(root/'intrinsics.json');intr['rgb_available']=False
            write_json(root/'intrinsics.json',intr)
            config=load_config();config['segmentation']['automatic_checkpoint']=None
            with self.assertRaisesRegex(ValueError,'RGB'):AnnotationSession(root,config)
            with self.assertRaisesRegex(ValueError,'RGB'):load_scene(root,config)

    def test_saved_pose_constraints_require_exact_matching_frames(self):
        from tests.test_annotations import annotation_fixture
        from transparent3d.scene import read_json,write_json,load_scene
        from transparent3d.config import load_config
        with TemporaryDirectory() as tmp:
            root=Path(tmp);records=annotation_fixture(root)
            folder=root/'processing/pose_refinement';folder.mkdir(parents=True)
            (folder/'refined_frames.json').write_bytes((root/'frames.json').read_bytes())
            write_json(folder/'report.json',dict(accepted=True,support_plane_constraints={'locked':True}))
            config=load_config();config['segmentation']['automatic_checkpoint']=None
            self.assertTrue(load_scene(root,config).pose_refinement['accepted'])
            records[0]['frame_number']=123;write_json(root/'frames.json',records)
            self.assertFalse(load_scene(root,config).pose_refinement)

    def test_prepared_automatic_masks_keep_auxiliary_maps_and_reject_mutation(self):
        import hashlib
        from tests.test_annotations import annotation_fixture
        from transparent3d.scene import load_scene
        from transparent3d.config import load_config
        with TemporaryDirectory() as tmp:
            root=Path(tmp);records=annotation_fixture(root);folder=root/'predictions';folder.mkdir()
            metadata={}
            for record in records:
                name=record['stem'];mask=np.zeros((120,160),np.uint8);mask[42:83,66:94]=255
                cv2.imwrite(str(folder/f'{name}.png'),mask)
                normal=np.zeros((3,120,160),np.float32);normal[2]=1
                aux=folder/f'{name}.npz';np.savez_compressed(aux,normal=normal,boundary=np.zeros((1,120,160),np.float32),confidence=np.ones((120,160),np.float32))
                metadata[name]=dict(source='automatic_prediction',method='own_Transparent3DMaskNet',human_reviewed=False,
                    mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),auxiliary_path=str(aux.relative_to(root)),
                    auxiliary_sha256=hashlib.sha256(aux.read_bytes()).hexdigest())
            config=load_config();scene=load_scene(root,config,masks_dir=folder,mask_metadata=metadata)
            self.assertEqual(len(scene.views),3)
            for view in scene.views:
                self.assertEqual(view.provenance['source'],'automatic_prediction');self.assertFalse(view.provenance['human_reviewed'])
                np.testing.assert_array_equal(view.normal[2],1);np.testing.assert_array_equal(view.feature_confidence,1)
            path=folder/'0.png';changed=cv2.imread(str(path),0);changed[10,10]=255;cv2.imwrite(str(path),changed)
            with self.assertRaisesRegex(ValueError,'không khớp metadata'):load_scene(root,config,masks_dir=folder,mask_metadata=metadata)
            with self.assertRaisesRegex(ValueError,'thư mục mask'):load_scene(root,config,mask_metadata=metadata)


if __name__=='__main__':unittest.main()
