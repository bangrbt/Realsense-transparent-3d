"""Automatic target masks must use RGB-D evidence, not manual labels or CAD."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import torch
from transparent3d.automatic_rgbd import build_selector,project_voxels,refine_rgb,depth_cue
from transparent3d.depth_processing import filter_depth
from transparent3d.camera import RealSenseCamera
from transparent3d.benchmark import create_case,shape_bank
from transparent3d.scene import read_json,intrinsics_matrix,load_scene,write_json
from transparent3d.config import load_config
from transparent3d.annotations import predict_session
from transparent3d.tetrahedra import Tetrahedra
from transparent3d.reconstruction import support_field,ceiling_field
from transparent3d.rim_constraints import fit_circle


class AutomaticRGBDTests(unittest.TestCase):
    def test_depth_filter_rejects_spikes_preserves_holes_and_surface_steps(self):
        z=np.full((50,60),.6,np.float32);z[:,30:]=.9;z[15:20,12:17]=0;z[35,20]=1.7;z[0,0]=np.nan
        original=z.copy();result=filter_depth(z)
        np.testing.assert_array_equal(z,original)
        self.assertEqual(result.depth_m[35,20],0);self.assertFalse(result.raw_missing[35,20])
        self.assertTrue(result.raw_missing[17,14]);self.assertEqual(result.depth_m[17,14],0)
        self.assertAlmostEqual(float(result.depth_m[20,29]),.6,places=6)
        self.assertAlmostEqual(float(result.depth_m[20,30]),.9,places=6)
        self.assertTrue(np.isfinite(result.depth_m).all());self.assertEqual(result.report['missing_pixels_filled'],0)

    def test_voxel_projection_matches_opencv_with_distortion(self):
        rng=np.random.default_rng(17);points=rng.uniform(-.1,.1,(100,3)).astype(np.float32)
        pose=np.eye(4,dtype=np.float32);pose[:3,3]=[.02,.01,.6]
        K=np.array([[600.,0,320],[0,610.,240],[0,0,1.]],np.float32);D=np.array([-.05,.06,.001,-.001,-.02],np.float32)
        expected=cv2.projectPoints(points,np.zeros(3),pose[:3,3],K,D)[0][:,0]
        actual,z=project_voxels(*(torch.tensor(x) for x in [points,pose,K,D]))
        np.testing.assert_allclose(actual,expected,atol=5e-5);self.assertTrue((z>0).all())

    def test_automatic_graphcut_keeps_two_objects_and_a_hole(self):
        image=np.full((180,240,3),100,np.uint8);truth=np.zeros((180,240),np.uint8)
        cv2.circle(truth,(65,90),35,255,-1);cv2.circle(truth,(65,90),16,0,-1);truth[55:130,150:195]=255
        image[truth>0]=[180,200,230];proposal=cv2.dilate(truth,np.ones((5,5),np.uint8))
        mask,report=refine_rgb(image,proposal,np.full(truth.shape,255,np.uint8),{'rgb_refinement':'grabcut'})
        self.assertTrue(report['accepted']);self.assertEqual(mask[90,65],0)
        self.assertEqual(cv2.connectedComponents(mask)[0]-1,2)
        self.assertGreater(np.count_nonzero((mask>0)&(truth>0))/np.count_nonzero((mask>0)|(truth>0)),.95)

    def source(self,root):
        path=create_case(root,shape_bank()['multiple'],views=12,depth_mode='surface')
        cfg=load_config();cfg['segmentation'].update(automatic_rgbd=True,selection_resolution=40,use_scene_model=False,rgb_refinement='grabcut',automatic_checkpoint=None)
        intr=read_json(path/'intrinsics.json');records=read_json(path/'frames.json')
        return path,cfg,intr,records

    def test_selector_never_reads_labels_or_cad_and_holdout_cannot_change_proposal(self):
        with TemporaryDirectory() as folder:
            p,cfg,intr,records=self.source(Path(folder)/'input');original_imread=cv2.imread
            def safe_read(path,*args,**kwargs):
                self.assertNotIn('ground_truth',str(path));self.assertNotIn('/labels/',str(path))
                return original_imread(path,*args,**kwargs)
            with patch('cv2.imread',side_effect=safe_read):
                before=build_selector(p,records,intrinsics_matrix(intr),intr,read_json(p/'workspace.json'),cfg)
            self.assertEqual(len(before.objects),2)
            self.assertFalse(before.report['manual_labels_used'])
            self.assertTrue(before.report['heldout_views_excluded_from_shared_proposal'])
            for name in before.report['heldout_views']:
                image=cv2.imread(str(p/'color'/f'{name}.png'));image[:]=[20,100,220];cv2.imwrite(str(p/'color'/f'{name}.png'),image)
                depth=cv2.imread(str(p/'depth_raw'/f'{name}.png'),-1);depth[:]=0;cv2.imwrite(str(p/'depth_raw'/f'{name}.png'),depth)
            after=build_selector(p,records,intrinsics_matrix(intr),intr,read_json(p/'workspace.json'),cfg)
            self.assertNotEqual(before.key,after.key)
            np.testing.assert_array_equal(before.points,after.points)
            for name in before.report['training_views']:np.testing.assert_array_equal(before.masks[name],after.masks[name])

    def test_automatic_masks_persist_and_scene_loader_uses_the_same_cache(self):
        with TemporaryDirectory() as folder:
            p,cfg,_,_=self.source(Path(folder)/'input')
            with patch('transparent3d.annotations.classical_segment',side_effect=AssertionError('Wrong RGB-only fallback')):
                result=predict_session(p,cfg)
            self.assertFalse(result['failed']);self.assertEqual(result['predicted'],12)
            predictions=read_json(p/'predictions.json')
            self.assertTrue(all(r['method']=='own_RGBD_multiview_graphcut' for r in predictions.values()))
            self.assertTrue(all(r['human_reviewed'] is False for r in predictions.values()))
            with patch('transparent3d.scene.classical_segment',side_effect=AssertionError('Should load automatic cached masks')):
                scene=load_scene(p,cfg)
            self.assertEqual(len(scene.views),12)
            self.assertTrue(all(v.provenance['method']=='own_RGBD_multiview_graphcut' for v in scene.views))

    def test_empty_floor_does_not_become_an_object_after_noise_filtering(self):
        from tests.test_scan_pipeline import floor_image
        from transparent3d.geometry import orbit_pose
        pose=orbit_pose(.2,.4,.4,0);K=np.array([[180.,0,80],[0,180.,60],[0,0,1.]])
        image,depth=floor_image(pose,K,(120,160));depth[40,70]=1.9
        roi=np.zeros(depth.shape,np.uint8);roi[30:90,40:120]=255
        mask,report=depth_cue(image,depth,pose,K,np.zeros(5),.12,.2,roi)
        self.assertEqual(mask.sum(),0);self.assertGreater(report['rejected_pixels'],0)

    def test_support_halfspace_prevents_below_table_surfaces_with_deformed_tetrahedra(self):
        grid=Tetrahedra(12);positions=grid.points.clone().requires_grad_(True)
        center=torch.tensor([0.,0.,.02]);scale=torch.tensor([.1,.1,.12])
        sdf=positions.norm(dim=1)-.8;clipped=support_field(sdf,positions,center,scale)
        vertices,faces=grid.surface(positions,clipped);world=vertices*scale+center
        self.assertGreaterEqual(float(world[:,2].min().detach()),-.001001)
        world.sum().backward();self.assertTrue(torch.isfinite(positions.grad).all());self.assertGreater(len(faces),0)

    def test_camera_filter_keeps_raw_depth_and_does_not_fill_original_holes(self):
        raw=np.array([[0,500],[600,700]],np.uint16)
        class Frame:
            def __init__(self,a):self.a=a
            def get_data(self):return self.a
            def get_frame_number(self):return 1
            def get_timestamp(self):return 123.
        class Frames:
            def get_depth_frame(self):return Frame(raw)
            def get_color_frame(self):return Frame(np.zeros((2,2,3),np.uint8))
        class Pipeline:
            def wait_for_frames(self,n):return Frames()
        class Align:
            def process(self,f):return f
        class Filter:
            def process(self,f):return Frame(np.full_like(raw,550))
        camera=RealSenseCamera({});camera.pipeline=Pipeline();camera.align=Align();camera.depth_filters=(Filter(),)
        data=camera.read();np.testing.assert_array_equal(data['depth'],raw)
        self.assertEqual(data['depth_filtered'][0,0],0);self.assertFalse(data['depth_filter_metadata']['temporal_reuse'])

    def test_rim_height_and_diameter_come_from_camera_rays_not_manual_dimensions(self):
        from transparent3d.geometry import orbit_pose
        K=np.array([[500.,0,320],[0,500.,240],[0,0,1.]])
        t=np.arange(180)*2*np.pi/180;ring=np.c_[.032*np.cos(t)+.005,.032*np.sin(t)-.01,np.full(180,.12)]
        observations=[]
        for i,a in enumerate(np.linspace(0,2*np.pi,12,endpoint=False)):
            pose=orbit_pose(a,.5,.3+.1*(i%3),.07)
            xy=cv2.projectPoints(ring,cv2.Rodrigues(pose[:3,:3])[0],pose[:3,3],K,np.zeros(5))[0]
            ellipse=cv2.fitEllipse(xy.astype(np.float32))
            if i==3:ellipse=((ellipse[0][0]+70,ellipse[0][1]),ellipse[1],ellipse[2])
            observations.append((str(i),ellipse,pose))
        result=fit_circle(observations,K,.15,.3)
        self.assertTrue(result['accepted']);self.assertNotIn('3',result['source_views'])
        self.assertAlmostEqual(result['height_m'],.12,delta=.0005)
        self.assertAlmostEqual(result['diameter_m'],.064,delta=.0005)
        self.assertFalse(result['manual_dimensions_used'])
        self.assertFalse(fit_circle([observations[0]]*8,K,.15,.3)['accepted'])

    def test_observed_top_halfspace_preserves_a_finite_surface_and_gradients(self):
        grid=Tetrahedra(12);p=grid.points.clone().requires_grad_(True)
        center=torch.tensor([0.,0.,.07]);scale=torch.tensor([.1,.1,.1])
        sdf=ceiling_field(p.norm(dim=1)-.8,p,center,scale,.12)
        v,_=grid.surface(p,sdf);world=v*scale+center
        self.assertLessEqual(float(world[:,2].max().detach()),.120001)
        world.sum().backward();self.assertTrue(torch.isfinite(p.grad).all())

    def test_only_sub_tolerance_islands_are_removed_not_resolved_objects(self):
        import open3d as o3d
        from transparent3d.evaluation import clean_surface
        main=o3d.geometry.TriangleMesh.create_box(.05,.05,.1)
        real=o3d.geometry.TriangleMesh.create_box(.003,.003,.003).translate((.06,0,0))
        tiny=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector([[.02,.02,.02],[.02001,.02,.02],[.02,.02001,.02]]),
                                     o3d.utility.Vector3iVector([[0,1,2]]))
        mesh=main+real+tiny;clean,report=clean_surface(mesh)
        self.assertTrue(clean.is_watertight());self.assertFalse(clean.is_self_intersecting())
        self.assertEqual(len(clean.cluster_connected_triangles()[1]),2)
        self.assertEqual(len(report['removed_numerical_components']),1)
        np.testing.assert_allclose(np.ptp(np.asarray(clean.vertices),axis=0),np.ptp(np.asarray(mesh.vertices),axis=0))
