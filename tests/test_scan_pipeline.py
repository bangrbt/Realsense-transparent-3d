"""Class-independent evidence, capture selection and training/test separation."""
import unittest
import copy
from tempfile import TemporaryDirectory
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d
import torch
from transparent3d.geometry import orbit_pose
from transparent3d.scene import Scene,View
from transparent3d.background import PlanarBackground,OpaqueBackground,segment_reference
from transparent3d.depth_constraints import reliable_depth,surface_depth_loss
from transparent3d.acquisition import CapturePolicy
from transparent3d.volume import fit_volume
from transparent3d.scene import write_json
from transparent3d.benchmark import shape_bank,lathe
from transparent3d.evaluation import raycast_silhouettes,surface_metrics
from transparent3d.config import FitConfig
from transparent3d.reconstruction import reconstruct


def floor_image(pose,K,shape):
    y,x=np.indices(shape);rays=np.stack(((x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones(shape)),-1)
    direction=rays@pose[:3,:3];origin=-pose[:3,:3].T@pose[:3,3]
    distance=-origin[2]/direction[:,:,2];world=origin+distance[:,:,None]*direction
    texture=100+30*np.sin(world[:,:,0]*45)+25*np.cos(world[:,:,1]*40)
    image=np.repeat(np.uint8(np.clip(texture,0,255))[:,:,None],3,2)
    return image,distance.astype(np.float32)


def depth_scene(mode='surface'):
    K=np.array([[180.,0,80],[0,180.,60],[0,0,1.]])
    mesh=o3d.geometry.TriangleMesh.create_box(.06,.06,.1).translate((-.03,-.03,0))
    caster=o3d.t.geometry.RaycastingScene(nthreads=2);caster.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    views=[]
    for index,a in enumerate(np.linspace(0,2*np.pi,12,endpoint=False)):
        pose=orbit_pose(a,.35,.28,0);image,floor=floor_image(pose,K,(120,160))
        y,x=np.indices((120,160));rays=np.stack(((x-80)/180,(y-60)/180,np.ones_like(x)),-1)
        direction=rays@pose[:3,:3];origin=-pose[:3,:3].T@pose[:3,3]
        ray=np.concatenate((np.broadcast_to(origin,direction.shape),direction),-1).astype(np.float32)
        surface=caster.cast_rays(o3d.core.Tensor(ray),nthreads=2)['t_hit'].numpy();mask=np.isfinite(surface)
        depth=np.where(mask,surface,floor).astype(np.float32)
        if mode=='through' or (mode=='single' and index!=0):depth=floor.copy()
        views.append(View(str(index),image,np.uint8(mask),pose,{},sequence_index=index,depth_m=depth))
    return Scene(K,views,.15,.3)


class ScanPipelineTests(unittest.TestCase):
    def test_procedural_references_include_disconnected_shapes_and_a_real_hole(self):
        bank=shape_bank()
        for name,mesh in bank.items():
            self.assertTrue(mesh.is_watertight(),name);self.assertFalse(mesh.is_self_intersecting(),name)
        self.assertEqual(bank['ring'].euler_poincare_characteristic(),0)
        self.assertEqual(len(bank['multiple'].cluster_connected_triangles()[1]),2)

    def test_silhouettes_cannot_identify_a_hidden_cup_cavity(self):
        solid=lathe([(0,0),(.04,0),(.04,.1),(0,.1)])
        cup=lathe([(0,0),(.04,0),(.04,.1),(.034,.1),(.034,.006),(0,.006)])
        K=np.array([[180.,0,80],[0,180.,60],[0,0,1.]])
        views=[((120,160),orbit_pose(a,.4,.35,0)) for a in np.linspace(0,2*np.pi,8,endpoint=False)]
        first=list(raycast_silhouettes(solid,views,K));second=list(raycast_silhouettes(cup,views,K))
        for a,b in zip(first,second):np.testing.assert_array_equal(a,b)
        self.assertGreater(surface_metrics(solid,cup,samples=2000)['symmetric_mean_mm'],1.)

    def test_opaque_background_never_learns_color_from_the_target_workspace(self):
        scene=depth_scene();pose=scene.views[0].pose;K=scene.K
        empty,floor=floor_image(pose,K,(120,160));image=empty.copy();image[scene.views[0].mask>0]=[0,0,255]
        with TemporaryDirectory() as folder:
            root=Path(folder)
            for name in ['initialization','color','depth_raw','roi']:(root/name).mkdir()
            for name,array in [('initialization/empty_table_color.png',empty),('initialization/empty_table_depth.png',np.uint16(floor*1000)),
                               ('color/0000.png',image),('depth_raw/0000.png',np.uint16(scene.views[0].depth_m*1000))]:cv2.imwrite(str(root/name),array)
            write_json(root/'initialization/frame.json',{'T_cam_from_world':pose.tolist()})
            write_json(root/'workspace.json',{'radius_m':.15,'height_m':.3})
            records=[{'stem':'0000','pose_valid':True,'T_cam_from_world':pose.tolist()}]
            bg=OpaqueBackground.from_directory(root,K,{'coeffs':[0.]*5,'depth_scale':.001},records)
            self.assertIsNotNone(bg);self.assertTrue((bg.colors[:,0]==bg.colors[:,2]).all())
            reference,valid=bg.project(image,pose,np.uint8(scene.views[0].mask)*255)
            self.assertGreater(float(valid[scene.views[0].mask>0].mean()),.8)
            self.assertTrue((reference[valid,0]==reference[valid,2]).all())

    def test_end_to_end_hull_rgbd_and_joint_pose_run_without_reference_mesh(self):
        scene=depth_scene()
        for view in scene.views:view.pose_source='rgbd_background_estimated'
        scene.pose_refinement={'accepted':True,'support_plane_constraints':True}
        cfg=FitConfig(grid_resolution=8,image_size=40,iterations=15,hidden_width=64,workspace_bounds=True,
            auto_bounds=True,hull_initialization_steps=20,depth_weight=.05,optimise_estimated_poses=True,
            allow_interior_depth=True) # Explicit legacy experiment; production default rejects glass depth.
        with TemporaryDirectory() as folder:
            mesh,report=reconstruct(scene,cfg,'cpu',folder)
            self.assertTrue(mesh.has_triangles());self.assertTrue(report['initialization']['accepted'])
            self.assertGreater(report['depth_evidence']['accepted_points'],32)
            self.assertFalse(report['depth_evidence']['heldout_depth_used'])
            self.assertTrue((Path(folder)/'validated_depth_points.ply').is_file())
    def test_empty_plane_reprojection_matches_another_view_without_claiming_objects(self):
        K=np.array([[140.,0,80],[0,140.,60],[0,0,1.]])
        first=orbit_pose(0,.5,.4,0);second=orbit_pose(.2,.5,.4,0)
        image,z=floor_image(first,K,(120,160));target,_=floor_image(second,K,(120,160))
        model=PlanarBackground(image,z,first,K,np.zeros(5),1.)
        roi=np.zeros((120,160),np.uint8);roi[30:95,45:115]=255
        reference,valid=model.project(target,second,roi)
        self.assertGreater(valid[roi>0].mean(),.8)
        self.assertLess(np.abs(reference[valid].astype(float)-target[valid]).mean(),2.)
        same,same_valid=model.project(image,first,roi)
        mask,_=segment_reference(image,same,same_valid,roi,{'min_area':30})
        self.assertLess(np.count_nonzero(mask),20)

    def test_reference_segmentation_keeps_multiple_changed_regions(self):
        reference=np.full((100,140,3),110,np.uint8);image=reference.copy()
        image[25:75,25:50]=[30,50,220];image[40:80,80:110]=[220,40,30]
        roi=np.zeros((100,140),np.uint8);roi[10:90,10:130]=255
        mask,p=segment_reference(image,reference,np.ones(roi.shape,bool),roi,{'min_area':50})
        self.assertGreater(mask[30:70,30:45].mean(),250)
        self.assertGreater(mask[45:75,85:105].mean(),250)
        self.assertEqual(cv2.connectedComponents(mask)[0]-1,2)
        self.assertIsNone(p['shape_class_assumed'])

    def test_glass_depth_returns_on_the_floor_or_from_one_view_are_rejected(self):
        for mode in ['through','single']:
            scene=depth_scene(mode);evidence=reliable_depth(scene,list(range(12)))
            self.assertEqual(len(evidence.view_ids),0,mode)

    def test_depth_agreement_uses_only_training_views_and_has_geometry_gradients(self):
        scene=depth_scene();train=[i for i in range(12) if i not in [4,9]]
        evidence=reliable_depth(scene,train,max_points=128,allow_interior_depth=True)
        self.assertGreater(len(evidence.view_ids),32)
        self.assertFalse({4,9}&set(evidence.view_ids))
        world=evidence.world_points(scene).detach().requires_grad_(True)
        class Plane(torch.nn.Module):
            def __init__(self):super().__init__();self.height=torch.nn.Parameter(torch.tensor(.08))
            def forward(self,p):return p[:,2]-self.height,torch.zeros_like(p)
        model=Plane();loss=surface_depth_loss(model,world,torch.zeros(3),torch.ones(3))
        loss.backward();self.assertTrue(torch.isfinite(world.grad).all())
        self.assertTrue(torch.isfinite(model.height.grad))

    def test_auto_capture_requires_sharp_stable_novel_views_and_cooldown(self):
        board=np.uint8(np.indices((80,100)).sum(0)%2)*255;image=np.repeat(board[:,:,None],3,2)
        policy=CapturePolicy();poses=[orbit_pose(0)];new=orbit_pose(.4)
        self.assertFalse(policy.consider(image,new,0,poses,.2)[0])
        self.assertTrue(policy.consider(image,new,1,poses,.2)[0]);policy.saved(1)
        self.assertFalse(policy.consider(image,new,1.1,poses,.2)[0])
        self.assertFalse(policy.consider(image,poses[0],2,poses,.2)[0])
        self.assertFalse(policy.consider(np.zeros_like(image),new,3,poses,.2)[0])
        self.assertFalse(policy.consider(image,None,4,poses,.2)[0])

    def test_auto_volume_is_not_conditioned_on_heldout_masks_or_object_class(self):
        scene=depth_scene();train=[i for i in range(12) if i not in [4,9]]
        c,s,r=fit_volume(scene,train,[0,0,.15],.21,'cpu')
        self.assertTrue(r['accepted']);self.assertLess(s[0],.15)
        self.assertLess(c[2]-s[2],0);self.assertGreater(c[2]+s[2],.1)
        scene.views[4].mask[:]=1;scene.views[9].mask[:]=1
        c2,s2,_=fit_volume(scene,train,[0,0,.15],.21,'cpu')
        np.testing.assert_array_equal(c,c2);np.testing.assert_array_equal(s,s2)
