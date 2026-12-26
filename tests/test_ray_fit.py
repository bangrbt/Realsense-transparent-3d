import functools,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import open3d as o3d
import torch
from transparent3d.config import FitConfig,load_config,ROOT
from transparent3d.evaluation import raycast_silhouettes
from transparent3d.mesh_check import topology
from transparent3d.networks import Transparent3DSDF
from transparent3d.pose_optimization import PoseCorrections
from transparent3d.quality import geometry_view_split
from transparent3d.ray_fit import FieldLattice,HullTarget,RayPool,bounded_field,export_surface,ray_minimum
from transparent3d.reconstruction import mesh_from_checkpoint,reconstruct
from transparent3d.scene import Scene,View
from tests.test_top_bound import camera

DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
K=np.array([[420.,0,160],[0,420.,120],[0,0,1]])
RADIUS,HEIGHT=.030,.090


def settings(**changes):
    values=dict(ray_fit=True,iterations=120,hull_initialization_steps=150,grid_resolution=24,image_size=64,frequency_bands=4,
        hidden_width=64,workspace_bounds=True,support_plane_weight=.1,rays_per_step=2048,silhouette_top_constraint=True,pose_prior_weight=.05)
    return FitConfig.from_dict({**values,**changes})


def scene(shift=0.,source='synthetic_ground_truth'):
    truth=o3d.geometry.TriangleMesh.create_cylinder(RADIUS,HEIGHT,64,1).translate((0,0,HEIGHT/2))
    poses=[camera(e,a) for e in (25,42,60) for a in np.linspace(0,2*np.pi,10,endpoint=False)+e]
    rng=np.random.default_rng(3);views=[]
    for i,(m,p) in enumerate(zip(raycast_silhouettes(truth,[((240,320),p) for p in poses],K),poses)):
        p=p.copy();p[:3,3]+=rng.normal(0,shift,3) if shift else 0
        views.append(View(f'{i:02d}',np.zeros((240,320,3),np.uint8),np.uint8(m)*255,p,{},pose_source=source,sequence_index=i))
    return truth,Scene(K,views,.06,.13)


def surface_error_mm(mesh,truth):
    """Signed: negative where the reconstruction lies inside the true shape."""
    caster=o3d.t.geometry.RaycastingScene(nthreads=2);caster.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(truth))
    points=np.asarray(mesh.sample_points_uniformly(6000).points,np.float32)
    return 1000*caster.compute_signed_distance(o3d.core.Tensor(points),nthreads=2).numpy()


@functools.lru_cache(None)
def fitted():
    truth,s=scene(.0007,'fiducial_board_estimated');folder=TemporaryDirectory();seen=[];originals=[v.pose.copy() for v in s.views]
    mesh,report=reconstruct(s,settings(optimise_fiducial_poses=True,pose_translation_limit_m=.005,pose_rotation_limit_deg=1.),
        DEVICE,folder.name,progress=lambda i,n,score:seen.append((i,n,score)))
    return truth,s,originals,mesh,report,folder,seen


class RayFitTests(unittest.TestCase):
    def test_known_cylinder_is_closed_without_dents_and_metric(self):
        truth,_,_,mesh,report,_,seen=fitted();error=surface_error_mm(mesh,truth)
        self.assertTrue(report['watertight']);self.assertFalse(report['self_intersecting']);self.assertEqual(report['object_count'],1)
        # The old loop leaves 4.7 mm at this percentile on the same views.
        self.assertGreater(np.percentile(error,1),-1.5);self.assertLess(np.percentile(np.abs(error),95),1.5)
        self.assertAlmostEqual(report['extent_mm'][0],60,delta=2.);self.assertAlmostEqual(report['surface_z_bounds_mm'][1],90,delta=2.)
        self.assertGreater(report['mean_iou'],.96);self.assertEqual(seen[-1][:2],(119,120));self.assertGreater(seen[-1][2],.9)
        self.assertEqual(report['renderer'],'own_ray_minimum_of_signed_distance');self.assertIsNone(report['mesh_grid_resolution'])

    def test_checkpoint_restores_the_exported_mesh(self):
        _,_,_,mesh,_,folder,_=fitted();path=Path(folder.name)/'transparent3d_scene_sdf.pt'
        restored=mesh_from_checkpoint(path,device_name=DEVICE)
        self.assertEqual(len(restored.vertices),len(mesh.vertices))
        np.testing.assert_allclose(np.asarray(restored.vertices),np.asarray(mesh.vertices),atol=1e-7)
        self.assertLess(len(mesh_from_checkpoint(path,24,DEVICE).triangles),len(mesh.triangles))

    def test_inputs_stay_immutable_and_corrections_are_saved_apart(self):
        _,s,originals,_,report,folder,_=fitted()
        for view,pose in zip(s.views,originals):np.testing.assert_array_equal(view.pose,pose)
        self.assertTrue((Path(folder.name)/'optimized_frames.json').is_file());self.assertTrue(report['joint_pose_corrections']['applied'])
        self.assertTrue(all((Path(folder.name)/n).is_file() for n in ('loss.csv','iou.csv','optimization.png','mesh.ply')))

    def test_heldout_masks_never_reach_the_fit(self):
        _,s=scene();names=[];training,held=geometry_view_split(s.views,5);self.assertTrue(held)
        from transparent3d.contour_field import distance_map
        def seen(view):names.append(view.name);return distance_map(view)
        with TemporaryDirectory() as folder,patch('transparent3d.contour_field.distance_map',side_effect=seen),patch('transparent3d.ray_fit.distance_map',side_effect=seen):
            _,report=reconstruct(s,settings(iterations=2,hull_initialization_steps=60,silhouette_top_constraint=False),DEVICE,folder)
        self.assertEqual(set(names),{s.views[i].name for i in training});self.assertFalse(report['ray_fit']['heldout_masks_used'])

    def test_ray_minimum_matches_the_distance_of_a_line_to_a_sphere(self):
        center,scale=torch.tensor([0.,0,.05]),torch.full((3,),.06);radius=.02
        def field(p):return (p-center).norm(dim=-1)-radius
        lattice=FieldLattice(center,scale,48);lattice.refresh(field)
        origin=torch.tensor([[0.,-.4,.05]]).repeat(9,1);direction=torch.nn.functional.normalize(torch.tensor([[x,.4,0.] for x in np.linspace(-.04,.04,9)],dtype=torch.float32),dim=-1)
        hit,t=ray_minimum(field,lattice,origin,direction,center-scale,center+scale);self.assertTrue(hit.all())
        expected=torch.linalg.cross(center-origin,direction).norm(dim=-1)-radius
        # Through the exact centre the distance has a corner, so there the error is of first order.
        error=(field(origin+t[:,None]*direction)-expected).abs();centre=torch.arange(9)==4
        self.assertLess(float(error[~centre].max()),2e-4);self.assertLess(float(error[centre].max()),1e-3)
        miss,_=ray_minimum(field,lattice,origin,torch.tensor([[0.,0,1.]]).repeat(9,1),center-scale,center+scale);self.assertFalse(miss.any())

    def test_unknown_pixels_and_unseen_nodes_supply_no_target(self):
        _,s=scene();training,_=geometry_view_split(s.views,5)
        for v in s.views:v.valid_mask=np.ones_like(v.mask);v.valid_mask[:,:150]=0
        pool=RayPool(s,training,'cpu',4.)
        for rows in (pool.outline,pool.other):
            self.assertTrue(torch.isfinite(rows).all());self.assertGreaterEqual(float((rows[:,0]*K[0,0]+K[0,2]).min()),149.9)
        hull=HullTarget(s,training,[0,0,.05],[.06,.06,.07],'cpu',.004)
        self.assertTrue(torch.isfinite(hull.distance).all());self.assertGreater(hull.report['unobserved_nodes'],0)

    def test_batched_poses_equal_single_poses(self):
        poses=np.array([camera(e,a) for e,a in ((20,0),(40,1),(60,2),(30,4))])
        for locked in (False,True):
            model=PoseCorrections(poses,'cpu',.005,1.,locked)
            with torch.no_grad():model.offsets.copy_(torch.randn(4,6,generator=torch.Generator().manual_seed(1)))
            torch.testing.assert_close(model.poses(),torch.stack([model.pose(i) for i in range(4)]),atol=1e-6,rtol=0)

    def test_export_ignores_vertex_offsets_and_respects_planes(self):
        torch.manual_seed(1);model=Transparent3DSDF(2/16,2,32)
        def sphere(_,points,center,scale,floor_m=None,ceiling_m=None):
            value=(points-torch.tensor([0.,0,.02])).norm(dim=-1)-.03
            if floor_m is not None:value=torch.maximum(value,-points[...,2]-floor_m)
            return value if ceiling_m is None else torch.maximum(value,points[...,2]-ceiling_m)
        with patch('transparent3d.ray_fit.bounded_field',side_effect=sphere):
            mesh,info=export_surface(model,[0,0,.02],[.04,.04,.04],.001,.04,.002)
        z=1000*np.asarray(mesh.vertices)[:,2];self.assertAlmostEqual(z.min(),-1,places=3);self.assertAlmostEqual(z.max(),40,places=3)
        self.assertEqual(topology(mesh),(True,False));self.assertAlmostEqual(info['lattice_step_mm'],2.)

    def test_export_fills_voids_that_no_outline_can_show(self):
        torch.manual_seed(1);model=Transparent3DSDF(2/16,2,32)
        def shell(_,points,center,scale,floor_m=None,ceiling_m=None):
            self.assertFalse(torch.is_grad_enabled())       # a kept graph would fill a 6 GB GPU
            radius=points.norm(dim=-1);return torch.maximum(radius-.03,.008-radius)
        with patch('transparent3d.ray_fit.bounded_field',side_effect=shell):mesh,info=export_surface(model,[0,0,0],[.04]*3,step_m=.002)
        self.assertEqual(len(mesh.cluster_connected_triangles()[1]),1);self.assertEqual(topology(mesh),(True,False))
        self.assertEqual(len(info['filled_void_mm3']),1);self.assertAlmostEqual(info['filled_void_mm3'][0],4/3*np.pi*8**3,delta=150)

    def test_bounded_field_is_metric_for_anisotropic_volumes(self):
        torch.manual_seed(1);model=Transparent3DSDF(2/16,2,32);center,scale=torch.tensor([0.,0,.05]),torch.tensor([.05,.05,.1]);points=torch.rand(5,7,3)*.1
        value=bounded_field(model,points,center,scale);self.assertEqual(value.shape,(5,7))
        expected=model(((points-center)/scale).reshape(-1,3))[0].reshape(5,7)*scale.prod()**(1/3);torch.testing.assert_close(value,expected)

    def test_configuration_is_explicit_and_rejects_unused_evidence(self):
        self.assertFalse(FitConfig().ray_fit)
        for name,expected in (('default',False),('geotrans',True),('geotrans_aruco_a3_measured',True),('geotrans_btoge',False)):
            self.assertEqual(FitConfig.from_dict(load_config(ROOT/f'configs/{name}.yaml')['reconstruction']).ray_fit,expected,name)
        for bad in (dict(depth_weight=.1),dict(predicted_normal_weight=.1),dict(rays_per_step=10),dict(hull_anchor_weight=-1.),dict(ray_fit='yes')):
            with self.assertRaises(ValueError,msg=bad):settings(**bad)

    def test_cancel_stops_the_fit(self):
        _,s=scene()
        with TemporaryDirectory() as folder,self.assertRaises(InterruptedError):
            reconstruct(s,settings(),DEVICE,folder,cancelled=lambda:True)


if __name__=='__main__':unittest.main()
