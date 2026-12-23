"""Geometry/learning contracts and the isolated pretrained inference boundary."""
import ast
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
import open3d as o3d
import torch

from transparent3d.config import FitConfig
from transparent3d.geometry import orbit_pose, validate_pose
from transparent3d.networks import Transparent3DSDF, Transparent3DMaskNet, eikonal_loss
from transparent3d.rendering import hard_silhouette, soft_silhouette, project_vertices
from transparent3d.tetrahedra import Tetrahedra
from transparent3d.reconstruction import mask_mse, reconstruct, mesh_from_checkpoint
from transparent3d.segmentation import classical_segment, LearnedSegmenter
from transparent3d.scene import read_json, load_scene, write_json, Scene, View
from transparent3d.synthetic import create_scene
from transparent3d.training import segmentation_loss, SegmentationData, build_training_dataset
from transparent3d.evaluation import surface_metrics, raycast_silhouettes, height_metrics, clean_surface


ROOT = Path(__file__).resolve().parents[1]


class CoreTests(unittest.TestCase):
    def test_numerical_welding_closes_a_tiny_seam_without_rescaling(self):
        mesh=o3d.geometry.TriangleMesh.create_box(.04,.04,.1)
        vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.triangles).copy()
        corner=int(faces[0,0]);vertices=np.vstack((vertices,vertices[corner]+[8e-6,0,0]));faces[0,0]=len(vertices)-1
        mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(faces))
        self.assertFalse(mesh.is_watertight())
        fixed,report=clean_surface(mesh)
        self.assertTrue(fixed.is_watertight());self.assertLessEqual(report['weld_tolerance_m'],5e-5)
        np.testing.assert_allclose(np.ptp(np.asarray(fixed.vertices),axis=0),[.04,.04,.1],atol=1e-5)
    def test_physical_height_check_exposes_scale_error_without_altering_the_mesh(self):
        mesh=o3d.geometry.TriangleMesh.create_box(.04,.04,.11).translate((1.,2.,3.))
        vertices=np.asarray(mesh.vertices).copy()
        report=height_metrics(mesh,100.)
        self.assertAlmostEqual(report['absolute_height_error_mm'],10.)
        self.assertAlmostEqual(report['relative_height_error_percent'],10.)
        self.assertFalse(report['geometry_rescaled'])
        np.testing.assert_array_equal(vertices,np.asarray(mesh.vertices))
        with self.assertRaises(ValueError):height_metrics(mesh,0.)

    def test_foundation_adapter_is_isolated_and_never_downloads_during_inference(self):
        forbidden = {'transformers', 'torchvision', 'timm', 'nvdiffrast', 'huggingface_hub', 'src'}
        for source in (ROOT/'transparent3d').glob('*.py'):
            allowed={'transformers'} if source.name=='foundation_segmentation.py' else set()
            tree = ast.parse(source.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    self.assertFalse({n.name.split('.')[0] for n in node.names} & (forbidden-allowed), source.name)
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn((node.module or '').split('.')[0], forbidden-allowed, source.name)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr, ('hf_hub_download','snapshot_download','load_state_dict_from_url'), source.name)
                    if node.func.attr=='from_pretrained':
                        self.assertEqual(source.name,'foundation_segmentation.py')
                        options={k.arg:k.value for k in node.keywords}
                        self.assertIsInstance(options.get('local_files_only'),ast.Constant)
                        self.assertIs(options['local_files_only'].value,True)
                        if 'trust_remote_code' in options:
                            self.assertIs(options['trust_remote_code'].value,False)
        self.assertFalse((ROOT/'src').exists())

    def test_marching_tetrahedra_is_watertight_and_has_shared_edge_gradients(self):
        grid = Tetrahedra(8)
        positions = grid.points.clone().requires_grad_(True)
        sdf = (grid.points.norm(dim=-1)-.7).requires_grad_(True)
        vertices, faces = grid.surface(positions, sdf)
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices.detach().numpy()),
                                        o3d.utility.Vector3iVector(faces.numpy()))
        self.assertTrue(mesh.is_watertight()); self.assertTrue(mesh.is_orientable())
        vertices.square().sum().backward()
        self.assertTrue(torch.isfinite(sdf.grad).all()); self.assertGreater(float(sdf.grad.abs().sum()), 0)
        self.assertGreater(float(positions.grad.abs().sum()), 0)

    def test_sparse_rasterizer_uses_union_and_handles_outside_triangles(self):
        uv = torch.tensor([[5., 5.], [25., 5.], [15., 25.], [5., 10.], [25., 10.], [15., 30.]])
        faces = torch.tensor([[0, 1, 2], [3, 4, 5]])
        mask = hard_silhouette(uv, faces, (40, 40))
        self.assertTrue(bool(mask[15, 15])); self.assertFalse(bool(mask[38, 38]))
        self.assertFalse(bool(hard_silhouette(uv+100, faces, (40, 40)).any()))

    def test_own_renderer_has_finite_geometry_gradient(self):
        vertices = torch.tensor([[-.1, -.1, 1.], [.1, -.1, 1.], [0, .15, 1.]], requires_grad=True)
        K = torch.tensor([[80., 0, 24], [0, 80., 24], [0, 0, 1.]])
        output = soft_silhouette(vertices, torch.tensor([[0, 1, 2]]), torch.eye(4), K, (48, 48))
        output.sum().backward()
        self.assertTrue(torch.isfinite(vertices.grad).all())
        self.assertGreater(float((vertices.grad[:, :2]*vertices.detach()[:, :2]).sum()), 0.)

    def test_envelope_is_unweighted_mse_and_eikonal_is_continuous(self):
        values = torch.tensor([.1, .9], requires_grad=True)
        loss = mask_mse(values, torch.tensor([0., 1.]), 1.5)
        self.assertAlmostEqual(float(loss.detach()), .185, places=6)
        class Plane(torch.nn.Module):
            def __init__(self): super().__init__(); self.slope = torch.nn.Parameter(torch.tensor(2.))
            def forward(self, p): return self.slope*p[:, 0], torch.zeros_like(p)
        model = Plane(); eikonal = eikonal_loss(model, torch.tensor([[0., .2, .1], [0., .6, -.1]]))
        self.assertAlmostEqual(float(eikonal.detach()), 1.); eikonal.backward()
        self.assertAlmostEqual(float(model.slope.grad), 2.)
        cfg = FitConfig(iterations=100, decay_fraction=.5)
        self.assertEqual(cfg.alpha(0), 3.); self.assertEqual(cfg.alpha(25), 2.); self.assertEqual(cfg.alpha(50), 1.)

    def test_our_image_network_can_learn_without_external_backbone(self):
        torch.manual_seed(12); model = Transparent3DMaskNet()
        image = torch.rand(2, 5, 31, 45); target = torch.zeros(2, 1, 31, 45); target[:, :, 5:25, 10:35] = 1
        logits = model(image); self.assertEqual(logits.shape, target.shape)
        loss = segmentation_loss(logits, target); loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.parameters()), 0.)

    def test_blank_background_does_not_create_a_solid_object(self):
        image = np.full((64, 64, 3), 140, np.uint8); roi = np.zeros((64, 64), np.uint8); roi[8:56, 8:56] = 255
        result = classical_segment(image, roi, {}, image.copy())
        self.assertFalse(result.mask.any()); self.assertFalse(result.provenance['pretrained_weights_used'])

    def test_rejects_external_checkpoint_and_unverified_training_labels(self):
        with TemporaryDirectory() as folder:
            path = Path(folder); torch.save({'format': 'external_model', 'pretrained_weights_used': True}, path/'foreign.pt')
            with self.assertRaises(ValueError): LearnedSegmenter(path/'foreign.pt', 'cpu')
            write_json(path/'labels.json', {'a': {'source': 'old_model_prediction', 'path': 'a.png'}})
            with self.assertRaises(ValueError): SegmentationData(32, directory=path)

    def test_dataset_builder_uses_reviewed_labels_and_blocks_cross_split_duplicates(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name, color in (('a', 100), ('b', 150)):
                scene = root/name; (scene/'color').mkdir(parents=True); (scene/'labels').mkdir()
                cv2.imwrite(str(scene/'color/0000.png'), np.full((40, 40, 3), color, np.uint8))
                label = np.zeros((40, 40), np.uint8); label[10:30, 10:30] = 255
                cv2.imwrite(str(scene/'labels/0000.png'), label)
                write_json(scene/'labels.json', {'0000': {'source': 'manual', 'human_reviewed': True, 'path': 'labels/0000.png'}})
            report = build_training_dataset([root/'a'], [root/'b'], root/'combined')
            self.assertEqual(report['train_images'], 1); self.assertEqual(report['validation_images'], 1)
            merged = SegmentationData(32, directory=root/'combined')
            image, label = merged[0]; self.assertEqual(image.shape, (5, 32, 32)); self.assertEqual(label.shape, (1, 32, 32))
            cv2.imwrite(str(root/'b/color/0000.png'), np.full((40, 40, 3), 100, np.uint8))
            with self.assertRaises(ValueError): build_training_dataset([root/'a'], [root/'b'], root/'leaked')


    def test_training_preserves_paired_roi_and_never_reuses_moving_camera_global_background(self):
        from transparent3d.training import SegmentationData
        with TemporaryDirectory() as folder:
            root = Path(folder); scenes=[]
            for i in range(2):
                scene = root/f's{i}'; (scene/'color').mkdir(parents=True); (scene/'labels').mkdir(); (scene/'roi').mkdir()
                image = np.full((120,160,3),90+i*20,np.uint8)
                image[35:85,55:105] = [120,160,190]
                mask = np.zeros((120,160),np.uint8); mask[35:85,55:105] = 255
                roi = np.zeros_like(mask); roi[25:95,45:115] = 255
                cv2.imwrite(str(scene/'color/a.png'),image); cv2.imwrite(str(scene/'labels/a.png'),mask)
                cv2.imwrite(str(scene/'roi/a.png'),roi)
                cv2.imwrite(str(scene/'background.png'),np.zeros_like(image))
                write_json(scene/'labels.json',{'a':{'source':'manual','human_reviewed':True,'path':'labels/a.png'}})
                scenes.append(scene)
            target=root/'dataset'; build_training_dataset([scenes[0]],[scenes[1]],target)
            names=read_json(target/'split.json')['train']
            self.assertTrue((target/'roi'/f'{names[0]}.png').is_file())
            self.assertFalse((target/'background').exists())
            tensor,label=SegmentationData(96,directory=target,names=names)[0]
            self.assertEqual(tuple(tensor.shape),(5,96,96))
            self.assertTrue(torch.all(tensor[4]==0))
            self.assertGreater(float(label.mean()),.25)

    def test_sdf_initialization_and_checkpoint_surface_roundtrip(self):
        model = Transparent3DSDF(.25)
        points = torch.tensor([[.3, .4, 0.], [.6, 0, .8]])
        sdf, delta = model(points)
        torch.testing.assert_close(sdf, points.norm(dim=-1)-.8)
        self.assertFalse(bool(delta.any()))
        with TemporaryDirectory() as folder:
            path = Path(folder)/'own.pt'
            torch.save({'format': model.format_name, 'pretrained_weights_used': False,
                        'state_dict': model.state_dict(), 'cell_size': .25, 'center_m': [0, 0, .05],
                        'scale_m': .1, 'settings': {'grid_resolution': 8}}, path)
            mesh = mesh_from_checkpoint(path, 8)
            self.assertTrue(mesh.has_triangles()); self.assertTrue(mesh.is_watertight())

    def test_metric_evaluation_does_not_hide_scale_or_alignment(self):
        mesh = o3d.geometry.TriangleMesh.create_box(.1, .1, .1)
        result = surface_metrics(mesh, mesh, samples=500)
        self.assertLess(result['p95_mm'], .001)
        moved = o3d.geometry.TriangleMesh(mesh).translate((.02, 0, 0))
        self.assertGreater(surface_metrics(moved, mesh, samples=500)['p95_mm'], 19.)

    def test_scene_loader_ignores_legacy_masks_unless_explicitly_provided(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'color').mkdir(); (root/'masks_refined').mkdir()
            records = []
            for i, angle in enumerate((0, 2.1, 4.2)):
                name = str(i); cv2.imwrite(str(root/'color'/f'{name}.png'), np.full((64, 64, 3), 150, np.uint8))
                mask = np.zeros((64, 64), np.uint8); mask[20:40, 20:40] = 255
                cv2.imwrite(str(root/'masks_refined'/f'{name}.png'), mask)
                records.append({'stem': name, 'pose_valid': True, 'pose_source': 'calibrated', 'T_cam_from_world': orbit_pose(angle).tolist()})
            write_json(root/'frames.json', records)
            write_json(root/'intrinsics.json', {'fx': 80., 'fy': 80., 'cx': 32., 'cy': 32.})
            config = {'workspace': {'radius_m': .05, 'height_m': .15}, 'segmentation': {'min_area': 100}}
            with self.assertRaises(ValueError): load_scene(root, config)
            scene = load_scene(root, config, masks_dir=root/'masks_refined')
            self.assertEqual(len(scene.views), 3)
            self.assertEqual(scene.views[0].provenance['method'], 'explicit_user_mask')

    def test_estimated_poses_require_opt_in_and_world_frames_cannot_be_mixed(self):
        with TemporaryDirectory() as folder:
            root = create_scene(Path(folder)/'scene', views=4)
            records = json.loads((root/'frames.json').read_text())
            for record in records: record['pose_source'] = 'single_view_depth_estimate'
            write_json(root/'frames.json', records)
            config = {'workspace': {'radius_m': .085, 'height_m': .14}, 'segmentation': {'min_area': 100}}
            with self.assertRaises(ValueError): load_scene(root, config, root/'ground_truth_masks')
            config['allow_estimated_poses'] = True
            self.assertEqual(len(load_scene(root, config, root/'ground_truth_masks').views), 4)
            records[0]['pose_frame_id'] = 'one'; records[1]['pose_frame_id'] = 'another'
            write_json(root/'frames.json', records)
            with self.assertRaises(ValueError): load_scene(root, config, root/'ground_truth_masks')

    def test_geometry_training_improves_a_sphere_without_any_pretrained_state(self):
        K = np.array([[180., 0, 60.], [0, 180., 50.], [0, 0, 1.]])
        poses = [orbit_pose(a) for a in np.linspace(0, 2*np.pi, 6, endpoint=False)]
        truth = o3d.geometry.TriangleMesh.create_box(.045, .04, .09).translate((-.0225, -.02, 0))
        masks = list(raycast_silhouettes(truth, [((100, 120), p) for p in poses], K))
        views = [View(str(i), np.zeros((100, 120, 3), np.uint8), np.uint8(mask), pose,
                      {'method': 'synthetic_ground_truth'}) for i, (pose, mask) in enumerate(zip(poses, masks))]
        with TemporaryDirectory() as folder:
            scores = []
            mesh, report = reconstruct(Scene(K, views, .065, .13), FitConfig(grid_resolution=10, image_size=40, iterations=100,optimise_estimated_poses=True),
                                       'cpu', folder, progress=lambda i, total, score: scores.append(score))
            self.assertGreater(scores[-1], scores[0]+.15)
            self.assertFalse(report['pretrained_weights_used'])
            self.assertFalse(report['joint_pose_corrections']['applied'])
            self.assertTrue(mesh.is_watertight())
            restored = mesh_from_checkpoint(Path(folder)/'transparent3d_scene_sdf.pt', 10)
            np.testing.assert_allclose(np.asarray(restored.vertices), np.asarray(mesh.vertices), atol=1e-8)


    def test_heldout_camera_views_never_enter_geometry_optimization(self):
        from unittest.mock import patch
        K = np.array([[180.,0,60.],[0,180.,50.],[0,0,1.]])
        poses = [orbit_pose(a) for a in np.linspace(0,2*np.pi,10,endpoint=False)]
        truth = o3d.geometry.TriangleMesh.create_box(.045,.04,.09).translate((-.0225,-.02,0))
        masks = list(raycast_silhouettes(truth,[((100,120),p) for p in poses],K))
        views = [View(str(i),np.zeros((100,120,3),np.uint8),np.uint8(mask),pose,{'method':'synthetic_ground_truth'})
                 for i,(pose,mask) in enumerate(zip(poses,masks))]
        from transparent3d.reconstruction import training_view
        names = []
        def observed(view,*args):
            names.append(view.name); return training_view(view,*args)
        with TemporaryDirectory() as folder, patch('transparent3d.reconstruction.training_view',side_effect=observed):
            mesh,report = reconstruct(Scene(K,views,.065,.13),FitConfig(grid_resolution=6,image_size=32,iterations=1),'cpu',folder)
        self.assertEqual(report['independent_test_views'],['4','9'])
        self.assertNotIn('4',names); self.assertNotIn('9',names)
        self.assertEqual(set(names),set(report['training_views']))
        self.assertIsNotNone(report['heldout_mean_iou'])
        self.assertEqual(report['per_view']['4']['split'],'held_out_view')


    def test_volume_crop_preserves_metric_projection_and_increases_object_pixels(self):
        from transparent3d.reconstruction import training_view
        K = np.array([[320.,0,320.],[0,320.,180.],[0,0,1.]])
        pose = orbit_pose(.8,.7,.4,0)
        box = o3d.geometry.TriangleMesh.create_box(.04,.04,.09).translate((-.02,-.02,0))
        mask = next(raycast_silhouettes(box,[((360,640),pose)],K))
        view = View('crop',np.zeros((360,640,3),np.uint8),np.uint8(mask),pose,{})
        full = training_view(view,K,128,'cpu')
        cropped = training_view(view,K,128,'cpu',(np.array([0.,0.,.06]),.12))
        self.assertGreater(float(cropped['target'].sum()),float(full['target'].sum())*2)
        predicted = hard_silhouette(project_vertices(torch.tensor(np.asarray(box.vertices),dtype=torch.float32),
            cropped['pose'],cropped['K']),torch.tensor(np.asarray(box.triangles),dtype=torch.int64),cropped['shape'])
        truth = cropped['target']>.5
        self.assertGreater(float((predicted&truth).sum()/(predicted|truth).sum()),.9)
        self.assertLess(cropped['full_image_area_weight'],.5)


    def test_multiresolution_field_preserves_its_actual_grid_and_checkpoint_geometry(self):
        K=np.array([[180.,0,60.],[0,180.,50.],[0,0,1.]])
        poses=[orbit_pose(a) for a in np.linspace(0,2*np.pi,6,endpoint=False)]
        truth=o3d.geometry.TriangleMesh.create_box(.04,.04,.10).translate((-.02,-.02,0))
        masks=list(raycast_silhouettes(truth,[((100,120),p) for p in poses],K))
        views=[View(str(i),np.zeros((100,120,3),np.uint8),np.uint8(m),p,{}) for i,(m,p) in enumerate(zip(masks,poses))]
        for view in views:view.pose_source='rgbd_background_estimated'
        original_poses=[v.pose.copy() for v in views]
        config=FitConfig(grid_resolution=8,image_size=40,iterations=80,frequency_bands=3,hidden_width=64,
            fine_grid_resolution=12,fine_image_size=64,workspace_bounds=True,focus_foreground=True,
            normalize_mask_loss=True,select_best_training=True,normal_weight=.05,optimise_estimated_poses=True,support_plane_weight=.1)
        with TemporaryDirectory() as folder:
            mesh,report=reconstruct(Scene(K,views,.065,.14),config,'cpu',folder)
            self.assertEqual(report['mesh_grid_resolution'],12)
            self.assertGreaterEqual(report['selected_iteration'],40)
            restored=mesh_from_checkpoint(Path(folder)/'transparent3d_scene_sdf.pt')
            np.testing.assert_allclose(np.asarray(restored.vertices),np.asarray(mesh.vertices),atol=1e-8)
            self.assertTrue(np.isfinite(np.asarray(mesh.vertices)).all())
            self.assertTrue((Path(folder)/'optimized_frames.json').is_file())
            for view,original in zip(views,original_poses):np.testing.assert_array_equal(view.pose,original)

    @unittest.skipUnless(torch.cuda.is_available(), 'Requires GPU access outside sandbox')
    def test_custom_cuda_renderer_backpropagates(self):
        vertices = torch.tensor([[-.1, -.1, 1.], [.1, -.1, 1.], [0., .15, 1.]], device='cuda', requires_grad=True)
        output = soft_silhouette(vertices, torch.tensor([[0, 1, 2]], device='cuda'), torch.eye(4, device='cuda'),
                                 torch.tensor([[80., 0, 24], [0, 80., 24], [0, 0, 1.]], device='cuda'), (48, 48))
        output.sum().backward(); self.assertTrue(torch.isfinite(vertices.grad).all())
        self.assertGreater(float(vertices.grad.abs().sum()), 0)


if __name__ == '__main__': unittest.main()
