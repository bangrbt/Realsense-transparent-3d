"""From-scratch software smoke, not a benchmark of real transparent objects.

An eight-view hollow cup exercises segmentation/geometry. Three close views of
the same cup at higher resolution exercise actual ORB/PnP and background BA;
these local poses are checked separately from the full-orbit synthetic poses.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import open3d as o3d

from transparent3d.zero_label import generate_dataset,train_multitask
from transparent3d.annotations import predict_session
from transparent3d.scene import load_scene,read_json
from transparent3d.config import load_config,FitConfig
from transparent3d.reconstruction import reconstruct,mesh_from_checkpoint
from transparent3d.segmentation import LearnedSegmenter
from transparent3d.geometric_features import feature_maps
from transparent3d.geometry import orbit_pose,workspace_roi
from transparent3d.tracking import BackgroundTracker,pose_distance
from transparent3d.pose_refinement import extract_features,match_pair
from transparent3d.bundle_adjustment import bundle_from_edges
from transparent3d.auto_labels import mesh_labels
from transparent3d.auto_qc import check_scene
from transparent3d.evaluation import evaluate_geometry
from transparent3d.synthetic import glass_appearance


class ZeroLabelIntegrationTests(unittest.TestCase):
    def test_hollow_cup_network_pose_qc_field_export_and_evaluation(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);generate_dataset(root/'data',scenes=6,views=8,size=64)
            checkpoint=root/'transparent3d_mask_multitask.pt'
            trained=train_multitask(root/'data',checkpoint,epochs=32,batch_size=8)
            self.assertTrue(np.isfinite([row['loss'] for row in trained['history']]).all())
            source=root/'data/scenes/0000';config=load_config()
            config['segmentation']['automatic_checkpoint']=None
            config['segmentation']['min_area']=12;config['auto_qc']['enabled']=False
            config['pose_refinement']['enabled']=False
            result=predict_session(source,config,checkpoint,'cpu')
            self.assertEqual(result['predicted'],8);self.assertFalse(result['failed'])
            self.assertFalse((source/'labels.json').exists())
            predictions=read_json(source/'predictions.json')
            self.assertTrue(all(not row['human_reviewed'] for row in predictions.values()))
            scene=load_scene(source,config,checkpoint=checkpoint)
            self.assertTrue(all(v.normal is not None and v.boundary is not None for v in scene.views))
            reference=o3d.io.read_triangle_mesh(str(source/'reference.ply'))
            self.exercise_local_pose(reference,LearnedSegmenter(checkpoint,'cpu'))
            # Simulated handheld estimates start at the known full-orbit poses.
            # They are eligible for bounded joint corrections, not real pose GT.
            for view in scene.views:view.pose_source='rgbd_background_estimated'
            cfg=FitConfig(grid_resolution=8,image_size=32,iterations=12,hidden_width=48,
                workspace_bounds=True,auto_bounds=True,hull_initialization_steps=20,
                optimise_estimated_poses=True,support_plane_weight=.1,edt_weight=.03,
                predicted_normal_weight=.01,depth_weight=.05,narrow_band_export_resolution=16)
            with patch('open3d.io.read_triangle_mesh',side_effect=AssertionError('GT must not enter fitting')):
                mesh,report=reconstruct(scene,cfg,'cpu',root/'reconstruction')
            self.assertTrue(mesh.has_triangles());self.assertTrue(report['joint_pose_corrections']['applied'])
            self.assertFalse(report['depth_evidence']['interior_depth_used'])
            self.assertEqual(report['detail_supervision']['predicted_normal_views'],8)
            for extension in ('ply','obj'):self.assertTrue((root/f'reconstruction/mesh.{extension}').is_file())
            restored=mesh_from_checkpoint(root/'reconstruction/transparent3d_scene_sdf.pt')
            self.assertEqual(len(restored.triangles),len(mesh.triangles))
            _,qc=check_scene(scene,mesh,output=root/'qc.json')
            self.assertEqual(len(qc['views']),8);self.assertFalse(qc['independent_accuracy_verified'])
            metrics=evaluate_geometry(mesh,reference,samples=500)
            self.assertTrue(np.isfinite(metrics['chamfer_l1_mm']))
            self.assertTrue(np.isfinite(metrics['normal_angular_error_mean_deg']))

    def exercise_local_pose(self,mesh,predictor):
        rng=np.random.default_rng(17)
        texture=cv2.GaussianBlur(rng.integers(0,256,(1000,1000,3),dtype=np.uint8),(3,3),.6)
        K=np.array([[280.,0,160],[0,280.,120],[0,0,1.]])
        poses=[orbit_pose(.4+.04*i,.4,.35,.06) for i in range(3)]
        yy,xx=np.indices((240,320));rays=np.stack(((xx-160)/280,(yy-120)/280,np.ones((240,320))),-1)
        images=[];depths=[];backgrounds=[]
        for i,pose in enumerate(poses):
            origin=-pose[:3,:3].T@pose[:3,3];directions=rays@pose[:3,:3]
            z=-origin[2]/directions[:,:,2];points=origin+directions*z[...,None]
            background=cv2.remap(texture,((points[:,:,0]+1)*500).astype(np.float32),
                ((points[:,:,1]+1)*500).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
            mask,_,_=mesh_labels(mesh,(240,320),pose,K)
            images.append(glass_appearance(background,mask,17+i));backgrounds.append(background)
            depth=np.uint16(np.clip(z*1000,0,65535));depth[mask]=0;depths.append(depth)
        tracker=BackgroundTracker(K,np.zeros(5),.001,.08,.18)
        # Empty-table initialization has no glass depth holes.
        pose=poses[0];origin=-pose[:3,:3].T@pose[:3,3]
        table=np.uint16(np.clip((-origin[2]/(rays@pose[:3,:3])[:,:,2])*1000,0,65535))
        tracker.initialise(backgrounds[0],table,pose)
        estimates=[];features=[]
        for i,pose in enumerate(poses):
            neighbors=[dict(image=images[j],pose=poses[j]) for j in range(3) if j!=i]
            geometric,_=feature_maps(images[i],depths[i].astype(np.float32)*.001,K,pose,neighbors)
            roi=workspace_roi((240,320),pose,K,.08,.18)
            mask,_=predictor.segment(images[i],roi,geometric=geometric)
            estimate,quality=tracker.track(images[i],depths[i],object_mask=mask)
            self.assertTrue(quality['predicted_mask_excluded'])
            self.assertLess(pose_distance(estimate,pose)[0],.02)
            estimates.append(estimate)
            features.append(extract_features(str(i),images[i],depths[i],np.maximum(mask,roi),K,np.zeros(5),.001,2000,'orb'))
        edges=[]
        for i,j in ((0,1),(1,2),(0,2)):
            edge=match_pair(features[i],features[j],K,np.zeros(5));edge.update(i=i,j=j);edges.append(edge)
        refined,ba=bundle_from_edges(np.asarray(estimates),edges,K,np.zeros(5),max_points=80,max_evaluations=60)
        self.assertIn('applied',ba);np.testing.assert_array_equal(refined[0],estimates[0])
        self.assertGreater(ba.get('observations',0),24)


if __name__=='__main__':unittest.main()
