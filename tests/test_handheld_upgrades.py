import unittest
import cv2
import numpy as np
from transparent3d.bundle_adjustment import bundle_adjust
from transparent3d.auto_qc import classify_iou,coverage,check_scene
from transparent3d.geometry import orbit_pose
from transparent3d.tracking import BackgroundTracker
from types import SimpleNamespace


class HandheldUpgradeTests(unittest.TestCase):
    def test_qc_thresholds_and_missing_cavity_views(self):
        self.assertEqual(classify_iou(.9),'auto_accept');self.assertEqual(classify_iou(.75),'warning')
        self.assertEqual(classify_iou(.749),'auto_drop')
        with self.assertRaises(ValueError):classify_iou(.5,{'drop_iou':.9,'accept_iou':.8})
        with self.assertRaises(ValueError):classify_iou(float('nan'))
        report=coverage([SimpleNamespace(pose=orbit_pose(a)) for a in np.linspace(0,2*np.pi,8,endpoint=False)])
        self.assertEqual(report['high_elevation_views'],0)

    def test_qc_keeps_difficult_heldout_views_for_unbiased_evaluation(self):
        from unittest.mock import patch
        from transparent3d.scene import Scene,View
        import open3d as o3d
        K=np.array([[100.,0,32],[0,100.,32],[0,0,1.]])
        views=[]
        for i,angle in enumerate(np.linspace(0,2*np.pi,12,endpoint=False)):
            mask=np.zeros((64,64),np.uint8);mask[20:40,20:40]=1
            views.append(View(str(i),np.zeros((64,64,3),np.uint8),mask,orbit_pose(angle),{},sequence_index=i))
        scene=Scene(K,views,.1,.2);zero=np.zeros((64,64),bool)
        with patch('transparent3d.auto_qc.mesh_labels',return_value=(zero,None,None)):
            kept,report=check_scene(scene,o3d.geometry.TriangleMesh.create_box())
        self.assertEqual([v.name for v in kept.views],['4','9'])
        self.assertTrue(report['heldout_evaluation_views_never_removed'])
        self.assertFalse(report['safe_to_optimize'])
        self.assertTrue(report['views']['4']['retained_for_heldout_evaluation'])
        from transparent3d.quality import geometry_view_split
        train,test=geometry_view_split(kept.views,5)
        self.assertEqual(train,[]);self.assertEqual(test,[0,1])
        self.assertEqual(report['optimization_after']['views'],0)

    def test_mask_exclusion_dilates_before_orb_detection(self):
        K=np.array([[100.,0,64],[0,100.,48],[0,0,1.]])
        tracker=BackgroundTracker(K,np.zeros(5),.001,.1,.2)
        image=np.random.default_rng(17).integers(0,255,(96,128,3),dtype=np.uint8)
        mask=np.zeros((96,128),np.uint8);mask[30:60,40:80]=255
        pixels,_=tracker.features(image,object_mask=mask)
        if len(pixels):
            xy=np.rint(pixels).astype(int)
            excluded=cv2.dilate(mask,np.ones((25,25),np.uint8))
            self.assertFalse(excluded[xy[:,1],xy[:,0]].any())

    def test_segmentation_can_report_old_mesh_qc_but_reconstruction_still_blocks(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from tests.test_annotations import annotation_fixture
        from transparent3d.config import load_config
        from transparent3d.scene import load_scene
        import open3d as o3d
        with TemporaryDirectory() as tmp:
            root=Path(tmp);annotation_fixture(root);config=load_config()
            config['segmentation'].update(automatic_checkpoint=None,automatic_rgbd=False,projected_background=False)
            (root/'reconstruction').mkdir();(root/'reconstruction/mesh.ply').touch()
            unsafe=dict(safe_to_optimize=False,warnings=['insufficient coverage'])
            with patch('open3d.io.read_triangle_mesh',return_value=o3d.geometry.TriangleMesh.create_box()),patch(
                    'transparent3d.auto_qc.check_scene',side_effect=lambda scene,*a,**kw:(scene,unsafe)):
                with self.assertRaisesRegex(ValueError,'Auto-QC'):load_scene(root,config)
                inspected=load_scene(root,config,qc_report_only=True)
                self.assertFalse(inspected.auto_qc['safe_to_optimize'])
                self.assertEqual(len(inspected.views),3)

    def test_bundle_adjustment_anchors_camera_and_reduces_reprojection(self):
        rng=np.random.default_rng(17);K=np.array([[180.,0,80],[0,180.,60],[0,0,1.]])
        points=rng.uniform([-.15,-.15,0],[.15,.15,.08],(25,3))
        poses=np.array([orbit_pose(a,.5,.3,.02) for a in (0,.2,.4)])
        observations=[]
        for i,p in enumerate(poses):
            uv=cv2.projectPoints(points,cv2.Rodrigues(p[:3,:3])[0],p[:3,3],K,np.zeros(5))[0].reshape(-1,2)
            observations.extend((i,j,*xy) for j,xy in enumerate(uv))
        noisy=poses.copy();noisy[1:,0,3]+=.004
        corrected,report=bundle_adjust(noisy,points,observations,K,np.zeros(5),max_evaluations=100)
        np.testing.assert_array_equal(corrected[0],noisy[0])
        self.assertTrue(report['applied'],report)
        self.assertLess(report['median_reprojection_px_after'],report['median_reprojection_px_before'])
        self.assertFalse(report['heldout_matches_used'])
        fallback,report=bundle_adjust(noisy,points,observations,K,np.zeros(5),max_evaluations=1)
        self.assertFalse(report['applied']);np.testing.assert_array_equal(fallback,noisy)


if __name__=='__main__':unittest.main()
