"""Metric registration and global loop consistency with known transforms."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from transparent3d.pose_refinement import rigid_alignment,robust_alignment,optimise_graph,initial_graph,optimise_support_graph,workspace_exclusion
from transparent3d.geometry import orbit_pose


class PoseRefinementTests(unittest.TestCase):
    def test_pose_foreground_exclusion_uses_geometry_without_labels(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from transparent3d.config import load_config
        from transparent3d.scene import write_json
        image=np.zeros((240,320,3),np.uint8);K=np.array([[300,0,160],[0,300,120],[0,0,1.]])
        record={'T_cam_from_world':orbit_pose(0,.5,.3,0).tolist()}
        with TemporaryDirectory() as folder:
            root=Path(folder);write_json(root/'labels.json',{'bad':'must never be consulted'})
            with patch('transparent3d.pose_refinement.read_json',side_effect=AssertionError('No labels needed')):
                mask=workspace_exclusion(root,record,image,K,load_config())
            self.assertEqual(mask.shape,image.shape[:2]);self.assertTrue(mask.any())
            self.assertTrue((mask==0).any())

    def test_observed_table_planes_control_height_and_tilt_despite_drifting_edges(self):
        truth=np.array([orbit_pose(a,.5,.3,0) for a in np.linspace(0,1.,8)])
        world=np.linalg.inv(truth);biased=world.copy()
        for index in range(1,len(truth)):
            biased[index,2,3]+=.005*index
            biased[index,:3,:3]=biased[index,:3,:3]@Rotation.from_rotvec([.006*index,0,0]).as_matrix()
        noisy=np.linalg.inv(biased)
        edges=[{'i':i,'j':i+1,'T':noisy[i+1]@np.linalg.inv(noisy[i]),'weight':1.} for i in range(7)]
        planes=[{'normal_camera':p[:3,2].tolist(),'camera_height_m':float(c[2,3])} for p,c in zip(truth,world)]
        result,_=optimise_graph(noisy,edges,support_planes=planes)
        corrected=np.linalg.inv(result)
        self.assertLess(float(np.median(abs(corrected[:,2,3]-world[:,2,3]))),.005)
        angles=np.arccos(np.clip(np.einsum('ni,ni->n',result[:,:3,2],truth[:,:3,2]),-1,1))
        self.assertLess(float(np.median(angles)),np.radians(.5))
        locked,_=optimise_support_graph(result,edges,planes)
        np.testing.assert_allclose(np.linalg.inv(locked)[:,2,3],world[:,2,3],atol=1e-8)
        np.testing.assert_allclose(locked[:,:3,2],truth[:,:3,2],atol=1e-8)
        np.testing.assert_allclose(locked[0],truth[0],atol=1e-8)

    def test_rigid_registration_handles_outliers_without_moving_the_scale(self):
        rng=np.random.default_rng(17);source=rng.uniform(-.3,.3,(150,3))
        T=np.eye(4);T[:3,:3]=Rotation.from_rotvec([.2,-.1,.15]).as_matrix();T[:3,3]=[.08,-.04,.02]
        target=source@T[:3,:3].T+T[:3,3]+rng.normal(0,.0005,source.shape);target[:35]=rng.uniform(-1,1,(35,3))
        fit,inliers=robust_alignment(source,target)
        self.assertGreater(inliers.sum(),110);np.testing.assert_allclose(fit,T,atol=.002)
        with self.assertRaises(ValueError):robust_alignment(source[:5],target[:5])

    def test_global_graph_removes_drift_with_a_fixed_metric_anchor(self):
        truth=np.array([orbit_pose(a,.5,.3,0) for a in np.linspace(0,1.,8)])
        noisy=truth.copy()
        for index in range(1,len(truth)):
            noisy[index,:3,3]+=[.008*index,-.003*index,.002*index]
            noisy[index,:3,:3]=Rotation.from_rotvec([.005*index,0,0]).as_matrix()@noisy[index,:3,:3]
        edges=[]
        for i in range(len(truth)):
            for j in range(i+1,len(truth)):
                if j-i<=2 or i==0:edges.append({'i':i,'j':j,'T':truth[j]@np.linalg.inv(truth[i]),'weight':1.})
        result,report=optimise_graph(noisy,edges)
        np.testing.assert_allclose(result[0],truth[0],atol=1e-10)
        np.testing.assert_allclose(result,truth,atol=1e-4)
        self.assertLess(report['cost'],1e-5)
        with self.assertRaises(ValueError): initial_graph(truth[0],edges[:1],len(truth))


if __name__=='__main__':unittest.main()
