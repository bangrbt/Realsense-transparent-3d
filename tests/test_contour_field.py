import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from transparent3d.mesh_check import topology
import torch

from transparent3d.scene import View, write_json, write_image
from transparent3d.contour_field import consensus, extract_surface, stabilize_round_sections, refine
from transparent3d.contour_support import ContourSupport, context, digest
from transparent3d.reconstruction import training_view
from transparent3d.public_scene_adaptation import augment, contour_loss


class ContourTests(unittest.TestCase):
    def test_subpixel_coverage_conserves_strip_and_ignores_missing_pixels(self):
        mask=np.zeros((64,64),np.uint8)
        mask[:,31]=255
        view=View('strip',None,mask,np.eye(4),{})
        target=training_view(view,np.eye(3),32,'cpu')
        self.assertAlmostEqual(float(target['target'].sum()),16.)
        view.valid_mask=mask
        observed=training_view(view,np.eye(3),32,'cpu')
        self.assertEqual(float(observed['target'][4,15]),1.)
        self.assertEqual(float(observed['valid_mask'][4,15]),.5)
        image=np.zeros((64,64,3),np.uint8)
        _,row=augment(dict(image=image,mask=mask),32,np.random.default_rng(11),detail=True)
        self.assertEqual(float(row['mask'].sum()),16.)
        out={k:torch.zeros((1,1,32,32),requires_grad=True) for k in row}
        contour_loss(out,{k:torch.tensor(v[None]) for k,v in row.items()}).backward()
        self.assertTrue(torch.isfinite(out['mask'].grad).all())

    def test_observation_outlier_does_not_carve_and_unknown_is_not_background(self):
        K=np.array([[100.,0,20],[0,100.,20],[0,0,1.]])
        mask=np.zeros((40,40),np.uint8)
        mask[8:32,8:32]=1
        axes=[np.array(v,np.float32) for v in ([-.15,0,.15],[0],[1])]
        view=View('good',None,mask,np.eye(4),{})
        bad=View('bad',None,1-mask,np.eye(4),{})
        values=consensus(axes,[view]*39+[bad],K).ravel()
        self.assertTrue(values[0]>0 and values[1]<0 and values[2]>0)
        view.valid_mask=np.zeros_like(mask)
        self.assertTrue(np.isnan(consensus(axes,[view]*30,K)).all())

    def test_disconnected_lattice_preserves_two_components_and_orientation(self):
        x=np.linspace(-2,2,38,dtype=np.float32)
        a,b,c=np.meshgrid(x,x,x,indexing='ij')
        # Two signed distance fields in metres, centred at +/-10 mm.
        field=np.sqrt((abs(a)-1)**2+b*b+c*c)-.45
        mesh,_=extract_surface(field*.01,[x*.01]*3)
        self.assertTrue(mesh.is_watertight())
        self.assertEqual(len(mesh.cluster_connected_triangles()[1]),2)
        mesh.compute_triangle_normals()
        centers=np.asarray(mesh.vertices)[np.asarray(mesh.triangles)].mean(1)
        centers[:,0]-=.01*np.sign(centers[:,0])
        self.assertTrue((np.sum(centers*np.asarray(mesh.triangle_normals),axis=1)>0).all())

    def test_handle_and_elliptical_body_are_not_forced_to_circle(self):
        x=np.linspace(-2,2,65)
        a,b,c=np.meshgrid(x,x,x,indexing='ij')
        for field in (a*a+3*b*b-1,abs(a*a+b*b-1)-.22):
            result,count=stabilize_round_sections(field,[x]*3)
            self.assertEqual(count,0)
            np.testing.assert_array_equal(field,result)

    def test_support_projection_obeys_roi_and_rejects_changed_source(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/'contour_support'
            folder.mkdir()
            records=[dict(stem='a')]
            write_json(root/'frames.json',records)
            write_json(root/'intrinsics.json',{})
            write_json(root/'workspace.json',{})
            shape=(40,40)
            projection=np.zeros(shape,np.uint8)
            projection[8:32,8:32]=255
            for name in ('color','roi'):
                (root/name).mkdir()
                write_image(root/name/'a.png',projection)
            path=folder/'a.png'
            write_image(path,projection)
            model=root/'model.pt'
            model.write_bytes(b'test')
            info=context(root,model,records,5)
            info.update(projections={'a':digest(path)})
            write_json(folder/'manifest.json',info)
            support=ContourSupport(root,model,records,5)
            roi=np.full(shape,255,np.uint8)
            roi[:,20:]=0
            initial=np.zeros(shape,np.uint8)
            initial[2,2]=255
            result,_=support.apply('a',initial,roi,{})
            self.assertTrue(result[16,16])
            self.assertFalse(result[:,20:].any() or result[2,2])
            write_image(path,initial)
            with self.assertRaises(ValueError):
                support.apply('a',initial,roi,{})
            write_image(root/'color/a.png',initial)
            with self.assertRaises(ValueError):
                ContourSupport(root,model,records,5)

    def test_handheld_and_sparse_views_skip_calibrated_refinement(self):
        from transparent3d.scene import Scene
        for source,n in [('calibrated',10),('rgbd_background_estimated',30)]:
            views=[View(str(i),None,None,np.eye(4),{},pose_source=source) for i in range(n)]
            scene=Scene(np.eye(3),views,.1,.2)
            prior=object()
            result,info=refine(prior,scene,range(n),None,None,True,None)
            self.assertIs(result,prior)
            self.assertFalse(info['accepted'])

    def test_calibrated_refinement_ignores_heldout_and_checks_improvement(self):
        import open3d as o3d
        from transparent3d.geometry import orbit_pose
        from transparent3d.evaluation import raycast_silhouettes
        from transparent3d.scene import Scene
        center=np.array([0.,0.,.015])
        truth=o3d.geometry.TriangleMesh.create_sphere(.012).translate(center)
        prior=o3d.geometry.TriangleMesh.create_sphere(.016).translate(center)
        K=np.array([[250.,0.,72.],[0.,250.,72.],[0.,0.,1.]])
        poses=[orbit_pose(a,.12,.03+.05*(i%2),.015)
               for i,a in enumerate(np.linspace(0,2*np.pi,30,endpoint=False))]
        masks=raycast_silhouettes(truth,[((144,144),p) for p in poses],K)
        views=[View(str(i),None,np.uint8(m),p,{}) for i,(p,m) in enumerate(zip(poses,masks))]
        views.append(View('test',None,None,None,{},geometry_holdout=True))
        scene=Scene(K,views,.03,.04)
        # Legacy circular refinement is now an explicit opt-in. Keep its
        # historical geometry/accuracy contract separate from clean contour_off.
        result,info=refine(prior,scene,range(len(poses)),center,.03,False,None,stabilize=True)
        self.assertTrue(info['accepted'],info)
        self.assertEqual(topology(result),(True,False))   # Open3D reports pairs here that do not touch
        self.assertGreater(info['refined_train_iou_stride2'],info['prior_train_iou_stride2'])
        error=abs(np.linalg.norm(np.asarray(result.vertices)-center,axis=1)-.012)
        self.assertLess(float(np.mean(error)),.001)
        unchanged,rejection=refine(truth,scene,range(len(poses)),center,.03,False,None,stabilize=True)
        self.assertIs(unchanged,truth)
        self.assertEqual(rejection['reason'],'no_train_improvement')
