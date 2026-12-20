import unittest
import numpy as np
import torch
import open3d as o3d
from transparent3d.tetrahedra import Tetrahedra
from transparent3d.narrow_band import NarrowBandGrid
from transparent3d.detail_losses import edt_loss,refractive_extension
from transparent3d.evaluation import evaluate_geometry,make_mesh
from transparent3d.depth_constraints import reliable_depth


class DetailEvaluationTests(unittest.TestCase):
    def test_glass_depth_is_disabled_by_default(self):
        # The disabled gate must not even read a depth-bearing scene.
        result=reliable_depth(None,[])
        self.assertEqual(len(result.view_ids),0);self.assertFalse(result.report['interior_depth_used'])

    def test_edt_pushes_missing_foreground_and_excess_background(self):
        pred=torch.tensor([.2,.8],requires_grad=True);target=torch.tensor([1.,0.])
        loss=edt_loss(pred,target,torch.tensor([.5,.5]));loss.backward()
        self.assertLess(float(pred.grad[0]),0);self.assertGreater(float(pred.grad[1]),0)
        with self.assertRaises(ValueError):refractive_extension(None,1,surface=pred)

    def test_narrow_band_surface_is_conforming_and_watertight(self):
        coarse=Tetrahedra(12);sdf=coarse.points.norm(dim=-1)-.55
        band=NarrowBandGrid(coarse,sdf,24,.02);fine=Tetrahedra(24)
        vertices,faces=band.surface(band.points,band.points.norm(dim=-1)-.55)
        dense_vertices,dense_faces=fine.surface(fine.points,fine.points.norm(dim=-1)-.55)
        self.assertLess(len(band.points),len(fine.points));self.assertEqual(len(faces),len(dense_faces))
        mesh=make_mesh(vertices.numpy(),faces.numpy());self.assertTrue(mesh.is_watertight());self.assertFalse(mesh.is_self_intersecting())

    def test_registration_metrics_and_explicit_region_filters_keep_metric_scale(self):
        reference=o3d.geometry.TriangleMesh.create_box(.04,.05,.1)
        prediction=o3d.geometry.TriangleMesh(reference).translate((.015,-.01,0))
        original=np.asarray(prediction.vertices).copy()
        region={'rim':{'prediction':{'min':[-.1,-.1,.07],'max':[.1,.1,.12]},
                       'reference':{'min':[-.1,-.1,.07],'max':[.1,.1,.12]}}}
        result=evaluate_geometry(prediction,reference,align=True,regions=region,samples=500)
        self.assertLess(result['aligned']['chamfer_l1_mm'],result['raw']['chamfer_l1_mm'])
        self.assertEqual(result['registration']['scale'],1.)
        self.assertIn('normal_angular_error_mean_deg',result['regions']['rim'])
        np.testing.assert_array_equal(original,np.asarray(prediction.vertices))


if __name__=='__main__':unittest.main()
