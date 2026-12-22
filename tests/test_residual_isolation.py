import unittest
import numpy as np
import open3d as o3d
from transparent3d.isolation_3d import distances,render
from transparent3d.contour_field import stabilize_round_sections


class ResidualIsolationTests(unittest.TestCase):
    def test_identical_mesh_region_metrics_and_topology(self):
        mesh=o3d.geometry.TriangleMesh.create_box(.02,.02,.12)
        d=distances(mesh,mesh,samples=400)
        self.assertLess(d['regions']['all']['mean_mm'],1e-3)
        self.assertLess(d['regions']['body20_90']['p95_mm'],1e-3)
        self.assertIsNotNone(d['regions']['bottom_lt20'])
        self.assertEqual(d['fscore_mm']['1']['fscore'],1.)
        self.assertTrue(d['watertight'])
        self.assertEqual(d['self_intersection_pairs'],0)

    def test_orthographic_views_keep_scale(self):
        mesh=o3d.geometry.TriangleMesh.create_box(.02,.02,.12)
        im=render(mesh,title='unit');side=render(mesh,True,title='unit')
        self.assertEqual(im.shape,(545,300,3))
        self.assertEqual(side.shape,im.shape)
        shifted=o3d.geometry.TriangleMesh(mesh).translate([.03,0,0])
        a=(im[65:]!=245).any(2)
        b=(render(shifted,title='unit')[65:]!=245).any(2)
        delta=np.where(b)[1].mean()-np.where(a)[1].mean()
        self.assertAlmostEqual(delta,50,delta=2)

    def test_slice_stabilizer_does_not_force_130_or_mutate_input(self):
        axes=[np.arange(-.03,.031,.001,dtype='f'),np.arange(-.03,.031,.001,dtype='f'),np.arange(0,.06,.001,dtype='f')]
        x,y,z=np.meshgrid(*axes,indexing='ij')
        field=np.maximum(np.hypot(x,y)-(.023+.0002*np.sin(z*300)),np.maximum(.004-z,z-.054))
        old=field.copy()
        result,count=stabilize_round_sections(field,axes)
        np.testing.assert_array_equal(field,old)
        self.assertTrue(np.isfinite(result).all())
        self.assertGreater(count,0);self.assertLessEqual(count,len(axes[2]))
