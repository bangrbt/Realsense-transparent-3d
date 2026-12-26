import itertools,unittest
from fractions import Fraction
from unittest.mock import patch
import numpy as np
import open3d as o3d
from transparent3d.contour_field import extract_surface
from transparent3d.mesh_check import _exact_pair,_exact_side,_integers,is_self_intersecting,is_watertight,self_intersecting_pairs,topology


def exhaustive(vertices,faces):
    """Every pair decided with rational numbers: slow, but the reference."""
    found=set()
    for a,b in itertools.combinations(range(len(faces)),2):
        shared=np.argwhere(faces[a][:,None]==faces[b][None])
        if len(shared)<2 and _exact_pair(vertices[faces[a]],vertices[faces[b]],tuple(shared[0]) if len(shared) else None):found.add((a,b))
    return found


def sphere(x=0.):return o3d.geometry.TriangleMesh.create_sphere(.03,20).translate((x,0,0))


class MeshCheckTests(unittest.TestCase):
    def test_grid_search_equals_the_exhaustive_exact_answer(self):
        rng=np.random.default_rng(0)
        for kind in range(6):
            vertices=rng.normal(size=(24,3))*.05
            if kind%3==1:vertices=np.round(vertices,2)               # exact touches, coplanar faces
            if kind%3==2:vertices=vertices*[1,1,1e-4]                # nearly flat
            faces=np.array([rng.choice(24,3,False) for _ in range(30)])
            mine={tuple(sorted(map(int,p))) for p in self_intersecting_pairs(vertices,faces)}
            self.assertEqual(mine,exhaustive(vertices,faces),kind);self.assertTrue(mine)

    def test_integers_keep_every_sign_of_the_rational_value(self):
        rng=np.random.default_rng(1);points=rng.normal(size=(200,4,3))*10.**rng.integers(-12,3,(200,4,3))
        points[::3,3]=points[::3,0]+(points[::3,1]-points[::3,0])*.5;points[::5,:,2]=.1;points[7]=0
        for p in points:self.assertEqual(_exact_side(*_integers(p)),_exact_side(*[[Fraction(float(x)) for x in q] for q in p]))

    def test_same_surface_is_searched_once(self):
        mesh=sphere(.123)
        with patch('transparent3d.mesh_check.self_intersecting_pairs',wraps=self_intersecting_pairs) as search:
            for _ in range(3):self.assertEqual(topology(mesh),(True,False))
            self.assertEqual(search.call_count,1);self.assertEqual(topology(mesh+sphere(.13)),(False,True));self.assertEqual(search.call_count,2)

    def test_overlapping_and_separate_spheres(self):
        self.assertTrue(is_watertight(sphere()));self.assertEqual(topology(sphere()+sphere(.0601)),(True,False))
        for shift in (.01,.059):self.assertEqual(topology(sphere()+sphere(shift)),(False,True))

    def test_open_surface_is_not_closed_and_fold_through_a_corner_is_found(self):
        mesh=sphere();mesh.remove_triangles_by_index([5]);self.assertEqual(topology(mesh),(False,False))
        # Two faces share corner 0; the far edge of the second pierces the first.
        points=np.array([[0,0,0],[1,0,0],[0,1,0],[.4,.4,1],[.2,.2,-1]],float)
        self.assertEqual(self_intersecting_pairs(points,np.array([[0,1,2],[0,3,4]])).tolist(),[[0,1]])

    def test_surface_marched_through_disjoint_cells_has_no_crossing(self):
        axes=[np.linspace(-.04,.04,33,dtype=np.float32),np.linspace(-.04,.04,33,dtype=np.float32),np.linspace(-.01,.1,45,dtype=np.float32)]
        x,y,z=np.meshgrid(*axes,indexing='ij')
        field=np.maximum(np.maximum(np.hypot(x-.0003,y+.0007)-(.0255+.068*z),-z-.001),z-.0781)
        mesh,_=extract_surface(field,axes,None);self.assertFalse(is_self_intersecting(mesh));self.assertTrue(is_watertight(mesh))


if __name__=='__main__':unittest.main()
