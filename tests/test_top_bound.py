import functools,unittest
from types import SimpleNamespace
import cv2
import numpy as np
import open3d as o3d
from transparent3d.config import FitConfig
from transparent3d.contour_field import consensus
from transparent3d.evaluation import raycast_silhouettes
from transparent3d.geometry_router import RoutingPolicy,contour_surface
from transparent3d.top_bound import estimate_top,message,rim_is_top,section_radius

K=np.array([[300.,0,160],[0,300.,120],[0,0,1]])
RINGS=(27,45,65)


def camera(elevation,azimuth,target=(0,0,.05),distance=.42):
    e=np.radians(elevation);c=distance*np.array([np.cos(e)*np.cos(azimuth),np.cos(e)*np.sin(azimuth),np.sin(e)])
    z=np.array(target)-c;z/=np.linalg.norm(z);x=np.cross(z,[0,0,1.]);x/=np.linalg.norm(x)
    T=np.eye(4);T[:3,:3]=[x,np.cross(z,x),z];T[:3,3]=-T[:3,:3]@c
    return T


def solid(profile):
    """Convex solid of revolution through (radius, z) pairs, metres."""
    a=np.linspace(0,2*np.pi,64,endpoint=False)
    points=np.concatenate([np.column_stack((r*np.cos(a),r*np.sin(a),np.full(64,z))) for r,z in profile])
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points)).compute_convex_hull()[0]


def dome(radius,start,rise):
    return solid([(radius,0),*[(max(radius*np.sqrt(1-t*t),1e-5),start+rise*t) for t in np.linspace(0,1,10)]])


SHAPES=dict(cup=lambda:solid([(.033,0),(.033,.1)]),dome=lambda:dome(.04,.075,.025),shallow=lambda:dome(.035,.09,.010))


@functools.lru_cache(None)
def scene(shape,rings=RINGS,shift=0.):
    poses=[camera(e,a) for e in rings for a in np.linspace(0,2*np.pi,8,endpoint=False)+e]
    masks=raycast_silhouettes(SHAPES[shape](),[((240,320),p) for p in poses],K);rng=np.random.default_rng(3);views=[]
    for i,(m,p) in enumerate(zip(masks,poses)):
        p=p.copy();p[:3,3]+=rng.normal(0,shift,3) if shift else 0
        views.append(SimpleNamespace(name=str(i),mask=m.astype('u1')*255,pose=p,valid_mask=None))
    return SimpleNamespace(K=K,views=views,radius=.06,height=.14)


@functools.lru_cache(None)
def result(shape,constrain=True,rim=None,rings=RINGS,shift=0.):
    s=scene(shape,rings,shift);observed=None if rim is None else dict(accepted=True,height_m=rim)
    mesh,info=contour_surface(s,range(len(s.views)),policy=RoutingPolicy(fine_step_m=.0015),constrain_top=constrain,rim=observed)
    return 1000*np.asarray(mesh.vertices)[:,2].max(),mesh,info['top_constraint']


class TopBoundTests(unittest.TestCase):
    def test_false_cap_over_flat_opening_is_removed(self):
        before,_,off=result('cup',False);after,mesh,report=result('cup')
        self.assertEqual(off['reason'],'disabled');self.assertGreater(before,104)
        self.assertTrue(report['applied'],report);self.assertAlmostEqual(after,100,delta=1.5)
        self.assertTrue(mesh.is_watertight());self.assertFalse(report['manual_dimensions_used'])
        self.assertIsNone(message(report))

    def test_only_the_cap_changes(self):
        a,b=result('cup',False)[1],result('cup')[1]
        for z in (.02,.05,.08):self.assertAlmostEqual(section_radius(a,z),section_radius(b,z),delta=1e-5)

    def test_rounded_top_is_never_clipped(self):
        before=result('dome',False)[0]
        for rim in (None,.08,.12):
            after,_,report=result('dome',rim=rim)
            self.assertFalse(report['applied'],report);self.assertEqual(before,after)

    def test_shallow_dome_needs_rgb_confirmation(self):
        _,_,report=result('shallow')
        self.assertFalse(report['applied'],report);self.assertGreater(report['roundness_ratio'],.25)

    def test_narrow_elevations_cannot_separate_flat_from_rounded(self):
        rings=(38,40,42);_,_,report=result('cup',rings=rings)
        self.assertFalse(report['applied']);self.assertEqual(report['reason'],'elevation_range_cannot_separate_flat_from_rounded')
        self.assertIn('khoảng',message(report))
        after,_,report=result('cup',rim=.1,rings=rings)
        self.assertTrue(report['applied']);self.assertAlmostEqual(after,100,delta=2)

    def test_conflicting_poses_are_refused(self):
        s=scene('cup',shift=.012);small=solid([(.02,0),(.02,.06)]);report=estimate_top(small,s.views,K)
        self.assertEqual(report['reason'],'hull_does_not_cover_masks');self.assertIn('Chưa kiểm được',message(report))
        self.assertEqual(estimate_top(small,s.views[:5],K)['reason'],'too_few_views')

    def test_rgb_circle_must_agree_with_silhouettes(self):
        report=result('cup',rim=.112)[2]
        self.assertFalse(report['applied']);self.assertEqual(report['reason'],'rgb_rim_above_silhouette_bound')
        report=result('cup')[2]
        self.assertFalse(rim_is_top(dict(height_m=.07),report));self.assertTrue(rim_is_top(dict(height_m=.098),report))

    def test_section_radius_of_known_cylinder(self):
        self.assertAlmostEqual(section_radius(SHAPES['cup'](),.05),.033,delta=2e-4)

    def test_lattice_wider_than_opencv_limit(self):
        s=scene('cup');x=np.linspace(-.1,.1,190,dtype='f');z=np.array([.03,.06],'f')
        field=consensus([x,x,z],s.views[:12],K);self.assertEqual(field.shape,(190,190,2))
        part=consensus([x[90:100],x,z],s.views[:12],K);np.testing.assert_allclose(field[90:100],part,atol=1e-7)

    def test_setting_is_off_unless_requested(self):
        self.assertFalse(FitConfig.from_dict({}).silhouette_top_constraint)
        with self.assertRaises(ValueError):FitConfig.from_dict(dict(silhouette_top_constraint=1))


if __name__=='__main__':unittest.main()
