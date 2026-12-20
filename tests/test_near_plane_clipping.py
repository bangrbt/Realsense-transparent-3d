import unittest
import torch
from transparent3d.rendering import clip_mesh_near_plane,project_vertices,hard_silhouette,soft_silhouette


class NearPlaneClippingTests(unittest.TestCase):
    def setUp(self):
        self.pose=torch.eye(4,dtype=torch.float64)
        self.K=torch.tensor([[20.,0,16],[0,20.,16],[0,0,1]],dtype=torch.float64)

    def test_crossing_mesh_matches_manually_clipped_polygon_and_has_finite_gradient(self):
        vertices=torch.tensor([[-.01,-.01,-.01],[.02,-.01,.04],[0,.02,.04]],dtype=torch.float64,requires_grad=True)
        faces=torch.tensor([[0,1,2]])
        clipped,triangles=clip_mesh_near_plane(vertices,faces,self.pose,near=.02)
        self.assertEqual(len(triangles),2);self.assertEqual(len(clipped),4)
        self.assertGreaterEqual(float(clipped[:,2].min()),.02-1e-12)
        manual=torch.stack((vertices[1],vertices[2],vertices[0]+.6*(vertices[2]-vertices[0]),vertices[0]+.6*(vertices[1]-vertices[0])))
        expected=hard_silhouette(project_vertices(manual,self.pose,self.K),torch.tensor([[0,1,2],[0,2,3]]),(32,32))
        actual=hard_silhouette(project_vertices(clipped,self.pose,self.K),triangles,(32,32))
        torch.testing.assert_close(actual,expected)
        (clipped.square().sum()).backward();self.assertTrue(torch.isfinite(vertices.grad).all())
        self.assertTrue((vertices.grad.abs().sum(1)>0).all())

    def test_adjacent_triangles_share_the_crossing_edge_intersection(self):
        vertices=torch.tensor([[-1.,-1.,-.1],[1.,-1.,.1],[1.,1.,.1],[-1.,1.,-.1]],dtype=torch.float64)
        clipped,triangles=clip_mesh_near_plane(vertices,torch.tensor([[0,1,2],[0,2,3]]),self.pose,near=.02)
        self.assertEqual(len(clipped),5);self.assertEqual(len(triangles),3)
        diagonal=vertices[0]+.6*(vertices[2]-vertices[0])
        match=((clipped-diagonal).abs().max(1).values<1e-12).nonzero().flatten()
        self.assertEqual(len(match),1);self.assertGreater(int((triangles==match[0]).sum()),1)

    def test_front_mesh_is_unchanged_and_raw_projection_keeps_its_guard(self):
        vertices=torch.tensor([[-.1,-.1,1.],[.1,-.1,1.],[0,.1,1.]],dtype=torch.float64)
        faces=torch.tensor([[0,1,2]]);clipped,triangles=clip_mesh_near_plane(vertices,faces,self.pose)
        self.assertIs(clipped,vertices);self.assertIs(triangles,faces)
        with self.assertRaises(ValueError):project_vertices(-vertices,self.pose,self.K)

    def test_all_behind_is_empty_and_crossing_soft_rasterizer_backpropagates(self):
        faces=torch.tensor([[0,1,2]])
        behind=torch.tensor([[-.1,0.,-.1],[.1,0.,-.1],[0.,.1,-.1]],dtype=torch.float64,requires_grad=True)
        empty=soft_silhouette(behind,faces,self.pose,self.K,(32,32));self.assertFalse(empty.any())
        empty.sum().backward();self.assertTrue(torch.isfinite(behind.grad).all())
        crossing=torch.tensor([[-.03,-.03,-.01],[.03,-.03,.15],[0,.03,.15]],dtype=torch.float64,requires_grad=True)
        mask=soft_silhouette(crossing,faces,self.pose,self.K,(32,32));mask.square().mean().backward()
        self.assertTrue(torch.isfinite(crossing.grad).all());self.assertGreater(float(crossing.grad.norm()),0)


if __name__=='__main__':unittest.main()
