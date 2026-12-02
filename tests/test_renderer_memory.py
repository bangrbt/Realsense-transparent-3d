"""Renderer minima must preserve gradients without saving dense pixel-edge graphs."""
import unittest
import torch
from transparent3d.rendering import contour_distance


class RendererMemoryTests(unittest.TestCase):
    def test_equal_distance_edges_preserve_averaged_gradients(self):
        pixels=torch.tensor([[0.,.7]],dtype=torch.float64)
        segments=torch.tensor([[[-1.,0.],[1.,0.]],[[-1.,0.],[1.,0.]]],dtype=torch.float64,requires_grad=True)
        result=contour_distance(pixels,segments,pixel_chunk=1,segment_chunk=1)
        result.sum().backward()
        torch.testing.assert_close(result,torch.sqrt(torch.tensor([.49+1e-6],dtype=torch.float64)))
        self.assertTrue(torch.isfinite(segments.grad).all())
        expected_y=-.7/float(result[0].detach())
        self.assertAlmostEqual(float(segments.grad[...,1].sum()),expected_y,places=10)
        torch.testing.assert_close(segments.grad[0],segments.grad[1])

    def test_tiled_distance_and_gradients_match_dense_reference(self):
        generator=torch.Generator().manual_seed(17)
        pixels=torch.randn(83,2,generator=generator,dtype=torch.float64)
        segments=torch.randn(19,2,2,generator=generator,dtype=torch.float64,requires_grad=True)
        a=segments[:,0];v=segments[:,1]-a
        t=(((pixels[:,None]-a)*v).sum(-1)/v.square().sum(-1).clamp_min(1e-8)).clamp(0,1)
        nearest=a+t[...,None]*v
        dense=((pixels[:,None]-nearest).square().sum(-1).amin(-1)+1e-6).sqrt()
        expected=torch.autograd.grad(dense.sum(),segments)[0]
        actual=contour_distance(pixels,segments,pixel_chunk=11,segment_chunk=7)
        gradient=torch.autograd.grad(actual.sum(),segments)[0]
        torch.testing.assert_close(actual,dense,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(gradient,expected,atol=1e-10,rtol=1e-10)

    def test_saved_autograd_storage_scales_with_pixels_instead_of_pixel_edge_pairs(self):
        generator=torch.Generator().manual_seed(31)
        pixels=torch.randn(2048,2,generator=generator)
        segments=torch.randn(157,2,2,generator=generator,requires_grad=True);saved=[]
        def pack(tensor):saved.append(tensor.numel());return tensor
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
            result=contour_distance(pixels,segments,pixel_chunk=128,segment_chunk=64)
            forward_saved=list(saved)
            result.sum().backward()
        self.assertTrue(torch.isfinite(segments.grad).all())
        self.assertLessEqual(max(forward_saved),2048*2)
        self.assertLess(sum(forward_saved),2048*80+len(segments)*20)


if __name__=='__main__':unittest.main()
