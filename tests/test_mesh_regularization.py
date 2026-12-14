import unittest
import torch
from transparent3d.mesh_regularization import adjacent_face_pairs, normal_consistency


class SurfaceRegularityTests(unittest.TestCase):
    def test_coplanar_faces_zero_and_fold_has_restoring_gradient(self):
        vertices = torch.tensor([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        faces = torch.tensor([[0, 1, 2], [0, 2, 3]])
        self.assertEqual(adjacent_face_pairs(faces).shape, (1, 2))
        self.assertAlmostEqual(float(normal_consistency(vertices, faces)), 0.)
        vertices[3, 2] = .5
        vertices.requires_grad_(True)
        loss = normal_consistency(vertices, faces); loss.backward()
        self.assertGreater(float(loss.detach()), 0.)
        self.assertTrue(torch.isfinite(vertices.grad).all())
        self.assertGreater(float(vertices.grad[3, 2]), 0.)

    def test_boundary_and_nonmanifold_edges_do_not_invent_neighbours(self):
        self.assertEqual(len(adjacent_face_pairs(torch.tensor([[0, 1, 2]]))), 0)
        self.assertEqual(len(adjacent_face_pairs(torch.tensor([[0, 1, 2], [1, 0, 3], [0, 1, 4]]))), 0)
