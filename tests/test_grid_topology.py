import unittest
import torch
from transparent3d.tetrahedra import Tetrahedra


class GridTopologyTests(unittest.TestCase):
    def test_structured_edges_match_previous_dense_construction_exactly(self):
        for resolution in [6,8,12]:
            grid=Tetrahedra(resolution)
            dense=grid.cells[:,grid.local_edges].reshape(-1,2).sort(-1).values
            edges,inverse=torch.unique(dense,dim=0,return_inverse=True)
            torch.testing.assert_close(grid.edges,edges,rtol=0,atol=0)
            torch.testing.assert_close(grid.cell_edges,inverse.reshape(-1,6),rtol=0,atol=0)
