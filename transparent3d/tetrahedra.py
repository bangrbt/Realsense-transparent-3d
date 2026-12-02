"""Marching tetrahedra implemented locally using sign partitions, with autograd."""
from itertools import combinations
import torch


class Tetrahedra:
    def __init__(self, resolution, device='cpu'):
        if not 6 <= resolution <= 64:
            raise ValueError('Độ phân giải tứ diện cần 6–64.')
        self.resolution = resolution
        axis = torch.linspace(-1., 1., resolution+1, device=device)
        self.points = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)
        n = resolution+1
        origins = torch.cartesian_prod(*(torch.arange(resolution, device=device),)*3)
        base = origins[:, 0]*n*n+origins[:, 1]*n+origins[:, 2]
        offsets = torch.tensor([0, 1, n, n+1, n*n, n*n+1, n*n+n, n*n+n+1], device=device)
        pattern = torch.tensor([[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7],
                                [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]], device=device)
        self.cells = (base[:, None, None]+offsets[pattern]).reshape(-1, 4)
        local = list(combinations(range(4), 2))
        self.local_edges = torch.tensor(local, device=device)
        edges = self.cells[:, self.local_edges].reshape(-1, 2).sort(-1).values
        self.edges, inverse = torch.unique(edges, dim=0, return_inverse=True)
        self.cell_edges = inverse.reshape(-1, 6)
        table = torch.full((16, 6), -1, dtype=torch.long, device=device)
        count = torch.zeros(16, dtype=torch.long, device=device)
        for code in range(1, 15):
            inside = [i for i in range(4) if code & (1 << i)]
            outside = [i for i in range(4) if i not in inside]
            if len(inside) == 2:
                a, b = inside; c, d = outside
                crossing = [(a, c), (a, d), (b, c), (a, d), (b, d), (b, c)]
            else:
                lone, others = (inside, outside) if len(inside) == 1 else (outside, inside)
                crossing = [(lone[0], other) for other in others]
            table[code, :len(crossing)] = torch.tensor([local.index(tuple(sorted(e))) for e in crossing], device=device)
            count[code] = len(crossing)//3
        self.table, self.count = table, count

    def surface(self, positions, sdf):
        negative = sdf < 0
        crossed = negative[self.edges[:, 0]] != negative[self.edges[:, 1]]
        endpoints = self.edges[crossed]
        if len(endpoints) == 0:
            raise ValueError('SDF không còn bề mặt. Giảm learning_rate hoặc kiểm tra ROI/mask/pose.')
        values = sdf[endpoints]
        ratio = values[:, 0]/(values[:, 0]-values[:, 1])
        vertices = positions[endpoints[:, 0]]+ratio[:, None]*(positions[endpoints[:, 1]]-positions[endpoints[:, 0]])
        mapping = torch.full((len(self.edges),), -1, dtype=torch.long, device=sdf.device)
        mapping[crossed] = torch.arange(len(endpoints), device=sdf.device)
        code = (negative[self.cells].long()*torch.tensor([1, 2, 4, 8], device=sdf.device)).sum(-1)
        active = self.count[code] > 0
        selected = mapping[self.cell_edges[active]].gather(1, self.table[code[active]].clamp_min(0))
        two = self.count[code[active]] == 2
        triangles = torch.cat((selected[:, :3], selected[two, 3:]), 0)
        # Consistent orientation follows the negative -> positive SDF direction.
        signs = negative[self.cells[active]].to(positions.dtype)
        cell_positions = positions[self.cells[active]]
        inner = (cell_positions*signs[..., None]).sum(1)/signs.sum(1, keepdim=True)
        outer = (cell_positions*(1-signs[..., None])).sum(1)/(1-signs).sum(1, keepdim=True)
        normals = torch.cross(vertices[triangles[:, 1]]-vertices[triangles[:, 0]],
                              vertices[triangles[:, 2]]-vertices[triangles[:, 0]], dim=-1)
        directions = torch.cat((outer-inner, (outer-inner)[two]), 0)
        reverse = (normals*directions).sum(-1) < 0
        triangles = torch.where(reverse[:, None], triangles[:, [0, 2, 1]], triangles)
        return vertices, triangles
