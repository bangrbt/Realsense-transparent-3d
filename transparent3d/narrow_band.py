"""Conforming fine lattice restricted to a coarse SDF band; export-only opt-in.

All retained cubes have identical refinement and share global lattice vertices.
No mixed-resolution faces or T-junctions are introduced. This samples an already
learned field more densely; it cannot establish unobserved glass wall thickness.
"""
import torch
from torch.nn import functional as F
from transparent3d.tetrahedra import Tetrahedra


@torch.no_grad()
def evaluate_field(model,points,chunk=32768):
    outputs=[model(block) for block in points.split(chunk)]
    return torch.cat([o[0] for o in outputs]),torch.cat([o[1] for o in outputs])


class NarrowBandGrid(Tetrahedra):
    def __init__(self,coarse,sdf,resolution,epsilon=.12):
        device=coarse.points.device
        super().__init__(6,device)
        if not coarse.resolution<=resolution<=96:raise ValueError('Độ phân giải narrow-band không hợp lệ.')
        self.resolution=resolution;c=coarse.resolution
        field=sdf.detach().reshape(c+1,c+1,c+1)
        corners=torch.stack([field[i:i+c,j:j+c,k:k+c] for i in range(2) for j in range(2) for k in range(2)])
        active=(corners.abs().amin(0)<epsilon)|((corners.amin(0)<0)&(corners.amax(0)>0))
        band=F.interpolate(active.float()[None,None],size=(resolution,)*3,mode='nearest')
        band=F.max_pool3d(band,5,stride=1,padding=2)[0,0]>0
        origins=band.nonzero();n=resolution+1
        if not len(origins):raise ValueError('Không có zero-crossing cho narrow-band.')
        offsets=torch.tensor([[i,j,k] for i in range(2) for j in range(2) for k in range(2)],device=device)
        xyz=origins[:,None]+offsets
        ids=xyz[:,:,0]*n*n+xyz[:,:,1]*n+xyz[:,:,2]
        unique,inverse=torch.unique(ids,sorted=True,return_inverse=True)
        points=torch.stack((unique//(n*n),(unique//n)%n,unique%n),-1)
        self.points=points.float()*(2/resolution)-1
        pattern=torch.tensor([[0,1,3,7],[0,3,2,7],[0,2,6,7],[0,6,4,7],[0,4,5,7],[0,5,1,7]],device=device)
        self.cells=inverse.reshape(-1,8)[:,pattern].reshape(-1,4)
        pairs=self.cells[:,self.local_edges].sort(-1).values
        self.edges,mapping=torch.unique(pairs.reshape(-1,2),dim=0,sorted=True,return_inverse=True)
        self.cell_edges=mapping.reshape(-1,6)
        self.report=dict(strategy='uniform_fine_lattice_with_coarse_band_culling',epsilon=epsilon,
                         resolution=resolution,retained_cubes=len(origins),total_fine_cubes=resolution**3,
                         retained_vertices=len(unique),thin_wall_accuracy_verified=False)
