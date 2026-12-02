"""Both learned models are local code, with random initialization only."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class ImageBlock(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.convolution = nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.ReLU(),
                                         nn.Conv2d(outputs, outputs, 3, padding=1), nn.ReLU())

    def forward(self, image):
        return self.convolution(image)


class GlassMaskNet(nn.Module):
    """Small encoder/decoder written for this project; emits foreground logits.

    Five inputs: normalized RGB, Canny, and optional empty-background difference. There is no
    model zoo, external backbone, pretrained state, or implicit download.
    """
    format_name = 'transparent3d-mask-v2'

    def __init__(self):
        super().__init__()
        self.fine = ImageBlock(5, 16)
        self.middle = ImageBlock(16, 32)
        self.coarse = ImageBlock(32, 64)
        self.decode_middle = ImageBlock(96, 32)
        self.decode_fine = ImageBlock(48, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, image):
        first = self.fine(image)
        second = self.middle(F.avg_pool2d(first, 2))
        third = self.coarse(F.avg_pool2d(second, 2))
        middle = self.decode_middle(torch.cat((F.interpolate(third, size=second.shape[-2:],
                                                              mode='bilinear', align_corners=False), second), 1))
        fine = self.decode_fine(torch.cat((F.interpolate(middle, size=first.shape[-2:],
                                                         mode='bilinear', align_corners=False), first), 1))
        return self.head(fine)


class ObjectSDF(nn.Module):
    """Scene-specific three-linear-layer field, SDF plus bounded grid displacement.

    Fourier coordinates and sphere residual initialization are documented
    project choices. Weights start randomly; the output head starts at zero
    to represent an enclosing sphere before fitting this scene's masks.
    """
    format_name = 'transparent3d-sdf-v1'

    def __init__(self, cell_size):
        super().__init__()
        self.cell_size = float(cell_size)
        self.field = nn.Sequential(nn.Linear(15, 96), nn.Softplus(beta=20),
                                   nn.Linear(96, 96), nn.Softplus(beta=20), nn.Linear(96, 4))
        nn.init.zeros_(self.field[-1].weight)
        nn.init.zeros_(self.field[-1].bias)

    def forward(self, points):
        encoded = torch.cat((points, torch.sin(math.pi*points), torch.cos(math.pi*points),
                             torch.sin(2*math.pi*points), torch.cos(2*math.pi*points)), -1)
        outputs = self.field(encoded)
        sdf = torch.linalg.vector_norm(points, dim=-1)-.8+.35*outputs[:, 0]
        delta = .2*self.cell_size*torch.tanh(outputs[:, 1:])
        return sdf, delta


def eikonal_loss(model, surface_points):
    if not len(surface_points):
        raise ValueError('Không có điểm zero-crossing để tính Eikonal.')
    points = surface_points if surface_points.requires_grad else surface_points.detach().requires_grad_(True)
    sdf, _ = model(points)
    gradient = torch.autograd.grad(sdf.sum(), points, create_graph=True)[0]
    return (gradient.norm(dim=-1)-1).square().mean()
