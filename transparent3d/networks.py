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


class Transparent3DMaskNet(nn.Module):
    """Small encoder/decoder; legacy mask logits or mask/boundary/normal heads.

    Legacy: RGB, Canny, background difference. Multitask: seven explainable
    RGB/gradient/homography/depth-anomaly channels. There is no
    model zoo, external backbone, pretrained state, or implicit download.
    """
    format_name = 'transparent3d-mask-v2'

    def __init__(self, input_channels=5, multitask=False, context=False, normalized=False):
        super().__init__()
        if input_channels not in (5,7):raise ValueError('MaskNet chỉ hỗ trợ schema 5 hoặc 7 kênh.')
        self.input_channels=input_channels;self.multitask=bool(multitask)
        self.format_name='transparent3d-mask-multitask-v1' if multitask else type(self).format_name
        self.has_context=bool(context)
        if context and (input_channels!=7 or not multitask):raise ValueError('Context MaskNet cần schema đa nhiệm 7 kênh.')
        if context:self.format_name='transparent3d-mask-multitask-v2'
        self.fine = ImageBlock(input_channels, 16)
        self.middle = ImageBlock(16, 32)
        self.coarse = ImageBlock(32, 64)
        if context:
            layers=[]
            for dilation in (2,4,8):
                layers.extend((nn.Conv2d(64,64,3,padding=dilation,dilation=dilation),nn.GroupNorm(8,64),nn.ReLU()))
            self.context=nn.Sequential(*layers)
            self.context_scale=nn.Parameter(torch.tensor(0.))
        self.decode_middle = ImageBlock(96, 32)
        self.decode_fine = ImageBlock(48, 16)
        self.head = nn.Conv2d(16, 1, 1)
        if multitask:
            self.boundary_head=nn.Conv2d(16,1,1)
            self.normal_head=nn.Conv2d(16,3,1)

        if normalized:
            if not context:
                raise ValueError('Normalized two-stage heads require context')
            self.format_name = 'transparent3d-mask-multitask-v3'
            for block in (self.fine,self.middle,self.coarse,self.decode_middle,self.decode_fine):
                first, _, last, _ = block.convolution
                channels = first.out_channels
                block.convolution = nn.Sequential(first, nn.GroupNorm(4,channels), nn.ReLU(),
                                                  last, nn.GroupNorm(4,channels), nn.ReLU())

    def forward(self, image):
        first = self.fine(image)
        second = self.middle(F.avg_pool2d(first, 2))
        third = self.coarse(F.avg_pool2d(second, 2))
        if self.has_context:third=third+self.context_scale*self.context(third)
        middle = self.decode_middle(torch.cat((F.interpolate(third, size=second.shape[-2:],
                                                              mode='bilinear', align_corners=False), second), 1))
        fine = self.decode_fine(torch.cat((F.interpolate(middle, size=first.shape[-2:],
                                                         mode='bilinear', align_corners=False), first), 1))
        mask=self.head(fine)
        if not self.multitask:return mask
        raw=self.normal_head(fine)
        normal=F.normalize(raw,dim=1,eps=1e-8)
        fallback=torch.zeros_like(raw);fallback[:,2]=1
        normal=torch.where(raw.norm(dim=1,keepdim=True)>1e-8,normal,fallback)
        return {'mask':mask,'boundary':self.boundary_head(fine),'normal':normal}


def mask_model_from_state(state):
    if state.get('pretrained_weights_used') is not False:
        raise ValueError('Checkpoint phải ghi nguồn trọng số do dự án tự huấn luyện.')
    fmt=state.get('format')
    if fmt==Transparent3DMaskNet.format_name:model=Transparent3DMaskNet()
    elif fmt=='transparent3d-mask-multitask-v1':model=Transparent3DMaskNet(7,True)
    elif fmt=='transparent3d-mask-multitask-v2':model=Transparent3DMaskNet(7,True,context=True)
    elif fmt=='transparent3d-mask-multitask-v3':model=Transparent3DMaskNet(7,True,context=True,normalized=True)
    else:raise ValueError('Sai định dạng checkpoint Transparent3DMaskNet.')
    model.load_state_dict(state['state_dict'],strict=True)
    return model


class Transparent3DSDF(nn.Module):
    """Scene-specific three-linear-layer field, SDF plus bounded grid displacement.

    Fourier coordinates and sphere residual initialization are documented
    project choices. Weights start randomly; the output head starts at zero
    to represent an enclosing sphere before fitting this scene's masks.
    """
    format_name = 'transparent3d-sdf-v1'

    def __init__(self, cell_size, frequency_bands=2, hidden_width=96):
        super().__init__()
        self.cell_size = float(cell_size)
        self.frequency_bands=int(frequency_bands);self.hidden_width=int(hidden_width)
        self.field = nn.Sequential(nn.Linear(3+6*self.frequency_bands, self.hidden_width), nn.Softplus(beta=20),
                                   nn.Linear(self.hidden_width, self.hidden_width), nn.Softplus(beta=20), nn.Linear(self.hidden_width, 4))
        nn.init.zeros_(self.field[-1].weight)
        nn.init.zeros_(self.field[-1].bias)

    def forward(self, points):
        features=[points]
        for band in range(self.frequency_bands):
            features.extend((torch.sin((2**band)*math.pi*points),torch.cos((2**band)*math.pi*points)))
        encoded = torch.cat(features,-1)
        outputs = self.field(encoded)
        sdf = torch.linalg.vector_norm(points, dim=-1)-.8+.35*outputs[:, 0]
        delta = .2*self.cell_size*torch.tanh(outputs[:, 1:])
        return sdf, delta


def eikonal_loss(model, surface_points, world_scale=None):
    if not len(surface_points):
        raise ValueError('Không có điểm zero-crossing để tính Eikonal.')
    points = surface_points if surface_points.requires_grad else surface_points.detach().requires_grad_(True)
    sdf, _ = model(points)
    gradient = torch.autograd.grad(sdf.sum(), points, create_graph=True)[0]
    if world_scale is not None:
        scale=torch.as_tensor(world_scale,device=gradient.device,dtype=gradient.dtype)
        gradient=gradient*scale.prod().pow(1/3)/scale
    return (gradient.norm(dim=-1)-1).square().mean()
