"""Trainable research components for the next GeoTrans phase.

These modules start from scratch and are deliberately NOT enabled by the Studio
profile. No published GeoTrans checkpoint exists in this project. BR-TEM uses
SAM2's post-Hiera FPN stride-4/8 interface, rather than changing its serialization.
"""
import torch
from torch import nn
from torch.nn import functional as F


def block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.GroupNorm(4, outputs), nn.GELU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1), nn.GroupNorm(4, outputs), nn.GELU())


class BoundaryReflectionEncoder(nn.Module):
    """Parallel dilated boundary filters + luminance/contrast reflection U-Net."""
    def __init__(self, width=16):
        super().__init__()
        if width < 4 or width % 4:
            raise ValueError('width phải chia hết cho 4.')
        sobel = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]])/8
        laplace = torch.tensor([[0., 1, 0], [1, -4, 1], [0, 1, 0]])/4
        self.register_buffer('derivatives', torch.stack((sobel, sobel.T, laplace))[:, None])
        self.boundary_branches = nn.ModuleList([nn.Conv2d(6, width, 3, padding=d, dilation=d) for d in (1, 2, 4)])
        self.boundary_fuse = block(3*width, width)
        self.reflection_fine = block(3, width)
        self.reflection_coarse = block(width, 2*width)
        self.reflection_decode = block(3*width, width)
        self.boundary_head = nn.Conv2d(width, 1, 1)
        self.reflection_head = nn.Conv2d(width, 1, 1)

    def forward(self, rgb):
        # RGB is explicitly [0,1], before the SAM processor normalization.
        gray = (rgb*rgb.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
        derivatives = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode='replicate'), self.derivatives)
        optical = torch.cat((rgb, derivatives), 1)
        boundary = self.boundary_fuse(torch.cat([F.gelu(layer(optical)) for layer in self.boundary_branches], 1))
        local = F.avg_pool2d(F.pad(gray, (3, 3, 3, 3), mode='replicate'), 7, stride=1)
        saturation = (rgb.amax(1, keepdim=True)-rgb.amin(1, keepdim=True))/rgb.amax(1, keepdim=True).clamp_min(1e-5)
        fine = self.reflection_fine(torch.cat((gray, (gray-local).relu(), 1-saturation), 1))
        coarse = self.reflection_coarse(F.avg_pool2d(fine, 2))
        reflection = self.reflection_decode(torch.cat((fine, F.interpolate(coarse, size=fine.shape[-2:], mode='bilinear', align_corners=False)), 1))
        return {'boundary_features': boundary, 'reflection_features': reflection,
                'boundary_logits': self.boundary_head(boundary), 'reflection_logits': self.reflection_head(reflection)}


class GeoTransBRTem(nn.Module):
    """Equation 2, explicit feature fusion at the two highest FPN resolutions."""
    format_name = 'transparent3d-geotrans-brtem-research-v1'

    def __init__(self, channels=(256, 256), width=16):
        super().__init__()
        self.cues = BoundaryReflectionEncoder(width)
        self.boundary_projection = nn.ModuleList([nn.Conv2d(width, c, 1) for c in channels])
        self.reflection_projection = nn.ModuleList([nn.Conv2d(width, c, 1) for c in channels])
        self.gates = nn.ModuleList([nn.Conv2d(c+2*width, 2, 1) for c in channels])
        # Exact identity at initialization, protecting pretrained image features.
        for projection in (*self.boundary_projection, *self.reflection_projection):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def forward(self, rgb, fpn_hidden_states):
        if len(fpn_hidden_states) < 2:
            raise ValueError('BR-TEM cần đặc trưng FPN stride 4 và 8.')
        cues = self.cues(rgb)
        result = list(fpn_hidden_states)
        for index in range(2):
            f = result[index]
            boundary = F.interpolate(cues['boundary_features'], size=f.shape[-2:], mode='bilinear', align_corners=False)
            reflection = F.interpolate(cues['reflection_features'], size=f.shape[-2:], mode='bilinear', align_corners=False)
            gates = self.gates[index](torch.cat((f, boundary, reflection), 1)).sigmoid()
            result[index] = f+gates[:, :1]*self.boundary_projection[index](boundary)+gates[:, 1:]*self.reflection_projection[index](reflection)
        return tuple(result), cues


class GeoTransABR(nn.Module):
    """Three-level residual U-Net. Input: RGB,z,EB,ER,G,R,geometry_valid (9ch)."""
    format_name = 'transparent3d-geotrans-abr-research-v1'

    def __init__(self, width=16):
        super().__init__()
        self.fine = block(9, width)
        self.middle = block(width, 2*width)
        self.coarse = block(2*width, 4*width)
        self.decode_middle = block(6*width, 2*width)
        self.decode_fine = block(3*width, width)
        self.head = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, tiles):
        first = self.fine(tiles)
        second = self.middle(F.avg_pool2d(first, 2))
        third = self.coarse(F.avg_pool2d(second, 2))
        middle = self.decode_middle(torch.cat((second, F.interpolate(third, size=second.shape[-2:], mode='bilinear', align_corners=False)), 1))
        fine = self.decode_fine(torch.cat((first, F.interpolate(middle, size=first.shape[-2:], mode='bilinear', align_corners=False)), 1))
        return self.head(fine)


def tiled_abr(model, features, active, tile_size=128, overlap=32):
    """Run only selected tiles; blend residuals using a cosine window.

    Batched single image interface, keeps gradients through overlap blending.
    Caller must load a separately validated trained ABR before using in products.
    """
    if features.ndim != 4 or features.shape[:2] != (1, 9) or active.shape != features.shape[-2:]:
        raise ValueError('ABR cần features [1,9,H,W] và active [H,W].')
    if tile_size < 8 or not 0 <= overlap < tile_size:
        raise ValueError('Kích thước tile hoặc overlap ABR không hợp lệ.')
    h, w = features.shape[-2:]
    accumulator = torch.zeros_like(features[:, :1])
    weights = torch.zeros_like(accumulator)
    ys = sorted(set([*range(0, max(h-tile_size, 0)+1, tile_size-overlap), max(h-tile_size, 0)]))
    xs = sorted(set([*range(0, max(w-tile_size, 0)+1, tile_size-overlap), max(w-tile_size, 0)]))
    count = 0
    for y in ys:
        for x in xs:
            if not bool(active[y:y+tile_size, x:x+tile_size].any()):
                continue
            tile = features[:, :, y:y+tile_size, x:x+tile_size]
            dh, dw = tile.shape[-2:]
            padded = F.pad(tile, (0, max(0, 8-dw), 0, max(0, 8-dh)), mode='replicate')
            residual = model(padded)[:, :, :dh, :dw]
            window = (torch.hann_window(dh, periodic=False, device=features.device).clamp_min(.01)[:, None]
                      *torch.hann_window(dw, periodic=False, device=features.device).clamp_min(.01)[None, :])
            # Nonzero rim weights retain the physical outer image boundary.
            accumulator[:, :, y:y+dh, x:x+dw] += residual*window
            weights[:, :, y:y+dh, x:x+dw] += window
            count += 1
    return accumulator/weights.clamp_min(1e-8), {'selected_tiles': count, 'trained_weights_assumed': True}
