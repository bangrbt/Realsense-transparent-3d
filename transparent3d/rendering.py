"""Our own silhouette renderer using PyTorch tensor operations, CPU or CUDA.

Hard union rasterization and contour visibility are discrete. Gradients use
the distance to visible projected contour edges, with a sigmoid coverage
surrogate. This is an explicit project approximation, not exact rasterizer
derivatives. No external renderer, learned model or checkpoint is used.
"""
import torch
from torch.nn import functional as F


def project_vertices(vertices, pose, K):
    camera = vertices@pose[:3, :3].T+pose[:3, 3]
    if bool((camera[:, 2].detach() <= .01).any()):
        raise ValueError('Bề mặt vượt mặt phẳng camera. Kiểm tra hiệu chuẩn hoặc giảm ROI.')
    return camera[:, :2]/camera[:, 2:]@K[:2, :2].T+K[:2, 2]


def cross2(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


@torch.no_grad()
def hard_silhouette(uv, faces, shape):
    """Sparse triangle bounding-box rasterization on the selected device.

    Enumerate only pixel/triangle pairs within projected bounding boxes. Union
    with scatter avoids both overlap cancellation and an H*W*faces allocation.
    """
    h, w = shape
    triangles = uv[faces]
    lower = triangles.amin(1).ceil().long()
    upper = triangles.amax(1).floor().long()
    lower = torch.maximum(lower, lower.new_tensor([0, 0]))
    upper = torch.minimum(upper, upper.new_tensor([w-1, h-1]))
    dimensions = (upper-lower+1).clamp_min(0)
    counts = dimensions.prod(-1)
    total = int(counts.sum())
    output = torch.zeros(h*w, dtype=torch.int32, device=uv.device)
    if total == 0:
        return output.reshape(h, w).bool()
    if total > 12000000:
        raise ValueError('Mesh chiếu quá lớn. Kiểm tra đơn vị mét, ROI và pose camera.')
    ids = torch.repeat_interleave(torch.arange(len(faces), device=uv.device), counts)
    offsets = torch.arange(total, device=uv.device)-torch.repeat_interleave(counts.cumsum(0)-counts, counts)
    x = lower[ids, 0]+offsets%dimensions[ids, 0]
    y = lower[ids, 1]+torch.div(offsets, dimensions[ids, 0], rounding_mode='floor')
    pixels = torch.stack((x, y), -1).to(uv.dtype)
    t = triangles[ids]
    area = cross2(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
    orientation = torch.sign(area)
    inside = area.abs() > 1e-8
    for i, j in ((0, 1), (1, 2), (2, 0)):
        inside &= cross2(t[:, j]-t[:, i], pixels-t[:, i])*orientation >= -1e-5
    output.scatter_reduce_(0, y*w+x, inside.to(torch.int32), reduce='amax', include_self=True)
    return output.reshape(h, w).bool()


def soft_silhouette(vertices, faces, pose, K, shape, sigma=1.):
    uv = project_vertices(vertices, pose, K)
    hard = hard_silhouette(uv.detach(), faces, shape)
    projected = uv[faces]
    orientation = cross2(projected[:, 1]-projected[:, 0], projected[:, 2]-projected[:, 0]).detach().sign()
    all_edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), 0).sort(-1).values
    edges, inverse = torch.unique(all_edges, dim=0, return_inverse=True)
    count = torch.zeros(len(edges), device=vertices.device, dtype=vertices.dtype).scatter_add_(0, inverse, torch.ones_like(inverse, dtype=vertices.dtype))
    facing = torch.zeros_like(count).scatter_add_(0, inverse, orientation.repeat(3))
    contour = edges[(facing.abs() < count) | (count == 1)]
    if not len(contour):
        raise ValueError('Không có cạnh đường bao hợp lệ.')
    segments = uv[contour]
    with torch.no_grad():
        tangent = segments[:, 1]-segments[:, 0]
        normal = torch.stack((-tangent[:, 1], tangent[:, 0]), -1)
        normal /= normal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        sample = segments[:, :1]+tangent[:, None]*segments.new_tensor([.2, .5, .8])[None, :, None]
        h, w = shape
        def occupancy(points):
            grid = points/points.new_tensor([max(w-1, 1), max(h-1, 1)])*2-1
            return F.grid_sample(hard.to(uv.dtype)[None, None], grid[None], mode='nearest',
                                 align_corners=True, padding_mode='zeros')[0, 0] > .5
        visible = (occupancy(sample+normal[:, None]*1.1) != occupancy(sample-normal[:, None]*1.1)).any(-1)
    # Subpixel silhouettes can have no samples across a pixel; retain their
    # geometric contour rather than erasing their remaining gradient entirely.
    if bool(visible.any()):
        segments = segments[visible]
    ys, xs = torch.meshgrid(torch.arange(shape[0], device=vertices.device),
                            torch.arange(shape[1], device=vertices.device), indexing='ij')
    pixels = torch.stack((xs, ys), -1).reshape(-1, 2).to(vertices.dtype)
    start = segments[:, 0]; vector = segments[:, 1]-start
    lengths = vector.square().sum(-1).clamp_min(1e-8)
    distances = []
    for block in pixels.split(1024):
        displacement = block[:, None]-start[None]
        fraction = ((displacement*vector).sum(-1)/lengths).clamp(0, 1)
        nearest = start+fraction[..., None]*vector
        distances.append(((block[:, None]-nearest).square().sum(-1).amin(-1)+1e-6).sqrt())
    distance = torch.cat(distances).reshape(shape)
    sign = hard.to(vertices.dtype)*2-1
    return (sign*distance/max(sigma, .1)).sigmoid()
