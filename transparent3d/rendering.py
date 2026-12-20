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


def clip_mesh_near_plane(vertices,faces,pose,near=.0101):
    """Clip triangles at camera Z=near, sharing intersection vertices per edge.

    Classification/topology is discrete, like marching tetrahedra. Intersection
    positions retain gradients to original world vertices and camera pose.
    Never clamp projected Z, move the camera, or discard a crossing triangle.
    """
    if near<=.01:raise ValueError('Mặt phẳng clipping phải nằm trước ngưỡng chiếu 1 cm.')
    if not len(faces):return vertices[:0],faces
    z=(vertices@pose[:3,:3].T+pose[:3,3])[:,2]
    inside=z.detach()>=near
    if bool(inside.all()):return vertices,faces
    flags=inside[faces];counts=flags.sum(1)
    edges=torch.stack((faces,faces.roll(-1,1)),-1).sort(-1).values
    unique,inverse=torch.unique(edges.reshape(-1,2),dim=0,return_inverse=True)
    crossing=inside[unique].sum(1)==1;cut=unique[crossing]
    edge_ids=faces.new_full((len(unique),),-1)
    edge_ids[crossing]=torch.arange(len(cut),device=faces.device)+len(vertices)
    per_face=edge_ids[inverse].reshape(-1,3)
    if len(cut):
        a,b=cut.unbind(1);t=(near-z[a])/(z[b]-z[a])
        intersections=vertices[a]+t[:,None]*(vertices[b]-vertices[a])
        expanded=torch.cat((vertices,intersections),0)
    else:expanded=vertices
    triangles=[faces[counts==3]]
    for count in (1,2):
        rows=torch.nonzero(counts==count).flatten()
        if not len(rows):continue
        pivot=(flags[rows] if count==1 else ~flags[rows]).long().argmax(1)
        front=per_face[rows,pivot];back=per_face[rows,(pivot+2)%3]
        if count==1:
            triangles.append(torch.stack((faces[rows,pivot],front,back),1))
        else:
            first=faces[rows,(pivot+1)%3];second=faces[rows,(pivot+2)%3]
            triangles.extend((torch.stack((first,second,back),1),torch.stack((first,back,front),1)))
    clipped=torch.cat(triangles,0)
    if not len(clipped):return vertices[:0],faces[:0]
    used,remapped=torch.unique(clipped.reshape(-1),sorted=True,return_inverse=True)
    return expanded[used],remapped.reshape(-1,3)


def cross2(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


class _ContourDistance(torch.autograd.Function):
    @staticmethod
    def forward(ctx,pixels,segments,pixel_chunk,segment_chunk):
        ctx.save_for_backward(pixels,segments);ctx.pixel_chunk=pixel_chunk
        start=segments[:,0];vector=segments[:,1]-start
        lengths=vector.square().sum(-1).clamp_min(1e-8);distances=[]
        for block in pixels.split(pixel_chunk):
            best=block.new_full((len(block),),float('inf'))
            for offset in range(0,len(start),segment_chunk):
                a=start[offset:offset+segment_chunk];v=vector[offset:offset+segment_chunk]
                delta=block[:,None]-a[None]
                t=((delta*v).sum(-1)/lengths[offset:offset+segment_chunk]).clamp(0,1)
                nearest=a+t[...,None]*v
                values=(block[:,None]-nearest).square().sum(-1).amin(-1)
                best=torch.minimum(best,values)
            distances.append((best+1e-6).sqrt())
        return torch.cat(distances)

    @staticmethod
    def backward(ctx,upstream):
        pixels,segments=ctx.saved_tensors
        pixel_gradient=torch.zeros_like(pixels) if ctx.needs_input_grad[0] else None
        edge_gradient=torch.zeros_like(segments) if ctx.needs_input_grad[1] else None
        # Recompute one bounded tile at a time. Unlike selecting one winner,
        # dense amin here preserves PyTorch's averaged gradient at equal minima.
        # No pixel-by-edge activation survives between forward and backward.
        chunk=min(ctx.pixel_chunk,max(1,2**20//max(1,len(segments))))
        for begin in range(0,len(pixels),chunk):
            end=min(begin+chunk,len(pixels))
            with torch.enable_grad():
                block=pixels[begin:end].detach().requires_grad_(ctx.needs_input_grad[0])
                edges=segments.detach().requires_grad_(ctx.needs_input_grad[1])
                a=edges[:,0];v=edges[:,1]-a
                t=(((block[:,None]-a)*v).sum(-1)/v.square().sum(-1).clamp_min(1e-8)).clamp(0,1)
                q=a+t[...,None]*v
                values=((block[:,None]-q).square().sum(-1).amin(-1)+1e-6).sqrt()
                variables=([block] if ctx.needs_input_grad[0] else [])+([edges] if ctx.needs_input_grad[1] else [])
                gradients=torch.autograd.grad(values,variables,upstream[begin:end],create_graph=False)
            if pixel_gradient is not None:pixel_gradient[begin:end]=gradients[0]
            if edge_gradient is not None:edge_gradient+=gradients[-1]
        return pixel_gradient,edge_gradient,None,None


def contour_distance(pixels,segments,pixel_chunk=1024,segment_chunk=512):
    """Exact distances and first derivatives, including averaged equal minima.

    Save only pixels/segments. Recompute bounded distance tiles in backward,
    retaining the original dense-amin derivative without its activation graph.
    Higher-order renderer derivatives are not implemented or used by fitting.
    """
    return _ContourDistance.apply(pixels,segments,pixel_chunk,segment_chunk)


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
    vertices,faces=clip_mesh_near_plane(vertices,faces,pose)
    if not len(faces):return vertices.new_zeros(shape)+(vertices.sum()+pose.sum())*0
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
    distance = contour_distance(pixels,segments).reshape(shape)
    sign = hard.to(vertices.dtype)*2-1
    return (sign*distance/max(sigma, .1)).sigmoid()
