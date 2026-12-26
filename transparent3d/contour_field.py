"""Metric refinement of a fitted SDF using native training silhouettes.

Use a separate, isotropic lattice in world metres. The MLP defines the
search region and prior. No class template, sensor depth or CAD is needed.
"""
import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from transparent3d.evaluation import make_mesh, clean_surface, raycast_silhouettes
from transparent3d.quality import reconstruction_preflight
from transparent3d.tetrahedra import Tetrahedra
from transparent3d.mesh_check import is_self_intersecting, topology


def distance_map(view):
    # Distances to pixel edges, positive outside. Unknown pixels give no vote.
    mask = np.uint8(view.mask > 0)
    inside = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1-mask, cv2.DIST_L2, 5)
    distance = outside-inside + mask.astype(np.float32)-.5
    if view.valid_mask is not None:
        distance[view.valid_mask == 0] = np.nan
    return distance


def azimuth_sectors(views, count=8):
    if count<4:raise ValueError('At least four azimuth sectors required')
    centers=np.array([-v.pose[:3,:3].T@v.pose[:3,3] for v in views])
    return np.floor((np.arctan2(centers[:,1],centers[:,0])+np.pi)*count/(2*np.pi)).astype(int)%count


def sector_field(votes, sectors, weights=None):
    """Median within each azimuth sector; require two >=90 degree sectors to carve.

    Unknown projections abstain. This is an opt-in robust visual hull, not a
    claim to recover concavities invisible in all input silhouettes.
    """
    medians=[];ids=sorted(set(sectors.tolist()))
    for sector in ids:
        use=sectors==sector;a=votes[...,use];order=np.argsort(a,axis=-1)
        ordered=np.take_along_axis(a,order,-1);known=np.isfinite(ordered)
        w=np.ones(int(use.sum()),'f') if weights is None else weights[use]
        cumulative=np.cumsum(w[order]*known,axis=-1)
        index=np.argmax(cumulative>=.5*cumulative[...,-1:],axis=-1)
        value=np.take_along_axis(ordered,index[...,None],-1)[...,0]
        medians.append(np.where(known.any(-1),value,np.nan))
    result=np.full(votes.shape[:-1],-np.inf,dtype='f');valid_pairs=np.zeros(result.shape,bool)
    for i,a in enumerate(ids):
        for j in range(i+1,len(ids)):
            delta=abs(a-ids[j]);delta=min(delta,8-delta)
            if delta<2:continue
            pair=np.minimum(medians[i],medians[j]);known=np.isfinite(pair)
            result=np.maximum(result,np.where(known,pair,-np.inf));valid_pairs|=known
    result[~valid_pairs]=np.nan
    return result


def consensus(axes, views, K, cancelled=None, weights=None, mode='rank_trim'):
    """Trim isolated carving errors. Count only valid projections per node."""
    if mode not in ('rank_trim','sector_agreement'):raise ValueError('Unknown consensus mode')
    if not views:raise ValueError('No contour donors')
    sectors=azimuth_sectors(views) if mode=='sector_agreement' else None
    if weights is not None:
        weights = np.asarray(weights,np.float32)
        if weights.shape!=(len(views),) or not np.isfinite(weights).all() or np.any(weights<=0):
            raise ValueError('Invalid donor confidence')
    maps = [distance_map(v) for v in views]
    matrices = [np.float32(K @ v.pose[:3]) for v in views]
    focal = float(np.sqrt(K[0, 0]*K[1, 1]))
    shape = tuple(map(len, axes))
    result = np.empty(shape, np.float32)
    x, y = np.meshgrid(*axes[:2], indexing='ij')
    xy = np.column_stack([x.ravel(), y.ravel()])
    for start in range(0, shape[2], 8):
        if cancelled and cancelled():
            raise InterruptedError('Đã dừng tinh chỉnh đường bao.')
        z = axes[2][start:start+8]
        xyz = np.empty((len(xy), len(z), 3), np.float32)
        xyz[:, :, :2] = xy[:, None, :]
        xyz[:, :, 2] = z
        votes = np.empty((len(xy), len(z), len(views)), np.float32)
        for i, (matrix, image) in enumerate(zip(matrices, maps)):
            uvw = xyz.reshape(-1, 3) @ matrix[:, :3].T + matrix[:, 3]
            depth = uvw[:, 2].reshape(len(xy), -1)
            uv = uvw[:, :2] / np.maximum(uvw[:, 2:], .01)
            # OpenCV limits each remap dimension to signed short; wide objects need several blocks.
            uv = uv.reshape(-1, len(z), 2)
            sampled = np.concatenate([cv2.remap(image, uv[k:k+30000], None, cv2.INTER_LINEAR,
                                                borderMode=cv2.BORDER_CONSTANT, borderValue=float('nan')
                                                ).reshape(-1, len(z))
                                      for k in range(0, len(uv), 30000)])
            votes[..., i] = np.where(depth > .05, sampled*(depth/focal), np.nan)
        valid = np.isfinite(votes).sum(-1)
        # Average a short band around the 96th percentile of signed distances.
        if mode=='sector_agreement':
            field=sector_field(votes,sectors,weights)
        elif weights is None:
            votes.sort(axis=-1)
            rank = np.maximum(0, valid-1-np.rint(.04*(valid-1)).astype(int))
            indices = np.clip(rank[..., None]+np.arange(-1, 2), 0, np.maximum(0, valid-1)[..., None])
            field = np.take_along_axis(votes, indices, axis=-1).mean(axis=-1)
        else:
            order = votes.argsort(axis=-1)
            ordered = np.take_along_axis(votes,order,axis=-1)
            cumulative = np.cumsum(weights[order]*np.isfinite(ordered),axis=-1)
            indices = np.argmax(cumulative>=.96*cumulative[...,-1:],axis=-1)
            field = np.take_along_axis(ordered,indices[...,None],axis=-1)[...,0]
        field[valid < .75*len(views)] = np.nan
        result[:, :, start:start+len(z)] = field.reshape(*shape[:2], -1)
    return result


def stabilize_round_sections(field, axes):
    """Regularize only a long stack of nearly circular, coaxial sections.

    Infer both axis and radius from observed intersections. Fade out at
    changes of profile, holes or disconnected sections (handles and tips).
    """
    x,y,_ = axes
    step = float(x[1]-x[0])
    inside = field < 0
    area = inside.sum(axis=(0,1))
    radius = step*np.sqrt(area/np.pi)
    broad = radius > max(8*step, .75*radius.max())
    if broad.sum() < max(12, .5*np.count_nonzero(area)):
        return field, 0
    centres = np.column_stack([(inside.sum(axis=1).T @ x)/np.maximum(1,area),
                               (inside.sum(axis=0).T @ y)/np.maximum(1,area)])
    centre = np.median(centres[broad], axis=0)
    distance = np.hypot(x[:,None]-centre[0],y[None,:]-centre[1])
    deviation = ((distance[:,:,None] < radius) != inside).sum(axis=(0,1))/np.maximum(area,1)
    eligible = broad & (deviation < .07)
    for i in np.flatnonzero(eligible):
        contours = cv2.findContours(np.uint8(inside[:,:,i]),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
        if len(contours) != 1:
            eligible[i] = False
    if eligible.sum() < .6*broad.sum():
        return field, 0
    confidence = gaussian_filter1d(eligible.astype(float),2.)
    weights = .9*eligible*np.clip((confidence-.5)*2,0,1)**2
    smooth = gaussian_filter1d(radius,1.5)
    result = field.copy()
    for i in np.flatnonzero(eligible):
        # Preserve steps and taper. Only suppress short-range diameter jitter.
        r = radius[i] + np.clip(smooth[i]-radius[i],-.3*step,.3*step)
        result[:,:,i] += weights[i]*np.clip(distance-r-field[:,:,i],-2*step,2*step)
    return result, int(eligible.sum())


def extract_surface(field, axes, triangle_limit=40000):
    """March only sign-changing cubes with shared global edge indices."""
    grid = Tetrahedra(6)
    negative = field < 0
    low = negative[:-1, :-1, :-1]
    changed = np.zeros_like(low)
    for corner in np.ndindex(2, 2, 2):
        changed |= low != negative[tuple(slice(i, i+n) for i, n in zip(corner, low.shape))]
    base = np.argwhere(changed)
    if not len(base):
        raise ValueError('Không tìm thấy mặt đổi dấu.')
    offsets = np.array(list(np.ndindex(2, 2, 2)))
    ids = np.ravel_multi_index(tuple((base[:, None]+offsets).transpose(2, 0, 1)), field.shape)
    nodes, mapping = np.unique(ids.ravel(), return_inverse=True)
    pattern = [[0,1,3,7],[0,3,2,7],[0,2,6,7],[0,6,4,7],[0,4,5,7],[0,5,1,7]]
    cells = mapping.reshape(-1, 8)[:, pattern].reshape(-1, 4)
    grid.cells = torch.from_numpy(cells)
    pairs = np.sort(cells[:, grid.local_edges.numpy()].reshape(-1, 2), axis=1)
    keys, inverse = np.unique(pairs[:, 0]*len(nodes)+pairs[:, 1], return_inverse=True)
    grid.edges = torch.from_numpy(np.column_stack(divmod(keys, len(nodes))))
    grid.cell_edges = torch.from_numpy(inverse.reshape(-1, 6))
    points = np.column_stack([axis[index] for axis, index in zip(axes, np.unravel_index(nodes, field.shape))])
    values = field.ravel()[nodes].astype(np.float64)
    # Avoid coincident vertices when the table exactly meets lattice nodes.
    values[np.abs(values) < 1e-9] = 1e-9
    vertices, faces = grid.surface(torch.from_numpy(points).double(), torch.from_numpy(values))
    surface = make_mesh(vertices.numpy(), faces.numpy())
    original = len(surface.triangles)
    # Bound the cost of exact self-intersection tests on coplanar tetrahedra.
    if triangle_limit and original > triangle_limit:
        surface = surface.simplify_quadric_decimation(triangle_limit)
        surface.compute_vertex_normals()
    surface, info = clean_surface(surface)
    info['triangles_before_quadric_decimation'] = original
    return surface, info


def score(mesh, views, K, cancelled):
    scores = []
    # Same pixel centres in each image, at half stride in both dimensions.
    camera = K.copy()
    camera[:2] *= .5
    shapes = [(v.mask[::2, ::2].shape, v.pose) for v in views]
    for v, hit in zip(views, raycast_silhouettes(mesh, shapes, camera)):
        if cancelled and cancelled():
            raise InterruptedError('Đã dừng kiểm tra đường bao.')
        mask = v.mask[::2, ::2] > 0
        known = True if v.valid_mask is None else v.valid_mask[::2, ::2] > 0
        scores.append((hit & mask & known).sum()/max(1, ((hit | mask) & known).sum()))
    return float(np.mean(scores))


def refine(mesh, scene, training, center, scale, floor, ceiling, cancelled=None, *, stabilize=False, consensus_mode='rank_trim'):
    """Guard by camera coverage, mesh topology and train-only reprojection."""
    views = [scene.views[i] for i in training]
    report = dict(accepted=False, method='native_contour_consensus', training_views=len(views),
                  heldout_masks_used=False, reference_mesh_used=False)
    def keep(reason):
        return mesh, dict(report, reason=reason)

    if len(views) < 24 or any(v.pose_source not in ('calibrated', 'robot_hand_eye') for v in views):
        return keep('requires_dense_calibrated_views')
    coverage = reconstruction_preflight([v.pose for v in views], 90., True)
    if not coverage['minimum_azimuth_coverage_passed']:
        return keep('insufficient_training_coverage')
    if not mesh.is_edge_manifold(False) or not mesh.is_vertex_manifold():
        return keep('non_manifold_prior')
    report['prior_signed_distance_used'] = not is_self_intersecting(mesh)
    vertices = np.asarray(mesh.vertices)
    pad = .12*np.ptp(vertices, axis=0).max()
    lo = np.maximum(center-scale, vertices.min(0)-pad)
    hi = np.minimum(center+scale, vertices.max(0)+pad)
    if (hi <= lo).any():
        return keep('invalid_volume')
    # Bound memory even for large workspaces. Units are metres along every axis.
    step = max(.0008, float((hi-lo).max()/176), float((hi-lo)[:2].max()/135))
    axes = [np.arange(a, b, step, dtype=np.float32) for a,b in zip(lo,hi)]
    report.update(step_mm=1000*step, nodes_xyz=list(map(len, axes)))
    field = consensus(axes, views, scene.K, cancelled,mode=consensus_mode)
    if not np.isfinite(field).all():
        return keep('insufficient_pixel_coverage')
    # The prior retains influence on weak contours. Limit its contribution
    # near thin features, for which the coarse MLP is usually over-smoothed.
    band = np.where(np.abs(field) < 4*step)
    if not len(band[0]):
        return keep('empty_contours')
    if report['prior_signed_distance_used']:
        import open3d as o3d
        caster = o3d.t.geometry.RaycastingScene(nthreads=2)
        caster.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        points = np.column_stack([axis[idx] for axis, idx in zip(axes, band)])
        prior = caster.compute_signed_distance(o3d.core.Tensor(points), nthreads=2).numpy()
        field[band] += .06*np.clip(prior-field[band], -3*step, 3*step)
    field = gaussian_filter(field, sigma=1.)
    report['near_circular_slices']=0
    report['contour_stabilization']=stabilize
    if stabilize:field, report['near_circular_slices'] = stabilize_round_sections(field, axes)
    if floor:
        field = np.maximum(field, -axes[2]-.001)
    if ceiling is not None:
        field = np.maximum(field, axes[2]-ceiling)
    if field.min() >= 0 or any(np.take(field, [0,-1], axis=k).min() <= 0 for k in range(3)):
        return keep('empty_or_truncated_field')
    candidate, cleanup = extract_surface(field, axes)
    report.update(cleanup=cleanup)
    if topology(candidate) != (True, False):
        return keep('invalid_topology')
    if len(candidate.cluster_connected_triangles()[1]) != len(mesh.cluster_connected_triangles()[1]):
        return keep('changed_component_count')
    report['prior_train_iou_stride2'] = score(mesh, views, scene.K, cancelled)
    report['refined_train_iou_stride2'] = score(candidate, views, scene.K, cancelled)
    if report['refined_train_iou_stride2'] <= report['prior_train_iou_stride2']:
        return keep('no_train_improvement')
    return candidate, dict(report, accepted=True)
