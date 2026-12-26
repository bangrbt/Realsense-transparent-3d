"""Fit Transparent3DSDF to every training silhouette through camera rays.

The mesh-silhouette loop moves only the few vertices that currently lie on a
visible outline. A ring dent whose outline is hidden behind the wider rings
above and below it then costs nothing, and noise from a small view batch digs
such dents at random. Here every step sees rays from all training views:

1. The signed pixel distance d(u) from a mask outline (positive outside) times
   depth/focal is the metric distance by which the ray through u misses the
   object, or enters it when negative.
2. For a signed distance field f this is the minimum of f along that ray, so
   the loss compares both numbers in metres. Outline pixels are regressed;
   pixels further away only have to lie on the correct side.
3. Silhouettes determine at most the largest shape that no mask contradicts.
   Where the field cuts inside that hull without evidence it is pulled back,
   and closed voids inside it, which no outline can show, are filled.
4. Unit gradient and slowly varying normals are asked for near the surface.

World frame: metres, support plane z=0. Hidden cavities and wall thickness are
not observed by any of these terms.
"""
import math

import numpy as np
import open3d as o3d
import torch
from torch.nn import functional as F

from transparent3d.contour_field import consensus, distance_map, extract_surface
from transparent3d.mesh_check import is_self_intersecting

BAND_M = .004
EXPORT_STEP_M = .001
MAX_EXPORT_NODES = 8_000_000


def bounded_field(model, points, center, scale, floor_m=None, ceiling_m=None):
    """Metric signed distance at world points, clipped by the measured planes."""
    value = model(((points-center)/scale).reshape(-1, 3))[0].reshape(points.shape[:-1])*scale.prod().pow(1/3)
    if floor_m is not None:
        value = torch.maximum(value, -points[..., 2]-floor_m)
    if ceiling_m is not None:
        value = torch.maximum(value, points[..., 2]-ceiling_m)
    return value


def fill_voids(mesh):
    """Drop closed inner surfaces (negative volume): silhouettes never see them."""
    if not mesh.is_edge_manifold(allow_boundary_edges=False):
        return mesh, []  # the volume of an open surface has no meaning
    labels, _, _ = mesh.cluster_connected_triangles()
    labels = np.asarray(labels)
    corners = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)]
    corners = corners-corners.mean((0, 1))
    volume = np.bincount(labels, np.einsum('ij,ij->i', corners[:, 0], np.cross(corners[:, 1], corners[:, 2]))/6)
    voids = np.flatnonzero(volume < 0)
    if len(voids) and len(voids) < len(volume):
        mesh = o3d.geometry.TriangleMesh(mesh)
        mesh.remove_triangles_by_mask(np.isin(labels, voids)); mesh.remove_unreferenced_vertices()
    else:
        voids = voids[:0]
    return mesh, [round(float(-volume[i]*1e9), 1) for i in voids]


@torch.no_grad()
def export_surface(model, center, scale, floor_m=None, ceiling_m=None, step_m=EXPORT_STEP_M):
    """March the zero level on an even metric lattice, ignoring vertex offsets.

    The ray loss never sees the offsets learned per lattice vertex, so they are
    left out. Marching disjoint cells cannot make faces cross; reducing the
    triangle count afterwards can, so more triangles are kept when it does.
    """
    device = next(model.parameters()).device
    center, scale = np.asarray(center, float), np.broadcast_to(np.asarray(scale, float), (3,))
    step_m = max(step_m, float((np.prod(2*scale)/MAX_EXPORT_NODES)**(1/3)))
    axes = [np.linspace(c-s, c+s, max(8, int(np.ceil(2*s/step_m))+1), dtype=np.float32) for c, s in zip(center, scale)]
    middle, extent = [torch.as_tensor(np.array(v), dtype=torch.float32, device=device) for v in (center, scale)]
    x, y = [torch.as_tensor(a, device=device) for a in axes[:2]]
    plane = torch.stack(torch.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2)
    layers = []
    for z in torch.as_tensor(axes[2], device=device).split(max(1, 200_000//len(plane))):
        points = torch.cat((plane[:, None].expand(-1, len(z), 2), z[None, :, None].expand(len(plane), -1, 1)), -1)
        layers.append(bounded_field(model, points, middle, extent, floor_m, ceiling_m).cpu())
    field = torch.cat(layers, 1).reshape(tuple(map(len, axes))).numpy()
    for limit in (40000, 120000, None):
        mesh, cleanup = extract_surface(field, axes, limit)
        if cleanup['triangles_before_quadric_decimation'] <= (limit or 0) or not is_self_intersecting(mesh):
            break
    mesh, voids = fill_voids(mesh)
    return mesh, dict(cleanup, triangle_limit=limit, lattice_step_mm=1000*step_m, filled_void_mm3=voids)


class HullTarget:
    """Training-only consensus distance on a coarse metric lattice."""
    def __init__(self, scene, training, center, scale, device, step_m=.002, cancelled=None):
        center, scale = np.asarray(center, float), np.broadcast_to(scale, (3,)).astype(float)
        axes = [np.linspace(c-s, c+s, max(8, int(np.ceil(2*s/step_m))+1), dtype=np.float32)
                for c, s in zip(center, scale)]
        field = consensus(axes, [scene.views[i] for i in training], scene.K, cancelled)
        known = np.isfinite(field)
        if not (field[known] < 0).any():
            raise ValueError('Các mask không có phần giao chung; kiểm tra pose và mask.')
        points = np.stack(np.meshgrid(*axes, indexing='ij'), -1)
        self.points = torch.as_tensor(points[known], device=device)
        self.distance = torch.as_tensor(field[known], device=device)
        near = self.distance.abs() < BAND_M
        self.near, self.far = torch.nonzero(near).flatten(), torch.nonzero(~near).flatten()
        self.report = dict(method='training_silhouette_consensus_distance', step_mm=step_m*1000,
                           nodes=int(known.sum()), unobserved_nodes=int((~known).sum()),
                           heldout_masks_used=False)

    def sample(self, count, generator):
        def pick(ids, n):
            return ids[torch.randint(len(ids), (n,), device=ids.device, generator=generator)] if len(ids) else ids
        ids = torch.cat((pick(self.near, count*3//4), pick(self.far, count//4)))
        return self.points[ids], self.distance[ids]


class RayPool:
    """Outline-band and off-band pixels of all training views."""
    def __init__(self, scene, training, device, band_px, off_band=6000, seed=17):
        rng = np.random.default_rng(seed)
        self.device = device
        inverse = np.linalg.inv(scene.K)
        self.focal = float(np.sqrt(scene.K[0, 0]*scene.K[1, 1]))
        pools = ([], [])
        for slot, index in enumerate(training):
            distance = distance_map(scene.views[index])
            band = np.abs(distance) <= band_px
            ys, xs = np.nonzero(scene.views[index].mask > 0)
            if not len(xs):
                continue
            margin = int(4*band_px)
            near = np.zeros_like(band)
            near[max(0, ys.min()-margin):ys.max()+margin, max(0, xs.min()-margin):xs.max()+margin] = True
            for pool, select in zip(pools, (band, near & np.isfinite(distance) & ~band)):
                y, x = np.nonzero(select)
                if pool is pools[1] and len(x) > off_band:
                    keep = rng.choice(len(x), off_band, replace=False); y, x = y[keep], x[keep]
                rays = np.column_stack((x, y, np.ones(len(x)))) @ inverse.T
                pool.append(np.column_stack((rays[:, :2], distance[y, x], np.full(len(x), slot))))
        self.outline, self.other = [torch.as_tensor(np.concatenate(p), dtype=torch.float32, device=device) for p in pools]

    def sample(self, count, generator):
        rows = [p[torch.randint(len(p), (n,), device=self.device, generator=generator)]
                for p, n in ((self.outline, count*3//4), (self.other, count//4)) if len(p)]
        rows = torch.cat(rows)
        return rows[:, :2], rows[:, 2], rows[:, 3].long()


class FieldLattice:
    """Sampled copy of the field that proposes where each ray comes closest.

    Only the position of the minimum is read from it; the compared distance
    always comes from the network. Near a minimum the distance is flat along
    the ray, so a proposal off by a millimetre changes it to second order.
    """
    def __init__(self, center, scale, resolution=64):
        axis = torch.linspace(-1, 1, resolution, device=center.device)
        self.points = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1)*scale+center
        self.center, self.scale = center, scale

    @torch.no_grad()
    def refresh(self, field):
        self.values = torch.cat([field(p) for p in self.points.reshape(-1, 3).split(65536)]).reshape(self.points.shape[:3])

    def __call__(self, points):
        grid = ((points-self.center)/self.scale).flip(-1)
        return F.grid_sample(self.values[None, None], grid[None, None, None], align_corners=True, padding_mode='border')[0, 0, 0, 0]


@torch.no_grad()
def ray_minimum(field, lattice, origin, direction, low, high, samples=64):
    """Depth of the smallest field value inside the box; other rays are dropped."""
    inverse = 1/torch.where(direction.abs() < 1e-9, torch.full_like(direction, 1e-9), direction)
    a, b = (low-origin)*inverse, (high-origin)*inverse
    start = torch.minimum(a, b).amax(-1).clamp_min(.02); end = torch.maximum(a, b).amin(-1)
    hit = end > start+1e-4
    origin, direction, start, end = origin[hit], direction[hit], start[hit], end[hit]
    step = (end-start)/(samples-1)
    t = start[:, None]+step[:, None]*torch.arange(samples, device=origin.device)
    for evaluate, count in ((lattice, 0), (field, 7)):
        if count:
            t = t+step[:, None]*torch.linspace(-1, 1, count, device=origin.device)
            t = torch.minimum(torch.maximum(t, start[:, None]), end[:, None])
        values = evaluate((origin[:, None]+t[..., None]*direction[:, None]).reshape(-1, 3)).reshape(t.shape)
        t = t.gather(1, values.argmin(1, keepdim=True))
    return hit, t[:, 0]


def fit(model, scene, training, center, scale, config, pose_model=None, floor_m=None, ceiling_m=None,
        cancelled=None, progress=None):
    """Return the loss history and a provenance report; the model is updated.

    Poses of held-out views receive only the prior, never their own masks.
    """
    device = center.device
    generator = torch.Generator(device=device).manual_seed(config.seed)
    scale = scale.expand(3) if scale.ndim == 0 else scale
    low, high = center-scale*.995, center+scale*.995
    hull = HullTarget(scene, training, center.cpu().numpy(), scale.cpu().numpy(), device, cancelled=cancelled)
    distance_to_object = float(np.median([np.linalg.norm(scene.views[i].pose[:3, :3] @ center.cpu().numpy()
                                                         + scene.views[i].pose[:3, 3]) for i in training]))
    focal = float(np.sqrt(scene.K[0, 0]*scene.K[1, 1]))
    pool = RayPool(scene, training, device, max(2., BAND_M*focal/distance_to_object), seed=config.seed)
    fixed = torch.as_tensor(np.array([scene.views[i].pose for i in training]), dtype=torch.float32, device=device)
    ids = torch.as_tensor(training, device=device)

    # Start from the consensus distance, so the first rays already meet a shape.
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    for step in range(config.hull_initialization_steps):
        if cancelled and cancelled():
            raise InterruptedError('Đã hủy tối ưu theo yêu cầu.')
        points, target = hull.sample(8192, generator)
        loss = F.smooth_l1_loss(bounded_field(model, points, center, scale)/.001, target.clamp(-.03, .03)/.001)
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
    start_loss = float(loss.detach()) if config.hull_initialization_steps else None

    groups = [dict(params=model.parameters(), lr=config.learning_rate, base=config.learning_rate)]
    if pose_model is not None:
        groups.append(dict(params=pose_model.parameters(), lr=.003, base=.003))
    optimizer = torch.optim.Adam(groups)
    parameters = [p for g in groups for p in g['params']]
    warm = round(config.iterations*.25)
    lattice = FieldLattice(center, scale)
    def field(points):
        return bounded_field(model, points, center, scale, floor_m, ceiling_m)
    history = []
    for iteration in range(config.iterations):
        if cancelled and cancelled():
            raise InterruptedError('Đã hủy tối ưu theo yêu cầu.')
        end = min(config.learning_rate_end_ratio, .05)
        factor = end+(1-end)*.5*(1+math.cos(math.pi*iteration/config.iterations))
        for group in optimizer.param_groups:
            group['lr'] = group['base']*factor
        rays, pixels, view = pool.sample(config.rays_per_step, generator)
        move = pose_model is not None and iteration >= warm
        poses = pose_model.poses()[ids] if move else fixed
        rotation, shift = poses[view, :3, :3], poses[view, :3, 3]
        origin = -(rotation.transpose(1, 2) @ shift[..., None])[..., 0]
        direction = (rotation.transpose(1, 2) @ F.pad(rays, (0, 1), value=1.)[..., None])[..., 0]
        if iteration % 20 == 0:
            lattice.refresh(field)
        hit, depth = ray_minimum(field, lattice, origin.detach(), direction.detach(), low, high)
        # ``direction`` has unit camera z, so the ray parameter is the depth.
        value = field(origin[hit]+depth[:, None]*direction[hit])
        target = pixels[hit]*depth/pool.focal
        outline = target.abs() < BAND_M
        error = torch.where(outline, value-target, F.relu(BAND_M-value*target.sign())*-target.sign())
        silhouette = F.smooth_l1_loss(error/.001, torch.zeros_like(error))

        points, distance = hull.sample(2048, generator)
        points = points.requires_grad_(True)
        raw = bounded_field(model, points, center, scale)
        gradient = torch.autograd.grad(raw.sum(), points, create_graph=True)[0]
        near = distance.abs() < BAND_M
        eikonal = (gradient.norm(dim=-1)-1).square().mean()
        # Deeper inside no outline can witness a void, so there the field only
        # has to stay clearly negative.
        inside = distance < BAND_M
        hidden = (F.relu(raw-distance.clamp_min(-BAND_M))*inside).sum()/inside.sum().clamp_min(1)/.001
        # Compare normals 2 mm apart along the surface.
        normal = F.normalize(gradient, dim=-1, eps=1e-8)
        random = torch.randn(points.shape, device=device, generator=generator)
        tangent = F.normalize(torch.linalg.cross(normal.detach(), random), dim=-1, eps=1e-8)
        moved = (points.detach()+.002*tangent).requires_grad_(True)
        other = torch.autograd.grad(bounded_field(model, moved, center, scale).sum(), moved, create_graph=True)[0]
        smooth = ((normal-F.normalize(other, dim=-1, eps=1e-8)).square().sum(-1)*near).sum()/near.sum().clamp_min(1)
        pose_loss = pose_model.regularizer() if move else value.sum()*0
        total = (silhouette+config.hull_anchor_weight*hidden+config.ray_eikonal_weight*eikonal
                 +config.ray_smooth_weight*smooth+config.pose_prior_weight*pose_loss)
        if not bool(torch.isfinite(total)):
            raise ValueError('Loss không hữu hạn. Kiểm tra dữ liệu và learning_rate.')
        optimizer.zero_grad(set_to_none=True); total.backward()
        torch.nn.utils.clip_grad_norm_(parameters, config.gradient_clip_norm or 1., error_if_nonfinite=True)
        optimizer.step()
        if iteration % 25 == 0 or iteration == config.iterations-1:
            history.append(dict(iteration=iteration, total=float(total.detach()), silhouette=float(silhouette.detach()),
                                outline_error_mm=float(error.detach()[outline].abs().median()*1000) if bool(outline.any()) else 0.,
                                hidden_hull=float(hidden.detach()), eikonal=float(eikonal.detach()),
                                normal_consistency=float(smooth.detach()), pose_prior=float(pose_loss.detach())))
            if progress:
                progress(iteration)
    return history, dict(method='all_view_ray_distance_fit', band_mm=BAND_M*1000, hull=hull.report,
                         rays_per_step=config.rays_per_step, outline_pixels=len(pool.outline),
                         training_views=len(training), heldout_masks_used=False, initial_loss=start_loss,
                         pose_corrections_from_iteration=warm if pose_model is not None else None,
                         final_learning_rate=optimizer.param_groups[0]['lr'])
