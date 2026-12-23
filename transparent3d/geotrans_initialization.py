"""Soft probability carving -> metric EDT -> existing Transparent3DSDF/DMTet.

Only training views contribute. This is a one-way final geometry fit following
independent LOVO mask correction, not joint backpropagation through SAM2.
"""
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from transparent3d.geotrans_geometry import soft_carve, validated_observation


def soft_hull_target(scene, training, points, shape, scale):
    donors = []
    for index in training:
        view = scene.views[index]
        p = view.segmentation_probability
        # Explicit MaskNet/manual diagnostics may have no probability. The
        # fallback is declared and remains an observed binary silhouette.
        p = np.float32(view.mask > 0) if p is None else p
        known = view.probability_valid_mask
        known = np.ones(p.shape, bool) if known is None else known > 0
        if view.valid_mask is not None:
            known &= view.valid_mask > 0
        donors.append(validated_observation(view.name, p, known, view.pose))
    if len(donors) < 3:
        raise ValueError('Khởi tạo mềm cần ít nhất ba góc train độc lập.')
    occupancy, count, _ = soft_carve(points, donors, scene.K, min_donors=3)
    inside = ((occupancy >= .85) & (count >= 3) & (points[:, 2] >= -.001)).reshape(shape)
    if inside.sum() < 12 or inside.all():
        raise ValueError('Soft carving chưa có giao thể tích ổn định; kiểm tra pose/mask và độ phủ.')
    if any(np.take(inside, [0, -1], axis=k).any() for k in range(3)):
        raise ValueError('Soft hull chạm biên thể tích; mở rộng workspace hoặc kiểm tra pose/mask.')
    # Anisotropic metric spacing, followed by the same scalar SDF normalization
    # used by the project's original initialization.
    scale = np.broadcast_to(scale, (3,)).astype(np.float64)
    spacing = 2*scale/(np.asarray(shape)-1)
    metric_sdf = distance_transform_edt(~inside, sampling=spacing)-distance_transform_edt(inside, sampling=spacing)
    target = np.clip(metric_sdf.ravel()/np.prod(scale)**(1/3), -.7, .7).astype(np.float32)
    return target, {'method': 'soft_weighted_carving_metric_EDT', 'threshold': .85,
        'training': [v.name for v in donors], 'heldout_masks_used': False,
        'reference_mesh_used': False, 'negative_nodes': int(inside.sum()),
        'probability_fallback_views': [scene.views[i].name for i in training if scene.views[i].segmentation_probability is None]}


def initialize_soft_hull(model, grid, scene, training, center, scale, steps, seed=17, cancelled=None, progress=None):
    if not steps:
        return {'enabled': False}
    if cancelled and cancelled():
        raise InterruptedError('Đã dừng khởi tạo mềm.')
    with torch.no_grad():
        world = (grid.points*scale+center).cpu().numpy()
        n = grid.resolution+1
        target, report = soft_hull_target(scene, training, world, (n,)*3, scale.cpu().numpy())
        target = torch.as_tensor(target, device=grid.points.device)
        negative = torch.nonzero(target < 0).flatten()
        positive = torch.nonzero(target >= 0).flatten()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    rng = np.random.default_rng(seed)
    first, last = None, None
    for step in range(steps):
        if cancelled and cancelled():
            raise InterruptedError('Đã dừng khởi tạo mềm.')
        ids = torch.cat([group[torch.as_tensor(rng.integers(len(group), size=2048), device=grid.points.device)]
                         for group in (negative, positive)])
        prediction, _ = model(grid.points[ids])
        loss = (prediction-target[ids]).square().mean()
        if not bool(torch.isfinite(loss)):
            raise ValueError('Khởi tạo mềm sinh loss không hữu hạn.')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        last = float(loss.detach())
        if first is None:
            first = last
        if progress and step % 100 == 0:
            progress(step, steps)
    with torch.no_grad():
        sdf, _ = model(grid.points)
        if not bool(torch.isfinite(sdf).all() and (sdf < 0).any() and (sdf > 0).any()):
            raise ValueError('Khởi tạo mềm chưa tạo mặt SDF hợp lệ.')
    return dict(report, enabled=True, accepted=True, steps=steps, mse_initial=first, mse_final=last)
