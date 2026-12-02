"""Self-supervised scene geometry trained from zero, following TORM Eq. 2–5."""
import copy
import csv
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from transparent3d.config import FitConfig, select_device
from transparent3d.geometry import project
from transparent3d.networks import ObjectSDF, eikonal_loss
from transparent3d.tetrahedra import Tetrahedra
from transparent3d.rendering import project_vertices, hard_silhouette, soft_silhouette
from transparent3d.evaluation import make_mesh, split_mesh, raycast_silhouettes, component_diagnostics
from transparent3d.scene import write_json
from transparent3d.quality import capture_quality


def mask_mse(prediction, target, alpha):
    return (prediction-alpha*target).square().mean()


def training_view(view, K, size, device, bounds=None):
    full_h, full_w = view.mask.shape
    x0, y0, x1, y1 = 0, 0, full_w, full_h
    if bounds is not None:
        center, extent = bounds
        corners = np.array(np.meshgrid(*[[-extent,extent]]*3)).reshape(3,-1).T+center
        pixels, z = project(corners,view.pose,K)
        if (z>.02).all():
            lower,upper = pixels.min(0),pixels.max(0)
            # Include all target foreground, including masks exceeding the workspace.
            yy,xx = np.nonzero(view.mask)
            if len(xx):
                lower = np.minimum(lower,[xx.min(),yy.min()]); upper = np.maximum(upper,[xx.max()+1,yy.max()+1])
            margin = max(8., .06*float(np.max(upper-lower)))
            x0,y0 = np.maximum(np.floor(lower-margin),[0,0]).astype(int)
            x1,y1 = np.minimum(np.ceil(upper+margin),[full_w,full_h]).astype(int)
            if x1<=x0 or y1<=y0: x0,y0,x1,y1 = 0,0,full_w,full_h
    cropped = view.mask[y0:y1,x0:x1]
    h,w = cropped.shape
    ratio = min(1., size/max(h, w))
    width, height = max(1, round(w*ratio)), max(1, round(h*ratio))
    intrinsic = K.copy(); intrinsic[0,2] -= x0; intrinsic[1,2] -= y0
    sx, sy = width/w, height/h
    intrinsic[0] *= sx; intrinsic[1] *= sy
    intrinsic[0, 2] += .5*sx-.5; intrinsic[1, 2] += .5*sy-.5
    target = cv2.resize(cropped.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)
    distance = cv2.distanceTransform(np.uint8(target < .5), cv2.DIST_L2, 5)
    return {'crop_xywh': [int(x0),int(y0),int(w),int(h)], 'full_image_area_weight':float(w*h/(full_w*full_h)),
            'pose': torch.tensor(view.pose, dtype=torch.float32, device=device),
            'K': torch.tensor(intrinsic, dtype=torch.float32, device=device), 'shape': (height, width),
            'target': torch.tensor(target, device=device),
            'distance': torch.tensor(distance/max(height, width), device=device)}


@torch.no_grad()
def image_iou(vertices, faces, views):
    values = []
    for view in views:
        predicted = hard_silhouette(project_vertices(vertices, view['pose'], view['K']), faces, view['shape'])
        truth = view['target'] > .5
        values.append(float((predicted & truth).sum()/(predicted | truth).sum().clamp_min(1)))
    return float(np.mean(values))


def checked_step(model, optimizer, grid):
    weights = [p.detach().clone() for p in model.parameters()]
    moments = copy.deepcopy(optimizer.state_dict())
    rates = [g['lr'] for g in optimizer.param_groups]
    for retry in range(11):
        optimizer.step()
        with torch.no_grad():
            sdf, _ = model(grid.points)
            if bool(torch.isfinite(sdf).all() and (sdf < 0).any() and (sdf > 0).any()):
                return retry
            for parameter, weight in zip(model.parameters(), weights):
                parameter.copy_(weight)
        optimizer.load_state_dict(copy.deepcopy(moments))
        for group, rate in zip(optimizer.param_groups, rates):
            group['lr'] = rate*.5**(retry+1)
    raise ValueError('Tối ưu làm mất bề mặt. Kiểm tra ROI/pose/mask, hoặc giảm learning_rate.')


def reconstruct(scene, config, device_name, directory, progress=None, cancelled=None):
    import open3d as o3d
    config.validate(); device = select_device(device_name)
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    if len(scene.views) < 3:
        raise ValueError('Cần ít nhất ba mask có pose khác nhau.')
    centers = np.array([-v.pose[:3, :3].T@v.pose[:3, 3] for v in scene.views])
    azimuths = np.sort(np.degrees(np.arctan2(centers[:, 1], centers[:, 0])) % 360)
    gap = float(np.diff(np.r_[azimuths, azimuths[0]+360]).max())
    if gap > 240:
        raise ValueError('Các góc chưa bao quanh vật. Thu thêm ảnh phía còn lại.')
    directions = centers/np.linalg.norm(centers, axis=1, keepdims=True)
    retained = []
    for i, direction in enumerate(directions):
        if not any(direction@directions[j] > np.cos(np.radians(5)) for j in retained):
            retained.append(i)
    if len(retained) < 3:
        raise ValueError('Ít hơn ba hướng camera độc lập, không thể tối ưu đa góc.')
    heldout = retained[config.holdout_stride-1::config.holdout_stride] if config.holdout_stride and len(retained) >= 10 else []
    training = [i for i in retained if i not in heldout]
    center = np.array([0.,0.,scene.height*.5],np.float32)
    scale = float(np.sqrt(scene.radius**2+(scene.height*.5)**2)/.72)
    bounds = (center,scale*(1+.4/config.grid_resolution)) if config.crop_to_volume else None
    views = [training_view(scene.views[i],scene.K,config.image_size,device,bounds) for i in training]
    grid = Tetrahedra(config.grid_resolution, device)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type == 'cuda' else []):
        torch.manual_seed(config.seed)
        model = ObjectSDF(2/config.grid_resolution).to(device)
    # Volume comes from calibrated workspace dimensions, not a guessed 3D template.
    center_t = torch.tensor(center, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    rng = np.random.default_rng(config.seed)
    history, iou_history = [], []
    retries = 0; started = time.perf_counter()
    for iteration in range(config.iterations+1):
        if cancelled and cancelled():
            raise InterruptedError('Đã hủy tối ưu theo yêu cầu.')
        sdf, deformation = model(grid.points)
        deformed = grid.points+deformation
        surface, faces = grid.surface(deformed, sdf)
        world = surface*scale+center_t
        if iteration % 25 == 0 or iteration == config.iterations:
            score = image_iou(world, faces, views)
            iou_history.append({'iteration': iteration, 'training_iou': score})
            if progress:
                progress(iteration, config.iterations, score)
        if iteration == config.iterations:
            break
        selected = rng.choice(len(views), min(config.batch_views, len(views)), replace=False)
        sigma = 1.25-.65*iteration/config.iterations
        terms, contours = [], []
        for i in selected:
            view = views[i]
            prediction = soft_silhouette(world, faces, view['pose'], view['K'], view['shape'], sigma)
            terms.append(view['full_image_area_weight']*mask_mse(prediction,view['target'],config.alpha(iteration)))
            contours.append(view['full_image_area_weight']*(prediction*view['distance']).mean())
        mask_loss = torch.stack(terms).sum()
        contour_loss = torch.stack(contours).sum()
        regularizer = eikonal_loss(model, surface)
        loss = mask_loss+config.eikonal_weight*regularizer+config.contour_weight*contour_loss
        if not bool(torch.isfinite(loss)):
            raise ValueError('Loss không hữu hạn. Kiểm tra dữ liệu và learning_rate.')
        optimizer.zero_grad(set_to_none=True); loss.backward()
        retries += checked_step(model, optimizer, grid)
        if iteration % 25 == 0 or iteration == config.iterations-1:
            history.append({'iteration': iteration, 'alpha': config.alpha(iteration),
                            'total': float(loss.detach()), 'mask': float(mask_loss.detach()),
                            'eikonal': float(regularizer.detach()), 'contour': float(contour_loss.detach())})
    # Intersections in float64 avoid rounding tiny neighbouring mesh edges together.
    precise, triangles = grid.surface(deformed.detach().double(), sdf.detach().double())
    vertices = (precise*scale+center_t.double()).cpu().numpy()
    mesh = make_mesh(vertices, triangles.cpu().numpy())
    if not mesh.has_triangles():
        raise ValueError('Mesh xuất rỗng.')
    masks = list(raycast_silhouettes(mesh, [(v.mask.shape, v.pose) for v in scene.views], scene.K))
    per_view = {}
    for view, predicted in zip(scene.views, masks):
        truth = view.mask > 0
        iou = float((truth & predicted).sum()/max((truth | predicted).sum(), 1))
        per_view[view.name] = {'iou': iou, 'segmentation': view.provenance, 'pose_source': view.pose_source, 'pose_quality': view.pose_quality,
                               'split': 'held_out_view' if view.name in {scene.views[i].name for i in heldout}
                               else ('train' if view.name in {scene.views[i].name for i in training} else 'duplicate_direction_not_trained')}
        folder = directory/'reprojections'; folder.mkdir(exist_ok=True)
        overlay = view.image.copy()
        for binary, color in ((truth, (255, 220, 0)), (predicted, (0, 110, 255))):
            cs, _ = cv2.findContours(np.uint8(binary), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, cs, -1, color, 1)
        cv2.imwrite(str(folder/f'{view.name}.png'), overlay)
    objects = split_mesh(mesh)
    folder = directory/'objects'; folder.mkdir(exist_ok=True)
    for old in folder.glob('object_*.ply'): old.unlink()
    for i, component in enumerate(objects, 1):
        o3d.io.write_triangle_mesh(str(folder/f'object_{i:02d}.ply'), component)
        o3d.io.write_point_cloud(str(folder/f'object_{i:02d}_points.ply'), component.sample_points_uniformly(10000))
    for extension in ('ply', 'obj'):
        if not o3d.io.write_triangle_mesh(str(directory/f'mesh.{extension}'), mesh):
            raise OSError('Không xuất được mesh.')
    o3d.io.write_point_cloud(str(directory/'points.ply'), mesh.sample_points_uniformly(20000))
    torch.save({'format': ObjectSDF.format_name, 'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'cell_size': model.cell_size, 'center_m': center.tolist(), 'scale_m': scale,
                'settings': config.to_dict(), 'pretrained_weights_used': False}, directory/'scene_sdf.pt')
    for filename, rows in (('loss.csv', history), ('iou.csv', iou_history)):
        with (directory/filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    ious = [value['iou'] for value in per_view.values() if value['split'] == 'train']
    test_ious = [value['iou'] for value in per_view.values() if value['split'] == 'held_out_view']
    report = {'capture_quality': capture_quality([v.pose for v in scene.views],scene.height),
              'model': 'ObjectSDF_from_random_initialization', 'device': str(device),
              'pretrained_weights_used': False, 'renderer': 'own_torch_edge_distance_surrogate',
              'reference': 'TORM Eq. 2–5, DOI 10.1109/LRA.2025.3632680',
              'differences_from_paper': ['Project classical/own-trained segmentation replaces Grounding DINO and SAM',
                                         'Project PyTorch silhouette gradient surrogate',
                                         'Fourier features, MLP width and optimizer settings are project choices',
                                         'Optional bounded-volume crop, with area weighting; sampling and soft tails differ from full-image loss'],
              'iterations': config.iterations, 'elapsed_seconds': round(time.perf_counter()-started, 3),
              'settings': config.to_dict(), 'per_view': per_view, 'median_iou': float(np.median(ious)),
              'mean_iou': float(np.mean(ious)), 'max_azimuth_gap_deg': gap,
              'watertight': mesh.is_watertight(), 'self_intersecting': mesh.is_self_intersecting(),
              'object_count': len(objects), 'components': component_diagnostics(objects), 'optimizer_backtracks': retries,
              'workspace_edge_touched': bool(np.any(np.abs((vertices-center)/scale) > .98)),
              'extent_mm': (np.ptp(np.asarray(mesh.vertices), axis=0)*1000).tolist(),
              'training_views': [scene.views[i].name for i in training],
              'training_crops_xywh': {scene.views[i].name:v['crop_xywh'] for i,v in zip(training,views)},
              'independent_test_views': [scene.views[i].name for i in heldout],
              'heldout_mean_iou': float(np.mean(test_ious)) if test_ious else None,
              'heldout_median_iou': float(np.median(test_ious)) if test_ious else None,
              'evaluation_scope': 'Unseen camera views of this scene, not unseen-object generalization',
              'pose_sources': sorted({v.pose_source for v in scene.views}),
              'contains_estimated_poses': any(v.pose_source not in ('calibrated','robot_hand_eye','synthetic_ground_truth') for v in scene.views),
              'note': 'Training silhouette IoU is not metric accuracy. Inner cavities and thickness are not observed.'}
    write_json(directory/'report.json', report)
    _plot_history(directory, history, iou_history)
    return mesh, report


def _plot_history(directory, history, iou_history):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure = Figure(figsize=(11, 3.5), constrained_layout=True); FigureCanvasAgg(figure)
    losses, alpha, iou = figure.subplots(1, 3)
    for key in ('total', 'mask', 'eikonal'):
        losses.plot([v['iteration'] for v in history], [v[key] for v in history], label=key)
    losses.legend(); losses.set(xlabel='Step', ylabel='Raw loss terms')
    alpha.plot([v['iteration'] for v in history], [v['alpha'] for v in history]); alpha.set(xlabel='Step', ylabel='Envelope alpha')
    iou.plot([v['iteration'] for v in iou_history], [v['training_iou'] for v in iou_history]); iou.set(xlabel='Step', ylabel='Training IoU', ylim=(0, 1))
    figure.savefig(Path(directory)/'optimization.png', dpi=140)


def mesh_from_checkpoint(checkpoint, resolution=None, device_name='cpu'):
    device = select_device(device_name)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state.get('format') != ObjectSDF.format_name or state.get('pretrained_weights_used') is not False:
        raise ValueError('Checkpoint không phải ObjectSDF của dự án.')
    grid = Tetrahedra(resolution or state['settings']['grid_resolution'], device)
    model = ObjectSDF(state['cell_size']).to(device); model.load_state_dict(state['state_dict'])
    with torch.no_grad():
        sdf, delta = model(grid.points)
        vertices, faces = grid.surface((grid.points+delta).double(), sdf.double())
    vertices = vertices.cpu().numpy()*state['scale_m']+np.asarray(state['center_m'])
    return make_mesh(vertices, faces.cpu().numpy())
