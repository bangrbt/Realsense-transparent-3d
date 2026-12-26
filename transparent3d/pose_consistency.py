"""Cross-view agreement of silhouettes and camera poses, before surface fitting.

Support-plane checks constrain height and tilt; they cannot see a camera pose that
slides in XY or yaws about the table normal. A rigid object can: with correct poses
and masks, one volume must project onto every silhouette. This module carves a
coarse voting hull, projects it back and measures how far each silhouette sits
from it. No marker, label, reference mesh or glass depth is read.

The test is relative. A wrong but uniform scale (for example a board printed at
the wrong size) keeps every view consistent, so passing never verifies mm accuracy.
A failure does not separate a bad pose from a bad mask or a moved object.
"""
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from transparent3d.geometry import validate_pose
from transparent3d.geotrans_geometry import camera_pixels, camera_rays

DEFAULTS = dict(enabled=True, action='report', min_views=8, grid=56, vote=.75,
                max_median_offset_mm=3., max_p90_offset_mm=10., min_median_iou=.80)


@dataclass
class Silhouette:
    name: str
    mask: np.ndarray
    pose: np.ndarray


def resolve_options(options=None):
    options = dict(options or {}); unknown = set(options)-set(DEFAULTS)
    if unknown: raise ValueError(f'Tham số pose_consistency không được hỗ trợ: {sorted(unknown)}')
    result = dict(DEFAULTS, **options)
    if not isinstance(result['enabled'], bool) or result['action'] not in ('report', 'block'):
        raise ValueError('pose_consistency cần enabled true/false và action report hoặc block.')
    if not 6 <= int(result['min_views']) or not 24 <= int(result['grid']) <= 128 or not .5 < result['vote'] <= 1:
        raise ValueError('pose_consistency cần min_views ≥6, grid 24–128 và vote trong (0.5,1].')
    if min(result[k] for k in ('max_median_offset_mm', 'max_p90_offset_mm')) <= 0 or not 0 < result['min_median_iou'] < 1:
        raise ValueError('Ngưỡng pose_consistency không hợp lệ.')
    return result


def common_centre(origins, directions):
    """Robust (L1) world point closest to every silhouette-centre ray."""
    projectors = np.eye(3)-directions[:, :, None]*directions[:, None, :]
    weights = np.ones(len(origins))
    for _ in range(40):
        normal = np.einsum('n,nij->ij', weights, projectors)
        if np.linalg.cond(normal) > 1e6: raise ValueError('Các tia nhìn gần song song')
        centre = np.linalg.solve(normal, np.einsum('n,nij,nj->i', weights, projectors, origins))
        distance = np.linalg.norm(np.einsum('nij,nj->ni', projectors, centre-origins), axis=1)
        weights = 1/np.maximum(distance, 1e-3)
    return centre, distance


def common_volume(masks, poses, K, distortion=None, distortion_model='brown_conrady', grid=56):
    """Voxel samples around the point every silhouette looks at; no size template."""
    centroids = []; spans = []
    for mask in masks:
        m = cv2.moments(mask, binaryImage=True); x, y, w, h = cv2.boundingRect(mask)
        centroids.append((m['m10']/m['m00'], m['m01']/m['m00'])); spans.append(np.hypot(w, h))
    centroids = np.array(centroids); poses = np.asarray(poses)
    rays = np.c_[camera_rays(centroids[:, None], K, distortion, distortion_model), np.ones(len(masks))]
    R = poses[:, :3, :3]; t = poses[:, :3, 3]
    origins = -np.einsum('nji,nj->ni', R, t); directions = np.einsum('nji,nj->ni', R, rays)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    centre, ray_distance = common_centre(origins, directions); depth = (R@centre+t)[:, 2]
    if np.any(depth < .02): raise ValueError('Tâm chung nằm sau camera')
    metres_per_pixel = depth/np.sqrt(K[0, 0]*K[1, 1])
    # Bounds follow the observed silhouettes, not a size template.
    half = .75*float(np.median(np.array(spans)*metres_per_pixel)); step = 2*half/grid
    axis = (np.arange(grid)+.5)*step-half
    points = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)+centre
    return dict(centre=centre, ray_distance=ray_distance, centroids=centroids, metres_per_pixel=metres_per_pixel, step=step, points=points)


def project(points, pose, K, shape, distortion=None, distortion_model='brown_conrady'):
    """Integer pixels of world samples; samples outside the raster are set to 0 and flagged."""
    camera = points@pose[:3, :3].T+pose[:3, 3]; h, w = shape
    uv = np.rint(camera_pixels(camera, K, distortion, distortion_model))
    inside = (camera[:, 2] > .02)&(uv[:, 0] >= 0)&(uv[:, 0] < w)&(uv[:, 1] >= 0)&(uv[:, 1] < h)
    return np.where(inside[:, None], uv, 0).astype(np.int32), inside


def render(pixels, shape, voxel_px):
    """Silhouette of projected voxels, closed over the voxel spacing."""
    if not len(pixels): return None
    image = np.zeros(shape, np.uint8); image[pixels[:, 1], pixels[:, 0]] = 1
    size = int(np.ceil(voxel_px))+1; size += 1-size%2
    return cv2.morphologyEx(cv2.copyMakeBorder(image, size, size, size, size, cv2.BORDER_CONSTANT),
                            cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))[size:-size, size:-size]


def check(silhouettes, K, distortion=None, distortion_model='brown_conrady', options=None, cancelled=None):
    """Silhouettes are full-raster masks; pass distortion only for raw images."""
    options = resolve_options(options); K = np.asarray(K, float)
    distortion = None if distortion is None else np.asarray(distortion, float)
    report = dict(status='unknown', reasons=[], thresholds={k: options[k] for k in DEFAULTS if k not in ('enabled', 'action')},
                  thresholds_are_project_heuristics=True, metric_accuracy_verified=False,
                  scope='Relative agreement of masks and poses. Uniform scale error stays invisible; a failure does not identify pose, mask or object motion.')
    items = []; skipped = {}
    for item in silhouettes:
        mask = np.uint8(np.asarray(item.mask) > 0)
        if not mask.any(): skipped[item.name] = 'empty_mask'; continue
        if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
            skipped[item.name] = 'touches_image_edge'; continue
        items.append((item.name, mask, validate_pose(item.pose)))
    report.update(views=len(items), skipped=skipped)
    if len(items) < options['min_views']:
        report['reasons'].append(f"Chỉ có {len(items)} silhouette dùng được, cần ≥{options['min_views']}"); return report
    try: volume = common_volume([m for _, m, _ in items], [p for *_, p in items], K, distortion, distortion_model, options['grid'])
    except ValueError as exc: report['reasons'].append(str(exc)); return report
    centre, ray_distance, centroids, metres_per_pixel, step, points = (volume[k] for k in
        ('centre', 'ray_distance', 'centroids', 'metres_per_pixel', 'step', 'points'))
    report.update(common_centre_m=centre.tolist(), ray_distance_mm=dict(median=float(np.median(ray_distance)*1000),
                  p90=float(np.percentile(ray_distance, 90)*1000)))
    votes = np.zeros(len(points), np.int32); seen = np.zeros(len(points), np.int32); projections = []
    for (name, mask, pose) in items:
        if cancelled and cancelled(): raise InterruptedError('Cancelled during pose consistency check')
        uv, inside = project(points, pose, K, mask.shape, distortion, distortion_model)
        seen += inside; votes += inside&(mask[uv[:, 1], uv[:, 0]] > 0); projections.append((uv, inside))
    # Out-of-frame samples abstain, but a voxel still needs broad support.
    hull = (seen >= max(options['min_views'], .5*len(items)))&(votes >= options['vote']*seen)
    report['hull_voxels'] = int(hull.sum())
    if hull.sum() < 30:
        report.update(status='inconsistent'); report['reasons'].append('Không có vùng 3D chung đủ lớn giữa các silhouette'); return report
    rows = {}
    for (name, mask, pose), (uv, inside), centroid, scale in zip(items, projections, centroids, metres_per_pixel):
        image = render(uv[hull&inside], mask.shape, step/scale)
        if image is None: rows[name] = dict(offset_mm=None, offset_px=None, iou=0.); continue
        m = cv2.moments(image, binaryImage=True); delta = centroid-np.array([m['m10'], m['m01']])/m['m00']
        rows[name] = dict(offset_mm=float(np.linalg.norm(delta)*scale*1000), offset_px=[float(v) for v in delta],
                          iou=float(np.count_nonzero(image&mask)/np.count_nonzero(image|mask)))
    offsets = np.array([np.inf if r['offset_mm'] is None else r['offset_mm'] for r in rows.values()])
    ious = np.array([r['iou'] for r in rows.values()])
    finite = lambda v: float(v) if np.isfinite(v) else None
    median, p90 = np.median(offsets), np.percentile(offsets, 90, method='nearest')
    report.update(offset_mm=dict(median=finite(median), p90=finite(p90), max=finite(offsets.max())),
                  median_iou=float(np.median(ious)), voxel_mm=step*1000, per_view=rows,
                  suspect_views=[n for n, r in sorted(rows.items(), key=lambda p: -(p[1]['offset_mm'] if p[1]['offset_mm'] is not None else np.inf))
                                 if r['offset_mm'] is None or r['offset_mm'] > options['max_p90_offset_mm']])
    if median > options['max_median_offset_mm']: report['reasons'].append(f"độ lệch trung vị {median:.1f} mm vượt {options['max_median_offset_mm']:g} mm")
    if report['median_iou'] < options['min_median_iou']: report['reasons'].append(f"IoU tái chiếu khối chung {report['median_iou']:.2f} dưới {options['min_median_iou']:g}")
    # Most views disagreeing points at the trajectory; a bad tail with a good
    # median points at individual frames. Neither is proof of the cause.
    report['status'] = 'inconsistent' if report['reasons'] else 'suspect_views' if p90 > options['max_p90_offset_mm'] else 'consistent'
    if report['status'] == 'suspect_views': report['reasons'].append(f"độ lệch P90 {p90:.1f} mm vượt {options['max_p90_offset_mm']:g} mm")
    return report


def message(report):
    """One user-facing sentence, or None when no action is supported by evidence."""
    why = '; '.join(report['reasons'])
    if report['status'] == 'inconsistent':
        return f'Mask và pose không khớp giữa đa số góc ({why}). Thường do pose trôi hoặc vật/bảng bị dịch, cũng có thể do mask sai hàng loạt; xem lại mask, nếu mask đúng thì thu lại trước khi tin mesh.'
    if report['status'] == 'suspect_views':
        names = report['suspect_views']; shown = ', '.join(names[:5])+('…' if len(names) > 5 else '')
        return f'{len(names)} góc có mask hoặc pose lệch khỏi các góc còn lại ({why}): {shown}. Kiểm tra mask các góc này trước.'
    return None


def check_scene(scene, options=None, cancelled=None):
    """Scene rasters are already undistorted. Uses every view, but fits nothing."""
    return check([Silhouette(v.name, v.mask, v.pose) for v in scene.views], scene.K, options=options, cancelled=cancelled)


def check_session(directory, config, pose_file=None, masks_dir=None, cancelled=None):
    """Read-only check of saved masks in raw image coordinates."""
    from transparent3d.annotations import prediction_index
    from transparent3d.scene import intrinsics_matrix, read_json
    root = Path(directory); intr = read_json(root/'intrinsics.json'); records = read_json(pose_file or root/'frames.json')
    records = [r for r in records if r.get('pose_valid') and r.get('pose_quality', {}).get('loop_consistency_ok') is not False]
    if len({r['pose_frame_id'] for r in records if r.get('pose_frame_id')}) > 1:
        raise ValueError('Các view thuộc nhiều hệ tọa độ.')
    labels = read_json(root/'labels.json') if (root/'labels.json').is_file() and not config.get('ignore_manual_labels', False) else {}
    predicted = prediction_index(root); items = []; sources = {}; missing = []
    for record in records:
        name = record['stem']
        if Path(name).name != name or name in ('.', '..'): raise ValueError('Tên view không hợp lệ.')
        if masks_dir is not None: path, source = Path(masks_dir)/f'{name}.png', 'explicit_masks_dir'
        elif labels.get(name, {}).get('source') == 'manual': path, source = root/labels[name]['path'], 'manual_label'
        elif predicted.get(name, {}).get('path'): path, source = root/predicted[name]['path'], 'automatic_prediction'
        else: missing.append(name); continue
        mask = cv2.imread(str(path), 0)
        if mask is None: missing.append(name); continue
        items.append(Silhouette(name, mask, np.array(record['T_cam_from_world']))); sources[source] = sources.get(source, 0)+1
    report = check(items, intrinsics_matrix(intr), intr.get('coeffs'), intr.get('distortion_model', 'brown_conrady'),
                   config.get('pose_consistency'), cancelled)
    report.update(scene=str(root), pose_file=str(pose_file or root/'frames.json'), mask_sources=sources, missing_masks=missing,
                  pose_sources=sorted({r.get('pose_source', 'unknown') for r in records}), scene_files_modified=False)
    return report
