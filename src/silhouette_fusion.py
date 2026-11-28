"""Build a visual hull, then carve only free space corroborated by raw depth."""

from dataclasses import dataclass
import math

import cv2
import numpy as np
import open3d as o3d
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes


@dataclass
class View:
    index: int
    pose: np.ndarray
    mask: np.ndarray
    direction: np.ndarray
    azimuth_deg: float
    raw_depth: np.ndarray | None
    trusted_mask: np.ndarray | None


def _make_views(shapes, poses, K, masks, raw_depths, trusted_masks, distortion):
    n = len(poses)
    if len(masks) != n or any(items is not None and len(items) != n
                               for items in (raw_depths, trusted_masks)):
        raise ValueError("Mỗi góc nhìn phải có một ảnh, một tư thế và các mặt nạ tương ứng.")
    views, rejected = [], {}
    maps = {}
    for index, (shape, pose, mask) in enumerate(zip(shapes, poses, masks)):
        if mask is None or mask.shape != shape:
            rejected[index] = "thiếu mặt nạ"
            continue
        if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-3)
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-3)
                or pose[2, 3] <= .1):
            rejected[index] = "tư thế camera không hợp lệ"
            continue
        mask = (mask > 0).astype(np.uint8)
        if np.count_nonzero(mask) < 120:
            rejected[index] = "mặt nạ quá nhỏ"
            continue
        if any(np.any(border) for border in (mask[0], mask[-1], mask[:, 0], mask[:, -1])):
            rejected[index] = "vật chạm mép ảnh"
            continue
        count, _, areas, _ = cv2.connectedComponentsWithStats(mask)
        if count > 2 and areas[1:, cv2.CC_STAT_AREA].max() < .80 * np.count_nonzero(mask):
            rejected[index] = "mặt nạ bị tách thành nhiều mảnh"
            continue
        raw = raw_depths[index] if raw_depths is not None else None
        trusted = trusted_masks[index] if trusted_masks is not None else None
        if any(image is not None and image.shape != shape for image in (raw, trusted)):
            raise ValueError(f"Depth và mặt nạ tin cậy phải khớp ảnh ở góc {index}.")
        if distortion is not None and np.any(distortion):
            if shape not in maps:
                h, w = shape
                maps[shape] = cv2.initUndistortRectifyMap(K, distortion, None, K, (w, h), cv2.CV_32FC1)
            map_x, map_y = maps[shape]
            mask = cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST)
            if raw is not None:
                raw = cv2.remap(raw, map_x, map_y, cv2.INTER_NEAREST)
            if trusted is not None:
                trusted = cv2.remap(trusted, map_x, map_y, cv2.INTER_NEAREST)
            if np.count_nonzero(mask) < 120:
                rejected[index] = "mặt nạ quá nhỏ sau hiệu chỉnh ống kính"
                continue
        camera = -pose[:3, :3].T @ pose[:3, 3]
        direction = camera / np.linalg.norm(camera)
        if any(direction @ view.direction > math.cos(math.radians(7.0)) for view in views):
            rejected[index] = "góc trùng hoặc cách góc đã chọn dưới 7°"
            continue
        views.append(View(index, pose, mask, direction, math.degrees(math.atan2(camera[1], camera[0])),
                          raw, trusted))
    return views, rejected


def _project(points, pose, K):
    camera = points @ pose[:3, :3].T + pose[:3, 3]
    z = camera[:, 2]
    pixel = camera[:, :2] / np.maximum(z[:, None], 1e-3)
    pixel = pixel * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return pixel.astype(np.float32), z


def _sample(image, pixels, border, interpolation=cv2.INTER_LINEAR):
    # OpenCV remap requires both output dimensions below SHRT_MAX.
    uv = pixels.reshape(-1, 1, 2)
    return cv2.remap(image, uv, None, interpolation,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=border).ravel()


def _mesh_from_field(field, origin, pitch):
    if field.max() <= 0 or field.min() >= 0:
        raise ValueError("Các đường bao không giao nhau trong vùng quét. Kiểm tra mask, góc quay và kích thước vùng vật.")
    # A negative border closes the discretized volume, including the support plane.
    # Keep the interpolated crossings off grid vertices. Extremely short edges
    # can cause numerical self-intersections in the exported mesh.
    field = np.where(field > 0, np.maximum(field, .025 * pitch),
                     np.minimum(field, -.025 * pitch))
    field = np.pad(field, 1, constant_values=-pitch)
    vertices, faces, _, _ = marching_cubes(field, 0.0, spacing=(pitch,) * 3,
                                            gradient_direction="ascent", allow_degenerate=False)
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices + origin - pitch),
        o3d.utility.Vector3iVector(np.ascontiguousarray(faces)),
    )
    clusters, sizes, _ = mesh.cluster_connected_triangles()
    if len(sizes) > 1:
        mesh.remove_triangles_by_mask(np.asarray(sizes)[np.asarray(clusters)] < max(30, max(sizes) * .01))
        mesh.remove_unreferenced_vertices()
    return mesh


def _raycast(mesh, shapes_and_poses, K, distortion=None):
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    ray_grids = {}
    for (h, w), pose in shapes_and_poses:
        if (h, w) not in ray_grids:
            ys, xs = np.indices((h, w), dtype=np.float32)
            if distortion is not None and np.any(distortion):
                pixels = np.stack((xs, ys), axis=-1).reshape(-1, 1, 2)
                xy = cv2.undistortPoints(pixels, K, distortion).reshape(h, w, 2)
            else:
                xy = np.stack(((xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1]), axis=-1)
            ray_grids[h, w] = np.dstack((xy, np.ones_like(xs)))
        directions = (ray_grids[h, w] @ pose[:3, :3]).astype(np.float32)
        origin = (-pose[:3, :3].T @ pose[:3, 3]).astype(np.float32)
        rays = np.concatenate((np.broadcast_to(origin, directions.shape), directions), axis=-1)
        hits = scene.cast_rays(o3d.core.Tensor(rays), nthreads=2)
        front = hits["t_hit"].numpy()
        incidence = np.abs(np.einsum("ijk,ijk->ij", hits["primitive_normals"].numpy(), directions))
        yield front, incidence / np.linalg.norm(directions, axis=-1)


def render_front_depths(mesh, shapes_and_poses, K, distortion=None):
    """Render the first surface of the reconstructed mesh in each original RGB image."""
    for front, _ in _raycast(mesh, shapes_and_poses, K, distortion):
        yield np.where(np.isfinite(front), front, 0).astype(np.float32)


def _depth_evidence(mesh, views, K, pitch):
    evidence, diagnostics = [], {}
    for view, (front, incidence) in zip(views, _raycast(mesh, ((v.mask.shape, v.pose) for v in views), K)):
        hit = np.isfinite(front)
        silhouette = view.mask > 0
        overlap = hit & silhouette
        metrics = {"silhouette_iou": round(np.count_nonzero(overlap) /
                                            np.count_nonzero(hit | silhouette), 4)}
        if view.raw_depth is not None:
            raw = view.raw_depth
            valid = np.isfinite(raw) & (raw > .10)
            in_core = cv2.erode(view.mask, np.ones((5, 5), np.uint8)) > 0
            delta = np.subtract(raw, np.where(hit, front, 0))
            candidate = (overlap & in_core & valid & (incidence > .25)
                         & (delta >= -max(.004, 2 * pitch)) & (delta <= .012))
            if view.trusted_mask is None:
                candidate[:] = False
            else:
                candidate &= view.trusted_mask > 0
            count = int(np.count_nonzero(candidate))
            metrics.update(raw_missing_pixels=int(np.count_nonzero(silhouette & ~valid)),
                           raw_behind_hull_pixels=int(np.count_nonzero(overlap & valid & (delta > .012))),
                           trusted_depth_pixels=count if count >= 32 else 0)
            if count >= 32:
                evidence.append((view.pose, np.where(candidate, raw, 0).astype(np.float32),
                                 np.where(candidate, front, 0).astype(np.float32)))
        diagnostics[view.index] = metrics
    return evidence, diagnostics


def _carve_confirmed_depth(field, points, evidence, K, pitch):
    # Two geometrically distinct cameras must see the same voxel as free space.
    # Only the narrow band in front of an accepted first-surface depth can vote.
    eligible = np.flatnonzero(field.ravel() >= -2 * pitch)
    flat = field.ravel()
    changed = 0
    for start in range(0, len(eligible), 24000):
        indices = eligible[start:start + 24000]
        best = np.full(len(indices), -np.inf, np.float32)
        second = best.copy()
        for pose, raw, front in evidence:
            pixels, z = _project(points[indices], pose, K)
            measured = _sample(raw, pixels, 0, cv2.INTER_NEAREST)
            first_hit = _sample(front, pixels, 0, cv2.INTER_NEAREST)
            score = np.where((measured > 0) & (z >= first_hit - 2 * pitch),
                             measured - z - max(.002, pitch), -np.inf)
            second = np.maximum(second, np.minimum(best, score))
            best = np.maximum(best, score)
        proposed = np.minimum(flat[indices], -second)
        changed += int(np.count_nonzero((flat[indices] > 0) & (proposed <= 0)))
        flat[indices] = proposed
    return changed


def fuse_silhouettes(shapes, poses, K, masks, voxel_length, radius, height, min_ratio,
                     smooth_iterations, raw_depths=None, trusted_masks=None, distortion=None):
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("Thông số nội tại camera không hợp lệ.")
    if min(voxel_length, radius, height) <= 0:
        raise ValueError("Kích thước voxel và vùng quét phải dương.")
    views, rejected = _make_views(shapes, poses, K, masks, raw_depths, trusted_masks, distortion)
    if len(views) < 3:
        raise ValueError("Cần ít nhất 3 góc nhìn khác nhau có mặt nạ và tư thế hợp lệ để dựng đa góc.")
    azimuths = np.sort([view.azimuth_deg % 360 for view in views])
    max_gap = float(np.max(np.diff(np.r_[azimuths, azimuths[0] + 360])))
    if max_gap > 240:
        raise ValueError(f"Thiếu các góc quanh vật, khoảng trống góc phương vị {max_gap:.0f}°. Hãy thu thêm phía còn lại.")
    # Limit the largest grid dimension to bound latency and memory for tall objects.
    radius *= 1.15
    height *= 1.12
    pitch = max(voxel_length, 2 * radius / 128, height / 180)
    xs = np.arange(-radius, radius + pitch, pitch, dtype=np.float32)
    zs = np.arange(-.5 * pitch, height + pitch, pitch, dtype=np.float32)
    grid = np.meshgrid(xs, xs, zs, indexing="ij")
    points = np.stack(grid, axis=-1).reshape(-1, 3)
    field = np.empty(len(points), np.float32)
    silhouettes = []
    for view in views:
        inside = cv2.distanceTransform(view.mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        outside = cv2.distanceTransform(1 - view.mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        # A pixel straddles the contour at its edge, half a pixel from its center.
        silhouettes.append(np.where(view.mask > 0, inside - .5, .5 - outside))
    # Keep the order statistic itself. Averaging it with rejected silhouettes
    # lets a single clipped mask dominate even when the configured ratio allows it.
    skip = min(int(len(views) * (1 - np.clip(min_ratio, .5, 1.0)) + 1e-6), len(views) - 3)
    for start in range(0, len(points), 24000):
        chunk = points[start:start + 24000]
        values = np.empty((len(views), len(chunk)), np.float32)
        for i, (view, silhouette) in enumerate(zip(views, silhouettes)):
            pixels, z = _project(chunk, view.pose, K)
            distance = _sample(silhouette, pixels, -100.0) * (z / K[0, 0])
            values[i] = np.where(z > .1, distance, -.1)
        values.partition(skip, axis=0)
        field[start:start + len(chunk)] = values[skip]
    field = gaussian_filter(field.reshape(grid[0].shape), sigma=.7)
    field = np.minimum(field, grid[2])  # board support plane, z = 0
    origin = np.array([xs[0], xs[0], zs[0]])
    baseline = _mesh_from_field(field, origin, pitch)
    evidence, baseline_metrics = _depth_evidence(baseline, views, K, pitch)
    carved = 0
    mesh = baseline
    if len(evidence) >= 2:
        trial = field.copy()
        carved = _carve_confirmed_depth(trial, points, evidence, K, pitch)
        if carved and trial.max() > 0:
            mesh = _mesh_from_field(trial, origin, pitch)
        else:
            carved = 0
    if smooth_iterations:
        smoothed = mesh.filter_smooth_taubin(number_of_iterations=smooth_iterations)
        if not smoothed.is_self_intersecting():
            mesh = smoothed
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color((.68, .77, .84))

    for view, (front, _) in zip(views, _raycast(mesh, ((v.mask.shape, v.pose) for v in views), K)):
        hit, mask = np.isfinite(front), view.mask > 0
        baseline_metrics[view.index]["final_silhouette_iou"] = round(
            np.count_nonzero(hit & mask) / np.count_nonzero(hit | mask), 4)
    # Fall back to the RGB hull if metric carving damaged the outlines appreciably.
    if carved and any(metrics["final_silhouette_iou"] + .03 < metrics["silhouette_iou"]
                      for metrics in baseline_metrics.values()):
        mesh = baseline
        carved = 0
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color((.68, .77, .84))
        for metrics in baseline_metrics.values():
            metrics["final_silhouette_iou"] = metrics["silhouette_iou"]

    median_iou = float(np.median([m["final_silhouette_iou"] for m in baseline_metrics.values()]))
    clips_volume = bool(np.any(field[[0, -1]] > 0) or np.any(field[:, [0, -1]] > 0)
                        or np.any(field[:, :, -1] > 0))
    used = [view.index for view in views]
    return mesh, {
        "method": "visual_hull_with_verified_depth" if carved else "visual_hull",
        "used_indices": used,
        "rejected_indices": rejected,
        "max_azimuth_gap_deg": round(max_gap, 1),
        "median_silhouette_iou": round(median_iou, 4),
        "passes_silhouette_check": median_iou >= .70 and max_gap <= 90 and not clips_volume,
        "voxel_pitch_mm": round(1000 * pitch, 3),
        "depth_evidence_views": len(evidence),
        "voxels_carved_by_depth": carved,
        "workspace_edge_touched": clips_volume,
        "per_view": baseline_metrics,
    }
