"""Interactive Target Object Selection, Silhouette Axis Alignment & Local 3D Support-Plane Localization."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import cv2
import numpy as np
import open3d as o3d


@dataclass
class SelectedObjectTarget:
    """Represents a user-selected 3D/2D target object on a support surface."""

    bbox_xywh: Tuple[int, int, int, int]          # (x, y, w, h) in full camera image coords
    T_cam_from_base: np.ndarray                   # (4, 4) SE(3): origin at object base center, +Z UP
    radius_m: float                               # Estimated horizontal cylinder radius (meters)
    height_m: float                               # Estimated vertical object height (meters)
    base_distance_m: float                        # Metric distance from camera to object base
    plane_depth_m: np.ndarray                     # (H, W) float32 theoretical tabletop depth
    cylinder_roi_mask: np.ndarray                 # (H, W) uint8 3D cylinder projected mask (for 360 spin)
    tight_box_mask: np.ndarray                    # (H, W) uint8 padded 2D bounding box mask (for 1-view)
    bottom_ring_px: np.ndarray                    # (36, 2) int32 projected bottom circle
    top_ring_px: np.ndarray                       # (36, 2) int32 projected top circle
    fg_strokes: np.ndarray                        # (H, W) uint8 user '+' foreground brush mask
    bg_strokes: np.ndarray                        # (H, W) uint8 user '-' background brush mask

    @property
    def est_height_cm(self) -> float:
        return self.height_m * 100.0

    @property
    def est_diameter_cm(self) -> float:
        return self.radius_m * 200.0


def estimate_silhouette_2d_axis(
    mask: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, float, float, float]]:
    """
    Estimate the true 2D upright symmetry axis of a segmented object silhouette:
      Returns (center_2d [u, v], axis_up_2d [du, dv] with dv < 0, s_min, s_max, med_perp_width_px).
      Robust against camera roll (e.g. 15° tilted hand-held shots) and tapered necks!
    """
    ys, xs = np.where(mask > 0)
    if len(xs) < 60:
        return None

    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    mean_pt = np.mean(pts, axis=0)
    centered = pts - mean_pt
    cov = (centered.T @ centered) / max(len(pts) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Initial major axis from PCA; if nearly square, prefer image-up (0, -1)
    if eigvals[1] > 1.35 * max(eigvals[0], 1e-6):
        axis_init = eigvecs[:, 1].copy()
    else:
        axis_init = np.array([0.0, -1.0], dtype=np.float64)

    if axis_init[1] > 0:
        axis_init = -axis_init
    # Upright tabletop objects shouldn't tilt more than ~42 deg from image vertical
    if abs(axis_init[0]) > 0.67:
        axis_init = np.array([0.0, -1.0], dtype=np.float64)

    # Refine symmetry axis by fitting a line through perpendicular chord midpoints across [18%, 82%]
    s_init = centered @ axis_init
    n_init = np.array([-axis_init[1], axis_init[0]], dtype=np.float64)
    d_init = centered @ n_init
    s_lo, s_hi = float(np.percentile(s_init, 18)), float(np.percentile(s_init, 82))

    axis_up = axis_init
    if s_hi - s_lo >= 12.0:
        bins = np.linspace(s_lo, s_hi, 15)
        mid_s, mid_d = [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            in_b = (s_init >= b0) & (s_init < b1)
            if np.count_nonzero(in_b) >= 5:
                d_vals = d_init[in_b]
                mid_s.append(0.5 * (b0 + b1))
                mid_d.append(0.5 * float(np.percentile(d_vals, 95) + np.percentile(d_vals, 5)))
        if len(mid_s) >= 6:
            slope_d, intercept_d = np.polyfit(np.array(mid_s), np.array(mid_d), 1)
            if abs(slope_d) < 0.45:
                refined_dir = axis_init + slope_d * n_init
                refined_dir /= max(np.linalg.norm(refined_dir), 1e-8)
                if refined_dir[1] > 0:
                    refined_dir = -refined_dir
                mean_pt = mean_pt + intercept_d * n_init
                axis_up = refined_dir

    rel = pts - mean_pt
    s_proj = rel @ axis_up
    n_perp = np.array([-axis_up[1], axis_up[0]], dtype=np.float64)
    d_proj = rel @ n_perp

    s_min = float(np.percentile(s_proj, 0.5))
    s_max = float(np.percentile(s_proj, 99.5))

    # Median perpendicular width across [20%, 75%] of object height
    widths = []
    for q0, q1 in zip(np.linspace(0.18, 0.72, 10), np.linspace(0.24, 0.78, 10)):
        sb0 = s_min + q0 * (s_max - s_min)
        sb1 = s_min + q1 * (s_max - s_min)
        sel = (s_proj >= sb0) & (s_proj <= sb1)
        if np.count_nonzero(sel) >= 4:
            dv = d_proj[sel]
            widths.append(float(np.percentile(dv, 97) - np.percentile(dv, 3)))
    med_w = float(np.median(widths)) if widths else float(np.percentile(d_proj, 97) - np.percentile(d_proj, 3))
    return mean_pt, axis_up, s_min, s_max, max(med_w, 4.0)


def align_pose_to_silhouette_axis(
    transparent_mask: np.ndarray,
    K: np.ndarray,
    T_cam_from_world: np.ndarray,
    max_roll_correction_deg: float = 28.0,
    recenter_base: bool = True,
) -> np.ndarray:
    """
    Self-Calibrating 3D Upright Pose Refinement:
    Shiny ceramic tiles or oblique camera roll often leave local plane RANSAC normals tilted
    sideways relative to the true upright object silhouette.
    This aligns the 2D projection of +Z_world with the silhouette's 2D medial symmetry axis
    via a pure rotation around the viewing ray, and optionally locks the 3D base center onto
    the bottom silhouette contact!
    """
    est = estimate_silhouette_2d_axis(transparent_mask)
    if est is None:
        return T_cam_from_world.copy()

    mean_2d, axis_up_2d, s_min, _s_max, med_w_px = est
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    T_out = T_cam_from_world.copy().astype(np.float64)
    R_cw = T_out[:3, :3].copy()
    t_cw = T_out[:3, 3].copy()
    if t_cw[2] <= 0.12:
        return T_out

    # Project current 3D +Z_world axis at t_cw into 2D image coordinates
    p0 = t_cw
    p1 = t_cw + 0.10 * R_cw[:, 2]
    if p1[2] <= 0.08:
        return T_out

    u0 = fx * p0[0] / p0[2] + cx
    v0 = fy * p0[1] / p0[2] + cy
    u1 = fx * p1[0] / p1[2] + cx
    v1 = fy * p1[1] / p1[2] + cy
    proj_z_2d = np.array([u1 - u0, v1 - v0], dtype=np.float64)
    pz_norm = float(np.linalg.norm(proj_z_2d))

    if pz_norm > 1.5:
        proj_z_2d /= pz_norm
        # Signed angle in 2D image from proj_z_2d to axis_up_2d
        cross_2d = float(proj_z_2d[0] * axis_up_2d[1] - proj_z_2d[1] * axis_up_2d[0])
        dot_2d = float(np.clip(np.dot(proj_z_2d, axis_up_2d), -1.0, 1.0))
        dtheta = math.atan2(cross_2d, dot_2d)
        max_rad = math.radians(max_roll_correction_deg)
        if abs(dtheta) <= max_rad and abs(dtheta) > math.radians(0.4):
            # Rotate R_cw around unit viewing ray v_ray = p0 / ||p0|| by +dtheta
            # (In pinhole coords +X right, +Y down, +Z forward, right-hand rotation around +Z
            #  rotates 2D vectors by +dtheta!)
            v_ray = p0 / np.linalg.norm(p0)
            R_roll, _ = cv2.Rodrigues(v_ray * dtheta)
            R_cw = R_roll @ R_cw
            # Re-orthonormalize cleanly
            z_ax = R_cw[:, 2] / np.linalg.norm(R_cw[:, 2])
            x_ax = R_cw[:, 0] - np.dot(R_cw[:, 0], z_ax) * z_ax
            x_ax /= max(np.linalg.norm(x_ax), 1e-8)
            y_ax = np.cross(z_ax, x_ax)
            y_ax /= max(np.linalg.norm(y_ax), 1e-8)
            R_cw = np.column_stack([x_ax, y_ax, z_ax])
            T_out[:3, :3] = R_cw

    if recenter_base:
        # Bottom-most point along the 2D symmetry axis
        bot_2d = mean_2d + s_min * axis_up_2d
        u_bot, v_bot = float(bot_2d[0]), float(bot_2d[1])
        z_up_c = R_cw[:, 2]
        plane_rhs = float(np.dot(z_up_c, t_cw))
        ray_bot = np.array([(u_bot - cx) / fx, (v_bot - cy) / fy, 1.0], dtype=np.float64)
        denom = float(np.dot(z_up_c, ray_bot))
        if abs(denom) > 1e-4:
            z_hit = float(np.clip(plane_rhs / denom, 0.16, 2.20))
            if abs(z_hit - t_cw[2]) < 0.25:
                p_front_c = ray_bot * z_hit
                n_perp = np.array([-axis_up_2d[1], axis_up_2d[0]])
                f_perp = math.hypot(fx * n_perp[0], fy * n_perp[1])
                r_base = float(np.clip(0.5 * med_w_px * z_hit / max(f_perp, 1.0), 0.012, 0.150))
                to_cam_c = -p_front_c
                to_cam_table = to_cam_c - np.dot(to_cam_c, z_up_c) * z_up_c
                tc_n = float(np.linalg.norm(to_cam_table))
                if tc_n > 1e-5:
                    new_base_c = p_front_c - r_base * (to_cam_table / tc_n)
                    # Bound lateral shift smoothly to avoid wild jumps on partial silhouettes
                    if np.linalg.norm(new_base_c - t_cw) <= 0.065:
                        T_out[:3, 3] = new_base_c

    return T_out


def build_selected_object_target(
    depth_m: np.ndarray,
    K: np.ndarray,
    bbox_xywh: Tuple[int, int, int, int],
    fg_strokes: Optional[np.ndarray] = None,
    bg_strokes: Optional[np.ndarray] = None,
) -> SelectedObjectTarget:
    """
    Given a user-drawn 2D bounding box (x, y, w, h) covering the target object from its top
    down to its contact base on the table:
      1. Fits the 3D support plane specifically in the local neighborhood around the bottom
         of the user's box (immune to distant floors, walls, or other tables!).
      2. Stabilizes lateral plane roll on shiny surfaces so upright objects don't get skewed axes.
      3. Intersects the box's bottom-center ray with that plane to lock the exact 3D rotation
         origin (X_0, Y_0, 0) without relying on corrupted depth through clear glass.
      4. Computes exact metric radius_m & height_m and constructs both tight 2D box and 3D
         symmetric cylinder masks.
    """
    img_h, img_w = depth_m.shape[:2]
    x, y, bw, bh = bbox_xywh
    x = int(np.clip(x, 0, img_w - 8))
    y = int(np.clip(y, 0, img_h - 8))
    bw = int(np.clip(bw, 12, img_w - x))
    bh = int(np.clip(bh, 12, img_h - y))

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    # 1. Sample valid depth points in a wide support-plane collar around the bottom of the box
    #    Wider horizontal span (1.1x bw, min 65px) stabilizes roll normal on shiny floor tiles!
    pad_x = max(65, int(1.10 * bw))
    pad_y_up = int(0.18 * bh)
    pad_y_dn = max(55, int(0.60 * bh))

    ux0 = max(0, x - pad_x)
    ux1 = min(img_w, x + bw + pad_x)
    vy0 = max(0, y + bh - pad_y_up)
    vy1 = min(img_h, y + bh + pad_y_dn)

    collar_mask = np.zeros((img_h, img_w), dtype=bool)
    collar_mask[vy0:vy1, ux0:ux1] = True
    # Exclude interior of the object box so refracted rays through glass base never corrupt plane fit
    collar_mask[y : y + bh + 2, max(0, x - 3) : min(img_w, x + bw + 3)] = False

    uu, vv = np.meshgrid(np.arange(img_w, dtype=np.float32), np.arange(img_h, dtype=np.float32))
    valid_collar = collar_mask & (depth_m >= 0.18) & (depth_m <= 1.85)
    if np.count_nonzero(valid_collar) >= 120:
        z_p35 = float(np.percentile(depth_m[valid_collar], 35))
        near_collar = valid_collar & (depth_m <= z_p35 + 0.32)
        if np.count_nonzero(near_collar) >= 80:
            valid_collar = near_collar

    best_normal = None
    best_origin_plane = None

    if np.count_nonzero(valid_collar) >= 80:
        ys_c, xs_c = np.where(valid_collar)
        if len(xs_c) > 5500:
            sel = np.random.default_rng(7).choice(len(xs_c), size=5500, replace=False)
            ys_c, xs_c = ys_c[sel], xs_c[sel]
        zc = depth_m[ys_c, xs_c].astype(np.float64)
        pts_collar = np.column_stack(
            [(xs_c - cx) / fx * zc, (ys_c - cy) / fy * zc, zc]
        )
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_collar)

        rem = pcd
        for _ in range(3):
            if len(rem.points) < 50:
                break
            p_model, inliers = rem.segment_plane(
                distance_threshold=0.012, ransac_n=3, num_iterations=300
            )
            if len(inliers) < 40:
                break
            n = np.array(p_model[:3], dtype=np.float64)
            n /= max(np.linalg.norm(n), 1e-8)
            if n[1] > 0:
                n = -n  # Orient upward (-Y_cam)
            if n[1] < -0.45:
                # Least-squares SVD refinement over all RANSAC inliers for cleaner normal
                pts_in = np.asarray(rem.points)[inliers]
                origin_in = np.mean(pts_in, axis=0)
                _, _, vh = np.linalg.svd(pts_in - origin_in, full_matrices=False)
                n_svd = vh[-1, :]
                if n_svd[1] > 0:
                    n_svd = -n_svd
                best_normal = n_svd / max(np.linalg.norm(n_svd), 1e-8)
                best_origin_plane = origin_in
                break
            rem = rem.select_by_index(inliers, invert=True)

    if best_normal is None or best_origin_plane is None:
        valid_any = collar_mask & (depth_m > 0.20) & (depth_m < 2.20)
        if np.any(valid_any):
            z_est = float(np.median(depth_m[valid_any]))
        else:
            all_v = depth_m[(depth_m > 0.20) & (depth_m < 2.20)]
            z_est = float(np.median(all_v)) if all_v.size > 0 else 0.72
        pitch_rad = np.radians(28.0)
        best_normal = np.array([0.0, -np.cos(pitch_rad), -np.sin(pitch_rad)], dtype=np.float64)
        u_b = x + 0.5 * bw
        v_b = y + bh - 2.0
        best_origin_plane = np.array([(u_b - cx) / fx * z_est, (v_b - cy) / fy * z_est, z_est])

    # 2. Compute dense theoretical tabletop plane depth everywhere
    dx = (uu - cx) / fx
    dy = (vv - cy) / fy
    num = float(np.dot(best_normal, best_origin_plane))
    denom = best_normal[0] * dx + best_normal[1] * dy + best_normal[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        plane_depth = np.where(np.abs(denom) > 1e-5, num / denom, 0.0)
    plane_depth = np.where((plane_depth > 0.15) & (plane_depth < 3.5), plane_depth, 0.0).astype(
        np.float32
    )

    # 3. Intersect bottom-center of user's box with the plane, then shift back by radius R
    u_bot = float(x + 0.5 * bw)
    v_bot = float(min(img_h - 1, y + bh - 2))
    ray_bot = np.array([(u_bot - cx) / fx, (v_bot - cy) / fy, 1.0], dtype=np.float64)
    denom_bot = float(np.dot(best_normal, ray_bot))
    if abs(denom_bot) > 1e-4:
        z_front = float(np.clip(num / denom_bot, 0.20, 2.20))
    else:
        z_front = float(np.linalg.norm(best_origin_plane))

    p_front_c = ray_bot * z_front
    radius_m = float(np.clip(0.50 * bw * z_front / fx, 0.015, 0.160))

    z_axis = best_normal / np.linalg.norm(best_normal)
    x_cand = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_axis = x_cand - np.dot(x_cand, z_axis) * z_axis
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    R_cw = np.column_stack([x_axis, y_axis, z_axis])

    to_cam_c = -p_front_c
    to_cam_table = to_cam_c - np.dot(to_cam_c, z_axis) * z_axis
    tc_norm = float(np.linalg.norm(to_cam_table))
    if tc_norm > 1e-5:
        base_center_c = p_front_c - radius_m * (to_cam_table / tc_norm)
    else:
        base_center_c = p_front_c

    T_cw = np.eye(4, dtype=np.float64)
    T_cw[:3, :3] = R_cw
    T_cw[:3, 3] = base_center_c

    # 4. Solve metric object height_m from top-center ray (u_bot, y) closest approach to vertical axis
    ray_top = np.array([(u_bot - cx) / fx, (float(y) - cy) / fy, 1.0], dtype=np.float64)
    sol, _, _, _ = np.linalg.lstsq(np.column_stack([ray_top, -z_axis]), base_center_c, rcond=None)
    height_m = float(np.clip(sol[1] * 1.04, 0.035, 0.380))

    # Cylinder radius padded by 18% so rotating handles/spouts stay inside during 360° spin
    cyl_radius_m = float(np.clip(radius_m * 1.18, 0.020, 0.180))

    angles = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    ca = np.cos(angles) * cyl_radius_m
    sa = np.sin(angles) * cyl_radius_m
    bot_3d = np.stack([ca, sa, np.zeros_like(ca)], axis=1)
    top_3d = np.stack([ca, sa, np.full_like(ca, height_m)], axis=1)
    cyl_3d = np.vstack([bot_3d, top_3d]).astype(np.float64)

    rvec, _ = cv2.Rodrigues(R_cw)
    pts_2d, _ = cv2.projectPoints(cyl_3d, rvec, base_center_c.reshape(3, 1), K, np.zeros(5))
    pts_2d = pts_2d.reshape(-1, 2)
    cyl_hull = cv2.convexHull(pts_2d.astype(np.float32)).astype(np.int32)
    cylinder_roi_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.fillConvexPoly(cylinder_roi_mask, cyl_hull, 255)

    tight_box_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    bx0 = max(0, x - 6)
    by0 = max(0, y - 6)
    bx1 = min(img_w, x + bw + 6)
    by1 = min(img_h, y + bh + 6)
    tight_box_mask[by0:by1, bx0:bx1] = 255

    fg_s = (
        fg_strokes.copy()
        if fg_strokes is not None and fg_strokes.shape == (img_h, img_w)
        else np.zeros((img_h, img_w), dtype=np.uint8)
    )
    bg_s = (
        bg_strokes.copy()
        if bg_strokes is not None and bg_strokes.shape == (img_h, img_w)
        else np.zeros((img_h, img_w), dtype=np.uint8)
    )

    n_ring = len(angles)
    return SelectedObjectTarget(
        bbox_xywh=(x, y, bw, bh),
        T_cam_from_base=T_cw,
        radius_m=cyl_radius_m,
        height_m=height_m,
        base_distance_m=float(np.linalg.norm(base_center_c)),
        plane_depth_m=plane_depth,
        cylinder_roi_mask=cylinder_roi_mask,
        tight_box_mask=tight_box_mask,
        bottom_ring_px=np.round(pts_2d[:n_ring]).astype(np.int32),
        top_ring_px=np.round(pts_2d[n_ring:]).astype(np.int32),
        fg_strokes=fg_s,
        bg_strokes=bg_s,
    )
