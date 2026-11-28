"""Automatic 3D Tabletop / Box-Top Support Plane & Object Cylinder Localization via RANSAC."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import open3d as o3d


@dataclass
class SupportPlaneResult:
    success: bool
    T_cam_from_world: np.ndarray   # (4, 4) SE(3): origin at object base (or plane center), +Z_w UP
    plane_depth_m: np.ndarray      # (H, W) float32 theoretical depth of support plane at every pixel
    roi_mask: np.ndarray           # (H, W) uint8 tight 2D cylinder ROI around target object
    support_mask: np.ndarray       # (H, W) uint8 detected flat tabletop surface mask
    inlier_count: int
    effective_radius_m: float
    effective_z_max_m: float
    bottom_ring_px: Optional[np.ndarray] = None
    top_ring_px: Optional[np.ndarray] = None


def detect_tabletop_plane(
    depth_m: np.ndarray,
    K: np.ndarray,
    min_depth_m: float = 0.25,
    max_depth_m: float = 1.35,
    dist_thresh_m: float = 0.015,
    max_obj_height_m: float = 0.230,
    border_margin_px: int = 18,
    focus_object_cylinder: bool = True,
) -> SupportPlaneResult:
    """
    Detect the dominant horizontal 3D support surface (desk, table, box top) in an unposed
    RGB-D frame, localize the upright/transparent object resting on it, and construct a
    tight right-handed metric 3D workspace frame (+Z_world pointing UP at the object base).
    """
    h, w = depth_m.shape[:2]
    empty = SupportPlaneResult(
        success=False,
        T_cam_from_world=np.eye(4, dtype=np.float64),
        plane_depth_m=np.zeros((h, w), dtype=np.float32),
        roi_mask=np.zeros((h, w), dtype=np.uint8),
        support_mask=np.zeros((h, w), dtype=np.uint8),
        inlier_count=0,
        effective_radius_m=0.075,
        effective_z_max_m=max_obj_height_m,
    )

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    step = 3
    vs = np.arange(int(h * 0.18), int(h * 0.96), step)
    us = np.arange(int(w * 0.10), int(w * 0.90), step)
    uu_s, vv_s = np.meshgrid(us, vs)
    z_s = depth_m[vv_s, uu_s]
    valid_s = (z_s >= min_depth_m) & (z_s <= max_depth_m)

    if np.count_nonzero(valid_s) < 250:
        return empty

    u_pts = uu_s[valid_s].astype(np.float64)
    v_pts = vv_s[valid_s].astype(np.float64)
    z_pts = z_s[valid_s].astype(np.float64)
    pts_3d = np.column_stack(
        [(u_pts - cx) / fx * z_pts, (v_pts - cy) / fy * z_pts, z_pts]
    )

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_3d)

    best_normal = None
    best_origin = None
    best_score = -1.0
    remaining = pcd

    for _ in range(4):
        if len(remaining.points) < 150:
            break
        plane_model, inliers = remaining.segment_plane(
            distance_threshold=dist_thresh_m, ransac_n=3, num_iterations=250
        )
        if len(inliers) < 120:
            break

        n = np.array(plane_model[:3], dtype=np.float64)
        n_norm = np.linalg.norm(n)
        if n_norm < 1e-6:
            break
        n /= n_norm

        inlier_pts = np.asarray(remaining.points)[inliers]
        centroid = np.mean(inlier_pts, axis=0)
        if n[1] > 0:
            n = -n

        # Horizontal tabletop/box-top must have strong upward normal (-Y_cam <= -0.62)
        if n[1] < -0.62:
            u_cent = fx * centroid[0] / max(centroid[2], 0.1) + cx
            v_cent = fy * centroid[1] / max(centroid[2], 0.1) + cy
            pix_dist_norm = np.hypot((u_cent - 0.5 * w) / w, (v_cent - 0.58 * h) / h)
            score = float(len(inliers)) / (
                (centroid[2] ** 2) * (0.25 + 3.0 * pix_dist_norm)
            )
            if score > best_score:
                best_score = score
                best_normal = n
                best_origin = centroid

        remaining = remaining.select_by_index(inliers, invert=True)

    if best_normal is None or best_origin is None:
        return empty

    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    dx = (uu - cx) / fx
    dy = (vv - cy) / fy
    num = float(np.dot(best_normal, best_origin))
    denom = best_normal[0] * dx + best_normal[1] * dy + best_normal[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        plane_depth = np.where(np.abs(denom) > 1e-5, num / denom, 0.0)
    plane_depth = np.where((plane_depth > 0.15) & (plane_depth < 3.5), plane_depth, 0.0).astype(
        np.float32
    )

    valid_d = (depth_m >= min_depth_m) & (depth_m <= max_depth_m) & (plane_depth > 0.15)
    perp_err = np.abs(depth_m - plane_depth) * (abs(num) / np.maximum(plane_depth, 0.15))
    inlier_mask = np.where(valid_d & (perp_err <= dist_thresh_m), 255, 0).astype(np.uint8)

    closed_plane = cv2.morphologyEx(
        inlier_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    )
    num_labels, labels, stats, centroids_2d = cv2.connectedComponentsWithStats(closed_plane)
    if num_labels <= 1:
        return empty

    best_lbl = -1
    best_comp_score = -1.0
    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area < 1500:
            continue
        cu, cv_y = centroids_2d[lbl]
        c_dist = np.hypot((cu - 0.5 * w) / w, (cv_y - 0.58 * h) / h)
        c_score = float(area) / (0.20 + 3.0 * c_dist)
        if c_score > best_comp_score:
            best_comp_score = c_score
            best_lbl = lbl

    if best_lbl < 1:
        return empty

    comp_mask = np.where(labels == best_lbl, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_2d = cv2.convexHull(np.vstack(contours))
    support_hull = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(support_hull, hull_2d, 255)

    if border_margin_px > 0:
        k_erode = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * border_margin_px + 1, 2 * border_margin_px + 1)
        )
        interior_support = cv2.erode(support_hull, k_erode)
        if np.count_nonzero(interior_support) < 600:
            interior_support = support_hull
    else:
        interior_support = support_hull

    ys_in, xs_in = np.where((interior_support > 0) & (plane_depth > 0.15))
    if len(xs_in) < 100:
        return empty

    u_c = float(np.mean(xs_in))
    v_c = float(np.mean(ys_in))
    z_c = float(plane_depth[int(round(v_c)), int(round(u_c))])
    origin_c = np.array([(u_c - cx) / fx * z_c, (v_c - cy) / fy * z_c, z_c], dtype=np.float64)

    # Initial tabletop coordinate system
    z_axis = best_normal
    x_cand = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_axis = x_cand - np.dot(x_cand, z_axis) * z_axis
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    R_cw = np.column_stack([x_axis, y_axis, z_axis])
    T_cw_plane = np.eye(4, dtype=np.float64)
    T_cw_plane[:3, :3] = R_cw
    T_cw_plane[:3, 3] = origin_c
    T_wc_plane = np.linalg.inv(T_cw_plane)

    eff_radius = 0.068
    eff_z_max = max_obj_height_m
    obj_origin_c = origin_c.copy()

    if focus_object_cylinder:
        found_center_c, est_r, est_h = _find_target_object_base_on_plane(
            depth_m=depth_m,
            plane_depth=plane_depth,
            interior_support=interior_support,
            support_hull=support_hull,
            K=K,
            T_cw_plane=T_cw_plane,
            T_wc_plane=T_wc_plane,
            max_obj_height_m=max_obj_height_m,
        )
        if found_center_c is not None:
            obj_origin_c = found_center_c
            eff_radius = est_r
            eff_z_max = est_h

    T_cw = np.eye(4, dtype=np.float64)
    T_cw[:3, :3] = R_cw
    T_cw[:3, 3] = obj_origin_c

    # Project tight 3D object cylinder around obj_origin_c
    angles = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    ca = np.cos(angles) * eff_radius
    sa = np.sin(angles) * eff_radius
    bot_3d = np.stack([ca, sa, np.zeros_like(ca)], axis=1)
    top_3d = np.stack([ca, sa, np.full_like(ca, eff_z_max)], axis=1)
    cyl_3d = np.vstack([bot_3d, top_3d]).astype(np.float64)

    rvec, _ = cv2.Rodrigues(R_cw)
    pts_2d, _ = cv2.projectPoints(cyl_3d, rvec, obj_origin_c.reshape(3, 1), K, np.zeros(5))
    pts_2d = pts_2d.reshape(-1, 2)
    cyl_hull = cv2.convexHull(pts_2d.astype(np.float32)).astype(np.int32)
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(roi_mask, cyl_hull, 255)

    n_ring = len(angles)
    return SupportPlaneResult(
        success=True,
        T_cam_from_world=T_cw,
        plane_depth_m=plane_depth,
        roi_mask=roi_mask,
        support_mask=interior_support,
        inlier_count=int(np.count_nonzero(inlier_mask & (support_hull > 0))),
        effective_radius_m=eff_radius,
        effective_z_max_m=eff_z_max,
        bottom_ring_px=np.round(pts_2d[:n_ring]).astype(np.int32),
        top_ring_px=np.round(pts_2d[n_ring:]).astype(np.int32),
    )


def _find_target_object_base_on_plane(
    depth_m: np.ndarray,
    plane_depth: np.ndarray,
    interior_support: np.ndarray,
    support_hull: np.ndarray,
    K: np.ndarray,
    T_cw_plane: np.ndarray,
    T_wc_plane: np.ndarray,
    max_obj_height_m: float,
) -> Tuple[Optional[np.ndarray], float, float]:
    """
    Locate the 3D base center (on Z_w=0) of the prominent upright object on the tabletop:
      - Strategy 1: Tall upright foreground 3D points (6.5cm..24cm above plane) whose footprint
        projects inside support_hull (handles bottles with labels/caps even next to hands/keyboards).
      - Strategy 2: Purely transparent object footprint (IR holes / depth refraction cluster)
        strictly inside interior_support (handles 100% clear glass cups with zero opaque pixels).
    """
    h, w = depth_m.shape[:2]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    R_cw = T_cw_plane[:3, :3]
    t_cw = T_cw_plane[:3, 3]
    R_wc = T_wc_plane[:3, :3]
    t_wc = T_wc_plane[:3, 3]

    # Strategy 1: Check valid 3D points with height Z_w in [0.065m, max_obj_height_m + 0.03m]
    valid_d = (depth_m > 0.20) & (depth_m < 1.60)
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    pts_c = np.stack([(uu - cx) / fx * depth_m, (vv - cy) / fy * depth_m, depth_m], axis=-1)
    pts_w = (pts_c @ R_wc.T) + t_wc

    tall_mask = (
        valid_d
        & (pts_w[:, :, 2] >= 0.065)
        & (pts_w[:, :, 2] <= max_obj_height_m + 0.03)
    )
    # Project tall points vertically down onto Z_w = 0 to check if their base stands on support_hull!
    if np.count_nonzero(tall_mask) >= 120:
        tw_pts = pts_w[tall_mask]
        base_proj_w = np.column_stack([tw_pts[:, 0], tw_pts[:, 1], np.zeros(len(tw_pts))])
        base_proj_c = (base_proj_w @ R_cw.T) + t_cw
        ub = np.round(fx * base_proj_c[:, 0] / np.maximum(base_proj_c[:, 2], 0.1) + cx).astype(np.int32)
        vb = np.round(fy * base_proj_c[:, 1] / np.maximum(base_proj_c[:, 2], 0.1) + cy).astype(np.int32)
        in_img = (ub >= 0) & (ub < w) & (vb >= 0) & (vb < h)
        on_pad = np.zeros(len(tw_pts), dtype=bool)
        on_pad[in_img] = support_hull[vb[in_img], ub[in_img]] > 0

        if np.count_nonzero(on_pad) >= 100:
            # Cluster 2D image pixels of tall points standing on the pad and pick narrow upright object
            tall_on_pad_img = np.zeros((h, w), dtype=np.uint8)
            ys_t, xs_t = np.where(tall_mask)
            tall_on_pad_img[ys_t[on_pad], xs_t[on_pad]] = 255
            tall_on_pad_img = cv2.morphologyEx(
                tall_on_pad_img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 25))
            )
            nl, lbls, st, cents = cv2.connectedComponentsWithStats(tall_on_pad_img)
            best_i = -1
            best_sc = -1.0
            for i in range(1, nl):
                area = st[i, cv2.CC_STAT_AREA]
                bw, bh = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
                # Reject wide laptop screens (width > 180px & aspect > 1.3); prefer bottle/cup aspect!
                if area < 120 or bw > int(0.32 * w):
                    continue
                cu, cv_y = cents[i]
                dist_c = np.hypot((cu - 0.5 * w) / w, (cv_y - 0.5 * h) / h)
                sc = float(area) / (0.2 + 2.5 * dist_c)
                if sc > best_sc:
                    best_sc = sc
                    best_i = i

            if best_i >= 1:
                sel_mask = (lbls == best_i) & tall_mask
                sel_w = pts_w[sel_mask]
                xc_w = float(np.median(sel_w[:, 0]))
                yc_w = float(np.median(sel_w[:, 1]))
                top_z = float(np.percentile(sel_w[:, 2], 99)) + 0.055
                bw_px = float(st[best_i, cv2.CC_STAT_WIDTH])
                z_med = float(np.median(depth_m[sel_mask]))
                est_r = float(np.clip(0.68 * bw_px * z_med / fx, 0.038, 0.085))
                est_h = float(np.clip(top_z, 0.14, max_obj_height_m + 0.04))
                center_c = R_cw @ np.array([xc_w, yc_w, 0.0]) + t_cw
                return center_c, est_r, est_h

    # Strategy 2: 100% Clear Glass Object -> IR hole & refraction anomaly footprint inside interior_support
    on_plane = (depth_m > 0.15) & (np.abs(depth_m - plane_depth) <= 0.018)
    anom = (interior_support > 0) & (~on_plane)
    anom_u8 = cv2.morphologyEx(
        np.where(anom, 255, 0).astype(np.uint8),
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    anom_u8 = cv2.morphologyEx(
        anom_u8,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
    )
    nl, lbls, st, cents = cv2.connectedComponentsWithStats(anom_u8)
    best_i = -1
    best_sc = -1.0
    for i in range(1, nl):
        area = st[i, cv2.CC_STAT_AREA]
        bw = st[i, cv2.CC_STAT_WIDTH]
        if area < 120 or bw > int(0.35 * w):
            continue
        cu, cv_y = cents[i]
        dist_c = np.hypot((cu - 0.5 * w) / w, (cv_y - 0.5 * h) / h)
        sc = float(area) / (0.2 + 2.5 * dist_c)
        if sc > best_sc:
            best_sc = sc
            best_i = i

    if best_i >= 1:
        ys_a, xs_a = np.where(lbls == best_i)
        # Front-bottom rim of clear glass base on Z_w=0
        v_front = float(np.percentile(ys_a, 92))
        u_mid = float(np.median(xs_a))
        z_front = float(plane_depth[int(round(v_front)), int(round(u_mid))])
        if z_front > 0.15:
            bw_px = float(st[best_i, cv2.CC_STAT_WIDTH])
            r_obj = float(np.clip(0.50 * bw_px * z_front / fx, 0.025, 0.065))
            p_front_c = np.array([(u_mid - cx) / fx * z_front, (v_front - cy) / fy * z_front, z_front])
            p_front_w = R_wc @ p_front_c + t_wc
            cam_w = t_wc
            h_dir = cam_w[:2] - p_front_w[:2]
            h_norm = float(np.linalg.norm(h_dir))
            if h_norm > 1e-5:
                center_xy_w = p_front_w[:2] - r_obj * (h_dir / h_norm)
            else:
                center_xy_w = p_front_w[:2]
            center_c = R_cw @ np.array([center_xy_w[0], center_xy_w[1], 0.0]) + t_cw
            return center_c, float(np.clip(r_obj * 1.45, 0.045, 0.085)), 0.185

    return None, 0.075, max_obj_height_m
