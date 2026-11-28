"""Classical Image Processing (XLA) RGB-D feature extraction for transparent objects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import cv2
import numpy as np


def silhouette_border_fraction(mask: np.ndarray, roi_mask: np.ndarray) -> float:
    """Fraction of a silhouette's boundary clipped by its projected workspace."""
    if roi_mask is None or not np.any(mask):
        return 1.0
    boundary = (mask > 0) & (cv2.erode(mask, np.ones((3, 3), np.uint8)) == 0)
    distance = cv2.distanceTransform(roi_mask, cv2.DIST_L2, 3)
    return float(np.mean(distance[boundary] < 2.0)) if np.any(boundary) else 1.0


@dataclass
class RGBDFeatures:
    hole_mask: np.ndarray             # (H, W) uint8: 255 where D_raw == 0 inside workspace
    refraction_bleed_mask: np.ndarray # (H, W) uint8: 255 where D_raw > D_plane + tol (IR refraction)
    depth_jump_mask: np.ndarray       # (H, W) uint8: 255 at sharp depth discontinuities
    specular_mask: np.ndarray         # (H, W) uint8: 255 at specular highlights on glass/plastic
    edge_map: np.ndarray              # (H, W) uint8: Canny + Scharr refraction/silhouette edges
    grad_mag_norm: np.ndarray         # (H, W) float32 in [0, 1]: normalized RGB gradient magnitude
    reliable_depth_mask: np.ndarray   # (H, W) uint8: 255 where D455 metric depth is trustworthy
    transparent_mask: np.ndarray      # (H, W) uint8: 255 segmented transparent object silhouette
    vis_overlay: np.ndarray           # (H, W, 3) uint8 BGR diagnostic feature visualization
    measured_foreground_mask: Optional[np.ndarray] = None  # trustworthy raw object surface, not DL anchors


class RGBDFeatureExtractor:
    """Extracts complementary RGB + Raw Depth cues caused by light transmission/refraction."""

    def __init__(
        self,
        specular_v_thresh: int = 215,
        specular_s_thresh: int = 45,
        canny_low: int = 35,
        canny_high: int = 110,
        depth_jump_thresh_m: float = 0.035,
        plane_tol_m: float = 0.012,
    ) -> None:
        self.specular_v_thresh = int(specular_v_thresh)
        self.specular_s_thresh = int(specular_s_thresh)
        self.canny_low = int(canny_low)
        self.canny_high = int(canny_high)
        self.depth_jump_thresh_m = float(depth_jump_thresh_m)
        self.plane_tol_m = float(plane_tol_m)

    @classmethod
    def from_config(cls, cfg: Dict) -> "RGBDFeatureExtractor":
        f = cfg.get("features", cfg)
        return cls(
            specular_v_thresh=f.get("specular_v_thresh", 215),
            specular_s_thresh=f.get("specular_s_thresh", 45),
            canny_low=f.get("canny_low", 35),
            canny_high=f.get("canny_high", 110),
            depth_jump_thresh_m=f.get("depth_jump_thresh_m", 0.035),
            plane_tol_m=f.get("plane_tol_m", 0.012),
        )

    def extract(
        self,
        color_bgr: np.ndarray,
        depth_m: np.ndarray,
        roi_mask: Optional[np.ndarray] = None,
        plane_depth_m: Optional[np.ndarray] = None,
        use_grabcut: bool = False,
        K: Optional[np.ndarray] = None,
        T_cam_from_world: Optional[np.ndarray] = None,
        roi_radius_m: float = 0.075,
        roi_z_min_m: float = 0.004,
        roi_z_max_m: float = 0.240,
        bg_color_bgr: Optional[np.ndarray] = None,
        fast_preview: bool = False,
        user_box_xywh: Optional[tuple[int, int, int, int]] = None,
        fg_strokes: Optional[np.ndarray] = None,
        bg_strokes: Optional[np.ndarray] = None,
        use_sam2: bool = False,
        silhouette_mode: bool = False,
        silhouette_mask: Optional[np.ndarray] = None,
        sam2_device: str = "cuda",
    ) -> RGBDFeatures:
        h, w = depth_m.shape[:2]
        if roi_mask is None:
            # Default central workspace mask if board pose is not visible
            roi_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(
                roi_mask,
                (w // 2, h // 2),
                (int(w * 0.28), int(h * 0.36)),
                0,
                0,
                360,
                255,
                -1,
            )

        if user_box_xywh is not None:
            bx, by, bw, bh = user_box_xywh
            box_mask = np.zeros((h, w), dtype=np.uint8)
            box_mask[max(0, by) : min(h, by + bh), max(0, bx) : min(w, bx + bw)] = 255
            if fg_strokes is not None and fg_strokes.shape == (h, w):
                box_mask = cv2.bitwise_or(box_mask, fg_strokes)
            roi_mask = box_mask

        roi_bool = roi_mask > 0

        # 1. Raw depth holes (IR absorption / total reflection / stereo failure -> D == 0)
        hole_cond = depth_m <= 0.05
        invalid_depth = hole_cond | (depth_m > 4.0)
        hole_mask = np.where(hole_cond & roi_bool, 255, 0).astype(np.uint8)

        # 2. Spatial depth jump discontinuities
        depth_clean = np.where(invalid_depth, 0.0, depth_m).astype(np.float32)
        gx_d = cv2.Sobel(depth_clean, cv2.CV_32F, 1, 0, ksize=3)
        gy_d = cv2.Sobel(depth_clean, cv2.CV_32F, 0, 1, ksize=3)
        grad_d = np.hypot(gx_d, gy_d)
        depth_jump_mask = np.where((grad_d > self.depth_jump_thresh_m) & roi_bool, 255, 0).astype(
            np.uint8
        )

        # 3. Specular highlights: high V + low S + local bright peak (White Top-Hat)
        hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY)
        kernel_tophat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel_tophat)
        spec_cond = (
            (hsv[:, :, 2] >= self.specular_v_thresh)
            & (hsv[:, :, 1] <= self.specular_s_thresh)
            & (tophat >= 18)
            & roi_bool
        )
        specular_mask = np.where(spec_cond, 255, 0).astype(np.uint8)

        # 4. Multi-channel RGB refraction & silhouette edges
        if fast_preview:
            blurred = cv2.GaussianBlur(color_bgr, (3, 3), 0)
            gray_b = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
            sx = cv2.Sobel(gray_b, cv2.CV_32F, 1, 0, ksize=3)
            sy = cv2.Sobel(gray_b, cv2.CV_32F, 0, 1, ksize=3)
            max_grad = np.hypot(sx, sy)
            p99 = float(np.max(max_grad)) * 0.55 + 1e-6
        else:
            blurred = cv2.bilateralFilter(color_bgr, d=5, sigmaColor=35, sigmaSpace=35)
            max_grad = np.zeros((h, w), dtype=np.float32)
            for c in range(3):
                sx = cv2.Scharr(blurred[:, :, c], cv2.CV_32F, 1, 0)
                sy = cv2.Scharr(blurred[:, :, c], cv2.CV_32F, 0, 1)
                max_grad = np.maximum(max_grad, np.hypot(sx, sy))
            p99 = float(np.percentile(max_grad, 99.0)) + 1e-6

        grad_mag_norm = np.clip(max_grad / p99, 0.0, 1.0).astype(np.float32)

        edges_canny = cv2.Canny(blurred, self.canny_low, self.canny_high)
        edge_map = np.where((edges_canny > 0) & roi_bool, 255, 0).astype(np.uint8)

        # Optional fixed-camera empty background difference cue (highlights clear glass rims/handles!)
        bg_diff_mask = np.zeros((h, w), dtype=np.uint8)
        if bg_color_bgr is not None and bg_color_bgr.shape == color_bgr.shape:
            diff_bgr = np.max(
                np.abs(color_bgr.astype(np.int16) - bg_color_bgr.astype(np.int16)), axis=2
            )
            bg_diff_mask = np.where((diff_bgr >= 24) & roi_bool, 255, 0).astype(np.uint8)

        # 5. Table-plane geometric cues (when ArUco Ring Board pose is tracked)
        refraction_bleed_mask = np.zeros((h, w), dtype=np.uint8)
        above_plane_mask = np.zeros((h, w), dtype=np.uint8)
        on_table_mask = np.zeros((h, w), dtype=np.uint8)
        measured_foreground = np.zeros((h, w), dtype=np.uint8)

        if plane_depth_m is not None:
            valid_plane = (~invalid_depth) & (plane_depth_m > 0.1)
            diff = depth_m - plane_depth_m  # > 0 means measured deeper than physical table!
            refraction_bleed_mask = np.where(
                valid_plane & roi_bool & (diff > self.plane_tol_m), 255, 0
            ).astype(np.uint8)

            if K is not None and T_cam_from_world is not None:
                # Strict 3D cylinder membership check: rejects walls/monitors behind the board!
                T_wc = np.linalg.inv(T_cam_from_world)
                R_wc, t_wc = T_wc[:3, :3], T_wc[:3, 3]
                uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
                xc = (uu - float(K[0, 2])) / float(K[0, 0]) * depth_m
                yc = (vv - float(K[1, 2])) / float(K[1, 1]) * depth_m
                pts_c = np.stack([xc, yc, depth_m], axis=-1)
                pts_w = (pts_c @ R_wc.T) + t_wc
                in_3d_cyl = (
                    (~invalid_depth)
                    & ((pts_w[:, :, 0] ** 2 + pts_w[:, :, 1] ** 2) <= roi_radius_m**2)
                    & (pts_w[:, :, 2] >= max(roi_z_min_m, self.plane_tol_m))
                    & (pts_w[:, :, 2] <= roi_z_max_m)
                )
                above_plane_mask = np.where(in_3d_cyl & roi_bool, 255, 0).astype(np.uint8)

                # STRICT ANTI-BLEED-THROUGH FILTER FOR measured_foreground:
                # IR rays penetrate clear glass and hit the back wall / refracted floor behind
                # the object's axis. Only trust raw sensor depth as opaque foreground if:
                #   1. It lies on the FRONT half of the object facing the camera (or top-down view),
                #   2. Surrounding 5x5 depth is hole-free and smooth (no refraction speckle jumps),
                #   3. Pixel has distinct opaque color saturation (e.g. bottle label/cap, S >= 65)
                #      when a side-looking camera scans a transparent object.
                t_cw_vec = T_cam_from_world[:3, 3]
                z_ax_cam = T_cam_from_world[:3, 2]
                to_cam_c = -t_cw_vec + np.dot(t_cw_vec, z_ax_cam) * z_ax_cam
                tc_n = float(np.linalg.norm(to_cam_c))
                if tc_n > 0.08:
                    front_dir_w = R_wc @ (to_cam_c / tc_n)
                    s_front = (
                        pts_w[:, :, 0] * front_dir_w[0]
                        + pts_w[:, :, 1] * front_dir_w[1]
                        + pts_w[:, :, 2] * front_dir_w[2]
                    )
                    front_half_ok = s_front >= 0.004
                else:
                    front_half_ok = np.ones((h, w), dtype=bool)

                dense_valid = (
                    cv2.erode((~invalid_depth).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                )
                smooth_surf = dense_valid & (grad_d <= 0.015) & (~spec_cond)
                if user_box_xywh is not None or tc_n > 0.15:
                    opaque_color_ok = hsv[:, :, 1] >= 65
                else:
                    opaque_color_ok = np.ones((h, w), dtype=bool)

                measured_foreground = np.where(
                    in_3d_cyl
                    & roi_bool
                    & (pts_w[:, :, 2] >= max(0.025, 2 * self.plane_tol_m))
                    & front_half_ok
                    & smooth_surf
                    & opaque_color_ok,
                    255,
                    0,
                ).astype(np.uint8)
            else:
                above_plane_mask = np.where(
                    valid_plane & roi_bool & (diff < -self.plane_tol_m), 255, 0
                ).astype(np.uint8)

            on_table_mask = np.where(
                valid_plane & (np.abs(diff) <= self.plane_tol_m), 255, 0
            ).astype(np.uint8)
            # Suppress white-paper brightness on verified flat table pixels
            if not silhouette_mode:
                specular_mask = np.where(on_table_mask > 0, 0, specular_mask).astype(np.uint8)
                edge_map = np.where(on_table_mask > 0, 0, edge_map).astype(np.uint8)
                bg_diff_mask = np.where(on_table_mask > 0, 0, bg_diff_mask).astype(np.uint8)

        # 6. Fused Transparent Object Mask inside ROI
        seed_fg = (specular_mask > 0) | (bg_diff_mask > 0)
        if silhouette_mode:
            seed_fg |= (edge_map > 0) & (grad_mag_norm > .28)
        else:
            seed_fg |= (hole_mask > 0) | (refraction_bleed_mask > 0) | (above_plane_mask > 0)
        # Bridge RGB silhouette edges with depth anomalies to close transparent contours
        combined_cues = np.where(seed_fg | ((edge_map > 0) & (grad_mag_norm > 0.28)), 255, 0).astype(
            np.uint8
        )
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(combined_cues, cv2.MORPH_CLOSE, k_close, iterations=2)
        closed = cv2.bitwise_and(closed, roi_mask)

        # Fill interior contours and keep largest dominant object component(s) inside ROI
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled_mask = np.zeros((h, w), dtype=np.uint8)
        if user_box_xywh is not None:
            min_area = max(24, int(0.02 * user_box_xywh[2] * user_box_xywh[3]))
            min_seeds = 6 if fast_preview else 12
        elif fast_preview:
            min_area = max(40, int(0.0012 * h * w))
            min_seeds = 8
        else:
            min_area = max(150, int(0.002 * h * w))
            min_seeds = 25
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= min_area:
                hull = cv2.convexHull(cnt)
                # Keep contour if it actually contains depth/specular evidence
                cnt_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(cnt_mask, [hull if area < 2500 and not silhouette_mode else cnt], -1, 255, -1)
                if np.count_nonzero(seed_fg & (cnt_mask > 0)) >= min_seeds:
                    filled_mask = cv2.bitwise_or(filled_mask, cnt_mask)

        filled_mask = cv2.morphologyEx(filled_mask, cv2.MORPH_OPEN, k_open)
        filled_mask = cv2.bitwise_and(filled_mask, roi_mask)

        # Remove pixels that are confidently flat bare table with low RGB gradient
        if plane_depth_m is not None and not silhouette_mode:
            flat_table = (
                (on_table_mask > 0)
                & (grad_mag_norm < 0.18)
                & (specular_mask == 0)
            )
            # Erode flat_table slightly so object base rim isn't eaten away
            flat_table_u8 = cv2.erode(
                np.where(flat_table, 255, 0).astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            )
            filled_mask = np.where(flat_table_u8 > 0, 0, filled_mask).astype(np.uint8)
            # Re-close small interior gaps inside the glass body
            filled_mask = cv2.morphologyEx(filled_mask, cv2.MORPH_CLOSE, k_close)

        # Ensure crystal-clear objects inside an explicit user selection box don't drop out
        if user_box_xywh is not None and not silhouette_mode:
            bx, by, bw, bh = user_box_xywh
            if np.count_nonzero(filled_mask) < max(80, int(0.08 * bw * bh)):
                core = np.zeros((h, w), dtype=np.uint8)
                cx0 = max(0, int(bx + 0.18 * bw))
                cx1 = min(w, int(bx + 0.82 * bw))
                cy0 = max(0, int(by + 0.08 * bh))
                cy1 = min(h, int(by + 0.92 * bh))
                core[cy0:cy1, cx0:cx1] = 255
                if plane_depth_m is not None:
                    core = np.where((on_table_mask > 0) & (grad_mag_norm < 0.16), 0, core).astype(np.uint8)
                filled_mask = cv2.bitwise_or(filled_mask, cv2.bitwise_and(core, roi_mask))

        # Apply explicit user '+' foreground and '-' background brush strokes
        if fg_strokes is not None and fg_strokes.shape == (h, w):
            filled_mask = np.where(fg_strokes > 0, 255, filled_mask).astype(np.uint8)
        if bg_strokes is not None and bg_strokes.shape == (h, w):
            filled_mask = np.where(bg_strokes > 0, 0, filled_mask).astype(np.uint8)

        if silhouette_mask is not None:
            if silhouette_mask.shape != depth_m.shape:
                raise ValueError("Kích thước mặt nạ RGB không khớp ảnh.")
            filled_mask = np.where(silhouette_mask > 0, 255, 0).astype(np.uint8)
        elif use_sam2 and not fast_preview:
            from src.sam2_segmenter import Sam2TransparentSegmenter

            sam_box = user_box_xywh
            if sam_box is None:
                roi_area_px = int(np.count_nonzero(roi_mask))
                # If roi_mask is already a tight projected 3D object cylinder (< 24% of frame),
                # frame the full object cylinder so partial classical cues never truncate half the bottle!
                if 200 <= roi_area_px <= int(0.24 * h * w):
                    bx_r, by_r, bw_r, bh_r = cv2.boundingRect(roi_mask)
                    inset_x = int(0.05 * bw_r)
                    inset_y = int(0.03 * bh_r)
                    x0_s = bx_r + inset_x
                    y0_s = by_r + inset_y
                    x1_s = bx_r + bw_r - inset_x
                    y1_s = by_r + bh_r - inset_y
                    if np.count_nonzero(filled_mask) > 150:
                        bx_f, by_f, bw_f, bh_f = cv2.boundingRect(filled_mask)
                        # Union with classical cues if they sit cleanly inside ROI
                        x0_s = max(bx_r, min(x0_s, bx_f - 6))
                        y0_s = max(by_r, min(y0_s, by_f - 6))
                        x1_s = min(bx_r + bw_r, max(x1_s, bx_f + bw_f + 6))
                        y1_s = min(by_r + bh_r, max(y1_s, by_f + bh_f + 6))
                    sam_box = (x0_s, y0_s, max(14, x1_s - x0_s), max(14, y1_s - y0_s))
                elif np.count_nonzero(filled_mask) > 120:
                    bx_s, by_s, bw_s, bh_s = cv2.boundingRect(filled_mask)
                    pad_s = 12
                    x0_s = max(0, bx_s - pad_s)
                    y0_s = max(0, by_s - pad_s)
                    x1_s = min(w, bx_s + bw_s + pad_s)
                    y1_s = min(h, by_s + bh_s + pad_s)
                    sam_box = (x0_s, y0_s, x1_s - x0_s, y1_s - y0_s)

            if sam_box is not None and sam_box[2] >= 14 and sam_box[3] >= 14:
                sam_seg = Sam2TransparentSegmenter.get_shared(device=sam2_device)
                sam_mask = sam_seg.segment(
                    color_bgr=color_bgr,
                    bbox_xywh=sam_box,
                    fg_strokes=fg_strokes,
                    bg_strokes=bg_strokes,
                    optical_seed_mask=np.where(seed_fg, 255, 0).astype(np.uint8),
                    flat_table_mask=on_table_mask if plane_depth_m is not None and not silhouette_mode else None,
                    preserve_holes=silhouette_mode,
                )
                if sam_mask is not None and np.count_nonzero(sam_mask) >= 60:
                    sam_clipped = cv2.bitwise_and(sam_mask, roi_mask)
                    roi_area = max(int(np.count_nonzero(roi_mask)), 1)
                    if np.count_nonzero(sam_clipped) <= 0.94 * roi_area:
                        filled_mask = sam_clipped

        elif use_grabcut and not silhouette_mode and np.count_nonzero(filled_mask) > 120:
            gc_fg_seed = measured_foreground > 0
            if user_box_xywh is not None:
                bx, by, bw, bh = user_box_xywh
                core_box = np.zeros((h, w), dtype=bool)
                core_box[
                    max(0, int(by + 0.12 * bh)) : min(h, int(by + 0.88 * bh)),
                    max(0, int(bx + 0.18 * bw)) : min(w, int(bx + 0.82 * bw)),
                ] = True
                optical_core = core_box & ((hole_mask > 0) | (refraction_bleed_mask > 0))
                gc_fg_seed = gc_fg_seed | optical_core

            filled_mask = self._refine_with_grabcut(
                color_bgr,
                roi_mask,
                filled_mask,
                gc_fg_seed,
                on_table_mask,
                fg_strokes=fg_strokes,
                bg_strokes=bg_strokes,
            )
            if fg_strokes is not None and fg_strokes.shape == (h, w):
                filled_mask = np.where(fg_strokes > 0, 255, filled_mask).astype(np.uint8)
            if bg_strokes is not None and bg_strokes.shape == (h, w):
                filled_mask = np.where(bg_strokes > 0, 0, filled_mask).astype(np.uint8)

        # 7. Reliable metric depth mask (valid D455 depth outside corrupted transparent region)
        dilated_trans = cv2.dilate(
            filled_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        reliable_cond = (
            (~invalid_depth)
            & (dilated_trans == 0)
            & (grad_d <= self.depth_jump_thresh_m)
        )
        reliable_depth_mask = np.where(reliable_cond, 255, 0).astype(np.uint8)

        # 8. Diagnostic visualization overlay
        vis = (color_bgr.astype(np.float32) * 0.45).astype(np.uint8)
        # Tint transparent mask translucent cyan-blue
        trans_layer = np.zeros_like(vis)
        trans_layer[filled_mask > 0] = (220, 140, 0)  # BGR orange-cyan blend
        vis = cv2.addWeighted(vis, 1.0, trans_layer, 0.45, 0)
        # Red = Depth holes (D=0), Magenta = Refraction depth bleeding, Green = RGB edges, Yellow = Specular
        vis[hole_mask > 0] = (40, 40, 240)
        vis[refraction_bleed_mask > 0] = (230, 40, 230)
        vis[edge_map > 0] = (60, 245, 80)
        vis[specular_mask > 0] = (0, 255, 255)

        contours_vis, _ = cv2.findContours(filled_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours_vis, -1, (255, 255, 0), 2, cv2.LINE_AA)

        return RGBDFeatures(
            hole_mask=hole_mask,
            refraction_bleed_mask=refraction_bleed_mask,
            depth_jump_mask=depth_jump_mask,
            specular_mask=specular_mask,
            edge_map=edge_map,
            grad_mag_norm=grad_mag_norm,
            reliable_depth_mask=reliable_depth_mask,
            transparent_mask=filled_mask,
            vis_overlay=vis,
            measured_foreground_mask=cv2.erode(measured_foreground, np.ones((3, 3), np.uint8)),
        )

    @staticmethod
    def _refine_with_grabcut(
        color_bgr: np.ndarray,
        roi_mask: np.ndarray,
        init_mask: np.ndarray,
        definite_fg_bool: np.ndarray,
        on_table_mask: np.ndarray,
        fg_strokes: Optional[np.ndarray] = None,
        bg_strokes: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        gc_mask = np.full(roi_mask.shape, cv2.GC_PR_BGD, dtype=np.uint8)
        gc_mask[roi_mask == 0] = cv2.GC_BGD
        gc_mask[on_table_mask > 0] = cv2.GC_PR_BGD
        gc_mask[init_mask > 0] = cv2.GC_PR_FGD
        measured_seed = cv2.erode(definite_fg_bool.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        gc_mask[measured_seed & (roi_mask > 0)] = cv2.GC_FGD
        if fg_strokes is not None and fg_strokes.shape == roi_mask.shape:
            gc_mask[fg_strokes > 0] = cv2.GC_FGD
        if bg_strokes is not None and bg_strokes.shape == roi_mask.shape:
            gc_mask[bg_strokes > 0] = cv2.GC_BGD

        if np.count_nonzero((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)) < 50:
            return init_mask

        ys_r, xs_r = np.where(roi_mask > 0)
        if xs_r.size == 0:
            return init_mask
        h, w = roi_mask.shape
        pad = 28
        x0 = max(0, int(xs_r.min()) - pad)
        x1 = min(w, int(xs_r.max()) + 1 + pad)
        y0 = max(0, int(ys_r.min()) - pad)
        y1 = min(h, int(ys_r.max()) + 1 + pad)

        crop_bgr = np.ascontiguousarray(color_bgr[y0:y1, x0:x1])
        crop_gc = np.ascontiguousarray(gc_mask[y0:y1, x0:x1].copy())
        if not np.any((crop_gc == cv2.GC_BGD) | (crop_gc == cv2.GC_PR_BGD)):
            return init_mask

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(crop_bgr, crop_gc, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
            out = np.zeros_like(roi_mask)
            out[y0:y1, x0:x1] = np.where(
                (crop_gc == cv2.GC_FGD) | (crop_gc == cv2.GC_PR_FGD), 255, 0
            ).astype(np.uint8)
            return cv2.bitwise_and(out, roi_mask)
        except cv2.error:
            return init_mask
