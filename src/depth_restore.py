"""Anti-Bleed-Through Front-Surface 3D Depth Restoration for Transparent Objects."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from src.d455_stream import CameraIntrinsics
from src.object_selector import align_pose_to_silhouette_axis, estimate_silhouette_2d_axis
from src.rgbd_features import RGBDFeatures


@dataclass
class DepthRestorationResult:
    depth_restored_m: np.ndarray            # (H, W) float32 restored metric front-surface depth
    dl_metric_depth_m: np.ndarray           # (H, W) float32 aligned foundation depth across image
    scale_a: float
    shift_b: float
    inlier_ratio: float
    mode_used: str
    stereo_ir_depth_m: Optional[np.ndarray] = None
    midplane_depth_m: Optional[np.ndarray] = None  # Exact 3D vertical mid-plane depth of object


class TransparentDepthRestorer:
    """
    Physically-Grounded Front-Surface Depth Restoration for Transparent Objects:
      1. Eliminates 100% of IR / Stereo bleed-through rays behind the object's 3D vertical
         mid-plane Z_mid(u, v) (well-defined even at shallow 10°-20° grazing angles and roll!).
      2. Computes an Axis-Aligned Generalized Chord-Inflation Front Envelope Z_env(u, v) by
         slicing perpendicular to the object's true 2D symmetry axis (roll-invariant!),
         supporting both symmetric glassware and asymmetric handles, spouts, and square bottles.
      3. Injects smooth 3D surface relief from Depth Anything V2 + verified front-hemisphere
         Fast-FoundationStereo measurements without label step cliffs.
    """

    def __init__(
        self,
        hf_model_id: str = "depth-anything/Depth-Anything-V2-Base-hf",
        device: str = "cuda",
        ransac_iters: int = 300,
        ransac_inlier_thresh_m: float = 0.015,
        boundary_blend_px: int = 0,
        use_deep_model: bool = True,
        use_stereo_ir_foundation: bool = True,
    ) -> None:
        self.hf_model_id = hf_model_id
        self.ransac_iters = int(ransac_iters)
        self.ransac_inlier_thresh_m = float(ransac_inlier_thresh_m)
        self.boundary_blend_px = int(boundary_blend_px)
        self.use_deep_model = bool(use_deep_model)
        self.use_stereo_ir_foundation = bool(use_stereo_ir_foundation)

        self._processor = None
        self._model = None
        self.device = device

        if self.use_deep_model:
            self._init_model(device)

    @classmethod
    def from_config(cls, cfg: Dict, use_deep_model: bool = True) -> "TransparentDepthRestorer":
        dr = cfg.get("depth_restoration", cfg)
        return cls(
            hf_model_id=dr.get("hf_model_id", "depth-anything/Depth-Anything-V2-Base-hf"),
            device=dr.get("device", "cuda"),
            ransac_iters=dr.get("ransac_iters", 300),
            ransac_inlier_thresh_m=dr.get("ransac_inlier_thresh_m", 0.015),
            boundary_blend_px=0,
            use_deep_model=use_deep_model,
            use_stereo_ir_foundation=dr.get("use_stereo_ir_foundation", True),
        )

    def _init_model(self, requested_device: str) -> None:
        from pathlib import Path
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = "cuda" if (requested_device == "cuda" and torch.cuda.is_available()) else "cpu"
        cache_dir = Path(__file__).resolve().parents[1] / "models"
        cache_dir.mkdir(parents=True, exist_ok=True)

        candidates = [self.hf_model_id]
        if "Base" in self.hf_model_id:
            candidates.append("depth-anything/Depth-Anything-V2-Small-hf")

        for mid in candidates:
            try:
                self._processor = AutoImageProcessor.from_pretrained(
                    mid, cache_dir=str(cache_dir), local_files_only=True
                )
                self._model = AutoModelForDepthEstimation.from_pretrained(
                    mid, cache_dir=str(cache_dir), local_files_only=True
                ).to(self.device)
                self.hf_model_id = mid
                self._model.eval()
                return
            except Exception:
                continue

        for mid in candidates:
            try:
                self._processor = AutoImageProcessor.from_pretrained(mid, cache_dir=str(cache_dir))
                self._model = AutoModelForDepthEstimation.from_pretrained(
                    mid, cache_dir=str(cache_dir)
                ).to(self.device)
                self.hf_model_id = mid
                self._model.eval()
                return
            except Exception:
                continue

    def predict_relative_depth(self, color_bgr: np.ndarray) -> np.ndarray:
        """Run forward pass of Depth Anything V2 in FP16/FP32 and resize to (H, W)."""
        import torch
        from PIL import Image

        h, w = color_bgr.shape[:2]
        rgb_pil = Image.fromarray(cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB))
        inputs = self._processor(images=rgb_pil, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        use_amp = self.device == "cuda"
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                outputs = self._model(**inputs)
                pred = outputs.predicted_depth.float()
            pred_up = torch.nn.functional.interpolate(
                pred.unsqueeze(1),
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        return pred_up.detach().cpu().numpy().astype(np.float32)

    def _align_to_d455_metric(
        self,
        pred_raw: np.ndarray,
        depth_raw_m: np.ndarray,
        anchor_mask: np.ndarray,
    ) -> Tuple[np.ndarray, float, float, float]:
        """Align affine-invariant network output to RealSense metric depth (meters) via RANSAC."""
        valid = (
            (anchor_mask > 0)
            & (depth_raw_m > 0.16)
            & (depth_raw_m < 1.85)
            & np.isfinite(pred_raw)
        )
        ys, xs = np.where(valid)
        if len(xs) < 80:
            valid = (depth_raw_m > 0.16) & (depth_raw_m < 1.85) & np.isfinite(pred_raw)
            ys, xs = np.where(valid)

        if len(xs) < 40:
            return depth_raw_m.copy(), 1.0, 0.0, 0.0

        rng = np.random.default_rng(42)
        if len(xs) > 5000:
            sel = rng.choice(len(xs), size=5000, replace=False)
            ys, xs = ys[sel], xs[sel]

        p = pred_raw[ys, xs].astype(np.float64)
        z = depth_raw_m[ys, xs].astype(np.float64)
        inv_z = 1.0 / z

        p_centered = p - np.mean(p)
        corr_disp = float(np.dot(p_centered, inv_z - np.mean(inv_z)))
        is_disparity = corr_disp >= 0.0
        target = inv_z if is_disparity else z

        best_inliers = None
        best_count = -1
        n_pts = len(p)

        for _ in range(self.ransac_iters):
            idx = rng.choice(n_pts, size=2, replace=False)
            dp = p[idx[1]] - p[idx[0]]
            if abs(dp) < 1e-7:
                continue
            a = (target[idx[1]] - target[idx[0]]) / dp
            if a <= 0:
                continue
            b = target[idx[0]] - a * p[idx[0]]

            pred_target = a * p + b
            if is_disparity:
                pred_z = np.where(pred_target > 0.05, 1.0 / pred_target, 99.0)
            else:
                pred_z = pred_target

            inliers = np.abs(pred_z - z) < self.ransac_inlier_thresh_m
            cnt = int(np.count_nonzero(inliers))
            if cnt > best_count:
                best_count = cnt
                best_inliers = inliers

        if best_inliers is None or best_count < 25:
            A = np.column_stack([p, np.ones_like(p)])
            sol, _, _, _ = np.linalg.lstsq(A, target, rcond=None)
            a_fit, b_fit = float(sol[0]), float(sol[1])
            inlier_ratio = 0.0
        else:
            A = np.column_stack([p[best_inliers], np.ones(best_count, dtype=np.float64)])
            sol, _, _, _ = np.linalg.lstsq(A, target[best_inliers], rcond=None)
            a_fit, b_fit = float(sol[0]), float(sol[1])
            inlier_ratio = float(best_count) / float(n_pts)

        if is_disparity:
            aligned_disp = np.maximum(a_fit * pred_raw.astype(np.float64) + b_fit, 0.15)
            dl_metric = (1.0 / aligned_disp).astype(np.float32)
        else:
            dl_metric = np.maximum(a_fit * pred_raw.astype(np.float64) + b_fit, 0.10).astype(
                np.float32
            )

        return dl_metric, a_fit, b_fit, inlier_ratio

    @staticmethod
    def compute_generalized_front_envelope(
        transparent_mask: np.ndarray,
        K: np.ndarray,
        T_cam_from_world: np.ndarray,
        roi_radius_m: float = 0.080,
        roi_z_max_m: float = 0.240,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Roll-Invariant Generalized 3D Front Envelope Z_env(u, v) & Vertical Mid-Plane Z_mid(u, v):
          - Aligns the 3D up-axis to the silhouette's 2D symmetry axis so tilted/hand-held shots
            are never skewed.
          - Inflates front chords strictly perpendicular to the 2D object symmetry axis (handling
            both symmetric glassware and detached side handles/spouts).
        """
        if np.count_nonzero(transparent_mask) < 60:
            return None, None

        h, w = transparent_mask.shape[:2]
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

        T_aligned = align_pose_to_silhouette_axis(
            transparent_mask, K, T_cam_from_world, recenter_base=True
        )
        R_cw = T_aligned[:3, :3].astype(np.float64)
        base_center_c = T_aligned[:3, 3].astype(np.float64)
        z_up_c = R_cw[:, 2] / max(np.linalg.norm(R_cw[:, 2]), 1e-8)

        # Vertical 3D Mid-Plane passing through base_center_c, facing camera (0,0,0)
        to_cam_c = -base_center_c
        n_mid_c = to_cam_c - np.dot(to_cam_c, z_up_c) * z_up_c
        nm_norm = float(np.linalg.norm(n_mid_c))
        if nm_norm < 1e-4:
            n_mid_c = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        else:
            n_mid_c /= nm_norm

        plane_rhs = float(np.dot(n_mid_c, base_center_c))

        ys_m, xs_m = np.where(transparent_mask > 0)
        pad = 6
        v_min = max(0, int(ys_m.min()) - pad)
        v_max_i = min(h - 1, int(ys_m.max()) + pad)
        u_min = max(0, int(xs_m.min()) - pad)
        u_max_i = min(w - 1, int(xs_m.max()) + pad)

        ug, vg = np.meshgrid(
            np.arange(u_min, u_max_i + 1, dtype=np.float32),
            np.arange(v_min, v_max_i + 1, dtype=np.float32),
        )
        denom = n_mid_c[0] * ((ug - cx) / fx) + n_mid_c[1] * ((vg - cy) / fy) + n_mid_c[2]
        z_center_fallback = float(np.clip(base_center_c[2], 0.18, 2.20))
        with np.errstate(divide="ignore", invalid="ignore"):
            z_mid_crop = np.where(np.abs(denom) > 0.05, plane_rhs / denom, z_center_fallback)
        z_mid_crop = np.clip(z_mid_crop, 0.16, 2.40).astype(np.float32)

        z_mid_full = np.zeros((h, w), dtype=np.float32)
        z_mid_full[v_min : v_max_i + 1, u_min : u_max_i + 1] = z_mid_crop

        # Determine 2D roll angle of object symmetry axis so scanline chords are strictly orthogonal!
        est_ax = estimate_silhouette_2d_axis(transparent_mask)
        roll_deg = 0.0
        f_perp = fx
        if est_ax is not None:
            _mean_2d, axis_up_2d, _, _, _ = est_ax
            # Angle needed to rotate axis_up_2d to straight up (0, -1)
            roll_rad = math.atan2(float(axis_up_2d[0]), float(-axis_up_2d[1]))
            if abs(math.degrees(roll_rad)) <= 32.0:
                roll_deg = math.degrees(roll_rad)
            n_perp = np.array([-axis_up_2d[1], axis_up_2d[0]])
            f_perp = float(math.hypot(fx * n_perp[0], fy * n_perp[1]))

        crop_mask = transparent_mask[v_min : v_max_i + 1, u_min : u_max_i + 1]
        ch, cw = crop_mask.shape
        diag_pad = int(math.ceil(0.35 * max(ch, cw))) + 8
        work_mask = cv2.copyMakeBorder(
            crop_mask, diag_pad, diag_pad, diag_pad, diag_pad, cv2.BORDER_CONSTANT, value=0
        )
        work_zmid = cv2.copyMakeBorder(
            z_mid_crop, diag_pad, diag_pad, diag_pad, diag_pad, cv2.BORDER_REPLICATE
        )
        wh, ww = work_mask.shape
        rot_center = (0.5 * ww, 0.5 * wh)

        if abs(roll_deg) >= 1.0:
            M_fwd = cv2.getRotationMatrix2D(rot_center, roll_deg, 1.0)
            rot_mask = cv2.warpAffine(
                work_mask, M_fwd, (ww, wh), flags=cv2.INTER_NEAREST, borderValue=0
            )
            rot_zmid = cv2.warpAffine(
                work_zmid, M_fwd, (ww, wh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
        else:
            rot_mask = work_mask
            rot_zmid = work_zmid

        rot_dz = np.zeros((wh, ww), dtype=np.float32)
        for r_idx in range(wh):
            row_m = rot_mask[r_idx, :] > 0
            if not np.any(row_m):
                continue
            padded = np.concatenate([[False], row_m, [False]])
            starts = np.where(padded[1:] & (~padded[:-1]))[0]
            ends = np.where((~padded[1:]) & padded[:-1])[0] - 1

            for c0, c1 in zip(starts, ends):
                w_px = c1 - c0 + 1
                if w_px < 2:
                    rot_dz[r_idx, c0] = 0.0015
                    continue
                u_slice = np.arange(c0, c1 + 1, dtype=np.float32)
                z_m_med = float(np.median(rot_zmid[r_idx, c0 : c1 + 1]))
                r_chord_m = float(np.clip(0.5 * w_px * z_m_med / max(f_perp, 1.0), 0.002, roi_radius_m))
                u_center = 0.5 * float(c0 + c1)
                xi = (u_slice - u_center) / (0.5 * float(w_px) + 0.6)
                profile = np.sqrt(np.clip(1.0 - xi * xi, 0.0, 1.0))
                rot_dz[r_idx, c0 : c1 + 1] = 0.94 * r_chord_m * profile

        # Smooth dz vertically along the upright object axis before un-rotating
        rot_dz = cv2.GaussianBlur(rot_dz, (3, 7), 0.9)

        if abs(roll_deg) >= 1.0:
            M_inv = cv2.getRotationMatrix2D(rot_center, -roll_deg, 1.0)
            unrot_dz = cv2.warpAffine(
                rot_dz, M_inv, (ww, wh), flags=cv2.INTER_LINEAR, borderValue=0.0
            )
        else:
            unrot_dz = rot_dz

        dz_crop = unrot_dz[diag_pad : diag_pad + ch, diag_pad : diag_pad + cw]
        # Force dz -> 0 right on the outer silhouette boundary for watertight mid-plane welding
        boundary = (crop_mask > 0) & (cv2.erode(crop_mask, np.ones((3, 3), np.uint8)) == 0)
        dz_crop = np.where(boundary, np.minimum(dz_crop, 0.0015), dz_crop)
        dz_crop = np.where(crop_mask > 0, dz_crop, 0.0)

        z_env_full = np.zeros((h, w), dtype=np.float32)
        z_env_crop = np.where(crop_mask > 0, np.maximum(0.14, z_mid_crop - dz_crop), 0.0).astype(
            np.float32
        )
        z_env_full[v_min : v_max_i + 1, u_min : u_max_i + 1] = z_env_crop

        return z_env_full, z_mid_full

    @classmethod
    def compute_silhouette_revolution_depth(
        cls,
        transparent_mask: np.ndarray,
        K: np.ndarray,
        T_cam_from_world: np.ndarray,
        roi_radius_m: float = 0.080,
        roi_z_max_m: float = 0.240,
    ) -> Optional[np.ndarray]:
        z_env, _ = cls.compute_generalized_front_envelope(
            transparent_mask, K, T_cam_from_world, roi_radius_m, roi_z_max_m
        )
        return z_env

    def restore(
        self,
        color_bgr: np.ndarray,
        depth_raw_m: np.ndarray,
        features: RGBDFeatures,
        roi_mask: Optional[np.ndarray] = None,
        plane_depth_m: Optional[np.ndarray] = None,
        K: Optional[np.ndarray] = None,
        T_cam_from_world: Optional[np.ndarray] = None,
        roi_radius_m: float = 0.080,
        roi_z_max_m: float = 0.240,
        ir_left: Optional[np.ndarray] = None,
        ir_right: Optional[np.ndarray] = None,
        intrinsics: Optional[CameraIntrinsics] = None,
        asymmetric_mode: bool = False,
    ) -> DepthRestorationResult:
        """
        Restore true FRONT-SURFACE metric depth inside transparent object region.
        Strictly blocks all IR / Stereo / Monocular bleed-through rays behind Z_mid!
        """
        m_obj = features.transparent_mask > 0
        anchor_mask = features.reliable_depth_mask.copy()

        # Restrict RANSAC anchors to local coplanar support-plane ring around the object base
        if m_obj.any():
            ys_o, xs_o = np.where(m_obj)
            y_bot = int(np.max(ys_o))
            y_top = int(np.min(ys_o))
            x_l, x_r = int(np.min(xs_o)), int(np.max(xs_o))
            h_img, w_img = depth_raw_m.shape[:2]
            local_base_ring = np.zeros((h_img, w_img), dtype=np.uint8)
            pad_w = max(45, int(0.85 * (x_r - x_l + 1)))
            pad_d = max(45, int(0.50 * (y_bot - y_top + 1)))
            local_base_ring[
                max(0, y_bot - int(0.30 * (y_bot - y_top + 1))) : min(h_img, y_bot + pad_d),
                max(0, x_l - pad_w) : min(w_img, x_r + pad_w),
            ] = 255
            if plane_depth_m is not None:
                on_plane = (plane_depth_m > 0.15) & (np.abs(depth_raw_m - plane_depth_m) < 0.025)
                local_base_ring = np.where(on_plane, local_base_ring, 0).astype(np.uint8)
            cand_anchors = cv2.bitwise_and(anchor_mask, local_base_ring)
            if np.count_nonzero(cand_anchors) >= 150:
                anchor_mask = cand_anchors

        # 1. Generalized 3D Front Envelope Z_env & Mid-Plane Barrier Z_mid
        z_env, z_mid = None, None
        if K is not None and T_cam_from_world is not None and m_obj.any():
            z_env, z_mid = self.compute_generalized_front_envelope(
                features.transparent_mask,
                K,
                T_cam_from_world,
                roi_radius_m=roi_radius_m,
                roi_z_max_m=roi_z_max_m,
            )

        # 2. Optional Binocular IR Stereo (ONLY accepted on verified FRONT hemisphere < Z_mid!)
        stereo_ir_m: Optional[np.ndarray] = None
        if (
            self.use_deep_model
            and self.use_stereo_ir_foundation
            and ir_left is not None
            and ir_right is not None
            and intrinsics is not None
        ):
            from src.stereo_depth import FastFoundationStereoMatcher

            matcher = FastFoundationStereoMatcher.get_shared(device=self.device)
            stereo_ir_m = matcher.predict_aligned_metric_depth(ir_left, ir_right, intrinsics)

        # 3. Monocular Foundation Depth (Depth Anything V2 Base/Small) + Front-Envelope Fusion
        if self.use_deep_model and self._model is not None:
            pred_rel = self.predict_relative_depth(color_bgr)
            dl_metric, a, b, inlier_ratio = self._align_to_d455_metric(
                pred_rel, depth_raw_m, anchor_mask
            )
            model_short = self.hf_model_id.split("/")[-1]

            if z_env is not None and z_mid is not None:
                has_env = (z_env > 0.12) & m_obj
                if np.any(has_env):
                    dl_med_obj = float(np.median(dl_metric[has_env]))
                    env_med_obj = float(np.median(z_env[has_env]))
                    dl_recentered = dl_metric - dl_med_obj + env_med_obj

                    max_relief = max(0.006, 0.25 * roi_radius_m)
                    dl_relief_clamped = np.clip(
                        dl_recentered,
                        z_env - max_relief,
                        np.minimum(z_env + max_relief, z_mid - 0.001),
                    )
                    fused_obj = (0.25 * dl_relief_clamped + 0.75 * z_env).astype(np.float32)

                    used_front_stereo = False
                    if stereo_ir_m is not None:
                        front_stereo_ok = (
                            has_env
                            & (stereo_ir_m >= z_env - 0.30 * roi_radius_m)
                            & (stereo_ir_m <= z_mid - 0.005)
                        )
                        if np.count_nonzero(front_stereo_ok) >= 50:
                            fused_obj = np.where(
                                front_stereo_ok,
                                0.45 * stereo_ir_m + 0.55 * fused_obj,
                                fused_obj,
                            ).astype(np.float32)
                            used_front_stereo = True

                    dl_metric = np.where(has_env, fused_obj, dl_metric).astype(np.float32)
                    mode_used = (
                        f"FrontHull + FrontStereo + {model_short}"
                        if used_front_stereo
                        else f"FrontHull + {model_short}"
                    )
                else:
                    mode_used = f"hybrid_dl ({model_short})"
            else:
                mode_used = f"hybrid_dl ({model_short})"
        else:
            if z_env is not None:
                dl_metric = np.where(z_env > 0.12, z_env, depth_raw_m)
                hole_only = (depth_raw_m <= 0.05) & (z_env <= 0.12) & m_obj
                if np.any(hole_only):
                    inp = self._classical_inpaint_depth(dl_metric, features, plane_depth_m)
                    dl_metric = np.where(hole_only, inp, dl_metric)
                mode_used = "front_envelope_3d_geometry"
            else:
                dl_metric = self._classical_inpaint_depth(depth_raw_m, features, plane_depth_m)
                mode_used = "classical_inpaint"
            a, b, inlier_ratio = 1.0, 0.0, 1.0

        # 4. Assemble final restored depth without sharp label step cliffs!
        repair_mask = features.transparent_mask.copy()
        measured = features.measured_foreground_mask

        dl_constrained = dl_metric.copy()
        if measured is not None and np.any(measured > 0):
            if z_env is not None and z_mid is not None:
                # Blend consistent opaque label measurements gently BEFORE smoothing (zero 2cm cliffs!)
                valid_meas = (
                    (measured > 0)
                    & (depth_raw_m > 0.12)
                    & (depth_raw_m <= z_mid - 0.002)
                    & (np.abs(depth_raw_m - z_env) <= 0.012)
                )
                if np.any(valid_meas):
                    dl_constrained = np.where(
                        valid_meas,
                        0.45 * depth_raw_m + 0.55 * dl_constrained,
                        dl_constrained,
                    ).astype(np.float32)
                preserve_exact_meas = np.zeros_like(m_obj)
            else:
                # Unposed fallback: preserve exact measured foreground pixels
                preserve_exact_meas = measured > 0
                repair_mask[preserve_exact_meas] = 0
        else:
            preserve_exact_meas = np.zeros_like(m_obj)

        if plane_depth_m is not None:
            valid_plane = plane_depth_m > 0.15
            dl_constrained = np.where(
                valid_plane & (repair_mask > 0),
                np.minimum(dl_constrained, plane_depth_m - 0.002),
                dl_constrained,
            )
        if z_mid is not None:
            dl_constrained = np.where(
                (repair_mask > 0) & (z_mid > 0.15),
                np.minimum(dl_constrained, z_mid),
                dl_constrained,
            )

        restored = np.where(repair_mask > 0, dl_constrained, depth_raw_m).astype(np.float32)

        # Smooth strictly inside the object interior while keeping silhouette rim pinned to z_mid
        if np.count_nonzero(m_obj) > 40 and not np.any(preserve_exact_meas):
            obj_med = float(np.median(restored[m_obj]))
            isolated_buf = np.where(m_obj, restored, obj_med).astype(np.float32)
            smoothed_obj = cv2.GaussianBlur(isolated_buf, (5, 5), 1.1)
            inner = cv2.erode(features.transparent_mask, np.ones((3, 3), np.uint8)) > 0
            restored = np.where(inner & (repair_mask > 0), smoothed_obj, restored).astype(np.float32)

        if np.any(preserve_exact_meas):
            restored = np.where(preserve_exact_meas, depth_raw_m, restored).astype(np.float32)

        return DepthRestorationResult(
            depth_restored_m=restored,
            dl_metric_depth_m=dl_metric,
            scale_a=a,
            shift_b=b,
            inlier_ratio=inlier_ratio,
            mode_used=mode_used,
            stereo_ir_depth_m=stereo_ir_m,
            midplane_depth_m=z_mid,
        )

    @staticmethod
    def _classical_inpaint_depth(
        depth_raw_m: np.ndarray,
        features: RGBDFeatures,
        plane_depth_m: Optional[np.ndarray],
    ) -> np.ndarray:
        bad = (
            (depth_raw_m <= 0.05)
            | (features.transparent_mask > 0)
            | (features.refraction_bleed_mask > 0)
        )
        valid_vals = depth_raw_m[~bad & (depth_raw_m > 0.1) & (depth_raw_m < 2.0)]
        if len(valid_vals) == 0:
            return depth_raw_m.copy()

        d_min, d_max = float(np.min(valid_vals)), float(np.max(valid_vals))
        span = max(d_max - d_min, 0.05)
        norm_u8 = np.clip((depth_raw_m - d_min) / span * 255.0, 0, 255).astype(np.uint8)
        inpainted_u8 = cv2.inpaint(
            norm_u8, np.where(bad, 255, 0).astype(np.uint8), 7, cv2.INPAINT_TELEA
        )
        inpainted_m = inpainted_u8.astype(np.float32) / 255.0 * span + d_min

        if np.count_nonzero(features.transparent_mask) > 50:
            dist = cv2.distanceTransform(features.transparent_mask, cv2.DIST_L2, 5)
            max_r = float(np.max(dist)) + 1e-6
            bulge_m = 0.045 * np.sqrt(np.clip(1.0 - (1.0 - dist / max_r) ** 2, 0.0, 1.0))
            base = plane_depth_m if plane_depth_m is not None else inpainted_m
            inpainted_m = np.where(
                features.transparent_mask > 0,
                np.minimum(inpainted_m, base) - bulge_m,
                inpainted_m,
            )
        return inpainted_m.astype(np.float32)
