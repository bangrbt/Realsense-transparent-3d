"""Zero-Shot Metric Binocular Stereo Matching on RealSense Left/Right IR via Fast-FoundationStereo."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Optional

_ROOT_MODELS = Path(__file__).resolve().parents[1] / "models"
os.environ.setdefault("TRITON_CACHE_DIR", str(_ROOT_MODELS / ".triton_cache"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_ROOT_MODELS / ".inductor_cache"))

import cv2
import numpy as np

from src.d455_stream import CameraIntrinsics


class FastFoundationStereoMatcher:
    """
    Runs NVIDIA Fast-FoundationStereo ('23-36-37') on rectified (ir_left, ir_right) pairs
    from Intel RealSense D455 (95mm baseline) or D435i (50mm baseline), then reprojects
    and z-buffers the true metric 3D points into the aligned RGB Color camera frame.
    """

    _shared_instance: Optional["FastFoundationStereoMatcher"] = None

    def __init__(
        self,
        device: str = "cuda",
        valid_iters: int = 8,
        max_disp: int = 256,
    ) -> None:
        import torch

        self.device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.valid_iters = int(valid_iters)
        self.max_disp = int(max_disp)
        self.available = False
        self._model = None
        self._InputPadder = None

        root = Path(__file__).resolve().parents[1]
        ffs_repo = root / "third_party" / "Fast-FoundationStereo"
        ckpt_path = (
            root
            / "models"
            / "fast_foundation_stereo"
            / "foundationstereo"
            / "23-36-37"
            / "model_best_bp2_serialize.pth"
        )

        if not ffs_repo.exists() or not ckpt_path.exists():
            return

        if str(ffs_repo) not in sys.path:
            sys.path.insert(0, str(ffs_repo))

        try:
            from core.utils.utils import InputPadder

            self._InputPadder = InputPadder
            model = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            model.args.valid_iters = self.valid_iters
            model.args.max_disp = self.max_disp
            self._model = model.to(self.device).eval()
            self.available = True
        except Exception:
            self.available = False

    @classmethod
    def get_shared(cls, device: str = "cuda") -> "FastFoundationStereoMatcher":
        if cls._shared_instance is None:
            cls._shared_instance = cls(device=device)
        return cls._shared_instance

    def predict_aligned_metric_depth(
        self,
        ir_left_u8: np.ndarray,
        ir_right_u8: np.ndarray,
        intrinsics: CameraIntrinsics,
    ) -> Optional[np.ndarray]:
        """
        Compute true metric stereo depth (meters) aligned to RGB Color frame (H_rgb, W_rgb).
        Works seamlessly for both D455 (baseline ~0.095m) and D435i (baseline ~0.050m).
        """
        if (
            not self.available
            or self._model is None
            or self._InputPadder is None
            or ir_left_u8 is None
            or ir_right_u8 is None
            or ir_left_u8.shape != ir_right_u8.shape
        ):
            return None

        import torch

        h_ir, w_ir = ir_left_u8.shape[:2]
        # Mild CLAHE contrast enhancement helps passive glass reflections/refractions pop in IR
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(ir_left_u8) if ir_left_u8.ndim == 2 else cv2.cvtColor(ir_left_u8, cv2.COLOR_BGR2GRAY)
        r_eq = clahe.apply(ir_right_u8) if ir_right_u8.ndim == 2 else cv2.cvtColor(ir_right_u8, cv2.COLOR_BGR2GRAY)

        img0_np = np.repeat(l_eq[..., None], 3, axis=2)
        img1_np = np.repeat(r_eq[..., None], 3, axis=2)

        img0 = torch.as_tensor(img0_np, device=self.device, dtype=torch.float32)[None].permute(0, 3, 1, 2)
        img1 = torch.as_tensor(img1_np, device=self.device, dtype=torch.float32)[None].permute(0, 3, 1, 2)

        padder = self._InputPadder(img0.shape, divis_by=32, force_square=False)
        img0_p, img1_p = padder.pad(img0, img1)

        use_amp = self.device == "cuda"
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                disp_t = self._model.forward(
                    img0_p,
                    img1_p,
                    iters=self.valid_iters,
                    test_mode=True,
                    optimize_build_volume="pytorch1",
                )

        disp = padder.unpad(disp_t.float()).detach().cpu().numpy().reshape(h_ir, w_ir)

        # Reject out-of-frame left border & invalid tiny disparities
        yy, xx = np.meshgrid(np.arange(h_ir, dtype=np.float32), np.arange(w_ir, dtype=np.float32), indexing="ij")
        valid_disp = (disp >= 2.0) & ((xx - disp) >= 0.0) & np.isfinite(disp)
        if np.count_nonzero(valid_disp) < 200:
            return None

        K_ir = intrinsics.K_ir
        fx_ir, fy_ir = float(K_ir[0, 0]), float(K_ir[1, 1])
        cx_ir, cy_ir = float(K_ir[0, 2]), float(K_ir[1, 2])
        baseline_m = float(intrinsics.ir_baseline_m) if intrinsics.ir_baseline_m > 0.01 else 0.095

        z_ir = np.zeros((h_ir, w_ir), dtype=np.float32)
        z_ir[valid_disp] = (fx_ir * baseline_m) / disp[valid_disp]
        ok_z = valid_disp & (z_ir >= 0.16) & (z_ir <= 2.40)
        if np.count_nonzero(ok_z) < 200:
            return None

        # Transform 3D points from Left IR frame into aligned RGB Color camera frame
        T_c_ir = intrinsics.T_color_ir_mat
        R_ci = T_c_ir[:3, :3].astype(np.float32)
        t_ci = T_c_ir[:3, 3].astype(np.float32)

        us_v = xx[ok_z]
        vs_v = yy[ok_z]
        zs_v = z_ir[ok_z]
        xs_ir = (us_v - cx_ir) * zs_v / fx_ir
        ys_ir = (vs_v - cy_ir) * zs_v / fy_ir
        pts_ir = np.stack([xs_ir, ys_ir, zs_v], axis=1)
        pts_c = (pts_ir @ R_ci.T) + t_ci

        h_c, w_c = int(intrinsics.height), int(intrinsics.width)
        fx_c, fy_c = float(intrinsics.fx), float(intrinsics.fy)
        cx_c, cy_c = float(intrinsics.cx), float(intrinsics.cy)

        zc = pts_c[:, 2]
        uc = np.round(fx_c * pts_c[:, 0] / np.maximum(zc, 1e-5) + cx_c).astype(np.int32)
        vc = np.round(fy_c * pts_c[:, 1] / np.maximum(zc, 1e-5) + cy_c).astype(np.int32)

        in_bounds = (zc > 0.15) & (uc >= 0) & (uc < w_c) & (vc >= 0) & (vc < h_c)
        if np.count_nonzero(in_bounds) < 200:
            return None

        zbuf = np.full((h_c, w_c), np.inf, dtype=np.float32)
        np.minimum.at(zbuf, (vc[in_bounds], uc[in_bounds]), zc[in_bounds])

        # Fill 1-2px forward-warping gaps cleanly with 3x3 morphological z-splat
        has_val = np.isfinite(zbuf)
        z_rep = np.where(has_val, zbuf, 10.0).astype(np.float32)
        z_splat = cv2.erode(z_rep, np.ones((3, 3), np.uint8))
        aligned_stereo_m = np.where(z_splat < 9.5, z_splat, 0.0).astype(np.float32)
        return aligned_stereo_m
