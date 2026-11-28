#!/usr/bin/env python3
"""Chụp trực tiếp 1 khung hình thực tế từ D455, chạy khôi phục Depth bằng GPU và xuất đám mây điểm 3D."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
import open3d as o3d
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.d455_stream import D455Camera
from src.depth_restore import TransparentDepthRestorer
from src.reconstruct_3d import MultiView3DReconstructor
from src.rgbd_features import RGBDFeatureExtractor


def colorize_depth(depth_m: np.ndarray, d_min: float, d_max: float) -> np.ndarray:
    valid = depth_m > 0.05
    norm = np.clip((depth_m - d_min) / max(d_max - d_min, 1e-5), 0.0, 1.0)
    vis = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    vis[~valid] = (0, 0, 0)
    return vis


def main() -> int:
    with open(ROOT / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cam_cfg = cfg["camera"]
    extractor = RGBDFeatureExtractor.from_config(cfg)
    restorer = TransparentDepthRestorer.from_config(cfg, use_deep_model=True)
    reconstructor = MultiView3DReconstructor.from_config(cfg)
    reconstructor.depth_max_m = 3.5

    with D455Camera(
        width=cam_cfg["width"],
        height=cam_cfg["height"],
        fps=cam_cfg["fps"],
        enable_ir=True,
    ) as cam:
        intr = cam.intrinsics
        assert intr is not None
        frame = cam.read_frame()

    h, w = frame.depth_m.shape
    full_roi = np.full((h, w), 255, dtype=np.uint8)
    feats = extractor.extract(frame.color_bgr, frame.depth_m, roi_mask=full_roi)
    res = restorer.restore(frame.color_bgr, frame.depth_m, feats, roi_mask=full_roi)

    valid_vals = frame.depth_m[(frame.depth_m > 0.15) & (frame.depth_m < 3.5)]
    d_min = float(np.percentile(valid_vals, 5)) if valid_vals.size > 0 else 0.3
    d_max = float(np.percentile(valid_vals, 95)) if valid_vals.size > 0 else 3.0

    def banner(img: np.ndarray, txt: str) -> np.ndarray:
        p = img.copy()
        cv2.rectangle(p, (0, 0), (w, 34), (20, 20, 20), -1)
        cv2.putText(p, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
        return p

    raw_hole_pct = 100.0 * np.count_nonzero(frame.depth_m <= 0.05) / frame.depth_m.size
    rest_hole_pct = 100.0 * np.count_nonzero(res.depth_restored_m <= 0.05) / res.depth_restored_m.size

    grid = np.vstack(
        [
            np.hstack(
                [
                    banner(frame.color_bgr, "1. Live RGB D455"),
                    banner(
                        colorize_depth(frame.depth_m, d_min, d_max),
                        f"2. Raw Depth D455 (Holes: {raw_hole_pct:.1f}%)",
                    ),
                ]
            ),
            np.hstack(
                [
                    banner(feats.vis_overlay, "3. RGB-D Features (Holes + Edges + Glints)"),
                    banner(
                        colorize_depth(res.depth_restored_m, d_min, d_max),
                        f"4. GPU Restored Depth (Holes: {rest_hole_pct:.1f}%, Inliers: {res.inlier_ratio*100:.0f}%)",
                    ),
                ]
            ),
        ]
    )

    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    img_out = out_dir / "live_d455_restore_test.png"
    pcd_raw_out = out_dir / "live_d455_raw_pcd.ply"
    pcd_rest_out = out_dir / "live_d455_restored_pcd.ply"

    cv2.imwrite(str(img_out), grid)
    pcd_raw = reconstructor.single_view_point_cloud(frame.color_bgr, frame.depth_m, intr.K)
    pcd_rest = reconstructor.single_view_point_cloud(
        frame.color_bgr, res.depth_restored_m, intr.K
    )
    o3d.io.write_point_cloud(str(pcd_raw_out), pcd_raw)
    o3d.io.write_point_cloud(str(pcd_rest_out), pcd_rest)

    print(f"[OK] Tỷ lệ mất Depth (lỗ hổng) ban đầu của D455 : {raw_hole_pct:.1f}% -> Sau khôi phục GPU: {rest_hole_pct:.1f}%")
    print(f"[OK] Đám mây điểm 3D trước khôi phục : {len(pcd_raw.points):,} điểm ({pcd_raw_out})")
    print(f"[OK] Đám mây điểm 3D sau khôi phục   : {len(pcd_rest.points):,} điểm ({pcd_rest_out})")
    print(f"[OK] Ảnh đối chứng 4 khung hình      : {img_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
