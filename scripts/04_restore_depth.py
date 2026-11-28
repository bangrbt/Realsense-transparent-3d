#!/usr/bin/env python3
"""Khôi phục bản đồ chiều sâu (Depth Restoration) cho vật thể trong suốt từ đặc trưng RGB-D + Deep Learning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from tqdm import tqdm
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.board_pose import ArucoRingBoard
from src.d455_stream import CameraIntrinsics
from src.depth_restore import TransparentDepthRestorer
from src.rgbd_features import RGBDFeatureExtractor
from src.live_scan import ObjectWorkspace


def colorize_depth(depth_m: np.ndarray, d_min: float = 0.35, d_max: float = 1.15) -> np.ndarray:
    valid = depth_m > 0.05
    norm = np.clip((depth_m - d_min) / max(d_max - d_min, 1e-5), 0.0, 1.0)
    vis = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    vis[~valid] = (0, 0, 0)
    return vis


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Trích xuất đặc trưng RGB-D và khôi phục Depth vật trong suốt"
    )
    parser.add_argument(
        "--scan-dir",
        type=Path,
        required=True,
        help="Thư mục dữ liệu đã quét (VD: data/scans/scan_01)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "default.yaml",
        help="Đường dẫn file cấu hình YAML",
    )
    parser.add_argument(
        "--classical-only",
        action="store_true",
        help="Chạy khôi phục hình học + Inpainting thuần XLA (không dùng mạng Deep Learning)",
    )
    parser.add_argument(
        "--grabcut",
        action="store_true",
        default=True,
        help="Tinh chỉnh mặt nạ vật trong suốt bằng GrabCut đa kênh",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    frames_path = args.scan_dir / "frames.json"
    intr_path = args.scan_dir / "intrinsics.json"
    if not frames_path.exists() or not intr_path.exists():
        print(f"[LỖI] Không tìm thấy frames.json hoặc intrinsics.json trong {args.scan_dir}")
        return 1

    with open(frames_path, "r", encoding="utf-8") as f:
        frames_meta = json.load(f)
    with open(intr_path, "r", encoding="utf-8") as f:
        intr = CameraIntrinsics.from_dict(json.load(f))

    board = ArucoRingBoard.from_config(cfg)
    extractor = RGBDFeatureExtractor.from_config(cfg)

    print("[INFO] Khởi tạo bộ khôi phục chiều sâu vật trong suốt...")
    restorer = TransparentDepthRestorer.from_config(
        cfg, use_deep_model=not args.classical_only
    )
    print(f"[INFO] Chế độ chạy trên thiết bị: {restorer.device}")

    out_depth_dir = args.scan_dir / "depth_restored"
    out_mask_dir = args.scan_dir / "masks_refined"
    out_vis_dir = args.scan_dir / "vis_compare"
    for d in (out_depth_dir, out_mask_dir, out_vis_dir):
        d.mkdir(parents=True, exist_ok=True)

    for rec in tqdm(frames_meta, desc="Khôi phục Depth RGB-D"):
        stem = rec["stem"]
        color_bgr = cv2.imread(str(args.scan_dir / "color" / f"{stem}.png"), cv2.IMREAD_COLOR)
        depth_mm = cv2.imread(str(args.scan_dir / "depth_raw" / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
        if color_bgr is None or depth_mm is None:
            continue

        depth_raw_m = depth_mm.astype(np.float32) / 1000.0
        h, w = depth_raw_m.shape

        roi_mask = None
        plane_depth_m = None
        T_cw = None
        radius = float(rec.get("effective_radius_m", board.roi_radius_m))
        height = float(rec.get("effective_z_max_m", board.roi_z_max_m))
        if rec.get("pose_valid", False):
            T_cw = np.array(rec["T_cam_from_world"], dtype=np.float64)
            roi_path = args.scan_dir / "roi" / f"{stem}.png"
            roi_mask = cv2.imread(str(roi_path), cv2.IMREAD_GRAYSCALE) if roi_path.exists() else None
            if roi_mask is None:
                roi_mask, _ = ObjectWorkspace(radius, height, np.eye(4)).project((h, w), intr.K, T_cw)
            plane_depth_m = board.compute_table_plane_depth(h, w, intr.K, T_cw)

        feats = extractor.extract(
            color_bgr,
            depth_raw_m,
            roi_mask=roi_mask,
            plane_depth_m=plane_depth_m,
            use_grabcut=args.grabcut,
            K=intr.K if T_cw is not None else None,
            T_cam_from_world=T_cw,
            roi_radius_m=radius,
            roi_z_min_m=board.roi_z_min_m,
            roi_z_max_m=height,
        )
        res = restorer.restore(
            color_bgr,
            depth_raw_m,
            feats,
            roi_mask=roi_mask,
            plane_depth_m=plane_depth_m,
            K=intr.K,
            T_cam_from_world=T_cw,
            roi_radius_m=radius,
            roi_z_max_m=height,
        )

        restored_mm = np.clip(np.round(res.depth_restored_m * 1000.0), 0, 65535).astype(np.uint16)
        cv2.imwrite(str(out_depth_dir / f"{stem}.png"), restored_mm)
        cv2.imwrite(str(out_mask_dir / f"{stem}.png"), feats.transparent_mask)

        # Save 2x2 visual comparison report for slides/debugging
        valid_vals = res.depth_restored_m[(res.depth_restored_m > 0.2) & (res.depth_restored_m < 1.5)]
        d_min = float(np.percentile(valid_vals, 5)) - 0.05 if valid_vals.size > 0 else 0.35
        d_max = float(np.percentile(valid_vals, 95)) + 0.05 if valid_vals.size > 0 else 1.10

        raw_vis = colorize_depth(depth_raw_m, d_min, d_max)
        rest_vis = colorize_depth(res.depth_restored_m, d_min, d_max)

        def banner(img: np.ndarray, txt: str) -> np.ndarray:
            p = img.copy()
            cv2.rectangle(p, (0, 0), (w, 32), (20, 20, 20), -1)
            cv2.putText(p, txt, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            return p

        grid = np.vstack(
            [
                np.hstack([banner(color_bgr, f"RGB #{stem}"), banner(raw_vis, "Raw D455 Depth (Missing/Refracted)")]),
                np.hstack(
                    [
                        banner(feats.vis_overlay, "RGB-D Features & Mask"),
                        banner(rest_vis, f"Restored Depth (Inliers: {res.inlier_ratio*100:.0f}%)"),
                    ]
                ),
            ]
        )
        cv2.imwrite(str(out_vis_dir / f"{stem}.png"), grid)

    print(f"\n[OK] Đã khôi phục Depth xong cho toàn bộ phiên quét!")
    print(f"  -> Ảnh Depth đã khôi phục : {out_depth_dir}")
    print(f"  -> Ảnh so sánh trực quan  : {out_vis_dir}")
    print(f"\nBước tiếp theo -> Tái tạo khối 3D Mesh 360°:")
    print(f"  .venv/bin/python scripts/05_reconstruct_360.py --scan-dir {args.scan_dir} --compare-raw --visualize")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
