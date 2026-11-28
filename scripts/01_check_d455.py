#!/usr/bin/env python3
"""Kiểm tra kết nối phần cứng Intel RealSense D455, thông số nội tại và chụp 1 khung hình chẩn đoán."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.d455_stream import D455Camera, check_realsense_devices
from src.rgbd_features import RGBDFeatureExtractor


def colorize_depth(depth_m: np.ndarray, d_min: float = 0.30, d_max: float = 1.50) -> np.ndarray:
    valid = depth_m > 0.05
    norm = np.clip((depth_m - d_min) / max(d_max - d_min, 1e-5), 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    vis = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    vis[~valid] = (0, 0, 0)
    return vis


def main() -> int:
    parser = argparse.ArgumentParser(description="Kiểm tra camera Intel RealSense D455")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "default.yaml",
        help="Đường dẫn file cấu hình YAML",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs" / "d455_diagnostic.png",
        help="Đường dẫn lưu ảnh chẩn đoán 4 khung hình",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print("=" * 68)
    print("  KIỂM TRA PHẦN CỨNG INTEL REALSENSE D455")
    print("=" * 68)

    devices = check_realsense_devices()
    if not devices:
        print("[LỖI] Không tìm thấy thiết bị RealSense nào!")
        print(" -> Kiểm tra dây USB-C và chạy: bash scripts/setup_udev_d455.sh")
        return 1

    for idx, d in enumerate(devices):
        print(f"Thiết bị #{idx}: {d['name']}")
        print(f"  - Serial Number : {d['serial']}")
        print(f"  - Firmware      : {d['firmware']}")
        print(f"  - Chuẩn USB     : {d['usb_type']}")
        if str(d["usb_type"]).startswith("2"):
            print("  [CẢNH BÁO] Camera đang nhận chuẩn USB 2.x! Nên cắm cổng USB 3.x để đạt 848x480@30fps.")

    cam_cfg = cfg["camera"]
    extractor = RGBDFeatureExtractor.from_config(cfg)

    with D455Camera(
        width=cam_cfg["width"],
        height=cam_cfg["height"],
        fps=cam_cfg["fps"],
        enable_ir=cam_cfg.get("enable_ir", True),
        emitter_enabled=cam_cfg.get("emitter_enabled", 1),
        visual_preset=cam_cfg.get("visual_preset", "default"),
    ) as cam:
        intr = cam.intrinsics
        assert intr is not None
        print("\nThông số nội tại (Aligned Color-Depth):")
        print(f"  - Độ phân giải  : {intr.width} x {intr.height} @ {cam_cfg['fps']} FPS")
        print(f"  - fx, fy        : {intr.fx:.2f}, {intr.fy:.2f}")
        print(f"  - cx, cy        : {intr.cx:.2f}, {intr.cy:.2f}")
        print(f"  - Depth Scale   : {intr.depth_scale:.6f} m/unit")
        print(f"  - Visual Preset : {cam.current_preset_name}")
        print(f"  - IR Emitter    : {'ON' if cam.emitter_enabled else 'OFF'}")

        frame = cam.read_frame()
        valid_mask = (frame.depth_m > 0.05) & (frame.depth_m < 5.0)
        valid_ratio = 100.0 * float(np.count_nonzero(valid_mask)) / float(frame.depth_m.size)
        median_dist = float(np.median(frame.depth_m[valid_mask])) if np.any(valid_mask) else 0.0

        h, w = frame.depth_m.shape
        center_crop = frame.depth_m[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3]
        center_valid = center_crop[(center_crop > 0.05) & (center_crop < 5.0)]
        center_dist = float(np.median(center_valid)) if center_valid.size > 0 else 0.0

        print("\nThống kê khung hình thu được:")
        print(f"  - Tỷ lệ Depth hợp lệ toàn ảnh : {valid_ratio:.1f}%")
        print(f"  - Khoảng cách trung vị toàn ảnh: {median_dist:.3f} m")
        print(f"  - Khoảng cách vùng tâm ảnh     : {center_dist:.3f} m")
        if 0.0 < center_dist < cam_cfg.get("min_optimal_dist_m", 0.48):
            print(
                "  [LƯU Ý QUAN TRỌNG] Vật ở tâm ảnh đang quá gần (< 0.48m)! "
                "Với D455, hãy đặt cam cách vật 0.52m - 0.90m để stereo hoạt động chính xác."
            )

        feats = extractor.extract(frame.color_bgr, frame.depth_m)
        depth_vis = colorize_depth(frame.depth_m)
        if frame.ir_left is not None:
            ir_vis = cv2.cvtColor(frame.ir_left, cv2.COLOR_GRAY2BGR)
        else:
            ir_vis = np.zeros_like(frame.color_bgr)

        def label_panel(img: np.ndarray, title: str) -> np.ndarray:
            out = img.copy()
            cv2.rectangle(out, (0, 0), (w, 34), (20, 20, 20), -1)
            cv2.putText(
                out, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA
            )
            return out

        p1 = label_panel(frame.color_bgr, f"1. RGB ({w}x{h}) | Center Z={center_dist:.2f}m")
        p2 = label_panel(depth_vis, f"2. Raw Depth D455 (Valid: {valid_ratio:.1f}%, Black=Hole)")
        p3 = label_panel(ir_vis, "3. Left Infrared (IR Dot Pattern)")
        p4 = label_panel(
            feats.vis_overlay, "4. RGB-D Features (Red:Hole, Green:Edge, Yellow:Glint)"
        )

        grid = np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out), grid)
        print(f"\n[OK] Đã lưu ảnh chẩn đoán 4 góc nhìn tại: {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
