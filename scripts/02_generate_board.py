#!/usr/bin/env python3
"""Tạo bảng chuẩn ArUco Ring khổ A4 (300 DPI) để định vị 6-DoF khi quét 360° vật trong suốt."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.board_pose import ArucoRingBoard


def main() -> int:
    parser = argparse.ArgumentParser(description="Sinh ảnh bảng ArUco Ring khổ A4 (300 DPI)")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "default.yaml",
        help="Đường dẫn file cấu hình YAML",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Độ phân giải in (mặc định: 300 DPI cho khổ A4 210x297mm)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "boards" / "aruco_ring_A4_300dpi.png",
        help="Đường dẫn file ảnh PNG đầu ra",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    board = ArucoRingBoard.from_config(cfg)
    sheet = board.render_a4_sheet(dpi=args.dpi)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), sheet)

    print(f"[OK] Đã tạo bảng ArUco Ring khổ A4 ({sheet.shape[1]}x{sheet.shape[0]} px @ {args.dpi} DPI):")
    print(f"  -> File: {args.out}")
    print(f"  -> Số lượng mã ArUco vành khuyên: {len(board.marker_corners_3d)} mã")
    print(
        f"  -> LƯU Ý KHI IN: Chọn chế độ 'Actual Size / Scale 100%' (KHÔNG chọn Fit to Page) "
        f"và dùng thước kiểm tra vạch 100.0 mm ở cuối trang!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
