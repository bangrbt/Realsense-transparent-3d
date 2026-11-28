#!/usr/bin/env python3
"""Giao diện thu thập dữ liệu RGB-D 360° trực quan với Intel RealSense D455 và bảng ArUco Ring."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import List, Set

if not os.environ.get("DISPLAY"):
    import glob
    for _sock in reversed(sorted(glob.glob("/tmp/.X11-unix/X*"))):
        if os.access(_sock, os.R_OK | os.W_OK):
            os.environ["DISPLAY"] = ":" + _sock.rsplit("X", 1)[-1]
            break

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.board_pose import ArucoRingBoard, PoseEstimate
from src.d455_stream import D455Camera
from src.plane_ransac import detect_tabletop_plane
from src.rgbd_features import RGBDFeatureExtractor


def colorize_depth(depth_m: np.ndarray, d_min: float = 0.35, d_max: float = 1.25) -> np.ndarray:
    valid = depth_m > 0.05
    norm = np.clip((depth_m - d_min) / max(d_max - d_min, 1e-5), 0.0, 1.0)
    vis = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    vis[~valid] = (0, 0, 0)
    return vis


def draw_360_radar(canvas: np.ndarray, covered_bins: Set[int], current_bin: int | None, num_bins: int = 24) -> None:
    """Draw a 360-degree angular coverage ring in the top-right corner of the RGB view."""
    h, w = canvas.shape[:2]
    center = (w - 58, 58)
    radius = 40
    cv2.circle(canvas, center, radius + 6, (20, 20, 20), -1, cv2.LINE_AA)
    step_deg = 360.0 / num_bins

    for b in range(num_bins):
        a0 = b * step_deg
        a1 = (b + 1) * step_deg - 2.0
        if b == current_bin:
            color = (0, 255, 255)
            thick = 6
        elif b in covered_bins:
            color = (50, 230, 80)
            thick = 5
        else:
            color = (75, 75, 75)
            thick = 3
        cv2.ellipse(canvas, center, (radius, radius), 0.0, a0, a1, color, thick, cv2.LINE_AA)

    pct = int(round(100.0 * len(covered_bins) / num_bins))
    cv2.putText(
        canvas,
        f"{pct}%",
        (center[0] - 18, center[1] + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Thu thập chuỗi ảnh RGB-D 360° với D455")
    parser.add_argument(
        "--scan-name",
        type=str,
        default="scan_01",
        help="Tên thư mục phiên quét trong data/scans/<scan-name>",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "default.yaml",
        help="Đường dẫn file cấu hình YAML",
    )
    parser.add_argument(
        "--marker-mm",
        type=float,
        default=None,
        help="Chiều dài thực tế cạnh mã ArUco sau khi in (mm), dùng nếu máy in bị co giãn tỷ lệ",
    )
    parser.add_argument(
        "--allow-unposed",
        action="store_true",
        help="Cho phép nhấn SPACE lưu ảnh ngay cả khi chưa đặt bảng ArUco (chế độ test đơn góc)",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.marker_mm is not None and args.marker_mm > 5.0:
        orig_m = cfg["board"]["marker_length_m"]
        scale_ratio = (args.marker_mm / 1000.0) / orig_m
        cfg["board"]["marker_length_m"] = args.marker_mm / 1000.0
        cfg["board"]["marker_sep_m"] *= scale_ratio
        print(f"[INFO] Đã hiệu chỉnh tỷ lệ bảng in theo cạnh mã thực tế = {args.marker_mm:.2f} mm")

    scan_dir = ROOT / "data" / "scans" / args.scan_name
    for sub in ("color", "depth_raw", "ir", "masks"):
        (scan_dir / sub).mkdir(parents=True, exist_ok=True)

    cam_cfg = cfg["camera"]
    min_dist = float(cam_cfg.get("min_optimal_dist_m", 0.48))
    max_dist = float(cam_cfg.get("max_optimal_dist_m", 1.00))

    board = ArucoRingBoard.from_config(cfg)
    extractor = RGBDFeatureExtractor.from_config(cfg)

    num_angle_bins = 24  # 15 degrees per sector
    covered_bins: Set[int] = set()
    saved_records: List[dict] = []
    auto_capture = False
    last_save_time = 0.0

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
        with open(scan_dir / "intrinsics.json", "w", encoding="utf-8") as f:
            json.dump(intr.to_dict(), f, indent=2)

        win_name = "D455 Transparent 3D Scanner (SPACE: Save | A: Auto-360 | E: IR | P: Preset | Q: Quit)"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1360, 780)

        print("=" * 70)
        print(f"  ĐANG CHẠY THU THẬP DỮ LIỆU RGB-D -> {scan_dir}")
        print("  Phím tắt trên cửa sổ OpenCV:")
        print("    [SPACE] : Lưu khung hình hiện tại")
        print("    [A]     : Bật/Tắt chế độ Tự động chụp mỗi góc 15° quanh 360°")
        print("    [E]     : Bật/Tắt đèn chiếu tia hồng ngoại (IR Emitter)")
        print("    [P]     : Chuyển đổi chế độ Depth Preset (Default / High Accuracy / High Density)")
        print("    [Q/ESC] : Kết thúc và lưu manifest dữ liệu")
        print("=" * 70)

        while True:
            frame = cam.read_frame()
            h, w = frame.depth_m.shape

            pose, corners, ids = board.estimate_pose(frame.color_bgr, intr.K, intr.dist_coeffs)
            roi_mask = None
            plane_depth = None
            current_bin = None
            auto_plane = None

            if pose.success:
                roi_mask, _, _ = board.project_roi_cylinder_mask(h, w, intr.K, pose.T_cam_from_world)
                plane_depth = board.compute_table_plane_depth(h, w, intr.K, pose.T_cam_from_world)
                angle_360 = (pose.azimuth_deg + 360.0) % 360.0
                current_bin = int(angle_360 // (360.0 / num_angle_bins)) % num_angle_bins
                T_active = pose.T_cam_from_world
                r_active = board.roi_radius_m
                zmax_active = board.roi_z_max_m
            else:
                auto_plane = detect_tabletop_plane(frame.depth_m, intr.K)
                if auto_plane.success:
                    roi_mask = auto_plane.roi_mask
                    plane_depth = auto_plane.plane_depth_m
                    T_active = auto_plane.T_cam_from_world
                    r_active = auto_plane.effective_radius_m
                    zmax_active = auto_plane.effective_z_max_m
                else:
                    T_active = None
                    r_active = board.roi_radius_m
                    zmax_active = board.roi_z_max_m

            feats = extractor.extract(
                frame.color_bgr,
                frame.depth_m,
                roi_mask=roi_mask,
                plane_depth_m=plane_depth,
                K=intr.K if T_active is not None else None,
                T_cam_from_world=T_active,
                roi_radius_m=r_active,
                roi_z_min_m=0.005,
                roi_z_max_m=zmax_active,
            )

            # Check auto-capture trigger (new 15-deg sector with good pose & distance)
            should_save = False
            now = time.time()
            if (
                auto_capture
                and pose.success
                and current_bin is not None
                and current_bin not in covered_bins
                and pose.reproj_error_px < 2.2
                and min_dist <= pose.camera_distance_m <= max_dist
                and (now - last_save_time) > 0.45
            ):
                should_save = True

            # Build 2x2 visualization
            rgb_vis = board.draw_workspace_overlay(frame.color_bgr, intr.K, pose, corners, ids)
            if not pose.success and auto_plane is not None and auto_plane.success:
                rvec_p, _ = cv2.Rodrigues(auto_plane.T_cam_from_world[:3, :3])
                tvec_p = auto_plane.T_cam_from_world[:3, 3].reshape(3, 1)
                cv2.drawFrameAxes(rgb_vis, intr.K, np.zeros(5), rvec_p, tvec_p, 0.05, 2)
                if auto_plane.bottom_ring_px is not None and auto_plane.top_ring_px is not None:
                    cv2.polylines(rgb_vis, [auto_plane.bottom_ring_px], True, (0, 230, 100), 2, cv2.LINE_AA)
                    cv2.polylines(rgb_vis, [auto_plane.top_ring_px], True, (255, 200, 0), 1, cv2.LINE_AA)
            draw_360_radar(rgb_vis, covered_bins, current_bin, num_bins=num_angle_bins)

            # Distance & Pose status banner
            if pose.success:
                dist = pose.camera_distance_m
                if dist < min_dist:
                    status_color = (30, 30, 245)
                    dist_msg = f"QUA GAN ({dist:.2f}m < {min_dist:.2f}m) - Lui cam ra!"
                elif dist > max_dist:
                    status_color = (0, 165, 255)
                    dist_msg = f"HOI XA ({dist:.2f}m) - Tien lai gan ~0.65m"
                else:
                    status_color = (40, 210, 60)
                    dist_msg = f"POSE OK | Dist={dist:.2f}m | Az={pose.azimuth_deg:+.0f}d El={pose.elevation_deg:.0f}d"
            else:
                # Fallback median center distance even without board
                c_crop = frame.depth_m[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3]
                c_val = c_crop[(c_crop > 0.05) & (c_crop < 3.0)]
                c_dist = float(np.median(c_val)) if c_val.size > 0 else 0.0
                status_color = (0, 140, 255)
                dist_msg = f"Chua thay bang ArUco ({pose.num_markers} ma) | Tam Z~{c_dist:.2f}m"

            cv2.rectangle(rgb_vis, (0, 0), (w - 115, 36), (20, 20, 20), -1)
            cv2.putText(
                rgb_vis, dist_msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.56, status_color, 2, cv2.LINE_AA
            )

            depth_vis = colorize_depth(frame.depth_m)
            cv2.rectangle(depth_vis, (0, 0), (w, 34), (20, 20, 20), -1)
            hole_pct = (
                100.0 * np.count_nonzero(feats.hole_mask) / max(np.count_nonzero(roi_mask), 1)
                if roi_mask is not None
                else 100.0 * np.count_nonzero(frame.depth_m <= 0.05) / frame.depth_m.size
            )
            cv2.putText(
                depth_vis,
                f"Raw Depth D455 | Hole in ROI: {hole_pct:.1f}% | Preset: {cam.current_preset_name}",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.54,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            feat_vis = feats.vis_overlay.copy()
            cv2.rectangle(feat_vis, (0, 0), (w, 34), (20, 20, 20), -1)
            cv2.putText(
                feat_vis,
                "RGB-D Features (Cyan:Mask | Red:Hole | Mag:Refract | Yel:Glint)",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            if frame.ir_left is not None:
                ir_panel = cv2.cvtColor(frame.ir_left, cv2.COLOR_GRAY2BGR)
            else:
                ir_panel = np.full_like(frame.color_bgr, 30)

            cv2.rectangle(ir_panel, (0, 0), (w, 72), (20, 20, 20), -1)
            cv2.putText(
                ir_panel,
                f"Saved: {len(saved_records)} frames | Auto-360 [A]: {'ON' if auto_capture else 'OFF'} | IR [E]: {'ON' if cam.emitter_enabled else 'OFF'}",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.54,
                (100, 255, 180) if auto_capture else (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                ir_panel,
                "[SPACE]: Save Frame  [P]: Preset  [Q/ESC]: Finish & Save",
                (10, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )

            dashboard = np.vstack([np.hstack([rgb_vis, depth_vis]), np.hstack([feat_vis, ir_panel])])
            cv2.imshow(win_name, dashboard)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("a"):
                auto_capture = not auto_capture
                print(f"[AUTO-360] {'BẬT' if auto_capture else 'TẮT'}")
            elif key == ord("e"):
                state = cam.set_emitter(not cam.emitter_enabled)
                print(f"[IR EMITTER] {'ON' if state else 'OFF'}")
            elif key == ord("p"):
                preset = cam.cycle_visual_preset()
                print(f"[PRESET] Đã chuyển sang: {preset}")
            elif key == ord(" "):
                if pose.success or args.allow_unposed:
                    should_save = True
                else:
                    print(
                        "[BỎ QUA] Chưa định vị được bảng ArUco! Hãy để ít nhất 4 mã ArUco lọt vào khung hình "
                        "(hoặc chạy kèm --allow-unposed nếu muốn chụp thử không cần bảng)."
                    )

            if should_save:
                idx = len(saved_records)
                stem = f"{idx:04d}"
                cv2.imwrite(str(scan_dir / "color" / f"{stem}.png"), frame.color_bgr)
                # Save depth in millimeters (uint16) for standardized 1mm precision
                depth_mm = np.clip(np.round(frame.depth_m * 1000.0), 0, 65535).astype(np.uint16)
                cv2.imwrite(str(scan_dir / "depth_raw" / f"{stem}.png"), depth_mm)
                cv2.imwrite(str(scan_dir / "masks" / f"{stem}.png"), feats.transparent_mask)
                if frame.ir_left is not None:
                    cv2.imwrite(str(scan_dir / "ir" / f"{stem}.png"), frame.ir_left)

                rec = {
                    "id": idx,
                    "stem": stem,
                    "pose_valid": bool(pose.success),
                    "T_cam_from_world": pose.T_cam_from_world.tolist(),
                    "T_world_from_cam": pose.T_world_from_cam.tolist(),
                    "camera_distance_m": pose.camera_distance_m,
                    "azimuth_deg": pose.azimuth_deg,
                    "elevation_deg": pose.elevation_deg,
                    "reproj_error_px": pose.reproj_error_px,
                    "num_markers": pose.num_markers,
                }
                saved_records.append(rec)
                if current_bin is not None and pose.success:
                    covered_bins.add(current_bin)
                last_save_time = now

                with open(scan_dir / "frames.json", "w", encoding="utf-8") as f:
                    json.dump(saved_records, f, indent=2)

                print(
                    f"[SAVED #{idx:03d}] Dist={pose.camera_distance_m:.2f}m | "
                    f"Azimuth={pose.azimuth_deg:+6.1f}° | Coverage={len(covered_bins)}/{num_angle_bins} góc"
                )

        cv2.destroyAllWindows()

    print(f"\n[HOÀN TẤT] Đã lưu {len(saved_records)} khung hình tại: {scan_dir}")
    if len(saved_records) > 0:
        print(f"Bước tiếp theo -> Khôi phục chiều sâu vật trong suốt:")
        print(f"  .venv/bin/python scripts/04_restore_depth.py --scan-dir {scan_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
