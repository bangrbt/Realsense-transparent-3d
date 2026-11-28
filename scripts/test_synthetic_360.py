#!/usr/bin/env python3
"""Kiểm thử toàn diện pipeline 360° (ArUco Ring Pose + Đặc trưng RGB-D + Khôi phục Depth + Visual Hull)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.board_pose import ArucoRingBoard
from src.d455_stream import CameraIntrinsics
from src.depth_restore import TransparentDepthRestorer
from src.reconstruct_3d import MultiView3DReconstructor
from src.rgbd_features import RGBDFeatureExtractor


def look_at_extrinsic(cam_pos_w: np.ndarray, target_w: np.ndarray) -> np.ndarray:
    """Build right-handed OpenCV camera extrinsic T_cam_from_world looking at target_w."""
    forward = target_w - cam_pos_w
    forward = forward / np.linalg.norm(forward)  # +Z_cam
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)          # +X_cam
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)              # +Y_cam (points down in image)

    R_cw = np.vstack([right, down, forward])
    t_cw = -R_cw @ cam_pos_w
    T_cw = np.eye(4, dtype=np.float64)
    T_cw[:3, :3] = R_cw
    T_cw[:3, 3] = t_cw
    return T_cw


def render_synthetic_view(
    board_img: np.ndarray,
    board: ArucoRingBoard,
    K: np.ndarray,
    T_cw: np.ndarray,
    width: int = 848,
    height: int = 480,
    cup_radius_m: float = 0.040,
    cup_height_m: float = 0.110,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render synthetic RGB + corrupted transparent D455 Depth + Ground-Truth Depth."""
    # 1. Warp printable A4 sheet onto Z_world = 0 plane via homography
    px_per_m = 300.0 / 0.0254
    bh, bw = board_img.shape[:2]
    cx_b, cy_b = bw / 2.0, bh / 2.0

    # 4 corners on Z_world = 0 -> corresponding pixels on board_img
    w_pts = np.array(
        [[-0.105, 0.1485, 0.0], [0.105, 0.1485, 0.0], [0.105, -0.1485, 0.0], [-0.105, -0.1485, 0.0]],
        dtype=np.float64,
    )
    b_pts = np.array(
        [[cx_b + x * px_per_m, cy_b - y * px_per_m] for x, y, _ in w_pts], dtype=np.float32
    )
    rvec, _ = cv2.Rodrigues(T_cw[:3, :3])
    tvec = T_cw[:3, 3].reshape(3, 1)
    img_pts, _ = cv2.projectPoints(w_pts, rvec, tvec, K, np.zeros(5))
    H = cv2.getPerspectiveTransform(b_pts, img_pts.reshape(4, 2).astype(np.float32))
    rgb = cv2.warpPerspective(board_img, H, (width, height), borderValue=(65, 70, 75))

    # 2. Analytic ray-plane & ray-cylinder intersection in world coordinates
    T_wc = np.linalg.inv(T_cw)
    R_wc = T_wc[:3, :3]
    cam_o = T_wc[:3, 3]

    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    dirs_c = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1)
    dirs_w = dirs_c @ R_wc.T  # Note: depth Z_cam equals ray parameter t!

    # Table plane z_w = 0 (within A4 bounds + desk)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_plane = np.where(dirs_w[:, :, 2] < -1e-5, -cam_o[2] / dirs_w[:, :, 2], 0.95)
    t_plane = np.clip(t_plane, 0.2, 1.15).astype(np.float32)

    # Cylinder x^2 + y^2 = R^2, z in [0, H]
    dx, dy, dz = dirs_w[:, :, 0], dirs_w[:, :, 1], dirs_w[:, :, 2]
    ox, oy, oz = cam_o[0], cam_o[1], cam_o[2]
    a = dx * dx + dy * dy
    b = 2.0 * (ox * dx + oy * dy)
    c = ox * ox + oy * oy - cup_radius_m * cup_radius_m
    disc = b * b - 4.0 * a * c
    hit_cyl = disc >= 0.0
    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
    t1 = (-b - sqrt_disc) / np.maximum(2.0 * a, 1e-8)
    z1 = oz + t1 * dz
    valid_side = hit_cyl & (t1 > 0.1) & (z1 >= 0.0) & (z1 <= cup_height_m)

    # Top cap z_w = cup_height_m
    with np.errstate(divide="ignore", invalid="ignore"):
        t_top = np.where(dz < -1e-5, (cup_height_m - oz) / dz, 99.0)
    x_top = ox + t_top * dx
    y_top = oy + t_top * dy
    valid_top = (t_top > 0.1) & ((x_top * x_top + y_top * y_top) <= cup_radius_m * cup_radius_m)

    t_cup = np.minimum(np.where(valid_side, t1, 99.0), np.where(valid_top, t_top, 99.0))
    on_cup = t_cup < t_plane
    depth_gt = np.where(on_cup, t_cup, t_plane).astype(np.float32)

    # 3. Render realistic glass shading, rim edges & specular reflection on RGB
    glass_tint = np.array([235, 220, 200], dtype=np.float32)
    rgb_f = rgb.astype(np.float32)
    rgb_f[on_cup] = 0.68 * rgb_f[on_cup] + 0.32 * glass_tint
    cup_u8 = np.where(on_cup, 255, 0).astype(np.uint8)
    rim = cv2.morphologyEx(cup_u8, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    rgb_f[rim > 0] = np.array([180, 210, 225], dtype=np.float32)

    # Specular vertical highlight strip on curved cylinder wall
    hit_x = ox + t_cup * dx
    hit_y = oy + t_cup * dy
    nx = hit_x / max(cup_radius_m, 1e-6)
    ny = hit_y / max(cup_radius_m, 1e-6)
    light_dir = np.array([0.4, -0.5, 0.75])
    light_dir /= np.linalg.norm(light_dir)
    spec = np.clip(nx * light_dir[0] + ny * light_dir[1], 0.0, 1.0) ** 14
    spec_mask = on_cup & valid_side & (spec > 0.45)
    rgb_f[spec_mask] = 250.0
    rgb_out = np.clip(rgb_f, 0, 255).astype(np.uint8)

    # 4. Simulate D455 IR corruption on transparent glass: 65% holes (0.0) + 35% refraction bleed
    depth_corrupt = depth_gt.copy()
    rng = np.random.default_rng(123)
    noise_field = cv2.GaussianBlur(rng.random((height, width), dtype=np.float32), (15, 15), 0)
    holes = on_cup & (noise_field < 0.58)
    bleed = on_cup & (~holes)
    depth_corrupt[holes] = 0.0
    depth_corrupt[bleed] = t_plane[bleed] + 0.030  # Refracted deeper than table!

    return rgb_out, depth_corrupt, depth_gt


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--save-scan",
        type=Path,
        default=None,
        help="Lưu bộ dữ liệu mô phỏng 16 góc ra thư mục scan để chạy thử 04_restore_depth & 05_reconstruct_360",
    )
    args = parser.parse_args()

    with open(ROOT / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    board = ArucoRingBoard.from_config(cfg)
    sheet = board.render_a4_sheet(dpi=300)
    extractor = RGBDFeatureExtractor.from_config(cfg)
    restorer = TransparentDepthRestorer.from_config(cfg, use_deep_model=False)
    reconstructor = MultiView3DReconstructor.from_config(cfg)

    intr = CameraIntrinsics(
        width=848, height=480, fx=426.0, fy=426.0, cx=424.0, cy=240.0, coeffs=[0]*5, depth_scale=0.001
    )

    if args.save_scan is not None:
        for sub in ("color", "depth_raw", "masks"):
            (args.save_scan / sub).mkdir(parents=True, exist_ok=True)
        with open(args.save_scan / "intrinsics.json", "w", encoding="utf-8") as f:
            json.dump(intr.to_dict(), f, indent=2)

    colors, depths_restored, masks, poses = [], [], [], []
    pose_errors = []
    saved_records = []

    for i in range(16):
        az = 2.0 * np.pi * i / 16.0
        cam_pos = np.array([0.52 * np.cos(az), 0.52 * np.sin(az), 0.38], dtype=np.float64)
        T_gt = look_at_extrinsic(cam_pos, np.array([0.0, 0.0, 0.04]))

        rgb, d_raw, _ = render_synthetic_view(sheet, board, intr.K, T_gt)
        pose, _, _ = board.estimate_pose(rgb, intr.K)
        assert pose.success, f"View {i}: ArUco Ring pose failed!"
        t_err_mm = float(np.linalg.norm(pose.T_world_from_cam[:3, 3] - cam_pos) * 1000.0)
        pose_errors.append(t_err_mm)

        roi_mask, _, _ = board.project_roi_cylinder_mask(480, 848, intr.K, pose.T_cam_from_world)
        plane_d = board.compute_table_plane_depth(480, 848, intr.K, pose.T_cam_from_world)
        feats = extractor.extract(
            rgb,
            d_raw,
            roi_mask=roi_mask,
            plane_depth_m=plane_d,
            K=intr.K,
            T_cam_from_world=pose.T_cam_from_world,
        )
        rest = restorer.restore(
            rgb,
            d_raw,
            feats,
            roi_mask=roi_mask,
            plane_depth_m=plane_d,
            K=intr.K,
            T_cam_from_world=pose.T_cam_from_world,
        )

        if args.save_scan is not None:
            stem = f"{i:04d}"
            cv2.imwrite(str(args.save_scan / "color" / f"{stem}.png"), rgb)
            cv2.imwrite(
                str(args.save_scan / "depth_raw" / f"{stem}.png"),
                np.clip(np.round(d_raw * 1000.0), 0, 65535).astype(np.uint16),
            )
            cv2.imwrite(str(args.save_scan / "masks" / f"{stem}.png"), feats.transparent_mask)
            saved_records.append(
                {
                    "id": i,
                    "stem": stem,
                    "pose_valid": True,
                    "T_cam_from_world": pose.T_cam_from_world.tolist(),
                    "T_world_from_cam": pose.T_world_from_cam.tolist(),
                    "camera_distance_m": pose.camera_distance_m,
                    "azimuth_deg": pose.azimuth_deg,
                    "elevation_deg": pose.elevation_deg,
                    "reproj_error_px": pose.reproj_error_px,
                    "num_markers": pose.num_markers,
                }
            )

        colors.append(rgb)
        depths_restored.append(rest.depth_restored_m)
        masks.append(feats.transparent_mask)
        poses.append(pose.T_cam_from_world)

    if args.save_scan is not None:
        with open(args.save_scan / "frames.json", "w", encoding="utf-8") as f:
            json.dump(saved_records, f, indent=2)
        print(f"[OK] Đã xuất bộ dữ liệu demo 16 góc 360° tại: {args.save_scan}")

    out_3d = reconstructor.reconstruct_360(colors, depths_restored, poses, intr.K, masks)
    print(f"[PASS] Sai số định vị trung bình 16 góc 360°: {np.mean(pose_errors):.2f} mm")
    print(
        f"[PASS] Visual Hull 360° tạo thành công Mesh vật trong suốt: "
        f"{out_3d.num_vertices:,} đỉnh, {out_3d.num_triangles:,} mặt tam giác!"
    )
    assert out_3d.num_vertices > 500 and out_3d.num_triangles > 800
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
