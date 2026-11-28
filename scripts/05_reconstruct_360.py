#!/usr/bin/env python3
"""Tái tạo khối 3D Mesh 360° (TSDF Fusion + Visual Hull) từ chuỗi ảnh RGB-D đã khôi phục chiều sâu."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import List

if not os.environ.get("DISPLAY"):
    import glob
    for _sock in reversed(sorted(glob.glob("/tmp/.X11-unix/X*"))):
        if os.access(_sock, os.R_OK | os.W_OK):
            os.environ["DISPLAY"] = ":" + _sock.rsplit("X", 1)[-1]
            break

import cv2
import numpy as np
import open3d as o3d
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.d455_stream import CameraIntrinsics
from src.reconstruct_3d import MultiView3DReconstructor


def main() -> int:
    parser = argparse.ArgumentParser(description="Tái tạo 3D Mesh 360° cho vật thể trong suốt")
    parser.add_argument(
        "--scan-dir",
        type=Path,
        required=True,
        help="Thư mục dữ liệu đã quét và khôi phục Depth (VD: data/scans/scan_01)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "default.yaml",
        help="Đường dẫn file cấu hình YAML",
    )
    parser.add_argument(
        "--poisson-close",
        action="store_true",
        help="Làm kín bề mặt Poisson ở chế độ TSDF từ depth",
    )
    parser.add_argument(
        "--compare-raw",
        action="store_true",
        help="Tái tạo thêm bản 3D từ Raw Depth D455 gốc để so sánh Trước vs Sau khôi phục",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Mở cửa sổ xem mô hình 3D trực tiếp bằng Open3D sau khi hoàn tất",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    frames_path = args.scan_dir / "frames.json"
    intr_path = args.scan_dir / "intrinsics.json"
    restored_dir = args.scan_dir / "depth_restored"

    if not frames_path.exists() or not intr_path.exists():
        print(f"[LỖI] Thiếu frames.json hoặc intrinsics.json trong {args.scan_dir}")
        return 1
    if not restored_dir.exists():
        print(
            f"[LỖI] Chưa có thư mục {restored_dir}. "
            f"Hãy chạy scripts/04_restore_depth.py trước!"
        )
        return 1

    with open(frames_path, "r", encoding="utf-8") as f:
        frames_meta = json.load(f)
    with open(intr_path, "r", encoding="utf-8") as f:
        intr = CameraIntrinsics.from_dict(json.load(f))

    frames_meta = [rec for rec in frames_meta if rec.get("pose_valid", False)
                   and rec.get("pose_source", "aruco") in ("aruco", "background_pnp")]
    frame_ids = {rec.get("pose_frame_id", "legacy_aruco") for rec in frames_meta}
    if len(frame_ids) > 1:
        print("[LỖI] Dữ liệu chứa nhiều hệ tọa độ/vật khác nhau. Hãy tách thành các phiên quét riêng.")
        return 1
    reconstructor = MultiView3DReconstructor.from_config(cfg)
    reconstructor.roi_radius_m = max((float(rec.get("effective_radius_m", reconstructor.roi_radius_m))
                                     for rec in frames_meta), default=reconstructor.roi_radius_m)
    reconstructor.roi_z_max_m = max((float(rec.get("effective_z_max_m", reconstructor.roi_z_max_m))
                                    for rec in frames_meta), default=reconstructor.roi_z_max_m)
    out_3d_dir = args.scan_dir / "results_3d"
    out_3d_dir.mkdir(parents=True, exist_ok=True)

    colors: List[np.ndarray] = []
    depths_restored: List[np.ndarray] = []
    depths_raw: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    poses_cw: List[np.ndarray] = []

    for rec in frames_meta:
        if not rec.get("pose_valid", False):
            continue
        stem = rec["stem"]
        c_img = cv2.imread(str(args.scan_dir / "color" / f"{stem}.png"), cv2.IMREAD_COLOR)
        d_rest = cv2.imread(str(restored_dir / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
        d_raw = cv2.imread(str(args.scan_dir / "depth_raw" / f"{stem}.png"), cv2.IMREAD_UNCHANGED)

        mask_path = args.scan_dir / "masks_refined" / f"{stem}.png"
        if not mask_path.exists():
            mask_path = args.scan_dir / "masks" / f"{stem}.png"
        m_img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path.exists() else None

        if c_img is None or d_rest is None:
            continue

        colors.append(c_img)
        depths_restored.append(d_rest.astype(np.float32) / 1000.0)
        if d_raw is not None:
            depths_raw.append(d_raw.astype(np.float32) / 1000.0)
        masks.append(m_img if m_img is not None else np.zeros(d_rest.shape, dtype=np.uint8))
        poses_cw.append(np.array(rec["T_cam_from_world"], dtype=np.float64))

    if len(colors) == 0:
        print("[LỖI] Không có định vị đa góc nhìn hợp lệ. Quét với ArUco hoặc chế độ di chuyển camera.")
        return 1

    if len(colors) == 1:
        print("[INFO] Chỉ có 1 góc nhìn -> Xuất đám mây điểm 3D góc đơn...")
        pcd_single = reconstructor.single_view_point_cloud(
            colors[0], depths_restored[0], intr.K, poses_cw[0], crop_workspace=True
        )
        pcd_file = out_3d_dir / "single_view_restored.ply"
        o3d.io.write_point_cloud(str(pcd_file), pcd_single)
        print(f"[OK] Đã lưu đám mây điểm tại: {pcd_file}")
        if args.visualize:
            o3d.visualization.draw_geometries([pcd_single], window_name="Single-View 3D PointCloud")
        return 0

    print(f"[INFO] Đang xử lý đường bao từ {len(colors)} góc...")
    try:
        res_restored = reconstructor.reconstruct_360(
            colors_bgr=colors,
            depths_m=depths_restored,
            poses_cw=poses_cw,
            K=intr.K,
            object_masks=masks,
            close_mesh_poisson=args.poisson_close,
            raw_depths_m=depths_raw if len(depths_raw) == len(colors) else None,
            dist_coeffs=intr.dist_coeffs,
        )
    except ValueError as exc:
        print(f"[LỖI] {exc}")
        return 1
    quality = res_restored.diagnostics
    if quality["method"] == "visual_hull":
        print(f"[INFO] Dùng {res_restored.num_integrated_views}/{len(colors)} góc. "
              f"IoU đường bao {quality['median_silhouette_iou']:.0%}.")
        if not quality["passes_silhouette_check"]:
            print("[KIỂM TRA] Mesh cần đối chiếu lại mặt nạ và tư thế camera.")

    mesh_ply = out_3d_dir / "mesh_restored.ply"
    mesh_obj = out_3d_dir / "mesh_restored.obj"
    pcd_ply = out_3d_dir / "pointcloud_restored.ply"
    o3d.io.write_triangle_mesh(str(mesh_ply), res_restored.mesh)
    o3d.io.write_triangle_mesh(str(mesh_obj), res_restored.mesh)
    o3d.io.write_point_cloud(str(pcd_ply), res_restored.point_cloud)

    print(
        f"[OK] Mô hình 3D sau khôi phục RGB-D:\n"
        f"  -> Số đỉnh (Vertices)   : {res_restored.num_vertices:,}\n"
        f"  -> Số mặt (Triangles)   : {res_restored.num_triangles:,}\n"
        f"  -> File Mesh PLY / OBJ  : {mesh_ply} | {mesh_obj}\n"
        f"  -> File PointCloud PLY  : {pcd_ply}"
    )

    geoms_to_show = [res_restored.mesh]
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
    geoms_to_show.append(coord_frame)

    if args.compare_raw and len(depths_raw) == len(colors):
        print("[INFO] Đang tái tạo đối chứng từ Raw Depth D455 gốc (chưa khôi phục)...")
        raw_reconstructor = MultiView3DReconstructor.from_config(cfg)
        raw_reconstructor.roi_radius_m = reconstructor.roi_radius_m
        raw_reconstructor.roi_z_max_m = reconstructor.roi_z_max_m
        raw_reconstructor.use_visual_hull = False
        res_raw = raw_reconstructor.reconstruct_360(
            colors_bgr=colors,
            depths_m=depths_raw,
            poses_cw=poses_cw,
            K=intr.K,
            object_masks=None,
            close_mesh_poisson=False,
        )
        raw_ply = out_3d_dir / "mesh_raw_d455.ply"
        o3d.io.write_triangle_mesh(str(raw_ply), res_raw.mesh)
        print(
            f"[OK] Mô hình 3D đối chứng Raw D455 ({res_raw.num_vertices:,} đỉnh): {raw_ply}"
        )
        # Shift raw mesh 18cm along -X so both sit side-by-side in Open3D viewer
        if len(res_raw.mesh.vertices) > 0:
            raw_shifted = o3d.geometry.TriangleMesh(res_raw.mesh)
            raw_shifted.translate([-0.18, 0.0, 0.0])
            geoms_to_show.append(raw_shifted)

    if args.visualize:
        print("[INFO] Đang mở trình xem 3D Open3D (Trái: Raw D455 | Phải tại gốc tọa độ: Đã khôi phục RGB-D)...")
        o3d.visualization.draw_geometries(
            geoms_to_show,
            window_name="360 Transparent Object 3D Reconstruction (Right: Restored | Left: Raw D455)",
            width=1280,
            height=800,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
