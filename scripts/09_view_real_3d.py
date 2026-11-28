#!/usr/bin/env python3
"""Mở cửa sổ Open3D xem trực tiếp 2 mô hình 3D vật thật đã tái tạo (Ly thủy tinh & Chai Pocari Sweat)."""

from __future__ import annotations

import glob
import os
from pathlib import Path

os.environ.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
if not os.environ.get("DISPLAY"):
    for _sock in reversed(sorted(glob.glob("/tmp/.X11-unix/X*"))):
        if os.access(_sock, os.R_OK | os.W_OK):
            os.environ["DISPLAY"] = ":" + _sock.rsplit("X", 1)[-1]
            break

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    out_dir = ROOT / "outputs" / "real_captures"
    glass = o3d.io.read_triangle_mesh(str(out_dir / "ly_thuy_tinh_084m_3d_mesh.ply"))
    bottle = o3d.io.read_triangle_mesh(str(out_dir / "chai_pocari_sweat_3d_mesh.ply"))

    glass.compute_vertex_normals()
    bottle.compute_vertex_normals()

    g_cols = np.asarray(glass.vertex_colors)
    if len(g_cols) > 0:
        glass.vertex_colors = o3d.utility.Vector3dVector(
            0.40 * g_cols + 0.60 * np.array([0.28, 0.78, 0.96])
        )

    bottle.translate([0.16, 0.0, 0.0])
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)

    print("[INFO] Đang mở trình xem 3D Open3D (Kéo chuột trái để xoay 360°, con lăn để phóng to/thu nhỏ, Q để đóng)...")
    o3d.visualization.draw_geometries(
        [glass, bottle, axes],
        window_name="3D Transparent Reconstruction: Ly Thuy Tinh (Trai) & Chai Pocari Sweat (Phai)",
        width=1280,
        height=800,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
