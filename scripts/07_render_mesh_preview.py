#!/usr/bin/env python3
"""Xuất ảnh xem trước mô hình 3D Mesh từ 3 góc nhìn (Isometric, Ngang, Trên xuống)."""

from __future__ import annotations

import argparse
from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import open3d as o3d


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    mesh = o3d.io.read_triangle_mesh(str(args.mesh))
    total_v, total_t = len(mesh.vertices), len(mesh.triangles)
    if total_t == 0:
        parser.error(f"Không có mesh hợp lệ trong {args.mesh}")
    if total_t > 6000:
        mesh = mesh.simplify_quadric_decimation(6000)
    mesh.compute_triangle_normals()

    verts = np.asarray(mesh.vertices) * 100.0  # meters -> cm
    tris = np.asarray(mesh.triangles)
    norms = np.asarray(mesh.triangle_normals)
    bounds = np.array([verts.min(axis=0), verts.max(axis=0)])
    size = np.maximum(np.ptp(bounds, axis=0), .1)
    lower, upper = bounds - np.array([.08, -.08])[:, None] * size

    light = np.array([0.4, -0.5, 0.75])
    light /= np.linalg.norm(light)
    shade = np.clip(0.35 + 0.65 * np.abs(norms @ light), 0.2, 1.0)
    colors = np.column_stack(
        [0.22 * shade, 0.72 * shade, 0.94 * shade, np.full_like(shade, 0.93)]
    )

    fig = plt.figure(figsize=(12, 4.6), dpi=150)
    views = [
        (28, -45, "Phối cảnh 3D (Isometric)"),
        (10, 20, "Nhìn ngang (Side View)"),
        (78, 0, "Nhìn từ trên (Top-Down)"),
    ]
    for idx, (elev, azim, title) in enumerate(views):
        ax = fig.add_subplot(1, 3, idx + 1, projection="3d")
        poly = Poly3DCollection(
            verts[tris],
            facecolors=colors,
            linewidths=0.06,
            edgecolors=(0.1, 0.3, 0.45, 0.2),
        )
        ax.add_collection3d(poly)
        ax.set_xlim(lower[0], upper[0])
        ax.set_ylim(lower[1], upper[1])
        ax.set_zlim(lower[2], upper[2])
        ax.set_box_aspect(size)
        ax.view_init(elev=elev, azim=azim)
        ax.set_proj_type("ortho")
        ax.tick_params(labelsize=8, pad=1)
        ax.set_xlabel("X (cm)", fontsize=8, labelpad=4)
        ax.set_ylabel("Y (cm)", fontsize=8, labelpad=4)
        if idx == 2:
            ax.set_zticks([])
        else:
            ax.set_zlabel("Z (cm)", fontsize=8, labelpad=4)
        ax.set_title(title, fontsize=10, fontweight="bold")

    plt.suptitle(
        f"Bề mặt 3D tái tạo ({total_v:,} đỉnh | {total_t:,} mặt tam giác)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(.02, .055, .98, .93))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(args.out), bbox_inches="tight", pad_inches=.2)
    print(f"[OK] Đã xuất ảnh xem trước 3D Mesh tại: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
