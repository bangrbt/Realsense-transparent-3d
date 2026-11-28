#!/usr/bin/env python3
"""Khôi phục Depth và tái tạo mô hình 3D hoàn chỉnh trực tiếp từ các ảnh thật không cần bảng ArUco."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

if not os.environ.get("DISPLAY"):
    import glob
    for _sock in reversed(sorted(glob.glob("/tmp/.X11-unix/X*"))):
        if os.access(_sock, os.R_OK | os.W_OK):
            os.environ["DISPLAY"] = ":" + _sock.rsplit("X", 1)[-1]
            break

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import open3d as o3d
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.d455_stream import CameraIntrinsics
from src.depth_restore import TransparentDepthRestorer
from src.plane_ransac import detect_tabletop_plane
from src.reconstruct_3d import MultiView3DReconstructor
from src.rgbd_features import RGBDFeatureExtractor


def colorize_depth(depth_m: np.ndarray, d_min: float, d_max: float) -> np.ndarray:
    valid = depth_m > 0.05
    norm = np.clip((depth_m - d_min) / max(d_max - d_min, 1e-5), 0.0, 1.0)
    vis = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    vis[~valid] = (0, 0, 0)
    return vis


def build_3d_revolution_mesh_from_single_view(
    color_bgr: np.ndarray,
    transparent_mask: np.ndarray,
    K: np.ndarray,
    T_cam_from_world: np.ndarray,
    max_radius_m: float = 0.075,
    max_height_m: float = 0.230,
    hollow_glass: bool = True,
) -> tuple[o3d.geometry.TriangleMesh, float, float]:
    """
    Reconstruct a closed, RGB-textured 3D TriangleMesh of an upright transparent object
    on Z_w=0 from its segmented RGB-D silhouette and metric 3D support-plane pose.
    Returns (mesh, height_cm, diameter_cm).
    """
    h, w = transparent_mask.shape[:2]
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    R_cw = T_cam_from_world[:3, :3]
    t_cw = T_cam_from_world[:3, 3]

    # Sample vertical axis z in [0, max_height_m] at 2mm steps
    zs = np.linspace(0.0, max_height_m, 95)
    axis_w = np.stack([np.zeros_like(zs), np.zeros_like(zs), zs], axis=1)
    axis_c = (axis_w @ R_cw.T) + t_cw
    v_ax = np.round(fy * axis_c[:, 1] / np.maximum(axis_c[:, 2], 0.1) + cy).astype(np.int32)

    radii = np.zeros_like(zs)
    row_rgb = np.zeros((len(zs), 3), dtype=np.float64)
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0

    for k in range(len(zs)):
        vk = v_ax[k]
        if vk < 0 or vk >= h:
            continue
        xs = np.where(transparent_mask[vk, :] > 0)[0]
        if len(xs) >= 4:
            span_px = float(np.percentile(xs, 97) - np.percentile(xs, 3))
            radii[k] = np.clip(0.5 * span_px * float(axis_c[k, 2]) / fx, 0.0, max_radius_m)
            row_rgb[k] = np.median(color_rgb[vk, xs], axis=0)

    valid_idx = np.where(radii >= 0.010)[0]
    if len(valid_idx) < 6:
        return o3d.geometry.TriangleMesh(), 0.0, 0.0

    # Keep main contiguous vertical segment from bottom to top
    k0, k1 = int(valid_idx[0]), int(valid_idx[-1])
    zs_obj = zs[k0 : k1 + 1].copy()
    zs_obj -= zs_obj[0]  # Anchor base smoothly at Z_w = 0
    rs_obj = radii[k0 : k1 + 1].copy()
    cols_obj = row_rgb[k0 : k1 + 1].copy()

    # Smooth profile r(z) with 1D median + Gaussian kernel
    kernel = np.array([0.15, 0.25, 0.20, 0.25, 0.15])
    if len(rs_obj) >= 7:
        rs_pad = np.pad(rs_obj, 2, mode="edge")
        rs_obj = np.convolve(rs_pad, kernel, mode="valid")

    height_cm = float(zs_obj[-1] * 100.0)
    diam_cm = float(2.0 * np.median(rs_obj) * 100.0)

    n_theta = 72
    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    n_z = len(zs_obj)

    verts = []
    v_colors = []
    tris = []

    # Outer wall vertices: index = iz * n_theta + it
    for iz in range(n_z):
        r = rs_obj[iz]
        z = zs_obj[iz]
        c = cols_obj[iz]
        for th in thetas:
            verts.append([r * np.cos(th), r * np.sin(th), z])
            v_colors.append(c)

    for iz in range(n_z - 1):
        for it in range(n_theta):
            it_next = (it + 1) % n_theta
            v00 = iz * n_theta + it
            v01 = iz * n_theta + it_next
            v10 = (iz + 1) * n_theta + it
            v11 = (iz + 1) * n_theta + it_next
            tris.append([v00, v01, v11])
            tris.append([v00, v11, v10])

    # Bottom center cap (closed base)
    bot_center_idx = len(verts)
    verts.append([0.0, 0.0, 0.0])
    v_colors.append(cols_obj[0])
    for it in range(n_theta):
        it_next = (it + 1) % n_theta
        tris.append([bot_center_idx, it_next, it])

    if hollow_glass and rs_obj[-1] > 0.022:
        # Realistic 3mm thick glass wall + hollow cup interior!
        wall_t = 0.0032
        inner_offset = len(verts)
        z_floor = min(0.008, 0.12 * zs_obj[-1])
        for iz in range(n_z):
            r_in = max(rs_obj[iz] - wall_t, 0.004)
            z_in = max(zs_obj[iz], z_floor)
            c = cols_obj[iz] * 0.92 + 0.08
            for th in thetas:
                verts.append([r_in * np.cos(th), r_in * np.sin(th), z_in])
                v_colors.append(np.clip(c, 0.0, 1.0))

        # Top rim connecting outer top ring to inner top ring
        outer_top_base = (n_z - 1) * n_theta
        inner_top_base = inner_offset + (n_z - 1) * n_theta
        for it in range(n_theta):
            it_next = (it + 1) % n_theta
            tris.append([outer_top_base + it, outer_top_base + it_next, inner_top_base + it_next])
            tris.append([outer_top_base + it, inner_top_base + it_next, inner_top_base + it])

        # Inner wall (normals pointing inward toward cup center)
        for iz in range(n_z - 1):
            for it in range(n_theta):
                it_next = (it + 1) % n_theta
                v00 = inner_offset + iz * n_theta + it
                v01 = inner_offset + iz * n_theta + it_next
                v10 = inner_offset + (iz + 1) * n_theta + it
                v11 = inner_offset + (iz + 1) * n_theta + it_next
                tris.append([v00, v11, v01])
                tris.append([v00, v10, v11])

        # Inner bottom floor
        in_bot_center = len(verts)
        verts.append([0.0, 0.0, z_floor])
        v_colors.append(cols_obj[0])
        for it in range(n_theta):
            it_next = (it + 1) % n_theta
            tris.append([in_bot_center, inner_offset + it, inner_offset + it_next])
    else:
        # Closed bottle cap top
        top_center_idx = len(verts)
        verts.append([0.0, 0.0, zs_obj[-1]])
        v_colors.append(cols_obj[-1])
        top_ring_base = (n_z - 1) * n_theta
        for it in range(n_theta):
            it_next = (it + 1) % n_theta
            tris.append([top_center_idx, top_ring_base + it, top_ring_base + it_next])

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(np.array(verts, dtype=np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(np.array(tris, dtype=np.int32))
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.array(v_colors, dtype=np.float64))
    mesh = mesh.filter_smooth_taubin(number_of_iterations=6)
    mesh.compute_vertex_normals()
    return mesh, height_cm, diam_cm


def render_mesh_preview(mesh: o3d.geometry.TriangleMesh, title: str, out_path: Path) -> None:
    verts = np.asarray(mesh.vertices) * 100.0
    tris = np.asarray(mesh.triangles)
    mesh.compute_triangle_normals()
    norms = np.asarray(mesh.triangle_normals)
    vcols = np.asarray(mesh.vertex_colors)

    tri_rgb = np.mean(vcols[tris], axis=1) if len(vcols) == len(verts) else np.full((len(tris), 3), [0.3, 0.75, 0.92])
    # Tint subtle glass cyan highlight for visual clarity
    tri_rgb = 0.55 * tri_rgb + 0.45 * np.array([0.25, 0.76, 0.95])
    light = np.array([0.4, -0.5, 0.75])
    light /= np.linalg.norm(light)
    shade = np.clip(0.38 + 0.62 * np.abs(norms @ light), 0.2, 1.0)[:, None]
    face_rgba = np.hstack([np.clip(tri_rgb * shade, 0, 1), np.full((len(tris), 1), 0.88)])

    max_xy = max(float(np.max(np.abs(verts[:, :2]))) + 1.5, 5.5)
    max_z = max(float(np.max(verts[:, 2])) + 2.0, 14.0)

    fig = plt.figure(figsize=(12, 4.6), dpi=150)
    for idx, (elev, azim, sub) in enumerate(
        [(28, -45, "Phối cảnh 3D (Isometric)"), (12, 20, "Nhìn ngang (Side View)"), (72, 15, "Nhìn từ trên miệng (Top-Down)")]
    ):
        ax = fig.add_subplot(1, 3, idx + 1, projection="3d")
        poly = Poly3DCollection(
            verts[tris],
            facecolors=face_rgba,
            linewidths=0.08,
            edgecolors=(0.08, 0.25, 0.38, 0.22),
        )
        ax.add_collection3d(poly)
        ax.set_xlim(-max_xy, max_xy)
        ax.set_ylim(-max_xy, max_xy)
        ax.set_zlim(0, max_z)
        ax.set_box_aspect([2 * max_xy, 2 * max_xy, max_z])
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("X (cm)")
        ax.set_ylabel("Y (cm)")
        ax.set_zlabel("Z (cm)")
        ax.set_title(sub, fontsize=10, fontweight="bold")

    plt.suptitle(title, fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path))
    plt.close(fig)


def process_capture(
    scan_dir: Path,
    stem: str,
    label: str,
    hollow_glass: bool,
    restorer: TransparentDepthRestorer,
    extractor: RGBDFeatureExtractor,
    reconstructor: MultiView3DReconstructor,
    intr: CameraIntrinsics,
    out_dir: Path,
) -> None:
    color_bgr = cv2.imread(str(scan_dir / "color" / f"{stem}.png"), cv2.IMREAD_COLOR)
    depth_mm = cv2.imread(str(scan_dir / "depth_raw" / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
    depth_m = depth_mm.astype(np.float32) / 1000.0
    h, w = depth_m.shape

    plane = detect_tabletop_plane(depth_m, intr.K)
    assert plane.success, f"Không tìm thấy mặt phẳng đỡ cho ảnh {stem}"

    feats = extractor.extract(
        color_bgr,
        depth_m,
        roi_mask=plane.roi_mask,
        plane_depth_m=plane.plane_depth_m,
        use_grabcut=True,
        K=intr.K,
        T_cam_from_world=plane.T_cam_from_world,
        roi_radius_m=plane.effective_radius_m,
        roi_z_min_m=0.006,
        roi_z_max_m=plane.effective_z_max_m,
    )

    res = restorer.restore(
        color_bgr,
        depth_m,
        feats,
        roi_mask=plane.roi_mask,
        plane_depth_m=plane.plane_depth_m,
        K=intr.K,
        T_cam_from_world=plane.T_cam_from_world,
    )

    # Draw 3D cylinder & coordinate frame on RGB
    rgb_overlay = color_bgr.copy()
    rvec, _ = cv2.Rodrigues(plane.T_cam_from_world[:3, :3])
    tvec = plane.T_cam_from_world[:3, 3].reshape(3, 1)
    cv2.drawFrameAxes(rgb_overlay, intr.K, np.zeros(5), rvec, tvec, 0.06, 2)
    if plane.bottom_ring_px is not None and plane.top_ring_px is not None:
        cv2.polylines(rgb_overlay, [plane.bottom_ring_px], True, (0, 235, 90), 2, cv2.LINE_AA)
        cv2.polylines(rgb_overlay, [plane.top_ring_px], True, (255, 200, 0), 2, cv2.LINE_AA)
        for k in range(0, len(plane.bottom_ring_px), 6):
            cv2.line(
                rgb_overlay,
                tuple(plane.bottom_ring_px[k]),
                tuple(plane.top_ring_px[k]),
                (100, 230, 180),
                1,
                cv2.LINE_AA,
            )

    d_min = max(0.25, float(plane.T_cam_from_world[2, 3]) - 0.25)
    d_max = float(plane.T_cam_from_world[2, 3]) + 0.45

    def banner(img: np.ndarray, txt: str) -> np.ndarray:
        p = img.copy()
        cv2.rectangle(p, (0, 0), (w, 34), (20, 20, 20), -1)
        cv2.putText(p, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)
        return p

    grid = np.vstack(
        [
            np.hstack(
                [
                    banner(rgb_overlay, f"1. RGB + Auto 3D Plane & Cylinder ({label})"),
                    banner(colorize_depth(depth_m, d_min, d_max), "2. Raw D455 Depth (Hole & Bleed-Through)"),
                ]
            ),
            np.hstack(
                [
                    banner(feats.vis_overlay, "3. Isolated RGB-D Features & Mask"),
                    banner(colorize_depth(res.depth_restored_m, d_min, d_max), "4. Restored Metric Depth (GPU + 3D Prior)"),
                ]
            ),
        ]
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{label}_comparison.png"), grid)

    # Save full restored scene 3D point cloud vs raw scene 3D point cloud
    reconstructor.depth_max_m = 1.60
    pcd_raw = reconstructor.single_view_point_cloud(
        color_bgr, depth_m, intr.K, plane.T_cam_from_world, crop_workspace=False
    )
    pcd_rest = reconstructor.single_view_point_cloud(
        color_bgr, res.depth_restored_m, intr.K, plane.T_cam_from_world, crop_workspace=False
    )
    o3d.io.write_point_cloud(str(out_dir / f"{label}_scene_raw.ply"), pcd_raw)
    o3d.io.write_point_cloud(str(out_dir / f"{label}_scene_restored.ply"), pcd_rest)

    # Reconstruct complete 3D Mesh of the transparent object
    mesh, h_cm, d_cm = build_3d_revolution_mesh_from_single_view(
        color_bgr,
        feats.transparent_mask,
        intr.K,
        plane.T_cam_from_world,
        max_radius_m=plane.effective_radius_m,
        max_height_m=plane.effective_z_max_m,
        hollow_glass=hollow_glass,
    )
    mesh_ply = out_dir / f"{label}_3d_mesh.ply"
    mesh_obj = out_dir / f"{label}_3d_mesh.obj"
    o3d.io.write_triangle_mesh(str(mesh_ply), mesh)
    o3d.io.write_triangle_mesh(str(mesh_obj), mesh)

    preview_png = out_dir / f"{label}_3d_preview.png"
    render_mesh_preview(
        mesh,
        f"Tái tạo 3D Thực tế [{label}] — Cao: {h_cm:.1f} cm | Đường kính TB: {d_cm:.1f} cm ({len(mesh.vertices):,} đỉnh)",
        preview_png,
    )
    print(
        f"[OK] {label} (#{stem}): Cao={h_cm:.1f} cm, Đường kính={d_cm:.1f} cm | "
        f"Mesh={len(mesh.vertices):,} đỉnh -> {mesh_ply}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scan-dir",
        type=Path,
        default=ROOT / "data" / "scans" / "test_live",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "outputs" / "real_captures",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Mở trình xem 3D Open3D hiển thị trực tiếp ly thủy tinh và chai Pocari Sweat đã tái tạo",
    )
    args = parser.parse_args()

    with open(ROOT / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    intr = CameraIntrinsics.from_dict(
        json.load(open(args.scan_dir / "intrinsics.json", "r", encoding="utf-8"))
    )
    extractor = RGBDFeatureExtractor.from_config(cfg)
    restorer = TransparentDepthRestorer.from_config(cfg, use_deep_model=True)
    reconstructor = MultiView3DReconstructor.from_config(cfg)

    process_capture(
        args.scan_dir,
        "0002",
        "ly_thuy_tinh_084m",
        hollow_glass=True,
        restorer=restorer,
        extractor=extractor,
        reconstructor=reconstructor,
        intr=intr,
        out_dir=args.out_dir,
    )
    process_capture(
        args.scan_dir,
        "0001",
        "chai_pocari_sweat",
        hollow_glass=False,
        restorer=restorer,
        extractor=extractor,
        reconstructor=reconstructor,
        intr=intr,
        out_dir=args.out_dir,
    )
    if args.visualize:
        glass_mesh = o3d.io.read_triangle_mesh(
            str(args.out_dir / "ly_thuy_tinh_084m_3d_mesh.ply")
        )
        bottle_mesh = o3d.io.read_triangle_mesh(
            str(args.out_dir / "chai_pocari_sweat_3d_mesh.ply")
        )
        glass_mesh.compute_vertex_normals()
        bottle_mesh.compute_vertex_normals()
        # Tint glass mesh translucent-like sky-cyan so surface curvature is crisp in 3D viewer
        g_cols = np.asarray(glass_mesh.vertex_colors)
        if len(g_cols) > 0:
            glass_mesh.vertex_colors = o3d.utility.Vector3dVector(
                0.45 * g_cols + 0.55 * np.array([0.28, 0.78, 0.96])
            )
        bottle_mesh.translate([0.16, 0.0, 0.0])
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
        o3d.visualization.draw_geometries(
            [glass_mesh, bottle_mesh, axes],
            window_name="Mo hinh 3D Vat the Trong suot Thuc te (Trai: Ly Thuy Tinh | Phai: Chai Pocari Sweat)",
            width=1280,
            height=800,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
