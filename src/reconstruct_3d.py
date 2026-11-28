"""High-Precision 3D Transparent Reconstruction: Continuous SDF Space Carving + Roll-Invariant Meshing."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d

from src.silhouette_fusion import fuse_silhouettes
from src.object_selector import align_pose_to_silhouette_axis, estimate_silhouette_2d_axis


@dataclass
class ReconstructionOutput:
    mesh: o3d.geometry.TriangleMesh
    point_cloud: o3d.geometry.PointCloud
    num_integrated_views: int
    num_vertices: int
    num_triangles: int
    diagnostics: Dict = field(default_factory=dict)


def align_turntable_poses_to_silhouettes(
    masks: List[np.ndarray],
    poses_cw: List[np.ndarray],
    K: np.ndarray,
    max_shift_m: float = 0.045,
) -> List[np.ndarray]:
    """
    Markerless Freehand Turntable Auto-Centering (2D -> 3D Tabletop Plane X & Y Compensation!):
    When rotating an object by hand on a bare table without ArUco markers, minor lateral AND
    fore-aft hand shifts (2-40mm) between steps are detected from the silhouette's lower-body
    axis & base contact and compensated on the support plane so 360° SDF Space Carving stays sharp.
    """
    if not masks or len(masks) != len(poses_cw):
        return poses_cw

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    refined: List[np.ndarray] = []

    # Collect per-view bottom contact v_bot to compensate fore-aft hand drift across multi-view sets
    v_bots = []
    for mask in masks:
        if mask is not None and np.count_nonzero(mask) >= 100:
            ys, _ = np.where(mask > 0)
            v_bots.append(float(np.percentile(ys, 98.5)))
    v_bot_ref = float(np.median(v_bots)) if len(v_bots) >= 3 else None

    for mask, T_cw in zip(masks, poses_cw):
        T_new = T_cw.copy().astype(np.float64)
        if mask is None or np.count_nonzero(mask) < 100:
            refined.append(T_new)
            continue

        # First align camera roll around viewing ray so tilted handheld multi-view shots stay vertical
        if v_bot_ref is not None:
            T_new = align_pose_to_silhouette_axis(
                mask, K, T_new, max_roll_correction_deg=20.0, recenter_base=False
            )

        ys, xs = np.where(mask > 0)
        v_lo = np.percentile(ys, 45)
        v_hi = np.percentile(ys, 88)
        base_band = (ys >= v_lo) & (ys <= v_hi)
        u_sil = float(np.median(xs[base_band])) if np.any(base_band) else float(np.median(xs))
        v_bot = float(np.percentile(ys, 98.5))
        h_px = max(float(ys.max() - ys.min()), 10.0)
        z_est_h = float(np.clip(0.32 * h_px * max(T_new[2, 3], 0.3) / fy, 0.020, 0.085))

        z_w_cam = T_new[:3, 2] / max(np.linalg.norm(T_new[:3, 2]), 1e-8)
        p_axis_c = T_new[:3, :3] @ np.array([0.0, 0.0, z_est_h]) + T_new[:3, 3]

        if p_axis_c[2] > 0.12:
            if v_bot_ref is not None and z_w_cam[1] < -0.42:
                plane_rhs = float(np.dot(z_w_cam, T_new[:3, 3]))
                u_proj_h = fx * p_axis_c[0] / max(p_axis_c[2], 0.12) + cx
                ray_cur = np.array([(u_sil - cx) / fx, (v_bot - cy) / fy, 1.0], dtype=np.float64)
                ray_ref = np.array([(u_proj_h - cx) / fx, (v_bot_ref - cy) / fy, 1.0], dtype=np.float64)
                den_cur = float(np.dot(z_w_cam, ray_cur))
                den_ref = float(np.dot(z_w_cam, ray_ref))
                if abs(den_cur) > 1e-4 and abs(den_ref) > 1e-4:
                    p_cur = ray_cur * (plane_rhs / den_cur)
                    p_ref = ray_ref * (plane_rhs / den_ref)
                    delta_plane = p_cur - p_ref
                    delta_plane -= np.dot(delta_plane, z_w_cam) * z_w_cam
                    dn = float(np.linalg.norm(delta_plane))
                    if dn > max_shift_m:
                        delta_plane *= max_shift_m / dn
                    T_new[:3, 3] += delta_plane
                    refined.append(T_new)
                    continue

            # Standard horizontal plane-projected shift compensation
            u_proj = fx * p_axis_c[0] / p_axis_c[2] + cx
            du_px = u_sil - u_proj
            dx_cam = float(np.clip(du_px * p_axis_c[2] / fx, -max_shift_m, max_shift_m))
            shift_vec = np.array([dx_cam, 0.0, 0.0])
            if abs(z_w_cam[2]) < 0.96:
                shift_plane = shift_vec - np.dot(shift_vec, z_w_cam) * z_w_cam
            else:
                shift_plane = shift_vec
            T_new[:3, 3] += shift_plane

        refined.append(T_new)
    return refined


class MultiView3DReconstructor:
    """Reconstruct multi-view silhouettes or integrate explicitly requested depth-only TSDF."""

    def __init__(
        self,
        voxel_length_m: float = 0.0012,
        sdf_trunc_m: float = 0.010,
        depth_max_m: float = 1.35,
        roi_radius_m: float = 0.075,
        roi_z_min_m: float = 0.002,
        roi_z_max_m: float = 0.240,
        use_visual_hull: bool = True,
        visual_hull_min_views_ratio: float = 0.94,
        smooth_iterations: int = 10,
    ) -> None:
        self.voxel_length_m = float(voxel_length_m)
        self.sdf_trunc_m = float(sdf_trunc_m)
        self.depth_max_m = float(depth_max_m)
        self.roi_radius_m = float(roi_radius_m)
        self.roi_z_min_m = float(roi_z_min_m)
        self.roi_z_max_m = float(roi_z_max_m)
        self.use_visual_hull = bool(use_visual_hull)
        self.visual_hull_min_views_ratio = float(visual_hull_min_views_ratio)
        self.smooth_iterations = int(smooth_iterations)

    @classmethod
    def from_config(cls, cfg: Dict) -> "MultiView3DReconstructor":
        r = cfg.get("reconstruction", {})
        b = cfg.get("board", {})
        return cls(
            voxel_length_m=r.get("voxel_length_m", 0.0012),
            sdf_trunc_m=r.get("sdf_trunc_m", 0.010),
            depth_max_m=r.get("depth_max_m", 1.35),
            roi_radius_m=b.get("roi_radius_m", 0.075),
            roi_z_min_m=b.get("roi_z_min_m", 0.002),
            roi_z_max_m=b.get("roi_z_max_m", 0.240),
            use_visual_hull=r.get("use_visual_hull", True),
            visual_hull_min_views_ratio=r.get("visual_hull_min_views_ratio", 0.94),
            smooth_iterations=r.get("smooth_iterations", 10),
        )

    @staticmethod
    def make_o3d_intrinsic(width: int, height: int, K: np.ndarray) -> o3d.camera.PinholeCameraIntrinsic:
        return o3d.camera.PinholeCameraIntrinsic(
            width=int(width),
            height=int(height),
            fx=float(K[0, 0]),
            fy=float(K[1, 1]),
            cx=float(K[0, 2]),
            cy=float(K[1, 2]),
        )

    def single_view_point_cloud(
        self,
        color_bgr: np.ndarray,
        depth_m: np.ndarray,
        K: np.ndarray,
        T_cam_from_world: Optional[np.ndarray] = None,
        crop_workspace: bool = False,
        object_mask: Optional[np.ndarray] = None,
    ) -> o3d.geometry.PointCloud:
        """
        Convert a single RGB + metric depth frame into a clean Open3D PointCloud.
        When object_mask is provided, strictly isolates the reconstructed 3D object.
        """
        h, w = depth_m.shape[:2]
        d_use = depth_m.copy()
        if object_mask is not None and object_mask.shape == (h, w):
            safe_mask = cv2.erode(object_mask, np.ones((3, 3), np.uint8))
            if np.count_nonzero(safe_mask) < 30:
                safe_mask = object_mask
            d_use = np.where(safe_mask > 0, d_use, 0.0).astype(np.float32)

        intrinsic = self.make_o3d_intrinsic(w, h, K)
        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)

        o3d_color = o3d.geometry.Image(color_rgb)
        o3d_depth = o3d.geometry.Image((d_use * 1000.0).clip(0, 65535).astype(np.uint16))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d_color,
            o3d_depth,
            depth_scale=1000.0,
            depth_trunc=self.depth_max_m,
            convert_rgb_to_intensity=False,
        )

        extrinsic = (
            T_cam_from_world.astype(np.float64)
            if T_cam_from_world is not None
            else np.eye(4, dtype=np.float64)
        )
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsic, extrinsic)

        if crop_workspace and T_cam_from_world is not None and len(pcd.points) > 0:
            pcd = self._crop_pointcloud_cylinder(pcd)

        if len(pcd.points) > 60:
            pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.8)
        return pcd

    def reconstruct_360(
        self,
        colors_bgr: List[np.ndarray],
        depths_m: List[np.ndarray],
        poses_cw: List[np.ndarray],
        K: np.ndarray,
        object_masks: Optional[List[np.ndarray]] = None,
        close_mesh_poisson: bool = False,
        hollow_glass: bool = True,
        *,
        raw_depths_m: Optional[List[np.ndarray]] = None,
        trusted_depth_masks: Optional[List[np.ndarray]] = None,
        dist_coeffs: Optional[np.ndarray] = None,
    ) -> ReconstructionOutput:
        """Fuse object silhouettes, or integrate depth when explicitly requested.

        Multi-view reconstruction does not infer hollow interiors from the
        legacy hollow_glass argument.
        """
        if not colors_bgr or len(colors_bgr) != len(depths_m) or len(colors_bgr) != len(poses_cw):
            raise ValueError("Danh sách colors, depths và poses phải cùng độ dài và khác rỗng.")

        if self.use_visual_hull and object_masks is not None:
            mesh, diagnostics = fuse_silhouettes(
                [image.shape[:2] for image in colors_bgr], poses_cw, K, object_masks,
                self.voxel_length_m, self.roi_radius_m, self.roi_z_max_m,
                self.visual_hull_min_views_ratio, self.smooth_iterations,
                raw_depths_m, trusted_depth_masks, dist_coeffs,
            )
            pcd = mesh.sample_points_uniformly(
                number_of_points=min(36000, max(14000, len(mesh.vertices) * 2)),
                use_triangle_normal=True,
            )
            return ReconstructionOutput(
                mesh, pcd, len(diagnostics["used_indices"]),
                len(mesh.vertices), len(mesh.triangles), diagnostics,
            )

        h, w = depths_m[0].shape[:2]
        intrinsic = self.make_o3d_intrinsic(w, h, K)

        vol_length = max(2.35 * self.roi_radius_m, self.roi_z_max_m + 0.035)
        resolution = int(np.clip(round(vol_length / self.voxel_length_m), 112, 320))
        origin = np.array(
            [-0.5 * vol_length, -0.5 * vol_length, -0.015], dtype=np.float64
        )
        volume = o3d.pipelines.integration.UniformTSDFVolume(
            length=float(vol_length),
            resolution=resolution,
            sdf_trunc=self.sdf_trunc_m,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
            origin=origin,
        )

        integrated_count = 0

        for color_bgr, d_proc, T_cw in zip(colors_bgr, depths_m, poses_cw):
            color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
            o3d_color = o3d.geometry.Image(color_rgb)
            o3d_depth = o3d.geometry.Image(
                np.clip(d_proc * 1000.0, 0.0, 65535.0).astype(np.uint16)
            )
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d_color,
                o3d_depth,
                depth_scale=1000.0,
                depth_trunc=self.depth_max_m,
                convert_rgb_to_intensity=False,
            )
            volume.integrate(rgbd, intrinsic, T_cw.astype(np.float64))
            integrated_count += 1

        mesh = volume.extract_triangle_mesh()
        pcd = volume.extract_point_cloud()

        mesh = self._crop_mesh_cylinder(mesh)
        pcd = self._crop_pointcloud_cylinder(pcd)

        if len(mesh.triangles) > 0:
            mesh = self._clean_and_smooth_mesh(mesh, close_mesh_poisson=close_mesh_poisson)

        mesh.compute_vertex_normals()
        if len(pcd.points) > 50:
            pcd.estimate_normals()

        return ReconstructionOutput(
            mesh=mesh,
            point_cloud=pcd,
            num_integrated_views=integrated_count,
            num_vertices=len(mesh.vertices),
            num_triangles=len(mesh.triangles),
            diagnostics={"method": "depth_only_tsdf", "used_indices": list(range(integrated_count))},
        )

    def _crop_pointcloud_cylinder(self, pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
        pts = np.asarray(pcd.points)
        if len(pts) == 0:
            return pcd
        r2 = pts[:, 0] ** 2 + pts[:, 1] ** 2
        keep = (
            (r2 <= self.roi_radius_m**2)
            & (pts[:, 2] >= self.roi_z_min_m)
            & (pts[:, 2] <= self.roi_z_max_m)
        )
        return pcd.select_by_index(np.where(keep)[0])

    def _crop_mesh_cylinder(self, mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
        verts = np.asarray(mesh.vertices)
        if len(verts) == 0:
            return mesh
        r2 = verts[:, 0] ** 2 + verts[:, 1] ** 2
        outside = (
            (r2 > self.roi_radius_m**2)
            | (verts[:, 2] < self.roi_z_min_m)
            | (verts[:, 2] > self.roi_z_max_m)
        )
        out_mesh = o3d.geometry.TriangleMesh(mesh)
        out_mesh.remove_vertices_by_mask(outside)
        return out_mesh

    def _clean_and_smooth_mesh(
        self, mesh: o3d.geometry.TriangleMesh, close_mesh_poisson: bool = False
    ) -> o3d.geometry.TriangleMesh:
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_duplicated_vertices()
        mesh.remove_non_manifold_edges()

        tri_clusters, cluster_n_tris, _ = mesh.cluster_connected_triangles()
        tri_clusters = np.asarray(tri_clusters)
        cluster_n_tris = np.asarray(cluster_n_tris)

        if len(cluster_n_tris) > 0:
            largest_n = int(np.max(cluster_n_tris))
            remove_tris = cluster_n_tris[tri_clusters] < max(30, int(0.12 * largest_n))
            mesh.remove_triangles_by_mask(remove_tris)
            mesh.remove_unreferenced_vertices()

        if self.smooth_iterations > 0 and len(mesh.triangles) > 0:
            mesh = mesh.filter_smooth_taubin(number_of_iterations=self.smooth_iterations)

        if close_mesh_poisson and len(mesh.vertices) > 200:
            mesh.compute_vertex_normals()
            pcd_dense = mesh.sample_points_uniformly(number_of_points=min(45000, len(mesh.vertices) * 3))
            poisson_mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                pcd_dense, depth=8
            )
            densities = np.asarray(densities)
            poisson_mesh.remove_vertices_by_mask(densities < np.quantile(densities, 0.04))
            poisson_mesh = self._crop_mesh_cylinder(poisson_mesh)
            return poisson_mesh

        return mesh


def build_asymmetric_surface_mesh_from_single_view(
    color_bgr: np.ndarray,
    depth_restored_m: np.ndarray,
    transparent_mask: np.ndarray,
    K: np.ndarray,
    T_cam_from_world: np.ndarray,
    max_radius_m: float = 0.095,
    max_height_m: float = 0.260,
    midplane_depth_m: Optional[np.ndarray] = None,
) -> Tuple[o3d.geometry.TriangleMesh, float, float]:
    """
    Reconstruct a smooth, sawtooth-free, watertight NON-SYMMETRIC 3D object mesh from a
    single view's SAM 2 silhouette + Front-Surface Restored Metric Depth via a 3D Mid-Plane
    Signed Distance Field + Marching Cubes (immune to pixel-grid stair-stepping even at 45° tilt!).
    """
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes

    h, w = transparent_mask.shape[:2]
    if np.count_nonzero(transparent_mask) < 60:
        return o3d.geometry.TriangleMesh(), 0.0, 0.0

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    f_mean = 0.5 * (fx + fy)

    T_aligned = align_pose_to_silhouette_axis(
        transparent_mask, K, T_cam_from_world, recenter_base=True
    )
    R_cw = T_aligned[:3, :3].astype(np.float64)
    t_cw = T_aligned[:3, 3].astype(np.float64)
    T_wc = np.linalg.inv(T_aligned)

    from src.depth_restore import TransparentDepthRestorer

    z_env_clean, z_mid_clean = TransparentDepthRestorer.compute_generalized_front_envelope(
        transparent_mask, K, T_aligned, roi_radius_m=max_radius_m, roi_z_max_m=max_height_m
    )
    if z_mid_clean is None:
        return o3d.geometry.TriangleMesh(), 0.0, 0.0

    # 1. Sub-pixel 2D Signed Distance Field phi_2d(u, v) in meters & smooth half-thickness map h(u, v)
    m_blur = cv2.GaussianBlur(transparent_mask, (5, 5), 1.0)
    m_bin = np.where(m_blur >= 120, 255, 0).astype(np.uint8)
    dist_in = cv2.distanceTransform(m_bin, cv2.DIST_L2, 5)
    dist_out = cv2.distanceTransform(255 - m_bin, cv2.DIST_L2, 5)
    z_dist = float(np.clip(np.linalg.norm(t_cw), 0.18, 2.20))
    phi_2d = ((dist_in - dist_out) * (z_dist / max(f_mean, 1.0))).astype(np.float32)

    z_front_clamp = depth_restored_m.astype(np.float32)
    if z_env_clean is not None:
        z_front_clamp = np.where(
            m_bin > 0,
            np.clip(z_front_clamp, np.maximum(0.14, z_env_clean - 0.008), z_mid_clean),
            z_mid_clean,
        )
    half_thick_2d = np.where(
        (m_bin > 0) & (z_mid_clean > 0.14),
        np.clip(z_mid_clean - z_front_clamp, 0.0015, 1.05 * max_radius_m),
        0.0,
    ).astype(np.float32)
    # Dilate & smooth half_thick_2d slightly into exterior so bilinear lookups near rim never starve
    half_thick_dil = cv2.dilate(half_thick_2d, np.ones((5, 5), np.uint8))
    half_thick_2d = cv2.GaussianBlur(
        np.where(m_bin > 0, half_thick_2d, half_thick_dil), (7, 7), 1.4
    )

    # 2. Construct 3D voxel grid & project orthogonally onto mid-plane before camera projection!
    #    Projecting X_mid = X - s_mid * n_mid_w onto the image eliminates 100% of perspective fan-out!
    cam_w = T_wc[:3, 3].copy()
    n_mid_w = np.array([cam_w[0], cam_w[1], 0.0], dtype=np.float64)
    nm_len = float(np.linalg.norm(n_mid_w))
    if nm_len < 1e-5:
        n_mid_w = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    else:
        n_mid_w /= nm_len

    r_bound = float(np.clip(max_radius_m * 1.25, 0.040, 0.190))
    z_bound = float(np.clip(max_height_m * 1.12, 0.060, 0.360))
    vx = float(max(0.0016, (2.0 * r_bound) / 108.0, z_bound / 152.0))

    xs = np.arange(-r_bound, r_bound + 0.5 * vx, vx, dtype=np.float32)
    ys = np.arange(-r_bound, r_bound + 0.5 * vx, vx, dtype=np.float32)
    zs = np.arange(-2.0 * vx, z_bound + 2.0 * vx, vx, dtype=np.float32)
    nx, ny, nz = len(xs), len(ys), len(zs)
    Xg, Yg, Zg = np.meshgrid(xs, ys, zs, indexing="ij")
    n_xy = nx * ny

    # Orthogonal signed distance to vertical mid-plane
    s_mid = Xg * float(n_mid_w[0]) + Yg * float(n_mid_w[1])
    X_on_mid = Xg - s_mid * float(n_mid_w[0])
    Y_on_mid = Yg - s_mid * float(n_mid_w[1])
    pts_mid_flat = np.stack([X_on_mid.ravel(), Y_on_mid.ravel(), Zg.ravel()], axis=1)

    pc_mid = pts_mid_flat @ R_cw.astype(np.float32).T + t_cw.astype(np.float32)
    inv_z = 1.0 / np.maximum(pc_mid[:, 2], 0.08)
    u_map = (fx * pc_mid[:, 0] * inv_z + cx).reshape(n_xy, nz).astype(np.float32)
    v_map = (fy * pc_mid[:, 1] * inv_z + cy).reshape(n_xy, nz).astype(np.float32)

    phi_sil = cv2.remap(
        phi_2d, u_map, v_map, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-0.05
    ).reshape(nx, ny, nz)
    h_thick = cv2.remap(
        half_thick_2d, u_map, v_map, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    ).reshape(nx, ny, nz)

    # Ellipsoidal smooth join between silhouette SDF & front/back thickness SDF (zero sharp crease!)
    phi_thick = h_thick - np.abs(s_mid)
    phi_3d = np.minimum(phi_sil, phi_thick)
    phi_3d = gaussian_filter(phi_3d, sigma=0.95)

    occ_z = np.where(np.any(phi_3d > 0.0, axis=(0, 1)))[0]
    if len(occ_z) < 5:
        return o3d.geometry.TriangleMesh(), 0.0, 0.0

    # Extrapolate base contact cleanly to Z=0 and clip flat bottom
    iz_b0 = int(occ_z[0])
    iz_b_src = min(iz_b0 + max(2, int(round(0.007 / vx))), nz - 2)
    iz_zero = int(np.clip(np.searchsorted(zs, 0.0), 1, iz_b_src))
    for kz in range(iz_zero, iz_b_src):
        phi_3d[:, :, kz] = np.maximum(phi_3d[:, :, kz], phi_3d[:, :, iz_b_src])
    phi_3d = np.minimum(phi_3d, Zg)

    if float(phi_3d.max()) <= 0.0 or float(phi_3d.min()) >= 0.0:
        return o3d.geometry.TriangleMesh(), 0.0, 0.0

    verts_idx, faces, _, _ = marching_cubes(phi_3d, level=0.0, spacing=(vx, vx, vx))
    if len(verts_idx) < 40 or len(faces) < 40:
        return o3d.geometry.TriangleMesh(), 0.0, 0.0

    verts_arr = verts_idx.astype(np.float64) + np.array(
        [float(xs[0]), float(ys[0]), float(zs[0])], dtype=np.float64
    )
    verts_arr[:, 2] -= float(np.min(verts_arr[:, 2]))

    # Sample RGB colors cleanly using the mid-plane projection of each vertex
    s_v = verts_arr[:, 0] * n_mid_w[0] + verts_arr[:, 1] * n_mid_w[1]
    v_mid_w = verts_arr.copy()
    v_mid_w[:, 0] -= s_v * n_mid_w[0]
    v_mid_w[:, 1] -= s_v * n_mid_w[1]
    pc_v = v_mid_w @ R_cw.T + t_cw
    uv_u = np.clip(np.round(fx * pc_v[:, 0] / np.maximum(pc_v[:, 2], 0.1) + cx).astype(np.int32), 0, w - 1)
    uv_v = np.clip(np.round(fy * pc_v[:, 1] / np.maximum(pc_v[:, 2], 0.1) + cy).astype(np.int32), 0, h - 1)
    rgb_img = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    v_cols = rgb_img[uv_v, uv_u]

    xy_mid = np.median(verts_arr[:, :2], axis=0)
    verts_arr[:, 0] -= xy_mid[0]
    verts_arr[:, 1] -= xy_mid[1]

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts_arr)
    mesh.triangles = o3d.utility.Vector3iVector(faces.astype(np.int32))
    mesh.vertex_colors = o3d.utility.Vector3dVector(v_cols)
    mesh.compute_vertex_normals()
    v_check = np.asarray(mesh.vertices)
    n_check = np.asarray(mesh.vertex_normals)
    c_3d = np.mean(v_check, axis=0)
    if float(np.mean(np.sum((v_check - c_3d) * n_check, axis=1))) < 0.0:
        mesh.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.triangles)[:, [0, 2, 1]])

    mesh = mesh.filter_smooth_taubin(number_of_iterations=8)
    mesh.compute_vertex_normals()

    v_smooth = np.asarray(mesh.vertices)
    height_cm = float(np.percentile(v_smooth[:, 2], 99.5) * 100.0)
    span_x = float(np.percentile(v_smooth[:, 0], 98.5) - np.percentile(v_smooth[:, 0], 1.5))
    span_y = float(np.percentile(v_smooth[:, 1], 98.5) - np.percentile(v_smooth[:, 1], 1.5))
    diam_cm = 0.5 * (span_x + span_y) * 100.0
    return mesh, height_cm, diam_cm


def build_3d_revolution_mesh_from_single_view(
    color_bgr: np.ndarray,
    transparent_mask: np.ndarray,
    K: np.ndarray,
    T_cam_from_world: np.ndarray,
    max_radius_m: float = 0.075,
    max_height_m: float = 0.230,
    hollow_glass: bool = True,
) -> Tuple[o3d.geometry.TriangleMesh, float, float]:
    """
    Roll-Invariant & Perspective-De-Pinched 3D Surface of Revolution:
      1. Self-aligns the 3D rotation axis with the segmented object's 2D symmetry axis so
         camera roll (e.g. 15° hand tilt) never warps or clips cross-sections.
      2. Slices strictly perpendicular to the projected 2D object axis using dominant
         contiguous chords (immune to stray specks).
      3. Compensates exact perspective ellipse projection of circular top/bottom rims under
         camera elevation angle alpha (fixing inward 'tulip/bottle-neck' pinching on open cups
         and +2.5cm height inflation, while preserving genuine bottle necks & caps!).
    """
    h, w = transparent_mask.shape[:2]
    if np.count_nonzero(transparent_mask) < 60:
        return o3d.geometry.TriangleMesh(), 0.0, 0.0

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    T_aligned = align_pose_to_silhouette_axis(
        transparent_mask, K, T_cam_from_world, recenter_base=True
    )
    R_cw = T_aligned[:3, :3].astype(np.float64)
    t_cw = T_aligned[:3, 3].astype(np.float64)

    # Project 3D object axis [0, 0, z] into 2D image coordinates
    p0_c = t_cw
    p1_c = (R_cw @ np.array([0.0, 0.0, 0.12])) + t_cw
    if p0_c[2] <= 0.10 or p1_c[2] <= 0.10:
        return o3d.geometry.TriangleMesh(), 0.0, 0.0

    u0 = fx * p0_c[0] / p0_c[2] + cx
    v0 = fy * p0_c[1] / p0_c[2] + cy
    u1 = fx * p1_c[0] / p1_c[2] + cx
    v1 = fy * p1_c[1] / p1_c[2] + cy

    ax_2d = np.array([u1 - u0, v1 - v0], dtype=np.float64)
    ax_len = float(np.linalg.norm(ax_2d))
    if ax_len < 1.5:
        est = estimate_silhouette_2d_axis(transparent_mask)
        ax_2d = est[1] if est is not None else np.array([0.0, -1.0], dtype=np.float64)
    else:
        ax_2d /= ax_len

    n_perp = np.array([-ax_2d[1], ax_2d[0]], dtype=np.float64)
    f_perp = float(math.hypot(fx * n_perp[0], fy * n_perp[1]))

    # Camera elevation angle alpha relative to horizontal cross-section plane
    z_up_c = R_cw[:, 2] / max(np.linalg.norm(R_cw[:, 2]), 1e-8)
    v_to_cam = -p0_c / max(np.linalg.norm(p0_c), 1e-8)
    sin_alpha = float(np.clip(abs(np.dot(v_to_cam, z_up_c)), 0.0, 0.92))
    tan_alpha = sin_alpha / max(math.sqrt(1.0 - sin_alpha * sin_alpha), 0.28)

    # Transform all silhouette pixels into (s_along, d_perp) around projected base origin (u0, v0)
    ys_m, xs_m = np.where(transparent_mask > 0)
    du = xs_m.astype(np.float64) - u0
    dv = ys_m.astype(np.float64) - v0
    s_pts = du * ax_2d[0] + dv * ax_2d[1]
    d_pts = du * n_perp[0] + dv * n_perp[1]

    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    cols_pts = color_rgb[ys_m, xs_m]

    # Sample dense heights (starting slightly negative to capture front-base ellipse lip)
    n_samples = 128
    zs = np.linspace(-0.030, max_height_m * 1.18, n_samples)
    axis_w = np.stack([np.zeros_like(zs), np.zeros_like(zs), zs], axis=1)
    axis_c = (axis_w @ R_cw.T) + t_cw

    u_ax = fx * axis_c[:, 0] / np.maximum(axis_c[:, 2], 0.10) + cx
    v_ax = fy * axis_c[:, 1] / np.maximum(axis_c[:, 2], 0.10) + cy
    s_ax = (u_ax - u0) * ax_2d[0] + (v_ax - v0) * ax_2d[1]

    ds_step = max(abs(float(np.median(np.diff(s_ax)))), 1.0)
    half_band_px = max(1.35, 0.75 * ds_step)

    radii = np.zeros(n_samples, dtype=np.float64)
    row_rgb = np.zeros((n_samples, 3), dtype=np.float64)

    for k in range(n_samples):
        if axis_c[k, 2] <= 0.10:
            continue
        in_band = np.abs(s_pts - s_ax[k]) <= half_band_px
        if np.count_nonzero(in_band) < 4:
            continue

        d_slice = np.sort(d_pts[in_band])
        # Keep dominant contiguous chord (rejects any isolated speck > 4px away!)
        gaps = np.where(np.diff(d_slice) > 4.5)[0]
        if len(gaps) > 0:
            splits = np.split(d_slice, gaps + 1)
            d_chord = max(splits, key=len)
        else:
            d_chord = d_slice

        if len(d_chord) < 3:
            continue

        span_px = float(np.percentile(d_chord, 97.5) - np.percentile(d_chord, 2.5)) + 1.0
        tan_beta = 0.5 * span_px / max(f_perp, 1.0)
        sin_beta = tan_beta / math.sqrt(1.0 + tan_beta * tan_beta)
        radii[k] = float(np.clip(float(axis_c[k, 2]) * sin_beta, 0.0, max_radius_m * 1.15))
        row_rgb[k] = np.median(cols_pts[in_band], axis=0)

    valid_idx = np.where(radii >= 0.008)[0]
    if len(valid_idx) < 8:
        return o3d.geometry.TriangleMesh(), 0.0, 0.0

    k0, k1 = int(valid_idx[0]), int(valid_idx[-1])
    zs_raw = zs[k0 : k1 + 1].copy()
    rs_raw = radii[k0 : k1 + 1].copy()
    cols_raw = row_rgb[k0 : k1 + 1].copy()
    dz = float(zs_raw[1] - zs_raw[0]) if len(zs_raw) > 1 else 0.002

    # Fill any internal 1-slice zero gap via linear interpolation
    good = rs_raw >= 0.006
    if np.any(~good) and np.count_nonzero(good) >= 4:
        idx_all = np.arange(len(rs_raw))
        rs_raw = np.interp(idx_all, idx_all[good], rs_raw[good])
        for c_ch in range(3):
            cols_raw[:, c_ch] = np.interp(idx_all, idx_all[good], cols_raw[good, c_ch])

    n_raw = len(zs_raw)
    raw_span_m = float(zs_raw[-1] - zs_raw[0])

    # --- Perspective Ellipse De-Pinching at Bottom & Top ---
    # 1. Bottom base ellipse trim: front lip of circular base projects R_bot * tan(alpha) below center
    b_lo = max(1, int(0.14 * n_raw))
    b_hi = max(b_lo + 2, int(0.36 * n_raw))
    r_lower = float(np.percentile(rs_raw[b_lo:b_hi], 60))
    dz_bot_trim = float(np.clip(0.88 * r_lower * tan_alpha, 0.0, 0.16 * raw_span_m))
    k_bot_trim = int(np.clip(round(dz_bot_trim / max(dz, 1e-5)), 0, max(0, n_raw // 6)))

    # 2. Top rim ellipse trim: distinguish open glass cup from narrow-neck bottle!
    t_lo = max(k_bot_trim + 2, int(0.45 * n_raw))
    t_hi = max(t_lo + 2, int(0.76 * n_raw))
    r_body_upper = float(np.percentile(rs_raw[t_lo:t_hi], 75))
    dz_top_cup = float(np.clip(0.92 * r_body_upper * tan_alpha, 0.002, 0.22 * raw_span_m))
    k_cup_cap = int(np.clip(round(dz_top_cup / max(dz, 1e-5)), 1, max(1, n_raw // 4)))

    # Probe width well below the top ellipse arc to see if object has a genuine narrow bottle neck
    k_neck_probe = max(k_bot_trim + 3, n_raw - 1 - int(round(1.65 * k_cup_cap)))
    r_probe = float(np.median(rs_raw[max(0, k_neck_probe - 1) : min(n_raw, k_neck_probe + 2)]))
    has_bottle_neck = r_probe < 0.68 * r_body_upper

    if has_bottle_neck:
        # Bottle: only trim the tiny cap-top perspective ellipse (~3-5mm) & force closed cap!
        r_cap_est = max(float(np.percentile(rs_raw[max(0, n_raw - 8) :], 75)), 0.010)
        dz_cap_trim = float(np.clip(0.80 * r_cap_est * tan_alpha, 0.0, 0.008))
        k_top_trim = int(np.clip(round(dz_cap_trim / max(dz, 1e-5)), 0, max(0, n_raw // 10)))
        effective_hollow = False
    else:
        # Open cup / tumbler / jar: trim the top ellipse cap so the circular rim opens crisply!
        k_top_trim = k_cup_cap
        effective_hollow = hollow_glass

    end_idx = max(k_bot_trim + 8, n_raw - k_top_trim)
    zs_obj = zs_raw[k_bot_trim:end_idx].copy()
    rs_obj = rs_raw[k_bot_trim:end_idx].copy()
    cols_obj = cols_raw[k_bot_trim:end_idx].copy()
    zs_obj -= zs_obj[0]

    # Stabilize first 2 base slices & last 2 rim slices against edge rounding
    if len(rs_obj) >= 10:
        rs_obj[:2] = np.maximum(rs_obj[:2], 0.96 * rs_obj[2])
        if not has_bottle_neck:
            # Linear extrapolation of upper cup wall slope across top 3 slices for crisp glass lip
            slope_top = (rs_obj[-3] - rs_obj[-7]) / 4.0
            rs_obj[-2] = np.clip(rs_obj[-3] + slope_top, 0.85 * rs_obj[-3], 1.12 * rs_obj[-3])
            rs_obj[-1] = np.clip(rs_obj[-3] + 2.0 * slope_top, 0.85 * rs_obj[-3], 1.15 * rs_obj[-3])

    # Median + Savitzky/Gaussian-like smoothing along height for silky lathe profile
    if len(rs_obj) >= 9:
        # 3-tap median filter kills any 1-slice outlier notch
        r_med3 = np.median(
            np.vstack([np.pad(rs_obj, (1, 1), mode="edge")[i : i + len(rs_obj)] for i in range(3)]),
            axis=0,
        )
        kernel = np.array([0.12, 0.24, 0.28, 0.24, 0.12], dtype=np.float64)
        rs_obj = np.convolve(np.pad(r_med3, 2, mode="edge"), kernel, mode="valid")

    height_cm = float(zs_obj[-1] * 100.0)
    diam_cm = float(2.0 * np.percentile(rs_obj, 70) * 100.0)

    n_theta = 84
    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    n_z = len(zs_obj)

    verts = []
    v_colors = []
    tris = []

    for iz in range(n_z):
        r = rs_obj[iz]
        z = zs_obj[iz]
        c = cols_obj[iz]
        for ct, st in zip(cos_t, sin_t):
            verts.append([r * ct, r * st, z])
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

    bot_center_idx = len(verts)
    verts.append([0.0, 0.0, 0.0])
    v_colors.append(cols_obj[0])
    for it in range(n_theta):
        it_next = (it + 1) % n_theta
        tris.append([bot_center_idx, it_next, it])

    if effective_hollow and rs_obj[-1] > 0.018:
        wall_t = 0.0030
        inner_offset = len(verts)
        z_floor = min(0.009, 0.10 * zs_obj[-1])
        for iz in range(n_z):
            r_in = max(rs_obj[iz] - wall_t, 0.004)
            z_in = max(zs_obj[iz], z_floor)
            c = np.clip(cols_obj[iz] * 0.93 + 0.07, 0.0, 1.0)
            for ct, st in zip(cos_t, sin_t):
                verts.append([r_in * ct, r_in * st, z_in])
                v_colors.append(c)

        outer_top_base = (n_z - 1) * n_theta
        inner_top_base = inner_offset + (n_z - 1) * n_theta
        for it in range(n_theta):
            it_next = (it + 1) % n_theta
            tris.append([outer_top_base + it, outer_top_base + it_next, inner_top_base + it_next])
            tris.append([outer_top_base + it, inner_top_base + it_next, inner_top_base + it])

        for iz in range(n_z - 1):
            for it in range(n_theta):
                it_next = (it + 1) % n_theta
                v00 = inner_offset + iz * n_theta + it
                v01 = inner_offset + iz * n_theta + it_next
                v10 = inner_offset + (iz + 1) * n_theta + it
                v11 = inner_offset + (iz + 1) * n_theta + it_next
                tris.append([v00, v11, v01])
                tris.append([v00, v10, v11])

        in_bot_center = len(verts)
        verts.append([0.0, 0.0, z_floor])
        v_colors.append(cols_obj[0])
        for it in range(n_theta):
            it_next = (it + 1) % n_theta
            tris.append([in_bot_center, inner_offset + it, inner_offset + it_next])
    else:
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
    # Light 3-iteration Taubin polish keeps sharp flat base & rim lip without rounding corners!
    mesh = mesh.filter_smooth_taubin(number_of_iterations=3)
    mesh.compute_vertex_normals()
    return mesh, height_cm, diam_cm
