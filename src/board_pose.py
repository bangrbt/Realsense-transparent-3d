"""ArUco Ring Board generation, 6-DoF camera pose estimation, and 3D workspace projection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


ARUCO_DICT_MAP = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
}


@dataclass
class PoseEstimate:
    success: bool
    T_cam_from_world: np.ndarray      # (4, 4) float64 SE(3): p_cam = T_cw @ p_world
    T_world_from_cam: np.ndarray      # (4, 4) float64 SE(3): camera pose in world frame
    rvec: np.ndarray                  # (3, 1)
    tvec: np.ndarray                  # (3, 1)
    num_markers: int
    num_inliers: int
    reproj_error_px: float
    camera_distance_m: float          # Distance from camera center to board origin (0,0,0)
    azimuth_deg: float                # Viewing angle around +Z_world in [-180, 180]
    elevation_deg: float              # Elevation angle above table plane in [0, 90]


class ArucoRingBoard:
    """
    Perimeter ArUco board with a clean central object placement zone.

    World Coordinate Frame:
      - Origin (0, 0, 0) at exact center of the board.
      - +X_world: Right across the printed A4 page.
      - +Y_world: Up toward the top of the printed A4 page.
      - +Z_world: Up out of the table surface (right-handed SO(3)).
    """

    def __init__(
        self,
        dict_name: str = "DICT_4X4_50",
        grid_x: int = 5,
        grid_y: int = 7,
        marker_length_m: float = 0.028,
        marker_sep_m: float = 0.008,
        inner_empty_cols: Tuple[int, ...] = (1, 2, 3),
        inner_empty_rows: Tuple[int, ...] = (2, 3, 4),
        roi_radius_m: float = 0.075,
        roi_z_min_m: float = 0.002,
        roi_z_max_m: float = 0.240,
        min_markers_for_pose: int = 4,
    ) -> None:
        if dict_name not in ARUCO_DICT_MAP:
            raise ValueError(f"Unsupported ArUco dictionary: {dict_name}")

        self.dict_name = dict_name
        self.dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_MAP[dict_name])
        self.grid_x = grid_x
        self.grid_y = grid_y
        self.marker_length_m = float(marker_length_m)
        self.marker_sep_m = float(marker_sep_m)
        self.inner_empty_cols = set(inner_empty_cols)
        self.inner_empty_rows = set(inner_empty_rows)
        self.roi_radius_m = float(roi_radius_m)
        self.roi_z_min_m = float(roi_z_min_m)
        self.roi_z_max_m = float(roi_z_max_m)
        self.min_markers_for_pose = int(min_markers_for_pose)

        self.total_width_m = grid_x * marker_length_m + (grid_x - 1) * marker_sep_m
        self.total_height_m = grid_y * marker_length_m + (grid_y - 1) * marker_sep_m

        # Build marker 3D corner map: id -> (4, 3) float32 [TL, TR, BR, BL]
        self.marker_corners_3d: Dict[int, np.ndarray] = {}
        obj_points_list: List[np.ndarray] = []
        ids_list: List[int] = []

        pitch = self.marker_length_m + self.marker_sep_m
        half = 0.5 * self.marker_length_m
        marker_id = 0

        for row in range(self.grid_y):
            for col in range(self.grid_x):
                if col in self.inner_empty_cols and row in self.inner_empty_rows:
                    continue
                # Center of (col, row) in world coordinates (row=0 is top of sheet -> +Y)
                xc = -0.5 * self.total_width_m + half + col * pitch
                yc = +0.5 * self.total_height_m - half - row * pitch

                corners = np.array(
                    [
                        [xc - half, yc + half, 0.0],  # Corner 0: Top-Left
                        [xc + half, yc + half, 0.0],  # Corner 1: Top-Right
                        [xc + half, yc - half, 0.0],  # Corner 2: Bottom-Right
                        [xc - half, yc - half, 0.0],  # Corner 3: Bottom-Left
                    ],
                    dtype=np.float32,
                )
                self.marker_corners_3d[marker_id] = corners
                obj_points_list.append(corners)
                ids_list.append(marker_id)
                marker_id += 1

        self.board = cv2.aruco.Board(
            obj_points_list,
            self.dictionary,
            np.array(ids_list, dtype=np.int32),
        )

        detector_params = cv2.aruco.DetectorParameters()
        detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, detector_params)

    @classmethod
    def from_config(cls, cfg: Dict) -> "ArucoRingBoard":
        b = cfg.get("board", cfg)
        return cls(
            dict_name=b.get("dict_name", "DICT_4X4_50"),
            grid_x=b.get("grid_x", 5),
            grid_y=b.get("grid_y", 7),
            marker_length_m=b.get("marker_length_m", 0.028),
            marker_sep_m=b.get("marker_sep_m", 0.008),
            inner_empty_cols=tuple(b.get("inner_empty_cols", [1, 2, 3])),
            inner_empty_rows=tuple(b.get("inner_empty_rows", [2, 3, 4])),
            roi_radius_m=b.get("roi_radius_m", 0.075),
            roi_z_min_m=b.get("roi_z_min_m", 0.002),
            roi_z_max_m=b.get("roi_z_max_m", 0.240),
            min_markers_for_pose=b.get("min_markers_for_pose", 4),
        )

    def render_a4_sheet(self, dpi: int = 300) -> np.ndarray:
        """Render printable A4 portrait image (210mm x 297mm) at exact physical scale."""
        px_per_m = dpi / 0.0254
        a4_w_px = int(round(0.210 * px_per_m))
        a4_h_px = int(round(0.297 * px_per_m))
        canvas = np.full((a4_h_px, a4_w_px, 3), 255, dtype=np.uint8)

        cx_px = a4_w_px // 2
        cy_px = a4_h_px // 2
        marker_px = int(round(self.marker_length_m * px_per_m))

        # Draw subtle dark-gray matte placement circle in the center (helps RGB contrast on glass)
        roi_px = int(round(self.roi_radius_m * 0.72 * px_per_m))
        cv2.circle(canvas, (cx_px, cy_px), roi_px, (238, 238, 238), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx_px, cy_px), roi_px, (150, 150, 150), 2, cv2.LINE_AA)
        # Crosshair at exact (0, 0, 0)
        cv2.line(canvas, (cx_px - 20, cy_px), (cx_px + 20, cy_px), (120, 120, 120), 2)
        cv2.line(canvas, (cx_px, cy_px - 20), (cx_px, cy_px + 20), (120, 120, 120), 2)
        cv2.putText(
            canvas,
            "DAT VAT TRONG SUOT O TAM NAY",
            (cx_px - 190, cy_px + 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (130, 130, 130),
            2,
            cv2.LINE_AA,
        )

        # Render each ArUco marker at its exact metric coordinates
        for marker_id, corners_3d in self.marker_corners_3d.items():
            tl_3d = corners_3d[0]  # (xc - half, yc + half, 0)
            x0 = int(round(cx_px + tl_3d[0] * px_per_m))
            y0 = int(round(cy_px - tl_3d[1] * px_per_m))

            marker_img = cv2.aruco.generateImageMarker(self.dictionary, marker_id, marker_px)
            marker_bgr = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)
            canvas[y0 : y0 + marker_px, x0 : x0 + marker_px] = marker_bgr
            cv2.putText(
                canvas,
                f"ID:{marker_id}",
                (x0, y0 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (110, 110, 110),
                1,
                cv2.LINE_AA,
            )

        # Header & 100mm physical scale verification bar at bottom
        cv2.putText(
            canvas,
            f"D455 Transparent 3D Scan Board ({self.dict_name} | Marker={self.marker_length_m*1000:.1f}mm | In 100% Actual Size)",
            (90, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (40, 40, 40),
            2,
            cv2.LINE_AA,
        )

        bar_len_px = int(round(0.100 * px_per_m))  # Exact 100 mm bar
        bx0 = (a4_w_px - bar_len_px) // 2
        by0 = a4_h_px - 110
        cv2.line(canvas, (bx0, by0), (bx0 + bar_len_px, by0), (0, 0, 0), 4)
        cv2.line(canvas, (bx0, by0 - 15), (bx0, by0 + 15), (0, 0, 0), 3)
        cv2.line(
            canvas,
            (bx0 + bar_len_px, by0 - 15),
            (bx0 + bar_len_px, by0 + 15),
            (0, 0, 0),
            3,
        )
        cv2.putText(
            canvas,
            "Kiem tra thuoc: Doan thang nay phai dung bang 100.0 mm (10 cm)",
            (bx0 - 95, by0 + 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (30, 30, 30),
            2,
            cv2.LINE_AA,
        )
        return canvas

    def estimate_pose(
        self,
        color_bgr: np.ndarray,
        K: np.ndarray,
        dist_coeffs: Optional[np.ndarray] = None,
    ) -> Tuple[PoseEstimate, List[np.ndarray], Optional[np.ndarray]]:
        """Detect ArUco markers and solve 6-DoF pose with RANSAC outlier rejection."""
        if dist_coeffs is None:
            dist_coeffs = np.zeros(5, dtype=np.float64)

        gray = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY)
        corners_list, ids, _ = self.detector.detectMarkers(gray)

        empty_pose = PoseEstimate(
            success=False,
            T_cam_from_world=np.eye(4, dtype=np.float64),
            T_world_from_cam=np.eye(4, dtype=np.float64),
            rvec=np.zeros((3, 1), dtype=np.float64),
            tvec=np.zeros((3, 1), dtype=np.float64),
            num_markers=0 if ids is None else len(ids),
            num_inliers=0,
            reproj_error_px=999.0,
            camera_distance_m=0.0,
            azimuth_deg=0.0,
            elevation_deg=0.0,
        )

        if ids is None or len(ids) < self.min_markers_for_pose:
            return empty_pose, corners_list, ids

        obj_pts = []
        img_pts = []
        valid_marker_count = 0
        for marker_corners, marker_id_arr in zip(corners_list, ids):
            mid = int(marker_id_arr[0])
            if mid not in self.marker_corners_3d:
                continue
            obj_pts.append(self.marker_corners_3d[mid])
            img_pts.append(marker_corners.reshape(4, 2))
            valid_marker_count += 1

        if valid_marker_count < self.min_markers_for_pose:
            return empty_pose, corners_list, ids

        obj_pts_np = np.vstack(obj_pts).astype(np.float64)  # (4*M, 3)
        img_pts_np = np.vstack(img_pts).astype(np.float64)  # (4*M, 2)

        # Use RANSAC + IPPE_SQUARE/ITERATIVE so refracted markers seen through glass are rejected
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj_pts_np,
            img_pts_np,
            K,
            dist_coeffs,
            iterationsCount=200,
            reprojectionError=4.0,
            confidence=0.99,
            flags=cv2.SOLVEPNP_SQPNP,
        )
        if not ok or inliers is None or len(inliers) < self.min_markers_for_pose * 3:
            return empty_pose, corners_list, ids

        inlier_idx = inliers.ravel()
        ok, rvec, tvec = cv2.solvePnP(
            obj_pts_np[inlier_idx],
            img_pts_np[inlier_idx],
            K,
            dist_coeffs,
            rvec=rvec,
            tvec=tvec,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return empty_pose, corners_list, ids

        proj_pts, _ = cv2.projectPoints(obj_pts_np[inlier_idx], rvec, tvec, K, dist_coeffs)
        reproj_err = float(
            np.mean(np.linalg.norm(proj_pts.reshape(-1, 2) - img_pts_np[inlier_idx], axis=1))
        )

        R_cw, _ = cv2.Rodrigues(rvec)
        T_cw = np.eye(4, dtype=np.float64)
        T_cw[:3, :3] = R_cw
        T_cw[:3, 3] = tvec.ravel()

        T_wc = np.linalg.inv(T_cw)
        cam_pos_w = T_wc[:3, 3]

        # Reject ambiguous planar flip if camera appears below table (Z_world <= 0.02m)
        if cam_pos_w[2] <= 0.02:
            return empty_pose, corners_list, ids

        dist_m = float(np.linalg.norm(cam_pos_w))
        azimuth_deg = float(np.degrees(np.arctan2(cam_pos_w[1], cam_pos_w[0])))
        horiz_dist = float(np.hypot(cam_pos_w[0], cam_pos_w[1]))
        elevation_deg = float(np.degrees(np.arctan2(cam_pos_w[2], max(horiz_dist, 1e-6))))

        pose = PoseEstimate(
            success=True,
            T_cam_from_world=T_cw,
            T_world_from_cam=T_wc,
            rvec=rvec,
            tvec=tvec,
            num_markers=valid_marker_count,
            num_inliers=int(len(inlier_idx)),
            reproj_error_px=reproj_err,
            camera_distance_m=dist_m,
            azimuth_deg=azimuth_deg,
            elevation_deg=elevation_deg,
        )
        return pose, corners_list, ids

    def compute_table_plane_depth(
        self, height: int, width: int, K: np.ndarray, T_cam_from_world: np.ndarray
    ) -> np.ndarray:
        """
        Compute theoretical camera depth Z_cam (meters) of the Z_world=0 table plane at every pixel.
        Plane normal in camera coords: n_c = R_cw[:, 2], point on plane: t_cw = T_cw[:3, 3].
        Ray direction in normalized camera coords: d_c = [ (u-cx)/fx, (v-cy)/fy, 1 ]^T.
        Intersection scale Z_cam = (n_c . t_cw) / (n_c . d_c).
        """
        R_cw = T_cam_from_world[:3, :3]
        t_cw = T_cam_from_world[:3, 3]
        n_c = R_cw[:, 2]  # World +Z axis expressed in camera coordinates
        num = float(np.dot(n_c, t_cw))

        u = np.arange(width, dtype=np.float32)
        v = np.arange(height, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)

        dx = (uu - float(K[0, 2])) / float(K[0, 0])
        dy = (vv - float(K[1, 2])) / float(K[1, 1])
        denom = n_c[0] * dx + n_c[1] * dy + n_c[2]

        with np.errstate(divide="ignore", invalid="ignore"):
            plane_depth = np.where(np.abs(denom) > 1e-5, num / denom, 0.0)
        plane_depth = np.where((plane_depth > 0.1) & (plane_depth < 3.0), plane_depth, 0.0)
        return plane_depth.astype(np.float32)

    def project_roi_cylinder_mask(
        self, height: int, width: int, K: np.ndarray, T_cam_from_world: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Project the 3D ROI cylinder (x^2 + y^2 <= R^2, z in [z_min, z_max]) into 2D image.
        Returns:
          - roi_mask: (H, W) uint8 binary mask (255 inside projected cylinder convex hull)
          - bottom_ring_px: (N, 2) int32 projected bottom circle points
          - top_ring_px: (N, 2) int32 projected top circle points
        """
        angles = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
        cos_a = np.cos(angles) * self.roi_radius_m
        sin_a = np.sin(angles) * self.roi_radius_m

        bottom_3d = np.stack([cos_a, sin_a, np.full_like(cos_a, self.roi_z_min_m)], axis=1)
        top_3d = np.stack([cos_a, sin_a, np.full_like(cos_a, self.roi_z_max_m)], axis=1)
        all_3d = np.vstack([bottom_3d, top_3d]).astype(np.float64)

        rvec, _ = cv2.Rodrigues(T_cam_from_world[:3, :3])
        tvec = T_cam_from_world[:3, 3].reshape(3, 1)
        pts_2d, _ = cv2.projectPoints(all_3d, rvec, tvec, K, np.zeros(5))
        pts_2d = pts_2d.reshape(-1, 2)

        hull = cv2.convexHull(pts_2d.astype(np.float32)).astype(np.int32)
        roi_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(roi_mask, hull, 255)

        n = len(angles)
        return roi_mask, np.round(pts_2d[:n]).astype(np.int32), np.round(pts_2d[n:]).astype(np.int32)

    def draw_workspace_overlay(
        self,
        vis_bgr: np.ndarray,
        K: np.ndarray,
        pose: PoseEstimate,
        corners_list: List[np.ndarray],
        ids: Optional[np.ndarray],
    ) -> np.ndarray:
        """Draw detected markers, 3D coordinate axes, and 3D ROI scanning cylinder."""
        out = vis_bgr.copy()
        if ids is not None and len(ids) > 0:
            cv2.aruco.drawDetectedMarkers(out, corners_list, ids)

        if not pose.success:
            return out

        cv2.drawFrameAxes(out, K, np.zeros(5), pose.rvec, pose.tvec, 0.06, 2)
        _, bottom_px, top_px = self.project_roi_cylinder_mask(
            out.shape[0], out.shape[1], K, pose.T_cam_from_world
        )
        cv2.polylines(out, [bottom_px], isClosed=True, color=(0, 230, 100), thickness=2, lineType=cv2.LINE_AA)
        cv2.polylines(out, [top_px], isClosed=True, color=(255, 200, 0), thickness=1, lineType=cv2.LINE_AA)
        for i in range(0, len(bottom_px), 6):
            cv2.line(
                out,
                tuple(bottom_px[i]),
                tuple(top_px[i]),
                (100, 220, 180),
                1,
                cv2.LINE_AA,
            )
        return out
