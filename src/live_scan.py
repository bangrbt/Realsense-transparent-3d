"""Object workspaces, background camera tracking and measured view coverage.

All poses map one fixed object coordinate system into the camera. A support
plane alone cannot measure yaw and must never contribute to scan coverage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


@dataclass
class ScanCoverage:
    bins: int = 24
    covered: set[int] = field(default_factory=set)

    def sector(self, azimuth_deg: float) -> int:
        if not np.isfinite(azimuth_deg):
            raise ValueError("Góc nhìn không hợp lệ")
        return int((azimuth_deg % 360.0) / (360.0 / self.bins)) % self.bins

    @property
    def percent(self) -> int:
        # Reserve 100% for all sectors, regardless of rounding.
        return 100 if len(self.covered) == self.bins else int(100 * len(self.covered) / self.bins)


@dataclass
class ObjectWorkspace:
    radius_m: float
    height_m: float
    # Translation of the selected object's base in the board's coordinates.
    T_reference_from_object: np.ndarray

    def closest_depth_m(self, T_cw):
        """Closest optical depth of any part of the workspace, not base distance."""
        return float(T_cw[2, 3] + min(0., T_cw[2, 2] * self.height_m)
                     - self.radius_m * np.linalg.norm(T_cw[2, :2]))

    @classmethod
    def from_rectangle(cls, rect, K, T_cam_from_reference) -> "ObjectWorkspace":
        """Intersect the selected bottom center with the known support plane.

        Rectangle must include the object's top and contact point on the table.
        No depth samples through glass are used to choose the object's origin.
        """
        x, y, w, h = rect
        if w < 12 or h < 12:
            raise ValueError("Kéo khung bao trọn vật, từ đỉnh đến chân chạm bàn.")
        T = np.asarray(T_cam_from_reference, dtype=np.float64)
        normal, origin = T[:3, 2], T[:3, 3]
        ray = np.linalg.solve(K, [x + w / 2, y + h - 1, 1.0])
        denom = float(normal @ ray)
        if abs(denom) < 0.08:
            raise ValueError("Hạ camera nhìn chéo xuống để thấy mặt bàn và chân vật.")
        z = float(normal @ origin) / denom
        if not 0.2 < z < 1.5:
            raise ValueError("Không xác định được chân vật trên mặt bàn ở khoảng cách quét.")
        base_cam = z * ray
        base_ref = np.linalg.inv(T) @ np.r_[base_cam, 1.0]
        offset = np.eye(4)
        offset[:2, 3] = base_ref[:2]
        # Solve the closest approach between the top-center ray and vertical axis.
        top_ray = np.linalg.solve(K, [x + w / 2, y, 1.0])
        solution = np.linalg.lstsq(np.column_stack([top_ray, -normal]), base_cam, rcond=None)[0]
        height = float(solution[1])
        if not 0.025 <= height <= 0.5:
            raise ValueError("Khung chọn chưa rõ đỉnh/chân vật; chọn lại và nhìn chéo xuống bàn.")
        radius = float(0.60 * w * z / K[0, 0])
        return cls(float(np.clip(radius, 0.015, 0.20)), min(0.5, height * 1.12), offset)

    def project(self, shape, K, T_cw):
        h, w = shape
        angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        ring = np.column_stack([self.radius_m * np.cos(angles), self.radius_m * np.sin(angles), np.zeros(48)])
        points = np.vstack([ring, ring + [0, 0, self.height_m]])
        points_cam = points @ T_cw[:3, :3].T + T_cw[:3, 3]
        mask = np.zeros((h, w), np.uint8)
        if np.any(points_cam[:, 2] <= 0.1):
            return mask, False
        pixels = points_cam @ K.T
        pixels = pixels[:, :2] / pixels[:, 2:3]
        fully_visible = bool(np.all((pixels[:, 0] >= 5) & (pixels[:, 0] < w - 5)
                                    & (pixels[:, 1] >= 5) & (pixels[:, 1] < h - 5)))
        hull = cv2.convexHull(np.clip(pixels, -10000, 10000).astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(mask, hull, 255)
        return mask, fully_visible


def pose_angles(T_cw):
    camera_world = np.linalg.inv(T_cw)[:3, 3]
    horizontal = float(np.linalg.norm(camera_world[:2]))
    azimuth = float(np.degrees(np.arctan2(camera_world[1], camera_world[0])))
    elevation = float(np.degrees(np.arctan2(camera_world[2], horizontal)))
    return azimuth, elevation, float(np.linalg.norm(camera_world))


class BackgroundPoseTracker:
    """Experimental metric ORB/PnP tracking of a static, textured background.

    Excludes the selected glass and uses only valid raw background depth. Lost
    tracking keeps the last reference, so returning to it can recover without
    inventing a new coordinate system. This is local odometry, without SLAM loop
    closure; ArUco remains preferable for long scans and rotating objects.
    """

    def __init__(self, K, dist_coeffs=None):
        self.K = np.asarray(K, np.float64)
        self.dist = np.zeros(5) if dist_coeffs is None else np.asarray(dist_coeffs, np.float64)
        self.orb = cv2.ORB_create(nfeatures=1800, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.reference = None
        self.last_pose = None

    def _features(self, color, depth, excluded):
        valid = np.isfinite(depth) & (depth > 0.25) & (depth < 2.5)
        if excluded is not None:
            expanded = cv2.dilate(excluded, np.ones((21, 21), np.uint8))
            valid &= expanded == 0
        # Erosion avoids depth discontinuities at object boundaries.
        mask = cv2.erode(valid.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
        keypoints, descriptors = self.orb.detectAndCompute(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), mask)
        pixels = np.array([k.pt for k in keypoints], np.float64).reshape(-1, 2)
        return pixels, descriptors

    def initialize(self, color, depth, excluded, T_cw):
        pixels, desc = self._features(color, depth, excluded)
        if desc is None or len(pixels) < 35:
            raise ValueError("Nền quá ít đặc trưng. Thêm giấy có họa tiết quanh vật hoặc dùng bảng ArUco.")
        self.reference = (pixels, desc, depth.copy(), np.asarray(T_cw).copy())
        self.last_pose = np.asarray(T_cw).copy()

    def update(self, color, depth, excluded):
        if self.reference is None:
            return None, 0
        pixels, desc = self._features(color, depth, excluded)
        ref_pixels, ref_desc, ref_depth, ref_pose = self.reference
        if desc is None or len(desc) < 20:
            return None, 0
        matches = self.matcher.knnMatch(ref_desc, desc, k=2)
        good = [a for pair in matches if len(pair) == 2 for a, b in [pair] if a.distance < 0.70 * b.distance]
        if len(good) < 25:
            return None, 0
        uv = ref_pixels[[m.queryIdx for m in good]]
        target = pixels[[m.trainIdx for m in good]]
        z = ref_depth[np.rint(uv[:, 1]).astype(int), np.rint(uv[:, 0]).astype(int)]
        rays = cv2.undistortPoints(uv.reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)
        points = np.column_stack([rays * z[:, None], z]).astype(np.float64)
        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                points, target, self.K, self.dist, iterationsCount=150,
                reprojectionError=2.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP,
            )
        except cv2.error:
            return None, 0
        n = 0 if inliers is None else len(inliers)
        if not ok or n < 25 or n / len(good) < 0.45:
            return None, n
        keep = inliers.ravel()
        # Reject correspondences concentrated in a tiny patch or with incompatible depth.
        if np.min(np.ptp(target[keep], axis=0)) < 35:
            return None, n
        try:
            rvec, tvec = cv2.solvePnPRefineLM(points[keep], target[keep], self.K, self.dist, rvec, tvec)
        except cv2.error:
            return None, n
        if not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
            return None, n
        delta = np.eye(4)
        delta[:3, :3] = cv2.Rodrigues(rvec)[0]
        delta[:3, 3] = tvec.ravel()
        predicted = points @ delta[:3, :3].T + delta[:3, 3]
        dst = np.rint(target).astype(int)
        measured = depth[dst[:, 1], dst[:, 0]]
        compatible = np.abs(predicted[keep, 2] - measured[keep]) < 0.035
        if np.mean(compatible) < 0.65:
            return None, n
        pose = delta @ ref_pose
        relative = pose @ np.linalg.inv(self.last_pose)
        rotation = float(np.linalg.norm(cv2.Rodrigues(relative[:3, :3])[0]))
        if np.linalg.norm(relative[:3, 3]) > 0.18 or rotation > np.radians(20):
            return None, n
        self.last_pose = pose
        # Keep a stable keyframe while still maintaining overlap during an orbit.
        if np.linalg.norm(tvec) > 0.035 or np.linalg.norm(rvec) > np.radians(5):
            if len(pixels) >= 60:
                self.reference = (pixels, desc, depth.copy(), pose.copy())
        return pose, n
