"""Regression coverage for visual hull, missing depth and corroborated first returns."""

import unittest

import numpy as np
import open3d as o3d

from src.reconstruct_3d import MultiView3DReconstructor
from src.silhouette_fusion import render_front_depths


def object_pose(angle_deg):
    angle = np.radians(angle_deg)
    center = np.array([.48 * np.cos(angle), .48 * np.sin(angle), .16])
    forward = np.array([0, 0, .05]) - center
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = [right, np.cross(forward, right), forward]
    pose[:3, 3] = -pose[:3, :3] @ center
    return pose


class SilhouetteFusionTests(unittest.TestCase):
    def setUp(self):
        self.shape = (160, 200)
        self.K = np.array([[375., 0., 100.], [0., 375., 80.], [0., 0., 1.]])
        self.poses = [object_pose(angle) for angle in (0, 15, 45, 90, 135, 180, 225, 270, 315)]
        box = o3d.geometry.TriangleMesh.create_box(.060, .040, .100)
        box.translate((-.030, -.020, 0))
        render = [(self.shape, pose) for pose in self.poses]
        self.depths = list(render_front_depths(box, render, self.K))
        self.masks = [(depth > 0).astype(np.uint8) * 255 for depth in self.depths]
        self.colors = [np.zeros((*self.shape, 3), np.uint8)] * len(self.poses)
        self.rec = MultiView3DReconstructor(voxel_length_m=.002, roi_radius_m=.05,
                                          roi_z_max_m=.14, smooth_iterations=3)

    def test_transmitted_returns_do_not_modify_visual_hull(self):
        missing = [np.zeros_like(depth) for depth in self.depths]
        transmitted = [np.where(mask > 0, depth + .080, 0) for mask, depth in zip(self.masks, self.depths)]
        baseline = self.rec.reconstruct_360(self.colors, missing, self.poses, self.K, self.masks)
        result = self.rec.reconstruct_360(
            self.colors, transmitted, self.poses, self.K, self.masks,
            raw_depths_m=transmitted, trusted_depth_masks=self.masks,
        )
        np.testing.assert_array_equal(np.asarray(baseline.mesh.vertices), np.asarray(result.mesh.vertices))
        self.assertEqual(result.diagnostics["voxels_carved_by_depth"], 0)
        self.assertGreater(result.diagnostics["per_view"][0]["raw_behind_hull_pixels"], 100)
        self.assertGreater(result.diagnostics["median_silhouette_iou"], .89)
        size = np.ptp(np.asarray(result.mesh.vertices), axis=0)
        np.testing.assert_allclose(size, [.060, .040, .100], atol=.005)
        self.assertTrue(result.mesh.is_watertight())

    def test_only_independent_consistent_depth_carves(self):
        missing = [np.zeros_like(depth) for depth in self.depths]
        baseline = self.rec.reconstruct_360(self.colors, missing, self.poses, self.K, self.masks)
        render = [(self.shape, pose) for pose in self.poses[:2]]
        first_hits = list(render_front_depths(baseline.mesh, render, self.K))
        trusted = [np.zeros(self.shape, np.uint8) for _ in self.poses]
        for index, front in enumerate(first_hits):
            trusted[index][54:104, 88:113] = 255
            missing[index] = np.where((trusted[index] > 0) & (front > 0), front + .008, 0)
        single = self.rec.reconstruct_360(
            self.colors, missing, self.poses, self.K, self.masks,
            raw_depths_m=missing, trusted_depth_masks=[trusted[0]] + [trusted[-1]] * (len(trusted) - 1),
        )
        self.assertEqual(single.diagnostics["voxels_carved_by_depth"], 0)
        result = self.rec.reconstruct_360(
            self.colors, missing, self.poses, self.K, self.masks,
            raw_depths_m=missing, trusted_depth_masks=trusted,
        )
        self.assertGreater(result.diagnostics["voxels_carved_by_depth"], 0)
        self.assertEqual(result.diagnostics["method"], "visual_hull_with_verified_depth")
        self.assertTrue(result.mesh.is_watertight())

    def test_duplicate_or_missing_masks_cannot_fall_back_to_tsdf(self):
        with self.assertRaisesRegex(ValueError, "góc nhìn khác nhau"):
            self.rec.reconstruct_360(self.colors, self.depths, [self.poses[0]] * len(self.poses),
                                     self.K, self.masks)
        with self.assertRaisesRegex(ValueError, "mặt nạ"):
            self.rec.reconstruct_360(self.colors, self.depths, self.poses,
                                     self.K, [None] * len(self.poses))


if __name__ == "__main__":
    unittest.main()
