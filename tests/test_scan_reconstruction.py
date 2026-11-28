"""Regressions for floor leakage, overwritten raw measurements and orbit drift."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.depth_restore import TransparentDepthRestorer
from src.gui.workers import _prefer_refined_pose
from src.pose_refinement import refine_background_poses
from src.rgbd_features import RGBDFeatureExtractor


class ReconstructionRegressionTests(unittest.TestCase):
    def test_floor_depth_holes_are_not_hard_object_seeds(self):
        h, w = 140, 180
        color = np.full((h, w, 3), 130, np.uint8)
        color[35:115, 75:105] = (200, 45, 30)
        depth = np.ones((h, w), np.float32)
        depth[15:125, 50:130] = 0.0  # sensor dropout in the floor around the object
        depth[35:115, 75:105] = .8
        roi = np.zeros((h, w), np.uint8)
        roi[15:125, 50:130] = 255
        K = np.array([[200., 0, 90], [0, 200., 70], [0, 0, 1]])
        pose = np.diag([1., -1., -1., 1.])
        pose[2, 3] = 1.
        result = RGBDFeatureExtractor().extract(color, depth, roi, np.ones_like(depth),
                                                use_grabcut=True, K=K, T_cam_from_world=pose,
                                                roi_radius_m=.3, roi_z_max_m=.3)
        truth = np.zeros((h, w), bool)
        truth[35:115, 75:105] = True
        mask = result.transparent_mask > 0
        iou = np.count_nonzero(mask & truth) / np.count_nonzero(mask | truth)
        self.assertGreater(iou, .9)
        self.assertLess(np.count_nonzero(mask), .5 * np.count_nonzero(roi))

    def test_restoration_preserves_measured_surface_and_floor_holes(self):
        shape = (100, 100)
        raw = np.full(shape, .7, np.float32)
        raw[5:15, 5:15] = 0
        object_mask = np.zeros(shape, np.uint8)
        object_mask[25:80, 25:80] = 255
        measured = np.zeros(shape, np.uint8)
        measured[45:65, 45:65] = 255
        features = SimpleNamespace(transparent_mask=object_mask, measured_foreground_mask=measured,
                                   reliable_depth_mask=np.full(shape, 255, np.uint8),
                                   refraction_bleed_mask=np.zeros(shape, np.uint8))
        restorer = TransparentDepthRestorer(use_deep_model=False)
        with patch.object(restorer, "_classical_inpaint_depth", return_value=np.full(shape, .5, np.float32)):
            result = restorer.restore(np.full((*shape, 3), 120, np.uint8), raw, features)
        np.testing.assert_array_equal(result.depth_restored_m[measured > 0], raw[measured > 0])
        np.testing.assert_array_equal(result.depth_restored_m[object_mask == 0], raw[object_mask == 0])

    def test_pose_refinement_must_improve_the_same_object_views(self):
        def result(scores):
            return SimpleNamespace(diagnostics={
                "per_view": {i: {"final_silhouette_iou": score} for i, score in enumerate(scores)}
            })

        captured = result([.88, .84, .93, .89, .85])
        self.assertFalse(_prefer_refined_pose(captured, result([.65, .68, .70, .63, .59])))
        self.assertFalse(_prefer_refined_pose(captured, result([.96, .99, .97])))
        self.assertTrue(_prefer_refined_pose(captured, result([.91, .89, .96, .93, .91])))

    def test_rigid_scene_refinement_reduces_known_pose_drift(self):
        rng = np.random.default_rng(1)
        image = cv2.GaussianBlur(rng.integers(0, 256, (240, 320, 3), dtype=np.uint8), (3, 3), 0)
        K = np.array([[240., 0, 160], [0, 240., 120], [0, 0, 1]])
        colors, depths, poses, truth = [], [], [], []
        for i in range(4):
            shift = 5 * i
            colors.append(cv2.warpAffine(image, np.float32([[1, 0, shift], [0, 1, 0]]), (320, 240)))
            depths.append(np.full((240, 320), .8, np.float32))
            target = np.eye(4)
            target[0, 3] = shift * .8 / 240
            truth.append(target)
            corrupted = target.copy()
            corrupted[:3, 3] += [i * .005, i * .003, 0]
            poses.append(corrupted)
        originals = [T.copy() for T in poses]
        result = refine_background_poses(colors, depths, [None] * 4, poses, K)
        self.assertTrue(result.accepted)
        self.assertLess(result.after_mm, result.before_mm)
        before = sum(np.linalg.norm(a[:3, 3] - b[:3, 3]) for a, b in zip(poses, truth))
        after = sum(np.linalg.norm(a[:3, 3] - b[:3, 3]) for a, b in zip(result.poses, truth))
        self.assertLess(after, before * .5)
        for original, pose in zip(originals, poses):
            np.testing.assert_array_equal(original, pose)
        # An untextured scene cannot justify changing the coordinate system.
        blank = [np.full_like(image, 120)] * 4
        fallback = refine_background_poses(blank, depths, [None] * 4, poses, K)
        self.assertFalse(fallback.accepted)


if __name__ == "__main__":
    unittest.main()
