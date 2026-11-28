"""Hardware-free checks for coordinate consistency and honest scan progress."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from src.d455_stream import CameraIntrinsics
from src.live_scan import BackgroundPoseTracker, ObjectWorkspace, ScanCoverage, pose_angles
from src.scan_session import ScanSessionWriter


class LiveScanTests(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[426., 0, 424], [0, 426., 240], [0, 0, 1]])

    def test_coverage_counts_unique_views_and_wraps(self):
        coverage = ScanCoverage()
        for angle in [0, 1, 14, 360, 720]:
            coverage.covered.add(coverage.sector(angle))
        self.assertEqual(len(coverage.covered), 1)
        self.assertEqual(coverage.percent, 4)
        self.assertEqual(coverage.sector(-1), 23)
        coverage.covered.update(range(23))
        self.assertLess(coverage.percent, 100)
        coverage.covered.add(23)
        self.assertEqual(coverage.percent, 100)
        with self.assertRaises(ValueError):
            coverage.sector(float("nan"))

    def test_workspace_rectangle_uses_plane_and_offsets_selected_target(self):
        from scripts.test_synthetic_360 import look_at_extrinsic
        T = look_at_extrinsic(np.array([.0, -.65, .38]), np.array([0., 0., .05]))
        target = np.array([[.04, .015, 0], [.04, .015, .12]])
        camera_points = target @ T[:3, :3].T + T[:3, 3]
        uvw = camera_points @ self.K.T
        uv = uvw[:, :2] / uvw[:, 2:3]
        rect = (uv[0, 0] - 30, uv[1, 1], 60, uv[0, 1] - uv[1, 1] + 1)
        workspace = ObjectWorkspace.from_rectangle(rect, self.K, T)
        np.testing.assert_allclose(workspace.T_reference_from_object[:2, 3], target[0, :2], atol=.002)
        self.assertAlmostEqual(workspace.height_m, .12 * 1.12, delta=.005)
        object_pose = T @ workspace.T_reference_from_object
        mask, visible = workspace.project((480, 848), self.K, object_pose)
        self.assertTrue(visible)
        self.assertGreater(np.count_nonzero(mask), 1000)
        _, _, distance = pose_angles(object_pose)
        self.assertGreater(distance, .6)
        self.assertGreater(workspace.closest_depth_m(object_pose), .1)
        self.assertLess(workspace.closest_depth_m(object_pose), distance)
        # Selection touching the edge must not qualify as fully visible.
        offscreen = object_pose.copy()
        offscreen[0, 3] = -1.0
        _, visible = workspace.project((480, 848), self.K, offscreen)
        self.assertFalse(visible)

    def test_background_tracker_rejects_textureless_and_recovers_after_loss(self):
        K = np.array([[360., 0, 320], [0, 360., 240], [0, 0, 1]])
        depth = np.full((480, 640), .8, np.float32)
        blank = np.full((480, 640, 3), 128, np.uint8)
        tracker = BackgroundPoseTracker(K)
        with self.assertRaises(ValueError):
            tracker.initialize(blank, depth, None, np.eye(4))
        rng = np.random.default_rng(7)
        image = cv2.GaussianBlur(rng.integers(0, 256, (480, 640, 3), dtype=np.uint8), (3, 3), 0)
        excluded = np.zeros(depth.shape, np.uint8)
        excluded[150:340, 250:390] = 255
        anchor = np.eye(4)
        anchor[:3, 3] = [.1, -.03, .7]
        tracker.initialize(image, depth, excluded, anchor)
        shifted = cv2.warpAffine(image, np.float32([[1, 0, 6], [0, 1, 0]]), (640, 480))
        pose, inliers = tracker.update(shifted, depth, excluded)
        self.assertGreater(inliers, 25)
        self.assertIsNotNone(pose)
        expected = anchor.copy()
        expected[0, 3] += 6 * .8 / 360
        np.testing.assert_allclose(pose, expected, atol=.008)
        lost, _ = tracker.update(blank, depth, excluded)
        self.assertIsNone(lost)
        from unittest.mock import patch
        with patch("src.live_scan.cv2.solvePnPRansac", side_effect=cv2.error("degenerate geometry")):
            lost, _ = tracker.update(shifted, depth, excluded)
            self.assertIsNone(lost)
        recovered, _ = tracker.update(shifted, depth, excluded)
        self.assertIsNotNone(recovered)
        np.testing.assert_allclose(recovered, pose, atol=.002)

    def test_session_roundtrip_preserves_metric_pose_and_selection(self):
        intrinsics = CameraIntrinsics(848, 480, 426, 426, 424, 240, [0] * 5, .001)
        pose = np.eye(4)
        pose[:3, 3] = [.02, -.04, .7]
        sample = SimpleNamespace(color_bgr=np.full((480, 848, 3), 120, np.uint8),
                                 depth_raw_m=np.full((480, 848), .731, np.float32),
                                 roi_mask=np.full((480, 848), 255, np.uint8), ir_left=None,
                                 pose_valid=True, is_aruco_pose=False, pose_source="background_pnp",
                                 pose_frame_id="selection:9", T_cam_from_world=pose,
                                 azimuth_deg=42., camera_distance_m=.7,
                                 effective_radius_m=.056, effective_z_max_m=.183)
        with TemporaryDirectory() as directory:
            writer = ScanSessionWriter(Path(directory) / "scan", intrinsics, "moving_camera")
            writer.append(sample)
            record = json.loads((writer.directory / "frames.json").read_text())[0]
            self.assertEqual(record["pose_source"], "background_pnp")
            self.assertEqual(record["pose_frame_id"], "selection:9")
            np.testing.assert_array_equal(record["T_cam_from_world"], pose)
            depth = cv2.imread(str(writer.directory / "depth_raw/0000.png"), cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(depth, np.full((480, 848), 731, np.uint16))
            # A failed write cannot publish a view in the manifest.
            from unittest.mock import patch
            with patch("src.scan_session.cv2.imwrite", return_value=False):
                with self.assertRaises(OSError):
                    writer.append(sample)
            self.assertEqual(len(writer.records), 1)
            self.assertEqual(len(json.loads((writer.directory / "frames.json").read_text())), 1)


if __name__ == "__main__":
    unittest.main()
