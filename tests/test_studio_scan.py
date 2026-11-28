"""Headless Qt6 controller & interactive target-object selection tests."""

import os
import gc
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch  # Load before Qt6 on Python 3.10
import cv2
import numpy as np
import yaml

os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
os.environ.pop("QT_PLUGIN_PATH", None)

from PySide6.QtCore import QCoreApplication, QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QWidget

from src.d455_stream import CameraIntrinsics
from src.gui.interactive_cam_view import InteractiveCameraCanvas
from src.gui.studio_window import Transparent3DStudioWindow
from src.gui.workers import CapturedSample, ProcessingWorker, make_turntable_pose
from src.object_selector import build_selected_object_target
from src.reconstruct_3d import (
    align_turntable_poses_to_silhouettes,
    build_asymmetric_surface_mesh_from_single_view,
)

ROOT = Path(__file__).resolve().parents[1]


class HeadlessViewport(QWidget):
    """Offscreen placeholder for OpenGL 3D viewport during unit tests."""

    num_vertices = 0
    num_faces = 0
    height_cm = 0.0
    diameter_cm = 0.0
    show_axes_box = True

    def set_geometry_data(
        self,
        mesh=None,
        pcd=None,
        scene_pcd_restored=None,
        scene_pcd_raw=None,
        height_cm=0.0,
        diameter_cm=0.0,
        title="",
        auto_fit=True,
    ):
        self.height_cm = height_cm
        self.diameter_cm = diameter_cm
        self.num_vertices = len(mesh.vertices) if mesh is not None else 0
        self.num_faces = len(mesh.triangles) if mesh is not None else 0

    def set_show_scene_overlay(self, enabled: bool):
        pass

    def set_render_mode(self, mode: str):
        pass

    def set_preset_view(self, preset: str):
        pass

    def clear_geometry(self):
        self.num_vertices = 0
        self.num_faces = 0


class InteractiveStudioTests(unittest.TestCase):
    def require_scan(self, name, stems, include_roi=False):
        scan_dir = ROOT / "data" / "scans" / name
        required = [scan_dir / "intrinsics.json"]
        channels = ("color", "depth_raw", "roi") if include_roi else ("color", "depth_raw")
        required.extend(scan_dir / channel / f"{stem}.png" for channel in channels for stem in stems)
        if any(not path.is_file() for path in required):
            self.skipTest(f"Optional local scan is unavailable: {name}")
        return scan_dir

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = TemporaryDirectory()
        cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
        with patch.object(Transparent3DStudioWindow, "_initial_startup", lambda self: None):
            with patch("src.gui.studio_window.GL3DViewport", HeadlessViewport):
                self.win = Transparent3DStudioWindow(ROOT, cfg)
        self.intr = CameraIntrinsics(848, 480, 420.0, 420.0, 424.0, 240.0, [0.0] * 5, 0.001)
        self.win.intrinsics = self.intr

    def tearDown(self):
        self.win.close()
        self.win.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        del self.win
        # Release Qt callbacks and Matplotlib canvases while QApplication is alive.
        gc.collect()
        self.tmp.cleanup()

    def test_canvas_drag_box_freezes_frame_and_maps_exact_coordinates(self):
        canvas = InteractiveCameraCanvas()
        canvas.resize(848, 520)
        img1 = np.full((480, 848, 3), 120, dtype=np.uint8)
        pkt1 = {"id": 1, "raw_depth_m": np.full((480, 848), 0.72, dtype=np.float32)}
        pkt2 = {"id": 2, "raw_depth_m": np.full((480, 848), 0.95, dtype=np.float32)}
        canvas.update_live_frame(img1, pkt1)

        rect = canvas._compute_image_rect()
        sx = rect.width() / 848.0
        sy = rect.height() / 480.0
        p0 = QPointF(rect.x() + 300 * sx, rect.y() + 140 * sy)
        p1 = QPointF(rect.x() + 420 * sx, rect.y() + 310 * sy)

        captured = []
        canvas.boxSelected.connect(lambda box, pkt: captured.append((box, pkt)))

        canvas.mousePressEvent(
            QMouseEvent(QEvent.MouseButtonPress, p0, p0, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        )
        # Incoming frame during drag must NOT overwrite frozen packet!
        canvas.update_live_frame(img1, pkt2)
        canvas.mouseMoveEvent(
            QMouseEvent(QEvent.MouseMove, p1, p1, Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
        )
        canvas.mouseReleaseEvent(
            QMouseEvent(QEvent.MouseButtonRelease, p1, p1, Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
        )

        self.assertEqual(len(captured), 1)
        bx, by, bw, bh = captured[0][0]
        self.assertAlmostEqual(bx, 300, delta=2)
        self.assertAlmostEqual(by, 140, delta=2)
        self.assertAlmostEqual(bw, 120, delta=2)
        self.assertAlmostEqual(bh, 170, delta=2)
        self.assertEqual(captured[0][1]["id"], 1)

    def test_capture_requires_user_selection_in_single_and_turntable_modes(self):
        pkt = {
            "rgb_vis": np.full((480, 848, 3), 100, np.uint8),
            "sec_vis": np.zeros((216, 384, 3), np.uint8),
            "raw_color_bgr": np.full((480, 848, 3), 100, np.uint8),
            "raw_depth_m": np.full((480, 848), 0.72, np.float32),
            "raw_ir": None,
            "bg_color_bgr": None,
            "pose_ok": False,
            "is_aruco": False,
            "T_cw": np.eye(4),
            "azimuth_deg": 0.0,
            "dist_m": 0.72,
            "hole_pct": 0.0,
            "roi_mask": None,
            "plane_depth": None,
            "eff_r": 0.05,
            "eff_zmax": 0.15,
            "fps": 30.0,
            "intrinsics": self.intr,
        }
        self.win.latest_live_packet = pkt

        with patch("src.gui.studio_window.QMessageBox.information") as info_mock:
            self.win._trigger_capture()
            self.assertEqual(len(self.win.samples), 0)
            info_mock.assert_called_once()

        # Once user draws box, capture succeeds and locks exact target
        self.win._on_user_box_drawn((360, 180, 80, 140), pkt)
        self.assertIsNotNone(self.win.selected_target)
        # Simulate worker updating packet with locked target
        pkt["pose_ok"] = True
        pkt["T_cw"] = self.win.selected_target.T_cam_from_base
        pkt["roi_mask"] = self.win.selected_target.cylinder_roi_mask
        pkt["plane_depth"] = self.win.selected_target.plane_depth_m
        pkt["eff_r"] = self.win.selected_target.radius_m
        pkt["eff_zmax"] = self.win.selected_target.height_m

        self.win.combo_scan_mode.setCurrentIndex(1)  # Fixed-cam Turntable 360 mode
        self.win.spin_tt_steps.setValue(12)
        for _ in range(3):
            self.win._trigger_capture()

        self.assertEqual(len(self.win.samples), 3)
        self.assertAlmostEqual(abs(self.win.samples[0].turntable_angle_deg), 0.0)
        self.assertAlmostEqual(abs(self.win.samples[1].turntable_angle_deg), 30.0)
        self.assertAlmostEqual(abs(self.win.samples[2].turntable_angle_deg), 60.0)

    def test_real_glass_cup_and_pocari_bottle_target_selection_and_3d_mesh(self):
        scan_dir = self.require_scan("test_live", ("0001", "0002"))
        intr = CameraIntrinsics.from_dict(
            yaml.safe_load((scan_dir / "intrinsics.json").read_text(encoding="utf-8"))
        )
        cases = [
            ("0002", (370, 200, 53, 84), True),   # Clear glass cup on styrofoam box
            ("0001", (454, 82, 80, 236), False),  # Pocari Sweat bottle next to laptop/hand
        ]
        for stem, bbox, hollow in cases:
            with self.subTest(stem=stem):
                color = cv2.imread(str(scan_dir / "color" / f"{stem}.png"))
                depth_m = (
                    cv2.imread(str(scan_dir / "depth_raw" / f"{stem}.png"), cv2.IMREAD_UNCHANGED).astype(
                        np.float32
                    )
                    / 1000.0
                )
                target = build_selected_object_target(depth_m, intr.K, bbox)
                self.assertGreater(target.base_distance_m, 0.35)
                self.assertLess(target.base_distance_m, 1.35)

                sample = CapturedSample(
                    index=0,
                    label=stem,
                    color_bgr=color,
                    depth_raw_m=depth_m,
                    user_box_xywh=bbox,
                    pose_valid=True,
                    T_cam_from_world=target.T_cam_from_base,
                    camera_distance_m=target.base_distance_m,
                    roi_mask=target.cylinder_roi_mask,
                    plane_depth_m=target.plane_depth_m,
                    effective_radius_m=target.radius_m,
                    effective_z_max_m=target.height_m,
                )
                worker = ProcessingWorker(
                    self.win.cfg,
                    [sample],
                    intr,
                    selected_idx=0,
                    use_deep_model=False,
                    run_3d_reconstruction=True,
                    hollow_glass=hollow,
                )
                results, errors = [], []
                worker.finishedSuccess.connect(results.append)
                worker.failedError.connect(errors.append)
                worker.run()
                self.assertFalse(errors, errors)
                res = results[0]
                mask = sample.features.transparent_mask
                self.assertGreater(np.count_nonzero(mask), 400)
                # Strictly zero false-positive pixels outside user's bounding box!
                bx, by, bw, bh = bbox
                outside = mask.copy()
                outside[by : by + bh, bx : bx + bw] = 0
                self.assertEqual(int(np.count_nonzero(outside)), 0)
                self.assertIsNotNone(res["mesh"])
                self.assertGreater(len(res["mesh"].vertices), 500)
                self.assertGreater(res["height_cm"], 5.0)

    def test_d455_and_d435i_camera_profile_adaptation_and_asymmetric_sota(self):
        intr_455 = CameraIntrinsics(
            848, 480, 420.0, 420.0, 424.0, 240.0, [0.0] * 5, 0.001,
            model="Intel RealSense D455", ir_baseline_m=0.095,
        )
        intr_435i = CameraIntrinsics(
            848, 480, 424.0, 424.0, 424.0, 240.0, [0.0] * 5, 0.001,
            model="Intel RealSense D435I", ir_baseline_m=0.050,
        )
        self.assertFalse(intr_455.is_d435_family)
        self.assertTrue(intr_435i.is_d435_family)
        self.assertEqual(intr_455.optimal_z_range_m, (0.48, 0.92))
        self.assertEqual(intr_435i.optimal_z_range_m, (0.24, 0.62))

        # Verify distance badge switches cleanly for D435i closeup at 0.35m!
        self.win.intrinsics = intr_435i
        self.win._update_distance_badge(0.35)
        self.assertIn("D435i", self.win.lbl_dist_badge.text())
        self.assertIn("tối ưu", self.win.lbl_dist_badge.text())

        # Verify markerless turntable auto-centering compensates lateral hand shift
        mask_shifted = np.zeros((480, 848), dtype=np.uint8)
        mask_shifted[200:340, 440:500] = 255  # shifted +46px right of image center 424
        T0 = np.eye(4, dtype=np.float64)
        T0[2, 3] = 0.60
        refined = align_turntable_poses_to_silhouettes([mask_shifted], [T0], intr_455.K)
        self.assertGreater(refined[0][0, 3], 0.015)

        # Verify asymmetric 1-view mesh reconstruction + SAM2 + Stereo IR pipeline on GPU
        scan_dir = self.require_scan("test_live", ("0002",))
        color = cv2.imread(str(scan_dir / "color" / "0002.png"))
        depth_m = (
            cv2.imread(str(scan_dir / "depth_raw" / "0002.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
            / 1000.0
        )
        bbox = (370, 200, 53, 84)
        target = build_selected_object_target(depth_m, intr_455.K, bbox)
        sample = CapturedSample(
            index=0,
            label="ly_sota_asym",
            color_bgr=color,
            depth_raw_m=depth_m,
            sample_intrinsics=intr_455,
            user_box_xywh=bbox,
            pose_valid=True,
            T_cam_from_world=target.T_cam_from_base,
            camera_distance_m=target.base_distance_m,
            roi_mask=target.cylinder_roi_mask,
            plane_depth_m=target.plane_depth_m,
            effective_radius_m=target.radius_m,
            effective_z_max_m=target.height_m,
        )
        worker = ProcessingWorker(
            self.win.cfg,
            [sample],
            intr_455,
            selected_idx=0,
            use_deep_model=True,
            use_sam2=True,
            use_stereo_ir=True,
            run_3d_reconstruction=True,
            asymmetric_1view=True,
        )
        results, errors = [], []
        worker.finishedSuccess.connect(results.append)
        worker.failedError.connect(errors.append)
        worker.run()
        self.assertFalse(errors, errors)
        self.assertGreater(len(results[0]["mesh"].vertices), 200)

    def test_zero_ir_and_stereo_bleed_through_on_real_clear_glass_cup_and_pointcloud(self):
        """
        Simulate worst-case IR + Stereo penetration right through the clear glass cup
        in real D455 scan 'scan_20261127_221141_194604' onto background floor/wall (1.35m)
        and verify ZERO bleed-through in restored depth, 3D Mesh, and 3D Point Cloud!
        """
        sdir = self.require_scan("scan_20261127_221141_194604", ("0000",))
        intr = CameraIntrinsics.from_dict(
            yaml.safe_load((sdir / "intrinsics.json").read_text(encoding="utf-8"))
        )
        color = cv2.imread(str(sdir / "color" / "0000.png"))
        depth_m = (
            cv2.imread(str(sdir / "depth_raw" / "0000.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
            / 1000.0
        )
        bbox = (368, 252, 50, 88)
        target = build_selected_object_target(depth_m, intr.K, bbox)

        # Inject severe synthetic see-through rays (0.76m rear wall & 1.35m distant wall) inside glass box!
        corrupted_depth = depth_m.copy()
        corrupted_depth[260:330, 375:410] = 0.755  # rear-cylinder refraction trap
        corrupted_depth[255:285, 375:410] = 1.350  # wall behind glass

        sample = CapturedSample(
            index=0,
            label="clear_cup_bleed_test",
            color_bgr=color,
            depth_raw_m=corrupted_depth,
            ir_left=cv2.cvtColor(color, cv2.COLOR_BGR2GRAY),
            ir_right=cv2.cvtColor(color, cv2.COLOR_BGR2GRAY),
            sample_intrinsics=intr,
            user_box_xywh=bbox,
            pose_valid=True,
            T_cam_from_world=target.T_cam_from_base,
            camera_distance_m=target.base_distance_m,
            roi_mask=target.cylinder_roi_mask,
            plane_depth_m=target.plane_depth_m,
            effective_radius_m=target.radius_m,
            effective_z_max_m=target.height_m,
        )

        # Mock Fast-FoundationStereo also seeing right through the glass at 1.25m!
        fake_bleed_stereo = np.full_like(depth_m, 1.25, dtype=np.float32)
        with patch(
            "src.stereo_depth.FastFoundationStereoMatcher.predict_aligned_metric_depth",
            return_value=fake_bleed_stereo,
        ):
            for asym in (False, True):
                worker = ProcessingWorker(
                    self.win.cfg,
                    [sample],
                    intr,
                    selected_idx=0,
                    use_deep_model=True,
                    use_sam2=True,
                    use_stereo_ir=True,
                    run_3d_reconstruction=True,
                    hollow_glass=True,
                    asymmetric_1view=asym,
                )
                results, errors = [], []
                worker.finishedSuccess.connect(results.append)
                worker.failedError.connect(errors.append)
                worker.run()
                self.assertFalse(errors, errors)

                res = results[0]
                m_bool = sample.features.transparent_mask > 0
                # Clear glass cup must have ZERO false measured_foreground pixels
                self.assertEqual(int(np.count_nonzero(sample.features.measured_foreground_mask)), 0)
                # Restored depth inside glass cup must sit strictly on front cup surface (< 0.74m, never 1.25-1.35m!)
                rest_vals = sample.restoration.depth_restored_m[m_bool]
                self.assertLess(float(np.percentile(rest_vals, 98)), target.base_distance_m + 0.025)
                self.assertGreater(float(np.median(rest_vals)), 0.55)

                # Object point cloud MUST be strictly isolated to the cup (~8-12cm span)
                pcd_pts = np.asarray(res["pcd"].points)
                self.assertGreater(len(pcd_pts), 1000)
                max_span_m = float(np.max(np.ptp(pcd_pts, axis=0)))
                self.assertLess(max_span_m, 0.22)

                # Captured photo point clouds (BOTH restored scene & raw camera) MUST also be populated!
                self.assertIsNotNone(res["scene_pcd_restored"])
                self.assertIsNotNone(res["scene_pcd_raw"])
                self.assertGreater(len(res["scene_pcd_restored"].points), len(pcd_pts) + 5000)
                self.assertGreater(len(res["scene_pcd_raw"].points), 5000)

    def test_tilted_glass_cup_rim_and_freehand_360_turntable_sdf_carving(self):
        """
        Verify:
          1. Tilted clear glass cup ('scan_20261127_221350_619744') segments cleanly via SAM 2
             without floor bleed and reconstructs a true open-rimmed cup (not a pinched bottle!).
          2. Fixed-Camera + Freehand Rotating-Object 360° SDF Space Carving compensates both
             lateral and fore-aft hand shifts and extracts a smooth watertight 3D mesh.
        """
        sdir = self.require_scan("scan_20261127_221350_619744", ("0000",), include_roi=True)
        intr = CameraIntrinsics.from_dict(
            yaml.safe_load((sdir / "intrinsics.json").read_text(encoding="utf-8"))
        )
        color = cv2.imread(str(sdir / "color" / "0000.png"))
        depth_m = (
            cv2.imread(str(sdir / "depth_raw" / "0000.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
            / 1000.0
        )
        roi_disk = cv2.imread(str(sdir / "roi" / "0000.png"), cv2.IMREAD_GRAYSCALE)
        bbox = cv2.boundingRect(roi_disk)
        target = build_selected_object_target(depth_m, intr.K, bbox)

        sample = CapturedSample(
            index=0,
            label="tilted_cup",
            color_bgr=color,
            depth_raw_m=depth_m,
            sample_intrinsics=intr,
            user_box_xywh=bbox,
            pose_valid=True,
            T_cam_from_world=target.T_cam_from_base,
            camera_distance_m=target.base_distance_m,
            roi_mask=target.cylinder_roi_mask,
            plane_depth_m=target.plane_depth_m,
            effective_radius_m=target.radius_m,
            effective_z_max_m=target.height_m,
        )
        worker = ProcessingWorker(
            self.win.cfg,
            [sample],
            intr,
            selected_idx=0,
            use_deep_model=True,
            use_sam2=True,
            use_stereo_ir=False,
            run_3d_reconstruction=True,
            hollow_glass=True,
            asymmetric_1view=False,
        )
        results, errors = [], []
        worker.finishedSuccess.connect(results.append)
        worker.failedError.connect(errors.append)
        worker.run()
        self.assertFalse(errors, errors)

        res = results[0]
        mask_px = int(np.count_nonzero(sample.features.transparent_mask))
        # Must hug the ~2400px tilted glass cup cleanly, NOT leak across 4000+px of floor
        self.assertGreater(mask_px, 1600)
        self.assertLess(mask_px, 3100)

        verts = np.asarray(res["mesh"].vertices)
        z_max = float(np.max(verts[:, 2]))
        top_band = verts[:, 2] >= 0.92 * z_max
        r_top = float(np.percentile(np.hypot(verts[top_band, 0], verts[top_band, 1]), 90))
        mid_band = (verts[:, 2] >= 0.35 * z_max) & (verts[:, 2] <= 0.65 * z_max)
        r_mid = float(np.percentile(np.hypot(verts[mid_band, 0], verts[mid_band, 1]), 90))
        # Open glass cup top rim MUST remain wide open (>= 0.85 * r_mid), never pinched like a bottle neck!
        self.assertGreater(r_top, 0.85 * r_mid)

        # 2. Simulate 12-step Fixed-Cam + Rotating-Object 360° scan of a rectangular prism bottle
        #    with deliberate freehand shifts (±16mm X & Y) on the table plane!
        from src.reconstruct_3d import MultiView3DReconstructor

        T_base = target.T_cam_from_base.copy()
        T_base[:3, 3] = np.array([0.0, 0.08, 0.62], dtype=np.float64)
        h_img, w_img = 480, 848
        masks_360, poses_360, colors_360, depths_360 = [], [], [], []
        rng = np.random.default_rng(123)

        # Synthetic 6cm x 4cm x 12cm rectangular glass bottle
        box_pts = np.array(
            [
                [x, y, z]
                for x in np.linspace(-0.030, 0.030, 18)
                for y in np.linspace(-0.020, 0.020, 14)
                for z in np.linspace(0.0, 0.120, 32)
            ],
            dtype=np.float64,
        )
        for step_i in range(12):
            ang = step_i * 30.0
            T_nom = make_turntable_pose(T_base, ang)
            poses_360.append(T_nom)

            # Inject freehand horizontal + fore-aft table drift when rendering actual silhouette
            dx_hand = float(rng.uniform(-0.015, 0.015))
            dy_hand = float(rng.uniform(-0.012, 0.012))
            T_actual = T_nom.copy()
            T_actual[:3, 3] += T_base[:3, 0] * dx_hand + T_base[:3, 1] * dy_hand

            rvec, _ = cv2.Rodrigues(T_actual[:3, :3])
            proj, _ = cv2.projectPoints(box_pts, rvec, T_actual[:3, 3].reshape(3, 1), intr.K, np.zeros(5))
            hull = cv2.convexHull(proj.reshape(-1, 2).astype(np.float32)).astype(np.int32)
            m = np.zeros((h_img, w_img), dtype=np.uint8)
            cv2.fillConvexPoly(m, hull, 255)
            masks_360.append(m)
            colors_360.append(np.full((h_img, w_img, 3), 200, dtype=np.uint8))
            depths_360.append(np.full((h_img, w_img), 0.62, dtype=np.float32))

        aligned_poses = align_turntable_poses_to_silhouettes(masks_360, poses_360, intr.K)
        rec = MultiView3DReconstructor(roi_radius_m=0.065, roi_z_max_m=0.160)
        out_360 = rec.reconstruct_360(
            colors_360, depths_360, aligned_poses, intr.K, object_masks=masks_360, hollow_glass=False
        )
        self.assertGreater(out_360.num_vertices, 1500)
        v360 = np.asarray(out_360.mesh.vertices)
        sx = float(np.ptp(v360[:, 0]))
        sy = float(np.ptp(v360[:, 1]))
        sz = float(np.ptp(v360[:, 2]))
        # Rectangular 6cm x 4cm aspect ratio and ~11-12.5cm height must be accurately recovered!
        self.assertAlmostEqual(sx, 0.060, delta=0.010)
        self.assertAlmostEqual(sy, 0.040, delta=0.010)
        self.assertAlmostEqual(sz, 0.116, delta=0.014)


if __name__ == "__main__":
    unittest.main()
