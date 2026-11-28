"""Zero-Lag 30 FPS Multi-Camera Worker (D455 & D435i) + SOTA SAM2 & Fast-FoundationStereo Worker."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import math
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d

from PySide6.QtCore import QThread, Signal

from src.board_pose import ArucoRingBoard
from src.d455_stream import CameraIntrinsics, D455Camera
from src.depth_restore import DepthRestorationResult, TransparentDepthRestorer
from src.object_selector import SelectedObjectTarget, align_pose_to_silhouette_axis
from src.plane_ransac import detect_tabletop_plane
from src.pose_refinement import refine_background_poses
from src.reconstruct_3d import (
    MultiView3DReconstructor,
    build_3d_revolution_mesh_from_single_view,
    build_asymmetric_surface_mesh_from_single_view,
)
from src.rgbd_features import RGBDFeatureExtractor, RGBDFeatures, silhouette_border_fraction
from src.silhouette_fusion import render_front_depths
from src.scan_session import read_scan_images


def make_turntable_pose(T_cam_from_base: np.ndarray, angle_deg: float) -> np.ndarray:
    """Compute T_cam_from_obj = T_cam_from_base @ Rz(angle_deg) for fixed-cam turntable scan."""
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    Rz = np.array(
        [
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return T_cam_from_base @ Rz


@dataclass
class CapturedSample:
    index: int
    label: str
    color_bgr: np.ndarray
    depth_raw_m: np.ndarray
    ir_left: Optional[np.ndarray] = None
    ir_right: Optional[np.ndarray] = None
    sample_intrinsics: Optional[CameraIntrinsics] = None
    bg_color_bgr: Optional[np.ndarray] = None
    user_box_xywh: Optional[Tuple[int, int, int, int]] = None
    fg_strokes: Optional[np.ndarray] = None
    bg_strokes: Optional[np.ndarray] = None
    pose_valid: bool = False
    is_aruco_pose: bool = False
    is_turntable_pose: bool = False
    turntable_angle_deg: float = 0.0
    pose_source: str = ""
    pose_frame_id: str = ""
    reprojection_error_px: Optional[float] = None
    processing_pose: Optional[np.ndarray] = None
    silhouette_mask: Optional[np.ndarray] = None
    T_cam_from_world: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))
    azimuth_deg: float = 0.0
    camera_distance_m: float = 0.0
    roi_mask: Optional[np.ndarray] = None
    plane_depth_m: Optional[np.ndarray] = None
    effective_radius_m: float = 0.075
    effective_z_max_m: float = 0.230
    rgb_overlay: Optional[np.ndarray] = None
    features: Optional[RGBDFeatures] = None
    restoration: Optional[DepthRestorationResult] = None
    scene_pcd_restored: Optional[o3d.geometry.PointCloud] = None
    scene_pcd_raw: Optional[o3d.geometry.PointCloud] = None


def load_scan_samples(directory: Path, cfg: Dict, masks_dir: Optional[Path] = None):
    intr = CameraIntrinsics.from_dict(json.loads((directory / "intrinsics.json").read_text()))
    records = json.loads((directory / "frames.json").read_text())
    samples = []
    for index, record in enumerate(records):
        stem = record["stem"]
        valid = bool(record.get("pose_valid", False))
        aruco = bool(record.get("is_aruco_pose", valid))
        is_turntable = bool(record.get("is_turntable_pose", "turntable_angle_deg" in record and not aruco))
        source = record.get("pose_source", "")
        if not source and aruco:
            source = "aruco"
        elif not source and is_turntable:
            source = "indexed_turntable"
        box = record.get("user_box_xywh")
        samples.append(CapturedSample(
            index=index, label=stem, sample_intrinsics=intr, pose_valid=valid,
            is_aruco_pose=aruco, is_turntable_pose=is_turntable, pose_source=source,
            pose_frame_id=record.get("pose_frame_id", ""),
            turntable_angle_deg=float(record.get("turntable_angle_deg", 0)),
            reprojection_error_px=record.get("reprojection_error_px", record.get("reproj_error_px")),
            T_cam_from_world=np.array(record.get("T_cam_from_world", np.eye(4)), np.float64),
            azimuth_deg=float(record.get("azimuth_deg", 0)),
            camera_distance_m=float(record.get("camera_distance_m", 0)),
            user_box_xywh=tuple(box) if box is not None else None,
            effective_radius_m=float(record.get("effective_radius_m", cfg["board"]["roi_radius_m"])),
            effective_z_max_m=float(record.get("effective_z_max_m", cfg["board"]["roi_z_max_m"])),
            **read_scan_images(directory, stem, masks_dir),
        ))
    return intr, records, samples


class CameraStreamWorker(QThread):
    """
    30 FPS Acquisition Worker supporting live hot-swapping between Intel RealSense D455 & D435i,
    synchronized Left+Right Stereo IR streaming, and Dual-Illumination clean glass capture.
    """

    frameTick = Signal()
    cameraConnected = Signal(dict)
    cleanStereoCaptured = Signal(dict, str)
    bgCaptured = Signal()
    cameraError = Signal(str)
    cameraStopped = Signal()

    def __init__(
        self,
        cfg: Dict,
        device_serial: Optional[str] = None,
        preferred_model: str = "auto",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self.device_serial = device_serial
        self.preferred_model = preferred_model
        self._running = False
        self._lock = threading.Lock()

        self._pkt_lock = threading.Lock()
        self._latest_pkt: Optional[Dict] = None
        self._ui_busy: bool = False

        # "single_or_turntable" | "aruco_ring"
        self.pose_mode: str = "single_or_turntable"
        # "mask_preview" | "turbo" | "gray" | "ir" | "stereo_ir"
        self.depth_view_mode: str = "mask_preview"
        self.show_grid: bool = False
        self.show_3d_cage: bool = True
        self.clip_enabled: bool = False
        self.clip_max_m: float = 1.45

        self.selected_target: Optional[SelectedObjectTarget] = None
        self.bg_reference_bgr: Optional[np.ndarray] = None
        self._req_capture_bg: bool = False
        self._req_clean_shot_tag: Optional[str] = None

        self._pending_emitter: Optional[bool] = None
        self._pending_preset: Optional[str] = None
        self._pending_auto_exp: Optional[tuple[bool, int]] = None

    def consume_latest_packet(self) -> Optional[Dict]:
        with self._pkt_lock:
            pkt = self._latest_pkt
            self._latest_pkt = None
            self._ui_busy = False
            return pkt

    def request_stop(self) -> None:
        self._running = False

    def set_selected_target(self, target: Optional[SelectedObjectTarget]) -> None:
        with self._lock:
            self.selected_target = target

    def update_target_strokes(self, fg_u8: np.ndarray, bg_u8: np.ndarray) -> None:
        with self._lock:
            if self.selected_target is not None:
                self.selected_target.fg_strokes = fg_u8.copy()
                self.selected_target.bg_strokes = bg_u8.copy()

    def request_capture_bg(self) -> None:
        with self._lock:
            self._req_capture_bg = True

    def request_clean_stereo_capture(self, tag: str = "") -> None:
        with self._lock:
            self._req_clean_shot_tag = tag

    def clear_bg_ref(self) -> None:
        with self._lock:
            self.bg_reference_bgr = None

    def set_emitter(self, enabled: bool) -> None:
        with self._lock:
            self._pending_emitter = enabled

    def set_preset(self, preset_name: str) -> None:
        with self._lock:
            self._pending_preset = preset_name

    def set_exposure(self, auto_exp: bool, slider_val: int) -> None:
        with self._lock:
            self._pending_auto_exp = (auto_exp, slider_val)

    def _build_packet_from_frame(
        self,
        frame,
        intr: CameraIntrinsics,
        board: ArucoRingBoard,
        extractor: RGBDFeatureExtractor,
        sel_target: Optional[SelectedObjectTarget],
        bg_ref: Optional[np.ndarray],
        fps_ema: float,
    ) -> Dict:
        depth_m = frame.depth_m
        if self.clip_enabled:
            depth_m = np.where(depth_m > self.clip_max_m, 0.0, depth_m)

        h, w = depth_m.shape
        rgb_vis = frame.color_bgr.copy()

        pose_ok = False
        is_aruco = False
        T_cw = np.eye(4, dtype=np.float64)
        azimuth_deg = 0.0
        dist_m = 0.0
        roi_mask = None
        plane_depth = None
        eff_r = board.roi_radius_m
        eff_zmax = board.roi_z_max_m

        reprojection_error = None
        if self.pose_mode == "aruco_ring":
            pose, corners_full, ids = board.estimate_pose(frame.color_bgr, intr.K, intr.dist_coeffs)
            if pose.success:
                reprojection_error = pose.reproj_error_px
                if reprojection_error <= 2.5:
                    pose_ok = True
                    is_aruco = True
                    T_cw = pose.T_cam_from_world
                    azimuth_deg = pose.azimuth_deg
                    dist_m = pose.camera_distance_m
                    roi_mask, _, _ = board.project_roi_cylinder_mask(h, w, intr.K, T_cw)
                    plane_depth = board.compute_table_plane_depth(h, w, intr.K, T_cw)
                    if self.show_3d_cage:
                        rgb_vis = board.draw_workspace_overlay(rgb_vis, intr.K, pose, corners_full, ids)

        elif sel_target is not None:
            pose_ok = True
            T_cw = sel_target.T_cam_from_base
            dist_m = sel_target.base_distance_m
            roi_mask = sel_target.cylinder_roi_mask
            plane_depth = sel_target.plane_depth_m
            eff_r = sel_target.radius_m
            eff_zmax = sel_target.height_m
            if self.show_3d_cage:
                rvec_p, _ = cv2.Rodrigues(T_cw[:3, :3])
                tvec_p = T_cw[:3, 3].reshape(3, 1)
                cv2.drawFrameAxes(rgb_vis, intr.K, np.zeros(5), rvec_p, tvec_p, 0.05, 2)
                cv2.polylines(
                    rgb_vis, [sel_target.bottom_ring_px], True, (0, 230, 95), 2, cv2.LINE_AA
                )
                cv2.polylines(
                    rgb_vis, [sel_target.top_ring_px], True, (255, 200, 0), 1, cv2.LINE_AA
                )

        c_crop = depth_m[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3]
        if dist_m <= 0.05:
            c_valid = c_crop[(c_crop > 0.08) & (c_crop < 3.5)]
            dist_m = float(np.median(c_valid)) if c_valid.size > 0 else 0.0

        if roi_mask is not None and roi_mask.shape == depth_m.shape:
            hole_pct = 100.0 * float(
                np.count_nonzero((depth_m <= 0.05) & (roi_mask > 0))
            ) / max(int(np.count_nonzero(roi_mask)), 1)
        else:
            hole_pct = 100.0 * float(np.count_nonzero(c_crop <= 0.05)) / c_crop.size

        if self.show_grid:
            for frac in (0.25, 0.50, 0.75):
                gx = int(w * frac)
                gy = int(h * frac)
                cv2.line(rgb_vis, (gx, 0), (gx, h), (55, 55, 210), 1)
                cv2.line(rgb_vis, (0, gy), (w, gy), (55, 55, 210), 1)

        pw, ph = 384, 216
        d_max_vis = self.clip_max_m if self.clip_enabled else (0.95 if intr.is_d435_family else 1.45)
        d_view = self.depth_view_mode

        if d_view == "stereo_ir" and frame.ir_left is not None and frame.ir_right is not None:
            l_s = cv2.resize(frame.ir_left, (pw // 2, ph), interpolation=cv2.INTER_AREA)
            r_s = cv2.resize(frame.ir_right, (pw // 2, ph), interpolation=cv2.INTER_AREA)
            pair = np.hstack([l_s, r_s])
            sec_vis = cv2.cvtColor(pair, cv2.COLOR_GRAY2BGR)
            cv2.line(sec_vis, (pw // 2, 0), (pw // 2, ph), (56, 189, 248), 1)
        elif d_view in ("ir", "stereo_ir") and frame.ir_left is not None:
            ir_s = cv2.resize(frame.ir_left, (pw, ph), interpolation=cv2.INTER_AREA)
            sec_vis = cv2.cvtColor(ir_s, cv2.COLOR_GRAY2BGR)
        elif d_view == "mask_preview" and (sel_target is not None or is_aruco):
            rgb_h = cv2.resize(frame.color_bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            d_h = cv2.resize(depth_m, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
            roi_h = (
                cv2.resize(roi_mask, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
                if roi_mask is not None
                else None
            )
            pl_h = (
                cv2.resize(plane_depth, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
                if plane_depth is not None
                else None
            )
            bg_h = (
                cv2.resize(bg_ref, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                if bg_ref is not None
                else None
            )
            box_h = None
            fg_h = None
            bg_s_h = None
            if sel_target is not None:
                bx, by, bw_b, bh_b = sel_target.bbox_xywh
                box_h = (bx // 2, by // 2, max(8, bw_b // 2), max(8, bh_b // 2))
                fg_h = cv2.resize(
                    sel_target.fg_strokes, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST
                )
                bg_s_h = cv2.resize(
                    sel_target.bg_strokes, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST
                )
            f_h = extractor.extract(
                rgb_h,
                d_h,
                roi_mask=roi_h,
                plane_depth_m=pl_h,
                bg_color_bgr=bg_h,
                fast_preview=True,
                user_box_xywh=box_h,
                fg_strokes=fg_h,
                bg_strokes=bg_s_h,
                use_sam2=False,
            )
            sec_vis = cv2.resize(f_h.vis_overlay, (pw, ph), interpolation=cv2.INTER_AREA)
        elif d_view == "gray":
            d_s = cv2.resize(depth_m, (pw, ph), interpolation=cv2.INTER_NEAREST)
            valid_s = d_s > 0.05
            inv = np.clip(1.0 - (d_s - 0.18) / max(d_max_vis - 0.18, 0.1), 0.0, 1.0)
            g_u8 = np.where(valid_s, (inv * 245.0).astype(np.uint8), 0)
            sec_vis = cv2.cvtColor(g_u8, cv2.COLOR_GRAY2BGR)
        else:
            d_s = cv2.resize(depth_m, (pw, ph), interpolation=cv2.INTER_NEAREST)
            valid_s = d_s > 0.05
            d_min_v = 0.18 if intr.is_d435_family else 0.30
            norm = np.clip((d_s - d_min_v) / max(d_max_vis - d_min_v, 0.1), 0.0, 1.0)
            sec_vis = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
            sec_vis[~valid_s] = (15, 23, 42)

        return {
            "rgb_vis": rgb_vis,
            "sec_vis": sec_vis,
            "raw_color_bgr": frame.color_bgr,
            "raw_depth_m": depth_m,
            "raw_ir": frame.ir_left,
            "raw_ir_right": frame.ir_right,
            "bg_color_bgr": bg_ref,
            "pose_ok": pose_ok,
            "reprojection_error_px": reprojection_error,
            "frame_number": frame.frame_number,
            "is_aruco": is_aruco,
            "T_cw": T_cw,
            "azimuth_deg": azimuth_deg,
            "dist_m": dist_m,
            "hole_pct": hole_pct,
            "roi_mask": roi_mask,
            "plane_depth": plane_depth,
            "eff_r": eff_r,
            "eff_zmax": eff_zmax,
            "fps": fps_ema,
            "intrinsics": intr,
            "stereo_ir_active": frame.ir_right is not None,
        }

    def run(self) -> None:
        cam_cfg = self.cfg["camera"]
        board = ArucoRingBoard.from_config(self.cfg)
        extractor = RGBDFeatureExtractor.from_config(self.cfg)

        cam = D455Camera(
            width=cam_cfg["width"],
            height=cam_cfg["height"],
            fps=cam_cfg["fps"],
            enable_ir=True,
            enable_stereo_ir=cam_cfg.get("enable_stereo_ir", True),
            emitter_enabled=cam_cfg.get("emitter_enabled", 1),
            visual_preset=cam_cfg.get("visual_preset", "default"),
            warmup_frames=10,
            device_serial=self.device_serial,
            preferred_model=self.preferred_model,
        )

        try:
            intr = cam.start()
        except Exception as exc:
            self.cameraError.emit(str(exc))
            return

        color_sensor = None
        try:
            import pyrealsense2 as rs
            dev = cam.profile.get_device()
            for s in dev.query_sensors():
                if not s.is_depth_sensor():
                    color_sensor = s
                    break
        except Exception:
            rs = None

        self.cameraConnected.emit(
            {
                "intrinsics": intr,
                "model": intr.model,
                "serial": intr.serial,
                "usb_type": intr.usb_type,
                "firmware": intr.firmware,
                "preset": cam.current_preset_name,
                "stereo_ir": cam.stereo_ir_active,
                "baseline_mm": intr.ir_baseline_m * 1000.0,
            }
        )

        self._running = True
        fps_ema = 30.0
        t_prev = time.perf_counter()

        try:
            while self._running:
                with self._lock:
                    pe = self._pending_emitter
                    pp = self._pending_preset
                    pa = self._pending_auto_exp
                    do_bg = self._req_capture_bg
                    clean_shot_tag = self._req_clean_shot_tag
                    sel_target = self.selected_target
                    bg_ref = self.bg_reference_bgr
                    self._pending_emitter = None
                    self._pending_preset = None
                    self._pending_auto_exp = None
                    self._req_capture_bg = False
                    self._req_clean_shot_tag = None

                if pe is not None:
                    cam.set_emitter(pe)
                if pp is not None:
                    cam.set_visual_preset_by_name(pp)
                if pa is not None and color_sensor is not None and rs is not None:
                    auto_flag, exp_slider = pa
                    try:
                        if color_sensor.supports(rs.option.enable_auto_exposure):
                            color_sensor.set_option(
                                rs.option.enable_auto_exposure, 1.0 if auto_flag else 0.0
                            )
                        if not auto_flag and color_sensor.supports(rs.option.exposure):
                            rng = color_sensor.get_option_range(rs.option.exposure)
                            val = rng.min + (exp_slider / 100.0) ** 2 * min(rng.max - rng.min, 1200.0)
                            color_sensor.set_option(rs.option.exposure, float(val))
                    except Exception:
                        pass

                if clean_shot_tag is not None:
                    dual_frame = cam.capture_dual_illumination_frame()
                    clean_pkt = self._build_packet_from_frame(
                        dual_frame, intr, board, extractor, sel_target, bg_ref, fps_ema
                    )
                    self.cleanStereoCaptured.emit(clean_pkt, clean_shot_tag)
                    t_prev = time.perf_counter()
                    continue

                frame = cam.read_frame(grab_latest=True)
                t_now = time.perf_counter()
                dt = max(t_now - t_prev, 1e-4)
                t_prev = t_now
                fps_ema = 0.88 * fps_ema + 0.12 * (1.0 / dt)

                if do_bg:
                    with self._lock:
                        self.bg_reference_bgr = frame.color_bgr.copy()
                        bg_ref = self.bg_reference_bgr
                    self.bgCaptured.emit()

                pkt = self._build_packet_from_frame(
                    frame, intr, board, extractor, sel_target, bg_ref, fps_ema
                )

                should_notify = False
                with self._pkt_lock:
                    self._latest_pkt = pkt
                    if not self._ui_busy:
                        self._ui_busy = True
                        should_notify = True

                if should_notify:
                    self.frameTick.emit()

        except Exception as exc:
            self.cameraError.emit(str(exc))
        finally:
            cam.stop()
            self.cameraStopped.emit()


def _prefer_refined_pose(original, refined) -> bool:
    """Accept refinement only if it also improves the object reprojections."""
    if refined is None:
        return False
    if original is None:
        return True
    previous = original.diagnostics["per_view"]
    candidate = refined.diagnostics["per_view"]
    shared_views = previous.keys() & candidate.keys()
    if len(shared_views) < max(3, len(previous) - 1):
        return False
    previous_iou = np.median([previous[i]["final_silhouette_iou"] for i in shared_views])
    candidate_iou = np.median([candidate[i]["final_silhouette_iou"] for i in shared_views])
    return bool(candidate_iou > previous_iou + .02)


class ProcessingWorker(QThread):
    """
    SOTA Background Worker running:
      1. SAM 2.1 Prompted Transparent Boundary Segmentation
      2. Fast-FoundationStereo (Dual-IR) + Depth Anything V2 Metric Depth Restoration
      3. 1.2mm Multi-View Space Carving + TSDF (with Markerless Auto-Centering) or Single-View Mesh
    """

    progressUpdated = Signal(int, str)
    finishedSuccess = Signal(dict)
    failedError = Signal(str)

    _cached_restorer: Optional[TransparentDepthRestorer] = None

    def __init__(
        self,
        cfg: Dict,
        samples: List[CapturedSample],
        intrinsics: CameraIntrinsics,
        selected_idx: int = 0,
        use_deep_model: bool = True,
        use_sam2: bool = True,
        use_stereo_ir: bool = True,
        run_3d_reconstruction: bool = True,
        hollow_glass: bool = True,
        asymmetric_1view: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self.samples = samples
        self.intrinsics = intrinsics
        self.selected_idx = selected_idx
        self.use_deep_model = use_deep_model
        self.use_sam2 = use_sam2
        self.use_stereo_ir = use_stereo_ir
        self.run_3d_reconstruction = run_3d_reconstruction
        self.hollow_glass = hollow_glass
        self.asymmetric_1view = asymmetric_1view

    def _get_restorer(self) -> TransparentDepthRestorer:
        if self.use_deep_model:
            if ProcessingWorker._cached_restorer is None:
                ProcessingWorker._cached_restorer = TransparentDepthRestorer.from_config(
                    self.cfg, use_deep_model=True
                )
            ProcessingWorker._cached_restorer.use_stereo_ir_foundation = self.use_stereo_ir
            return ProcessingWorker._cached_restorer
        return TransparentDepthRestorer.from_config(self.cfg, use_deep_model=False)

    def run(self) -> None:
        try:
            if not self.samples:
                self.failedError.emit("Chưa có khung hình nào! Hãy chụp hoặc nạp dữ liệu trước.")
                return

            self.progressUpdated.emit(8, "Đang kiểm tra dữ liệu phiên quét...")
            board = ArucoRingBoard.from_config(self.cfg)
            extractor = RGBDFeatureExtractor.from_config(self.cfg)
            reconstructor = MultiView3DReconstructor.from_config(self.cfg)
            reconstructor.use_visual_hull = True
            K = self.intrinsics.K

            use_multiview = any(s.is_aruco_pose or s.is_turntable_pose
                                or s.pose_source == "background_pnp" for s in self.samples)
            multi_samples = [s for s in self.samples if s.pose_valid and
                             (s.is_aruco_pose or s.is_turntable_pose or s.pose_source == "background_pnp")]
            is_multiview_360 = use_multiview and self.run_3d_reconstruction
            sources = set()
            if is_multiview_360 and len(multi_samples) < 3:
                raise ValueError("Chưa đủ 3 khung hình có góc quay và tư thế hợp lệ.")
            if is_multiview_360:
                sources = {s.pose_source or ("aruco" if s.is_aruco_pose else "indexed_turntable")
                           for s in multi_samples}
                if len(sources) > 1 or len({s.pose_frame_id for s in multi_samples}) > 1:
                    raise ValueError("Các ảnh đa góc cần cùng một phiên và cùng hệ tọa độ.")
                if any((s.sample_intrinsics or self.intrinsics) != self.intrinsics for s in multi_samples):
                    raise ValueError("Các ảnh đa góc cần dùng cùng hiệu chuẩn camera.")
            target_list = multi_samples if is_multiview_360 else [self.samples[self.selected_idx]]
            refinement = None
            if is_multiview_360 and sources == {"background_pnp"}:
                refinement = refine_background_poses(
                    [s.color_bgr for s in target_list], [s.depth_raw_m for s in target_list],
                    [s.roi_mask for s in target_list], [s.T_cam_from_world for s in target_list],
                    K, self.intrinsics.dist_coeffs,
                )
            for s in self.samples:
                s.processing_pose = None
            for s in target_list:
                s.processing_pose = s.T_cam_from_world.copy()
            used_views = []
            rejected_views = {s.label: "thiếu tư thế hợp lệ" for s in self.samples if not s.pose_valid} if is_multiview_360 else {}
            diagnostics = {}
            n_total = len(target_list)

            for idx, s in enumerate(target_list):
                s_intr = s.sample_intrinsics or self.intrinsics
                K_s = s_intr.K
                pct = 12 + int(56.0 * idx / max(n_total, 1))
                self.progressUpdated.emit(pct, f"Đang tách đường bao ảnh {idx + 1}/{n_total}...")
                s.restoration = None
                h, w = s.depth_raw_m.shape
                rgb_over = s.color_bgr.copy()

                if s.is_aruco_pose and s.pose_valid:
                    s.roi_mask, bot_px, top_px = board.project_roi_cylinder_mask(
                        h, w, K_s, s.processing_pose
                    )
                    s.plane_depth_m = board.compute_table_plane_depth(h, w, K_s, s.processing_pose)
                    s.effective_radius_m = board.roi_radius_m
                    s.effective_z_max_m = board.roi_z_max_m
                    rvec, _ = cv2.Rodrigues(s.processing_pose[:3, :3])
                    tvec = s.processing_pose[:3, 3].reshape(3, 1)
                    cv2.drawFrameAxes(rgb_over, K_s, np.zeros(5), rvec, tvec, 0.06, 2)
                    cv2.polylines(rgb_over, [bot_px], True, (0, 230, 100), 2, cv2.LINE_AA)
                    cv2.polylines(rgb_over, [top_px], True, (255, 200, 0), 1, cv2.LINE_AA)

                elif s.pose_valid and (use_multiview or s.user_box_xywh is not None):
                    if s.plane_depth_m is None or is_multiview_360:
                        s.plane_depth_m = board.compute_table_plane_depth(h, w, K_s, s.processing_pose)
                    if s.roi_mask is None:
                        angles = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
                        ca = np.cos(angles) * s.effective_radius_m
                        sa = np.sin(angles) * s.effective_radius_m
                        cyl_3d = np.vstack(
                            [
                                np.stack([ca, sa, np.zeros_like(ca)], axis=1),
                                np.stack([ca, sa, np.full_like(ca, s.effective_z_max_m)], axis=1),
                            ]
                        ).astype(np.float64)
                        rvec_c, _ = cv2.Rodrigues(s.processing_pose[:3, :3])
                        pts_2d, _ = cv2.projectPoints(
                            cyl_3d, rvec_c, s.processing_pose[:3, 3].reshape(3, 1), K_s, np.zeros(5)
                        )
                        hull = cv2.convexHull(pts_2d.reshape(-1, 2).astype(np.float32)).astype(np.int32)
                        s.roi_mask = np.zeros((h, w), dtype=np.uint8)
                        cv2.fillConvexPoly(s.roi_mask, hull, 255)

                    rvec, _ = cv2.Rodrigues(s.processing_pose[:3, :3])
                    tvec = s.processing_pose[:3, 3].reshape(3, 1)
                    cv2.drawFrameAxes(rgb_over, K_s, np.zeros(5), rvec, tvec, 0.05, 2)
                    if s.user_box_xywh is not None:
                        bx, by, bw_b, bh_b = s.user_box_xywh
                        cv2.rectangle(
                            rgb_over, (bx, by), (bx + bw_b, by + bh_b), (255, 200, 0), 2, cv2.LINE_AA
                        )
                else:
                    pl = detect_tabletop_plane(s.depth_raw_m, K_s)
                    if pl.success:
                        s.pose_valid = True
                        s.processing_pose = pl.T_cam_from_world
                        s.T_cam_from_world = pl.T_cam_from_world
                        s.roi_mask = pl.roi_mask
                        s.plane_depth_m = pl.plane_depth_m
                        s.effective_radius_m = pl.effective_radius_m
                        s.effective_z_max_m = pl.effective_z_max_m
                        s.camera_distance_m = float(np.linalg.norm(pl.T_cam_from_world[:3, 3]))
                        rvec, _ = cv2.Rodrigues(pl.T_cam_from_world[:3, :3])
                        tvec = pl.T_cam_from_world[:3, 3].reshape(3, 1)
                        cv2.drawFrameAxes(rgb_over, K_s, np.zeros(5), rvec, tvec, 0.05, 2)

                roi_for_extract = s.roi_mask
                if not is_multiview_360:
                    active_box = s.user_box_xywh
                    active_fg = s.fg_strokes if active_box is not None else None
                    active_bg = s.bg_strokes if active_box is not None else None
                elif s.is_turntable_pose and s.user_box_xywh is not None:
                    # Fixed-Cam + Rotating-Object: expand box horizontally for rotating handles & minor hand shifts!
                    bx, by, bw_b, bh_b = s.user_box_xywh
                    pad_x = max(22, int(0.36 * bw_b))
                    pad_y = max(10, int(0.08 * bh_b))
                    x0_t = max(0, bx - pad_x)
                    x1_t = min(w, bx + bw_b + pad_x)
                    y0_t = max(0, by - pad_y)
                    y1_t = min(h, by + bh_b + pad_y)
                    if s.roi_mask is not None and np.any(s.roi_mask > 0):
                        rx, ry, rw_r, rh_r = cv2.boundingRect(s.roi_mask)
                        x0_t = max(0, min(x0_t, rx))
                        x1_t = min(w, max(x1_t, rx + rw_r))
                        roi_for_extract = cv2.dilate(
                            s.roi_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
                        )
                    active_box = (x0_t, y0_t, max(16, x1_t - x0_t), max(16, y1_t - y0_t))
                    active_fg = s.fg_strokes
                    active_bg = s.bg_strokes
                else:
                    active_box = s.user_box_xywh
                    active_fg = s.fg_strokes
                    active_bg = s.bg_strokes

                s.rgb_overlay = rgb_over
                s.features = extractor.extract(
                    s.color_bgr,
                    s.depth_raw_m,
                    roi_mask=roi_for_extract,
                    plane_depth_m=s.plane_depth_m,
                    use_grabcut=True,
                    K=s_intr.K if s.pose_valid else None,
                    T_cam_from_world=s.processing_pose if s.pose_valid else None,
                    roi_radius_m=s.effective_radius_m,
                    roi_z_min_m=0.004,
                    roi_z_max_m=s.effective_z_max_m,
                    bg_color_bgr=s.bg_color_bgr,
                    user_box_xywh=active_box,
                    fg_strokes=active_fg,
                    bg_strokes=active_bg,
                    use_sam2=(self.use_deep_model and self.use_sam2 and s.silhouette_mask is None),
                    silhouette_mode=is_multiview_360,
                    silhouette_mask=s.silhouette_mask,
                    sam2_device=self.cfg.get("depth_restoration", {}).get("device", "cuda"),
                )
                # Align 3D object pose axis to segmented 2D silhouette orientation in 1-view mode
                if (
                    not is_multiview_360
                    and s.pose_valid
                    and not use_multiview
                    and np.count_nonzero(s.features.transparent_mask) >= 80
                ):
                    s.processing_pose = align_pose_to_silhouette_axis(
                        s.features.transparent_mask,
                        K_s,
                        s.processing_pose,
                        recenter_base=True,
                    )
                    s.camera_distance_m = float(np.linalg.norm(s.processing_pose[:3, 3]))

            active_sample = (self.samples[self.selected_idx]
                             if any(s is self.samples[self.selected_idx] for s in target_list)
                             else target_list[0])

            def restore_sample(s):
                s_intr = s.sample_intrinsics or self.intrinsics
                s.restoration = self._get_restorer().restore(
                    s.color_bgr,
                    s.depth_raw_m,
                    s.features,
                    roi_mask=s.roi_mask,
                    plane_depth_m=s.plane_depth_m,
                    K=s_intr.K if s.pose_valid else None,
                    T_cam_from_world=s.processing_pose if s.pose_valid else None,
                    roi_radius_m=s.effective_radius_m,
                    roi_z_max_m=s.effective_z_max_m,
                    ir_left=s.ir_left,
                    ir_right=s.ir_right if self.use_stereo_ir else None,
                    intrinsics=s_intr,
                    asymmetric_mode=self.asymmetric_1view,
                )

            mesh: Optional[o3d.geometry.TriangleMesh] = None
            pcd: Optional[o3d.geometry.PointCloud] = None
            scene_pcd_restored: Optional[o3d.geometry.PointCloud] = None
            scene_pcd_raw: Optional[o3d.geometry.PointCloud] = None
            h_cm, d_cm = 0.0, 0.0
            title_3d = active_sample.label

            def _crop_scene_radius(cloud: o3d.geometry.PointCloud, max_r_m: float = 1.25) -> o3d.geometry.PointCloud:
                pts = np.asarray(cloud.points)
                if len(pts) == 0:
                    return cloud
                keep = (pts[:, 0] ** 2 + pts[:, 1] ** 2 <= max_r_m**2) & (pts[:, 2] >= -0.35) & (pts[:, 2] <= 1.20)
                return cloud.select_by_index(np.where(keep)[0])

            if self.run_3d_reconstruction:
                if is_multiview_360:
                    self.progressUpdated.emit(76, "Đang dựng đường bao RGB và kiểm tra depth đa góc...")
                    has_tt = sources == {"indexed_turntable"}
                    candidates = []
                    for s in multi_samples:
                        mask = s.features.transparent_mask
                        if (s.silhouette_mask is None and s.user_box_xywh is None and s.roi_mask is not None
                                and silhouette_border_fraction(mask, s.roi_mask)
                                > self.cfg.get("live_scan", {}).get("max_silhouette_border_fraction", .15)):
                            rejected_views[s.label] = "mặt nạ bị cắt ở mép vùng vật"
                        else:
                            candidates.append(s)
                    masks_list = [s.features.transparent_mask for s in candidates]
                    if len(candidates) < 3:
                        raise ValueError("Ít hơn 3 đường bao hợp lệ. Kiểm tra mặt nạ và vùng vật.")
                    # Keep the calibrated axis. Per-view recentering can erase real asymmetry.
                    reconstructor.roi_radius_m = max(s.effective_radius_m for s in candidates)
                    reconstructor.roi_z_max_m = max(s.effective_z_max_m for s in candidates)

                    def reconstruct(poses):
                        return reconstructor.reconstruct_360(
                            colors_bgr=[s.color_bgr for s in candidates],
                            depths_m=[s.depth_raw_m for s in candidates],
                            poses_cw=poses,
                            K=K,
                            object_masks=masks_list,
                            raw_depths_m=[s.depth_raw_m for s in candidates],
                            trusted_depth_masks=[s.features.measured_foreground_mask for s in candidates],
                            dist_coeffs=self.intrinsics.dist_coeffs,
                        )

                    try:
                        original = reconstruct([s.processing_pose for s in candidates])
                    except ValueError as exc:
                        if refinement is None or not refinement.accepted:
                            raise
                        original = None
                        original_error = exc

                    out_3d = original
                    refined = None
                    if refinement and refinement.accepted:
                        self.progressUpdated.emit(81, "Đang so sánh đường bao với tư thế hiệu chỉnh...")
                        poses = {s.index: pose for s, pose in zip(target_list, refinement.poses)}
                        try:
                            refined = reconstruct([poses[s.index] for s in candidates])
                        except ValueError:
                            if original is None:
                                raise original_error
                        refinement.accepted = _prefer_refined_pose(original, refined)
                        if refinement.accepted:
                            out_3d = refined
                            for sample in target_list:
                                sample.processing_pose = poses[sample.index]
                                sample.plane_depth_m = board.compute_table_plane_depth(
                                    *sample.depth_raw_m.shape, K, sample.processing_pose
                                )

                    diagnostics = out_3d.diagnostics
                    if refinement is not None:
                        diagnostics["original_pose_silhouette_iou"] = (
                            original.diagnostics["median_silhouette_iou"] if original is not None else None
                        )
                        diagnostics["refined_pose_silhouette_iou"] = (
                            refined.diagnostics["median_silhouette_iou"] if refined is not None else None
                        )
                    used_views = [candidates[i].label for i in diagnostics["used_indices"]]
                    rejected_views.update({candidates[i].label: reason
                                           for i, reason in diagnostics["rejected_indices"].items()})
                    diagnostics["per_view"] = {candidates[i].label: stats
                                               for i, stats in diagnostics["per_view"].items()}
                    active_sample = next((s for s in candidates if s is active_sample and s.label in used_views),
                                         candidates[diagnostics["used_indices"][0]])
                    mesh, pcd = out_3d.mesh, out_3d.point_cloud
                    mv = np.asarray(mesh.vertices)
                    h_cm = float(np.ptp(mv[:, 2]) * 100)
                    d_cm = float(max(np.ptp(mv[:, 0]), np.ptp(mv[:, 1])) * 100)
                    mode_tag = "góc bàn xoay ước lượng" if has_tt else "tư thế đã lưu"
                    status = "Đường bao đa góc" if diagnostics["passes_silhouette_check"] else "Bản dựng cần kiểm tra"
                    title_3d = f"{status} · {len(used_views)} ảnh · {mode_tag}"
                    self.progressUpdated.emit(88, "Đang chiếu bề mặt mesh trở lại từng ảnh...")
                    fronts = render_front_depths(
                        mesh, ((sample.depth_raw_m.shape, sample.processing_pose) for sample in multi_samples),
                        K, self.intrinsics.dist_coeffs,
                    )
                    for sample, front in zip(multi_samples, fronts):
                        restored = np.where(
                            (sample.features.transparent_mask > 0) | (front > 0),
                            front, sample.depth_raw_m,
                        )
                        sample.restoration = DepthRestorationResult(
                            restored, front, 1.0, 0.0, 0.0, diagnostics["method"]
                        )
                else:
                    self.progressUpdated.emit(82, "Đang dựng lưới 3D & đám mây điểm ảnh chụp...")
                    restore_sample(active_sample)
                    assert active_sample.features is not None and active_sample.restoration is not None
                    K_act = (active_sample.sample_intrinsics or self.intrinsics).K
                    reconstructor.depth_max_m = 1.85

                    if active_sample.pose_valid:
                        if self.asymmetric_1view:
                            mesh, h_cm, d_cm = build_asymmetric_surface_mesh_from_single_view(
                                active_sample.color_bgr,
                                active_sample.restoration.depth_restored_m,
                                active_sample.features.transparent_mask,
                                K_act,
                                active_sample.processing_pose,
                                max_radius_m=active_sample.effective_radius_m,
                                max_height_m=active_sample.effective_z_max_m,
                                midplane_depth_m=active_sample.restoration.midplane_depth_m,
                            )
                            title_3d = f"Ước lượng bề mặt từ 1 ảnh · {active_sample.label}"
                        else:
                            mesh, h_cm, d_cm = build_3d_revolution_mesh_from_single_view(
                                active_sample.color_bgr,
                                active_sample.features.transparent_mask,
                                K_act,
                                active_sample.processing_pose,
                                max_radius_m=active_sample.effective_radius_m,
                                max_height_m=active_sample.effective_z_max_m,
                                hollow_glass=self.hollow_glass,
                            )
                            title_3d = f"Ước lượng tròn xoay từ 1 ảnh · {active_sample.label}"

                    # 1. Reconstructed 3D Object Point Cloud (clean isolated 3D object)
                    if mesh is not None and len(mesh.vertices) > 100:
                        pcd = mesh.sample_points_uniformly(
                            number_of_points=min(35000, max(12000, len(mesh.vertices) * 3))
                        )
                    else:
                        pcd = reconstructor.single_view_point_cloud(
                            active_sample.color_bgr,
                            active_sample.restoration.depth_restored_m,
                            K_act,
                            active_sample.processing_pose if active_sample.pose_valid else None,
                            crop_workspace=active_sample.pose_valid,
                            object_mask=active_sample.features.transparent_mask,
                        )

                # 2. Build Captured Photo Point Clouds (BOTH Raw Camera & Restored Scene+Object!)
                if active_sample.features is not None and active_sample.restoration is not None:
                    K_sc = (active_sample.sample_intrinsics or self.intrinsics).K
                    T_sc = active_sample.processing_pose if active_sample.pose_valid else None
                    reconstructor.depth_max_m = 1.90

                    # (a) Raw Captured Camera Point Cloud (untouched sensor depth_raw_m)
                    raw_cloud = reconstructor.single_view_point_cloud(
                        active_sample.color_bgr,
                        active_sample.depth_raw_m,
                        K_sc,
                        T_sc,
                        crop_workspace=False,
                    )
                    if active_sample.pose_valid:
                        raw_cloud = _crop_scene_radius(raw_cloud, max_r_m=1.25)
                    scene_pcd_raw = raw_cloud
                    active_sample.scene_pcd_raw = raw_cloud

                    # (b) Restored Captured Photo Point Cloud (surrounding table/room + restored 3D object,
                    #     with penetrated IR ghost shadow behind the glass cleanly stripped!)
                    dil_obj = cv2.dilate(
                        active_sample.features.transparent_mask,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
                    )
                    d_bg_clean = np.where(dil_obj > 0, 0.0, active_sample.depth_raw_m).astype(np.float32)
                    bg_cloud = reconstructor.single_view_point_cloud(
                        active_sample.color_bgr,
                        d_bg_clean,
                        K_sc,
                        T_sc,
                        crop_workspace=False,
                    )
                    if active_sample.pose_valid:
                        bg_cloud = _crop_scene_radius(bg_cloud, max_r_m=1.25)

                    if pcd is not None and len(pcd.points) > 0:
                        scene_pcd_restored = bg_cloud + pcd
                    else:
                        scene_pcd_restored = bg_cloud
                    active_sample.scene_pcd_restored = scene_pcd_restored

            else:
                restore_sample(active_sample)
            if not is_multiview_360:
                used_views = [active_sample.label]

            self.progressUpdated.emit(100, "Hoàn tất!")
            self.finishedSuccess.emit(
                {
                    "active_sample": active_sample,
                    "mesh": mesh,
                    "pcd": pcd,
                    "scene_pcd_restored": scene_pcd_restored,
                    "scene_pcd_raw": scene_pcd_raw,
                    "height_cm": h_cm,
                    "diameter_cm": d_cm,
                    "title_3d": title_3d,
                    "is_multiview_360": is_multiview_360,
                    "used_views": used_views,
                    "rejected_views": rejected_views,
                    "pose_refinement": refinement,
                    "diagnostics": diagnostics,
                }
            )
        except Exception as exc:
            import traceback
            self.failedError.emit(f"{exc}\n{traceback.format_exc()}")
