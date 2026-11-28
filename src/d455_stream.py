"""Multi-Camera Intel RealSense (D455 & D435i) Controller with Dual-IR Stereo Capture."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import pyrealsense2 as rs
except ImportError as exc:
    rs = None
    _RS_IMPORT_ERROR = exc
else:
    _RS_IMPORT_ERROR = None


@dataclass
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    coeffs: list[float]
    depth_scale: float
    model: str = "RealSense D455"
    serial: str = ""
    usb_type: str = ""
    firmware: str = ""
    ir_fx: float = 0.0
    ir_fy: float = 0.0
    ir_cx: float = 0.0
    ir_cy: float = 0.0
    ir_baseline_m: float = 0.0
    T_color_from_ir_left: Optional[list[list[float]]] = None

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @property
    def K_ir(self) -> np.ndarray:
        if self.ir_fx > 1.0 and self.ir_fy > 1.0:
            return np.array(
                [
                    [self.ir_fx, 0.0, self.ir_cx],
                    [0.0, self.ir_fy, self.ir_cy],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
        return self.K

    @property
    def T_color_ir_mat(self) -> np.ndarray:
        if self.T_color_from_ir_left is not None:
            return np.array(self.T_color_from_ir_left, dtype=np.float64)
        return np.eye(4, dtype=np.float64)

    @property
    def is_d435_family(self) -> bool:
        m = self.model.lower()
        if "435" in m or "415" in m or "405" in m:
            return True
        if 0.010 < self.ir_baseline_m < 0.068:
            return True
        return False

    @property
    def optimal_z_range_m(self) -> Tuple[float, float]:
        """Return (min_optimal_m, max_optimal_m) tailored to D435i (50mm) vs D455 (95mm)."""
        if self.is_d435_family:
            return (0.24, 0.62)
        return (0.48, 0.92)

    @property
    def dist_coeffs(self) -> np.ndarray:
        return np.array(self.coeffs, dtype=np.float64)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "CameraIntrinsics":
        valid_keys = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


@dataclass
class RGBDFrame:
    color_bgr: np.ndarray                 # (H, W, 3) uint8 BGR
    depth_raw: np.ndarray                 # (H, W) uint16 aligned to color
    depth_m: np.ndarray                   # (H, W) float32 in meters, 0.0 where invalid
    ir_left: Optional[np.ndarray]         # (H, W) uint8 rectified Left IR (stream 1)
    timestamp_ms: float
    frame_number: int
    ir_right: Optional[np.ndarray] = None # (H, W) uint8 rectified Right IR (stream 2)
    emitter_was_off: bool = False         # True if IR pair was captured with dot emitter OFF


def check_realsense_devices() -> List[Dict[str, str]]:
    """Return metadata for all connected Intel RealSense devices (D455, D435i, etc.)."""
    if rs is None:
        raise RuntimeError(f"Chưa cài đặt pyrealsense2: {_RS_IMPORT_ERROR}")
    ctx = rs.context()
    devices_info: List[Dict[str, str]] = []
    for dev in ctx.query_devices():
        info = {}
        for key, enum_val in [
            ("name", rs.camera_info.name),
            ("serial", rs.camera_info.serial_number),
            ("firmware", rs.camera_info.firmware_version),
            ("usb_type", rs.camera_info.usb_type_descriptor),
            ("product_line", rs.camera_info.product_line),
            ("physical_port", rs.camera_info.physical_port),
        ]:
            info[key] = dev.get_info(enum_val) if dev.supports(enum_val) else "N/A"
        devices_info.append(info)
    return devices_info


class D455Camera:
    """
    Unified High-Performance Controller for Intel RealSense D455 & D435i:
      - Supports hot-selecting specific device by serial or model ('auto', 'd455', 'd435i')
      - Streams aligned RGB-D + calibrated Left/Right Rectified Stereo IR at 30 FPS
      - Supports dual-illumination capture (Active-IR table depth + Emitter-OFF clean glass stereo)
    """

    def __init__(
        self,
        width: int = 848,
        height: int = 480,
        fps: int = 30,
        enable_ir: bool = True,
        enable_stereo_ir: bool = True,
        emitter_enabled: int = 1,
        visual_preset: str = "default",
        warmup_frames: int = 12,
        device_serial: Optional[str] = None,
        preferred_model: str = "auto",
    ) -> None:
        if rs is None:
            raise RuntimeError(f"Không thể import pyrealsense2: {_RS_IMPORT_ERROR}")

        self.width = width
        self.height = height
        self.fps = fps
        self.enable_ir = enable_ir
        self.enable_stereo_ir = enable_stereo_ir
        self._emitter_enabled = emitter_enabled
        self._requested_preset = visual_preset.lower()
        self.warmup_frames = warmup_frames
        self.device_serial = device_serial.strip() if device_serial else None
        self.preferred_model = preferred_model.lower().strip()

        self.pipeline: Optional[rs.pipeline] = None
        self.profile: Optional[rs.pipeline_profile] = None
        self.align: Optional[rs.align] = None
        self.depth_sensor: Optional[rs.sensor] = None
        self.intrinsics: Optional[CameraIntrinsics] = None
        self._available_presets: List[Tuple[float, str]] = []
        self._preset_idx: int = 0
        self._stereo_ir_active: bool = False

    def _select_target_device(self, devices: List[Dict[str, str]]) -> Dict[str, str]:
        if self.device_serial:
            for d in devices:
                if d.get("serial") == self.device_serial:
                    return d
            raise RuntimeError(
                f"Không tìm thấy camera RealSense có Serial '{self.device_serial}'. "
                f"Thiết bị hiện có: {[d.get('name') + ' (' + d.get('serial', '') + ')' for d in devices]}"
            )

        if self.preferred_model in ("d455", "455"):
            for d in devices:
                if "455" in d.get("name", "").lower():
                    return d
            raise RuntimeError("Chưa cắm camera Intel RealSense D455 vào cổng USB!")

        if self.preferred_model in ("d435i", "d435", "435"):
            for d in devices:
                if "435" in d.get("name", "").lower():
                    return d
            raise RuntimeError("Chưa cắm camera Intel RealSense D435 / D435i vào cổng USB!")

        return devices[0]

    def start(self) -> CameraIntrinsics:
        devices = check_realsense_devices()
        if not devices:
            raise RuntimeError(
                "Không tìm thấy camera RealSense nào (D455 / D435i)! Hãy kiểm tra cáp USB 3.0+."
            )

        dev_info = self._select_target_device(devices)
        chosen_serial = dev_info.get("serial", "")

        # Try starting with both Left IR (1) and Right IR (2) first; fallback to Left IR if USB2
        for try_stereo in ([True, False] if (self.enable_ir and self.enable_stereo_ir) else [False]):
            pipe = rs.pipeline()
            cfg = rs.config()
            if chosen_serial and chosen_serial != "N/A":
                cfg.enable_device(chosen_serial)
            cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
            cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
            if self.enable_ir:
                cfg.enable_stream(rs.stream.infrared, 1, self.width, self.height, rs.format.y8, self.fps)
                if try_stereo:
                    cfg.enable_stream(rs.stream.infrared, 2, self.width, self.height, rs.format.y8, self.fps)
            try:
                self.profile = pipe.start(cfg)
                self.pipeline = pipe
                self._stereo_ir_active = try_stereo
                break
            except Exception:
                if not try_stereo:
                    raise

        assert self.profile is not None and self.pipeline is not None
        self.align = rs.align(rs.stream.color)

        dev = self.profile.get_device()
        self.depth_sensor = dev.first_depth_sensor()
        depth_scale = float(self.depth_sensor.get_depth_scale())

        # Minimize internal frame queue to guarantee zero-latency 30 FPS streaming
        for sensor in dev.query_sensors():
            if sensor.supports(rs.option.frames_queue_size):
                try:
                    sensor.set_option(rs.option.frames_queue_size, 2.0)
                except Exception:
                    pass

        self._available_presets = []
        if self.depth_sensor.supports(rs.option.visual_preset):
            opt_range = self.depth_sensor.get_option_range(rs.option.visual_preset)
            val = opt_range.min
            while val <= opt_range.max:
                desc = self.depth_sensor.get_option_value_description(
                    rs.option.visual_preset, val
                )
                if desc and desc.lower() != "custom":
                    self._available_presets.append((val, desc))
                val += opt_range.step if opt_range.step > 0 else 1.0
            self.set_visual_preset_by_name(self._requested_preset)

        self.set_emitter(bool(self._emitter_enabled))

        color_stream = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        c_intr = color_stream.get_intrinsics()

        ir_fx, ir_fy, ir_cx, ir_cy = 0.0, 0.0, 0.0, 0.0
        baseline_m = 0.095 if "455" in dev_info.get("name", "") else 0.050
        T_c_ir = np.eye(4, dtype=np.float64)

        if self.enable_ir:
            try:
                ir1_stream = self.profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
                i_intr = ir1_stream.get_intrinsics()
                ir_fx, ir_fy = float(i_intr.fx), float(i_intr.fy)
                ir_cx, ir_cy = float(i_intr.ppx), float(i_intr.ppy)

                extr_c = ir1_stream.get_extrinsics_to(color_stream)
                T_c_ir[:3, :3] = np.array(extr_c.rotation, dtype=np.float64).reshape(3, 3, order="F")
                T_c_ir[:3, 3] = np.array(extr_c.translation, dtype=np.float64)

                if self._stereo_ir_active:
                    ir2_stream = self.profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
                    extr_lr = ir2_stream.get_extrinsics_to(ir1_stream)
                    b_meas = float(np.linalg.norm(extr_lr.translation))
                    if 0.015 < b_meas < 0.200:
                        baseline_m = b_meas
            except Exception:
                pass

        self.intrinsics = CameraIntrinsics(
            width=c_intr.width,
            height=c_intr.height,
            fx=float(c_intr.fx),
            fy=float(c_intr.fy),
            cx=float(c_intr.ppx),
            cy=float(c_intr.ppy),
            coeffs=[float(c) for c in c_intr.coeffs],
            depth_scale=depth_scale,
            model=dev_info.get("name", "Intel RealSense"),
            serial=chosen_serial,
            usb_type=dev_info.get("usb_type", ""),
            firmware=dev_info.get("firmware", ""),
            ir_fx=ir_fx,
            ir_fy=ir_fy,
            ir_cx=ir_cx,
            ir_cy=ir_cy,
            ir_baseline_m=baseline_m,
            T_color_from_ir_left=T_c_ir.tolist(),
        )

        for _ in range(self.warmup_frames):
            self.pipeline.wait_for_frames(5000)

        return self.intrinsics

    def set_emitter(self, enabled: bool) -> bool:
        if self.depth_sensor and self.depth_sensor.supports(rs.option.emitter_enabled):
            self.depth_sensor.set_option(rs.option.emitter_enabled, 1.0 if enabled else 0.0)
            self._emitter_enabled = 1 if enabled else 0
        return bool(self._emitter_enabled)

    @property
    def emitter_enabled(self) -> bool:
        return bool(self._emitter_enabled)

    @property
    def stereo_ir_active(self) -> bool:
        return self._stereo_ir_active

    @property
    def current_preset_name(self) -> str:
        if not self._available_presets:
            return "Unknown"
        return self._available_presets[self._preset_idx][1]

    def set_visual_preset_by_name(self, target: str) -> str:
        if not self._available_presets or not self.depth_sensor:
            return "Unknown"
        norm_target = target.lower().replace("_", " ").strip()
        for idx, (val, desc) in enumerate(self._available_presets):
            if norm_target in desc.lower():
                self.depth_sensor.set_option(rs.option.visual_preset, val)
                self._preset_idx = idx
                return desc
        return self.current_preset_name

    def cycle_visual_preset(self) -> str:
        if not self._available_presets or not self.depth_sensor:
            return "Unknown"
        self._preset_idx = (self._preset_idx + 1) % len(self._available_presets)
        val, desc = self._available_presets[self._preset_idx]
        self.depth_sensor.set_option(rs.option.visual_preset, val)
        return desc

    def read_frame(self, timeout_ms: int = 5000, grab_latest: bool = True) -> RGBDFrame:
        if self.pipeline is None or self.align is None or self.intrinsics is None:
            raise RuntimeError("Camera chưa được khởi động (gọi start() trước).")

        frames = self.pipeline.wait_for_frames(timeout_ms)
        if grab_latest:
            while True:
                newer = self.pipeline.poll_for_frames()
                if not newer or not newer.get_color_frame() or not newer.get_depth_frame():
                    break
                frames = newer

        ir_left_img: Optional[np.ndarray] = None
        ir_right_img: Optional[np.ndarray] = None
        if self.enable_ir:
            ir1 = frames.get_infrared_frame(1)
            if ir1:
                ir_left_img = np.asanyarray(ir1.get_data()).copy()
            if self._stereo_ir_active:
                ir2 = frames.get_infrared_frame(2)
                if ir2:
                    ir_right_img = np.asanyarray(ir2.get_data()).copy()

        aligned_frames = self.align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("Không nhận được khung hình Color/Depth hợp lệ từ RealSense.")

        color_bgr = np.asanyarray(color_frame.get_data()).copy()
        depth_raw = np.asanyarray(depth_frame.get_data()).copy()
        depth_m = depth_raw.astype(np.float32) * self.intrinsics.depth_scale

        return RGBDFrame(
            color_bgr=color_bgr,
            depth_raw=depth_raw,
            depth_m=depth_m,
            ir_left=ir_left_img,
            ir_right=ir_right_img,
            emitter_was_off=not bool(self._emitter_enabled),
            timestamp_ms=float(color_frame.get_timestamp()),
            frame_number=int(color_frame.get_frame_number()),
        )

    def capture_dual_illumination_frame(self) -> RGBDFrame:
        """
        Capture a hybrid Active+Passive frame in ~75ms:
          - Active IR ON provides dense raw depth on flat tabletop/background
          - Passive IR OFF provides dot-free rectified (ir_left, ir_right) for FoundationStereo on glass!
        """
        was_on = self.emitter_enabled
        active_frame = self.read_frame(grab_latest=True)
        if not self._stereo_ir_active or not was_on:
            return active_frame

        try:
            self.set_emitter(False)
            # Drain 2 sensor exposure cycles (~65ms at 30Hz) so laser dots vanish completely
            for _ in range(2):
                self.pipeline.wait_for_frames(1000)
            passive_frame = self.read_frame(grab_latest=True)
            active_frame.ir_left = passive_frame.ir_left
            active_frame.ir_right = passive_frame.ir_right
            active_frame.color_bgr = passive_frame.color_bgr
            active_frame.emitter_was_off = True
        except Exception:
            pass
        finally:
            if was_on:
                self.set_emitter(True)
        return active_frame

    def stop(self) -> None:
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                pass
            self.pipeline = None

    def __enter__(self) -> "D455Camera":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


RealSenseCamera = D455Camera
