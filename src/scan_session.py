"""Persist each accepted view before counting it towards scan coverage."""

import json
from pathlib import Path

import cv2
import numpy as np


class ScanSessionWriter:
    def __init__(self, directory: Path, intrinsics, mode: str):
        self.directory = Path(directory)
        self.records = []
        self.directory.mkdir(parents=True, exist_ok=False)
        for sub in ("color", "depth_raw", "roi", "ir", "ir_right", "background", "fg", "bg"):
            (self.directory / sub).mkdir()
        self.intrinsics_dict = intrinsics.to_dict()
        self._write_json("intrinsics.json", self.intrinsics_dict)
        self._write_json("scan_info.json", {"mode": mode, "coverage_type": "azimuth_24_sectors",
                                           "depth_unit": "millimeters", "version": 1})

    def _write_json(self, name, data):
        path = self.directory / name
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)

    def append(self, sample):
        stem = f"{len(self.records):04d}"
        depth = np.nan_to_num(sample.depth_raw_m, nan=0.0, posinf=0.0, neginf=0.0)
        images = {f"color/{stem}.png": sample.color_bgr,
                  f"depth_raw/{stem}.png": np.clip(np.rint(depth * 1000), 0, 65535).astype(np.uint16)}
        if sample.roi_mask is not None:
            images[f"roi/{stem}.png"] = sample.roi_mask
        if sample.ir_left is not None:
            images[f"ir/{stem}.png"] = sample.ir_left
        for directory, attr in (("ir_right", "ir_right"), ("background", "bg_color_bgr"),
                                ("fg", "fg_strokes"), ("bg", "bg_strokes")):
            array = getattr(sample, attr, None)
            if array is not None and np.any(array):
                images[f"{directory}/{stem}.png"] = array
        for name, array in images.items():
            if not cv2.imwrite(str(self.directory / name), array):
                raise OSError(f"Không lưu được {name}")
        record = {"stem": stem, "pose_valid": sample.pose_valid,
                  "is_aruco_pose": sample.is_aruco_pose, "pose_source": sample.pose_source,
                  "pose_frame_id": sample.pose_frame_id,
                  "T_cam_from_world": sample.T_cam_from_world.tolist(),
                  "azimuth_deg": sample.azimuth_deg, "camera_distance_m": sample.camera_distance_m,
                  "effective_radius_m": sample.effective_radius_m,
                  "effective_z_max_m": sample.effective_z_max_m,
                  "is_turntable_pose": getattr(sample, "is_turntable_pose", False),
                  "turntable_angle_deg": getattr(sample, "turntable_angle_deg", 0.0),
                  "user_box_xywh": getattr(sample, "user_box_xywh", None),
                  "reprojection_error_px": getattr(sample, "reprojection_error_px", None)}
        # Publish the manifest last. Failed writes never advance progress.
        self._write_json("frames.json", self.records + [record])
        self.records.append(record)


def read_scan_images(directory, stem, masks_dir=None):
    """Read a manifest view and optional image channels from old and new scans."""
    channels = (("color", "color_bgr", cv2.IMREAD_COLOR),
                ("depth_raw", "depth_raw_m", cv2.IMREAD_UNCHANGED),
                ("roi", "roi_mask", cv2.IMREAD_GRAYSCALE),
                ("ir", "ir_left", cv2.IMREAD_GRAYSCALE),
                ("ir_right", "ir_right", cv2.IMREAD_GRAYSCALE),
                ("background", "bg_color_bgr", cv2.IMREAD_COLOR),
                ("fg", "fg_strokes", cv2.IMREAD_GRAYSCALE),
                ("bg", "bg_strokes", cv2.IMREAD_GRAYSCALE))
    images = {}
    for subdir, channel, mode in channels:
        path = directory / subdir / f"{stem}.png"
        images[channel] = cv2.imread(str(path), mode) if path.is_file() else None
        if path.is_file() and images[channel] is None:
            raise ValueError(f"Không đọc được ảnh {path}")
    color, depth = images["color_bgr"], images["depth_raw_m"]
    if color is None or depth is None or depth.ndim != 2 or color.shape[:2] != depth.shape:
        raise ValueError(f"Cặp ảnh RGB-D thiếu hoặc không hợp lệ ở khung {stem}")
    images["depth_raw_m"] = depth.astype(np.float32) / 1000.0
    mask_dirs = [directory / "masks_refined", directory / "masks"]
    if masks_dir is not None:
        mask_dirs.insert(0, masks_dir)
    for mask_dir in mask_dirs:
        path = mask_dir / f"{stem}.png"
        if path.is_file():
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != depth.shape:
                raise ValueError(f"Mặt nạ không khớp ảnh ở {path}")
            images["silhouette_mask"] = mask
            break
    return images
