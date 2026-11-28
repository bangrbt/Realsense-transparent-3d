#!/usr/bin/env python3
"""Read-only D455 live worker diagnostic, without opening a desktop window."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import cv2
import yaml
from PySide6.QtCore import QCoreApplication, QTimer

from src.gui.workers import CameraStreamWorker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=15)
    parser.add_argument("--snapshot-dir", type=Path)
    parser.add_argument("--rect", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--mode", choices=["turntable", "moving_camera"], default="moving_camera")
    args = parser.parse_args()
    app = QCoreApplication([])
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    worker = CameraStreamWorker(cfg)
    worker.scan_mode = args.mode
    counts = {"frames": 0, "selected_frames": 0, "valid_selected_poses": 0, "error": ""}

    def on_frame(packet):
        counts["frames"] += 1
        if args.rect and counts["frames"] == 1:
            worker.set_selection(tuple(args.rect), packet, 1)
        if packet["selection_ready"]:
            counts["selected_frames"] += 1
            counts["valid_selected_poses"] += int(packet["pose_ok"])
        if packet["selection_error"]:
            counts["error"] = packet["selection_error"]
        if counts["frames"] >= args.frames:
            if args.snapshot_dir:
                args.snapshot_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.snapshot_dir / "rgb.png"), packet["rgb_vis"])
                cv2.imwrite(str(args.snapshot_dir / "features.png"), packet["feat_vis"])
            counts.update({key: packet[key] for key in ("pose_source", "dist_m", "object_pixels", "sharpness", "tracking_inliers")})
            worker.request_stop()

    def on_error(message):
        counts["error"] = message
        worker.request_stop()

    def on_timeout():
        counts["error"] = "Timed out waiting for camera frames"
        worker.request_stop()

    worker.frameReady.connect(on_frame)
    worker.cameraError.connect(on_error)
    worker.finished.connect(app.quit)
    QTimer.singleShot(25000, on_timeout)
    worker.start()
    app.exec()
    worker.wait(6000)
    print(json.dumps(counts, indent=2, ensure_ascii=False))
    return int(bool(counts["error"]) or counts["frames"] < args.frames
               or bool(args.rect and not counts["valid_selected_poses"]))


if __name__ == "__main__":
    raise SystemExit(main())
