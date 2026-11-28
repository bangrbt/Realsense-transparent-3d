#!/usr/bin/env python3
"""Khởi chạy Giao diện Phần mềm D455 Transparent 3D Studio."""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
import sys
import yaml

os.environ.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

if not os.environ.get("DISPLAY"):
    for _sock in reversed(sorted(glob.glob("/tmp/.X11-unix/X*"))):
        if os.access(_sock, os.R_OK | os.W_OK):
            os.environ["DISPLAY"] = ":" + _sock.rsplit("X", 1)[-1]
            break

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Persist Triton / TorchInductor compiled kernels inside workspace models/ for instant 300ms Stereo GPU runs
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / "models" / ".triton_cache"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "models" / ".inductor_cache"))

# Import torch and cv2 BEFORE PySide6 so torch typing_extensions & Qt6 plugins load cleanly
import torch  # noqa: F401
import cv2  # noqa: F401
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
os.environ.pop("QT_PLUGIN_PATH", None)
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

from PySide6.QtCore import QTimer
from PySide6.QtGui import QColor, QFont, QPalette, QSurfaceFormat
from PySide6.QtWidgets import QApplication

from src.gui.studio_window import Transparent3DStudioWindow


def main() -> int:
    parser = argparse.ArgumentParser(description="D455 Transparent 3D Studio GUI")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "default.yaml",
    )
    parser.add_argument(
        "--snapshot-out",
        type=Path,
        default=None,
        help="Chụp ảnh kiểm tra giao diện tự động sau khi khởi tạo rồi tiếp tục chạy",
    )
    args = parser.parse_args()

    # Compatibility OpenGL 2.1 + 4x MSAA anti-aliasing for smooth 3D mesh edges
    fmt = QSurfaceFormat()
    fmt.setVersion(2, 1)
    fmt.setProfile(QSurfaceFormat.CompatibilityProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv)
    app.setApplicationName("D455 Transparent 3D Studio")
    app.setStyle("Fusion")

    # Global Arial Regular typography
    app_font = QFont("Arial", 10, QFont.Weight.Normal)
    app_font.setStyleHint(QFont.StyleHint.SansSerif)
    app.setFont(app_font)

    pal = QPalette()
    pal.setColor(QPalette.Window, QColor("#f1f5f9"))
    pal.setColor(QPalette.WindowText, QColor("#1e293b"))
    pal.setColor(QPalette.Base, QColor("#ffffff"))
    pal.setColor(QPalette.AlternateBase, QColor("#f8fafc"))
    pal.setColor(QPalette.Text, QColor("#1e293b"))
    pal.setColor(QPalette.Button, QColor("#ffffff"))
    pal.setColor(QPalette.ButtonText, QColor("#1e293b"))
    pal.setColor(QPalette.Highlight, QColor("#2563eb"))
    pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    app.setPalette(pal)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    win = Transparent3DStudioWindow(ROOT, cfg)
    win.show()

    if args.snapshot_out is not None:
        out_dir = args.snapshot_out
        out_dir.mkdir(parents=True, exist_ok=True)

        def _capture_tabs() -> None:
            names = [
                "step1_cam_select",
                "step2_xla_features",
                "step3_ml_depth",
                "step4_3d_model",
            ]
            for idx, name in enumerate(names):
                win._switch_stage_tab(idx)
                app.processEvents()
                win.grab().save(str(out_dir / f"ui_{name}.png"))
            win._switch_stage_tab(0)
            app.processEvents()
            print(f"[OK] Đã lưu ảnh chụp 4 màn hình giao diện tại: {out_dir}")

        QTimer.singleShot(4200, _capture_tabs)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
