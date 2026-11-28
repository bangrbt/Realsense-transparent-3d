"""Studio Figure Sub-Panels, Depth Profile Plots, and Documentation (Arial Regular Theme)."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

import os
import matplotlib
matplotlib.use("QtAgg")
from matplotlib import font_manager as _fm

# Ensure Matplotlib uses Liberation2 (metric-exact Arial Regular with full Vietnamese Unicode) over legacy v1
_LIB2_REGULAR = "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"
if os.path.exists(_LIB2_REGULAR):
    _fm.fontManager.ttflist = [
        f for f in _fm.fontManager.ttflist if "/truetype/liberation/" not in getattr(f, "fname", "")
    ]
    _fm.fontManager.addfont(_LIB2_REGULAR)

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
matplotlib.rcParams["font.weight"] = "normal"
matplotlib.rcParams["axes.titleweight"] = "normal"
matplotlib.rcParams["axes.labelweight"] = "normal"

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)


def bgr_to_qpixmap(img_bgr: np.ndarray, max_w: int = 0, max_h: int = 0) -> QPixmap:
    if img_bgr is None or img_bgr.size == 0:
        return QPixmap()
    if img_bgr.ndim == 2:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
    pix = QPixmap.fromImage(qimg)
    if max_w > 0 and max_h > 0:
        pix = pix.scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    return pix


def colorize_depth_turbo(depth_m: np.ndarray, d_min: float = 0.35, d_max: float = 1.25) -> np.ndarray:
    valid = depth_m > 0.05
    norm = np.clip((depth_m - d_min) / max(d_max - d_min, 1e-5), 0.0, 1.0)
    vis = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    vis[~valid] = (15, 23, 42)
    return vis


class _StudioSubplotCard(QFrame):
    """Clean Studio subplot card with Arial Regular typography."""

    def __init__(self, title: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("SubplotCard")
        self.setStyleSheet(
            """
            QFrame#SubplotCard {
                background-color: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 6px;
            }
            """
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(5)

        self.title_lbl = QLabel(title)
        self.title_lbl.setAlignment(Qt.AlignCenter)
        self.title_lbl.setStyleSheet(
            "font-family: \"Arial\"; font-weight: normal; font-size: 11px; "
            "color: #1e293b; background: #f8fafc; padding: 4px 6px; border: 1px solid #eef2f6; border-radius: 4px;"
        )
        self.img_lbl = QLabel("Chưa có dữ liệu")
        self.img_lbl.setAlignment(Qt.AlignCenter)
        self.img_lbl.setMinimumSize(200, 125)
        self.img_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.img_lbl.setStyleSheet(
            "font-family: \"Arial\"; font-weight: normal; "
            "background-color: #0f172a; color: #94a3b8; font-size: 11px; border: none; border-radius: 4px;"
        )

        lay.addWidget(self.title_lbl)
        lay.addWidget(self.img_lbl, 1)
        self._raw_bgr: Optional[np.ndarray] = None

    def set_image(self, img_bgr: np.ndarray) -> None:
        self._raw_bgr = img_bgr
        self._refresh_pixmap()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._raw_bgr is not None:
            self._refresh_pixmap()

    def _refresh_pixmap(self) -> None:
        if self._raw_bgr is None:
            return
        w = max(140, self.img_lbl.width() - 4)
        h = max(95, self.img_lbl.height() - 4)
        self.img_lbl.setPixmap(bgr_to_qpixmap(self._raw_bgr, w, h))


class FeaturesAnalysisTab(QWidget):
    """Step 2: 6-Channel Classical Image Processing (XLA) Feature Decomposition."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setStyleSheet("background-color: #ffffff;")
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        grid = QGridLayout()
        grid.setSpacing(8)
        self.card_rgb = _StudioSubplotCard("(a) Ảnh màu RGB & Khung vùng quét 3D")
        self.card_raw_d = _StudioSubplotCard("(b) Bản đồ độ sâu thô D455 (m)")
        self.card_holes = _StudioSubplotCard("(c) Lỗ hổng mất tia hồng ngoại (D_raw = 0)")
        self.card_bleed = _StudioSubplotCard("(d) Khúc xạ xuyên mặt bàn (D_raw > D_plane)")
        self.card_spec_edge = _StudioSubplotCard("(e) Điểm lóa phản xạ & Biên Scharr")
        self.card_mask = _StudioSubplotCard("(f) Mặt nạ tách vật trong suốt (GrabCut)")

        for idx, card in enumerate(
            [
                self.card_rgb,
                self.card_raw_d,
                self.card_holes,
                self.card_bleed,
                self.card_spec_edge,
                self.card_mask,
            ]
        ):
            grid.addWidget(card, idx // 3, idx % 3)

        root.addLayout(grid, 1)

        self.summary_bar = QLabel("Chỉ số đặc trưng: Chưa có dữ liệu")
        self.summary_bar.setStyleSheet(
            "font-family: \"Arial\"; font-weight: normal; font-size: 11px; "
            "color: #334155; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 5px; padding: 6px 12px;"
        )
        root.addWidget(self.summary_bar)

    def update_analysis(
        self,
        rgb_overlay: np.ndarray,
        depth_raw_m: np.ndarray,
        features,
        roi_mask: Optional[np.ndarray],
        plane_z_m: float,
        d_min: float,
        d_max: float,
    ) -> None:
        self.card_rgb.set_image(rgb_overlay)
        self.card_raw_d.set_image(colorize_depth_turbo(depth_raw_m, d_min, d_max))

        dim_rgb = (rgb_overlay.astype(np.float32) * 0.36).astype(np.uint8)
        hole_vis = dim_rgb.copy()
        hole_vis[features.hole_mask > 0] = (45, 45, 240)
        self.card_holes.set_image(hole_vis)

        bleed_vis = dim_rgb.copy()
        bleed_vis[features.refraction_bleed_mask > 0] = (230, 40, 230)
        self.card_bleed.set_image(bleed_vis)

        se_vis = dim_rgb.copy()
        se_vis[features.edge_map > 0] = (50, 235, 80)
        se_vis[features.specular_mask > 0] = (0, 255, 255)
        self.card_spec_edge.set_image(se_vis)

        mask_vis = dim_rgb.copy()
        fg = features.transparent_mask > 0
        mask_vis[fg] = np.clip(rgb_overlay[fg].astype(np.int32) + [45, 35, -20], 0, 255).astype(
            np.uint8
        )
        cnts, _ = cv2.findContours(
            features.transparent_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(mask_vis, cnts, -1, (255, 255, 0), 2, cv2.LINE_AA)
        self.card_mask.set_image(mask_vis)

        roi_px = max(int(np.count_nonzero(roi_mask)) if roi_mask is not None else depth_raw_m.size, 1)
        hole_pct = 100.0 * np.count_nonzero(features.hole_mask) / roi_px
        bleed_pct = 100.0 * np.count_nonzero(features.refraction_bleed_mask) / roi_px
        spec_px = int(np.count_nonzero(features.specular_mask))
        edge_pct = 100.0 * np.count_nonzero(features.edge_map) / roi_px
        mask_px = int(np.count_nonzero(features.transparent_mask))

        self.summary_bar.setText(
            f"Lỗ hổng IR: {hole_pct:.1f}%   •   Khúc xạ xuyên bàn: {bleed_pct:.1f}%   •   "
            f"Điểm lóa: {spec_px:,} px   •   Mật độ biên: {edge_pct:.1f}%   •   "
            f"Diện tích mặt nạ: {mask_px:,} px   •   Khoảng cách đế Z0: {plane_z_m:.3f} m"
        )


class DepthChartsTab(QWidget):
    """Step 3: Depth Restoration Maps & Scientific Cross-Section / Histogram Plots."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setStyleSheet("background-color: #ffffff;")
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        self.card_raw = _StudioSubplotCard("Depth thô từ RealSense")
        self.card_dl = _StudioSubplotCard("Depth ước lượng")
        self.card_rest = _StudioSubplotCard("Depth kết quả và đường cắt ngang")
        top_row.addWidget(self.card_raw)
        top_row.addWidget(self.card_dl)
        top_row.addWidget(self.card_rest)
        root.addLayout(top_row, 5)

        chart_frame = QFrame()
        chart_frame.setStyleSheet(
            "background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 6px;"
        )
        chart_lay = QVBoxLayout(chart_frame)
        chart_lay.setContentsMargins(6, 4, 6, 4)

        self.fig = Figure(figsize=(8.8, 3.0), dpi=100, facecolor="#ffffff")
        self.canvas = FigureCanvasQTAgg(self.fig)
        chart_lay.addWidget(self.canvas)
        root.addWidget(chart_frame, 5)

    def update_depth_charts(
        self,
        depth_raw_m: np.ndarray,
        dl_metric_m: np.ndarray,
        depth_restored_m: np.ndarray,
        transparent_mask: np.ndarray,
        plane_depth_m: Optional[np.ndarray],
        inlier_ratio: float,
        mode_used: str,
        d_min: float,
        d_max: float,
    ) -> None:
        from_mesh = mode_used.startswith("visual_hull")
        self.card_dl.title_lbl.setText("Bề mặt mesh chiếu về ảnh" if from_mesh else "Depth ước lượng")
        self.card_rest.title_lbl.setText("Depth cảnh có bề mặt mesh" if from_mesh else "Depth khôi phục")
        result_label = "Chiếu từ mesh" if from_mesh else "Depth khôi phục"
        self.card_raw.set_image(colorize_depth_turbo(depth_raw_m, d_min, d_max))
        self.card_dl.set_image(colorize_depth_turbo(dl_metric_m, d_min, d_max))

        rest_vis = colorize_depth_turbo(depth_restored_m, d_min, d_max)
        ys, xs = np.where(transparent_mask > 0)
        h, w = depth_raw_m.shape
        row_cut = int(np.median(ys)) if len(ys) > 20 else h // 2
        u0 = max(0, int(np.min(xs)) - 45) if len(xs) > 20 else w // 4
        u1 = min(w - 1, int(np.max(xs)) + 45) if len(xs) > 20 else 3 * w // 4

        cv2.line(rest_vis, (u0, row_cut), (u1, row_cut), (255, 255, 255), 2, cv2.LINE_AA)
        self.card_rest.set_image(rest_vis)

        self.fig.clear()
        ax1 = self.fig.add_subplot(1, 2, 1)
        ax2 = self.fig.add_subplot(1, 2, 2)

        u_axis = np.arange(u0, u1 + 1)
        raw_slice = depth_raw_m[row_cut, u0 : u1 + 1]
        rest_slice = depth_restored_m[row_cut, u0 : u1 + 1]

        ax1.plot(u_axis, raw_slice, "--", color="#ef4444", linewidth=1.3, label="Depth thô")
        if plane_depth_m is not None:
            plane_slice = plane_depth_m[row_cut, u0 : u1 + 1]
            ax1.plot(u_axis, plane_slice, ":", color="#10b981", linewidth=1.4, label="Mặt bàn đỡ")
        ax1.plot(u_axis, rest_slice, "-", color="#2563eb", linewidth=1.9, label=result_label)
        if len(xs) > 20:
            ax1.axvspan(int(np.min(xs)), int(np.max(xs)), color="#2563eb", alpha=0.09, label="Vùng vật thể")

        ax1.set_ylim(max(0.0, d_min - 0.15), min(2.8, d_max + 0.65))
        ax1.set_title(f"Mặt cắt độ sâu ngang (Dòng y = {row_cut} px)", fontsize=9.5, fontweight="normal")
        ax1.set_xlabel("Tọa độ ngang u (pixel)", fontsize=8.5)
        ax1.set_ylabel("Độ sâu Z (m)", fontsize=8.5)
        ax1.grid(True, linestyle=":", color="#cbd5e1")
        ax1.legend(loc="upper right", fontsize=8, frameon=True)

        mask_bool = (
            transparent_mask > 0
            if np.count_nonzero(transparent_mask) > 30
            else np.ones_like(depth_raw_m, dtype=bool)
        )
        raw_vals = depth_raw_m[mask_bool]
        rest_vals = depth_restored_m[mask_bool]
        bins = np.linspace(0.0, min(2.6, max(float(np.max(rest_vals)) + 0.3, 1.2)), 36)
        ax2.hist(raw_vals, bins=bins, color="#ef4444", alpha=0.50, label="Depth thô")
        ax2.hist(rest_vals, bins=bins, color="#2563eb", alpha=0.75, label=result_label)
        ax2.set_title(
            "Phân bố depth trong vùng vật" if from_mesh
            else f"Phân bố depth trong vùng vật (RANSAC {inlier_ratio*100:.0f}%)",
            fontsize=9.5,
            fontweight="normal",
        )
        ax2.set_xlabel("Độ sâu Z (m)", fontsize=8.5)
        ax2.set_ylabel("Số lượng điểm ảnh", fontsize=8.5)
        ax2.grid(True, linestyle=":", color="#cbd5e1")
        ax2.legend(loc="upper right", fontsize=8, frameon=True)

        self.fig.tight_layout()
        self.canvas.draw_idle()


class DocumentationTab(QWidget):
    """System Documentation Widget (Arial Regular)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        doc = QTextBrowser()
        doc.setStyleSheet(
            "background: #ffffff; border: none; padding: 14px; "
            "font-family: \"Arial\"; font-weight: normal; font-size: 12px; color: #1e293b;"
        )
        lay.addWidget(doc)
