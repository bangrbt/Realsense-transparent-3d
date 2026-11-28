"""Large Interactive Camera & Live Mask Canvas for Direct Object Selection (Arial Regular Studio Theme)."""

from __future__ import annotations

from typing import Optional, Set, Tuple

import cv2
import numpy as np

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget


class InteractiveCameraCanvas(QWidget):
    """
    Large aspect-correct 16:9 RGB Camera Canvas supporting:
      1. 'box' mode: Left-click & drag to select exact target object [x, y, w, h]
         (freezes frame while dragging for pixel-exact alignment).
      2. 'fg_brush' mode: Paint green '+' strokes to force object foreground.
      3. 'bg_brush' mode: Paint red '-' strokes (or Right-click drag anytime) to erase background.
    """

    boxSelected = Signal(tuple, object)       # ((x, y, w, h), frozen_packet)
    strokesUpdated = Signal(object, object)   # (fg_strokes_u8, bg_strokes_u8)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

        self.tool_mode: str = "box"  # "box" | "fg_brush" | "bg_brush"
        self.brush_radius_px: int = 9

        self._qimg: Optional[QImage] = None
        self._img_w: int = 848
        self._img_h: int = 480
        self._latest_pkt: Optional[dict] = None
        self._frozen_pkt: Optional[dict] = None

        # Active selection state in full camera coordinates (848x480)
        self.selected_bbox: Optional[Tuple[int, int, int, int]] = None
        self.fg_strokes = np.zeros((480, 848), dtype=np.uint8)
        self.bg_strokes = np.zeros((480, 848), dtype=np.uint8)

        # Mouse drag state
        self._dragging_box: bool = False
        self._painting_fg: bool = False
        self._painting_bg: bool = False
        self._drag_start_pt: Optional[QPointF] = None
        self._drag_curr_pt: Optional[QPointF] = None
        self._frozen_draw_rect: Optional[QRectF] = None

        self._covered_sectors: Set[int] = set()
        self._status_hint: str = (
            "Giữ chuột trái kéo khung từ đỉnh xuống chân vật chạm bàn   •   Chuột phải: Xóa nền thừa"
        )

        self._update_cursor()

    def set_tool_mode(self, mode: str) -> None:
        self.tool_mode = mode
        if mode == "box":
            self._status_hint = (
                "Kéo khung chuột trái bao trọn vật (từ miệng/nắp xuống đáy chạm bàn)   •   Chuột phải: Xóa nền"
            )
        elif mode == "fg_brush":
            self._status_hint = (
                "Cọ [+] Thêm vùng vật: Tô chuột trái vào vùng kính bị khuyết   •   Chuột phải: Xóa nền"
            )
        elif mode == "bg_brush":
            self._status_hint = (
                "Cọ [-] Xóa nền thừa: Tô chuột trái vào chi tiết thừa lọt trong khung chọn"
            )
        self._update_cursor()
        self.update()

    def _update_cursor(self) -> None:
        if self.tool_mode in ("box", "fg_brush", "bg_brush"):
            self.setCursor(Qt.CrossCursor)
        else:
            self.unsetCursor()

    def clear_selection(self) -> None:
        self.selected_bbox = None
        self.fg_strokes.fill(0)
        self.bg_strokes.fill(0)
        self._dragging_box = False
        self._painting_fg = False
        self._painting_bg = False
        self.set_tool_mode("box")
        self.update()

    def set_coverage_sectors(self, sectors: Set[int]) -> None:
        self._covered_sectors = set(sectors)
        self.update()

    def update_live_frame(self, vis_bgr: np.ndarray, pkt: Optional[dict] = None) -> None:
        if self._dragging_box:
            return  # Freeze display while user drags selection rectangle

        if vis_bgr is None or vis_bgr.size == 0:
            return
        h, w = vis_bgr.shape[:2]
        if (h, w) != (self._img_h, self._img_w):
            self._img_h, self._img_w = h, w
            self.fg_strokes = np.zeros((h, w), dtype=np.uint8)
            self.bg_strokes = np.zeros((h, w), dtype=np.uint8)

        disp = vis_bgr.copy()
        if np.any(self.fg_strokes > 0):
            disp[self.fg_strokes > 0] = (74, 222, 128)
        if np.any(self.bg_strokes > 0):
            disp[self.bg_strokes > 0] = (96, 96, 248)

        rgb = np.ascontiguousarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))
        self._qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        if pkt is not None:
            self._latest_pkt = pkt
        self.update()

    def _compute_image_rect(self) -> QRectF:
        if self._qimg is None or self._qimg.width() == 0 or self._qimg.height() == 0:
            return QRectF()
        avail_w = max(1.0, float(self.width()) - 4.0)
        avail_h = max(1.0, float(self.height()) - 4.0)
        scale = min(avail_w / self._qimg.width(), avail_h / self._qimg.height())
        rw = self._qimg.width() * scale
        rh = self._qimg.height() * scale
        return QRectF((self.width() - rw) * 0.5, (self.height() - rh) * 0.5, rw, rh)

    def _widget_to_image_xy(self, pos: QPointF, img_rect: QRectF) -> Tuple[int, int]:
        if img_rect.width() <= 1 or img_rect.height() <= 1:
            return 0, 0
        ix = int(np.clip((pos.x() - img_rect.x()) * self._img_w / img_rect.width(), 0, self._img_w - 1))
        iy = int(np.clip((pos.y() - img_rect.y()) * self._img_h / img_rect.height(), 0, self._img_h - 1))
        return ix, iy

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        bg_path = QPainterPath()
        bg_path.addRoundedRect(QRectF(self.rect()), 6.0, 6.0)
        painter.fillPath(bg_path, QColor("#0f172a"))

        img_rect = (
            self._frozen_draw_rect
            if (self._dragging_box and self._frozen_draw_rect)
            else self._compute_image_rect()
        )

        if self._qimg is not None and not img_rect.isEmpty():
            painter.drawImage(img_rect, self._qimg)

            # Active locked selection bounding box
            if self.selected_bbox is not None and not self._dragging_box:
                bx, by, bw, bh = self.selected_bbox
                sx = img_rect.width() / float(self._img_w)
                sy = img_rect.height() / float(self._img_h)
                r_locked = QRectF(
                    img_rect.x() + bx * sx,
                    img_rect.y() + by * sy,
                    bw * sx,
                    bh * sy,
                )
                painter.setPen(QPen(QColor("#38bdf8"), 1.8, Qt.DashLine))
                painter.setBrush(Qt.NoBrush)
                painter.drawRect(r_locked)

                # Clean corner squares
                painter.setBrush(QColor("#38bdf8"))
                painter.setPen(Qt.NoPen)
                for pt in (
                    r_locked.topLeft(),
                    r_locked.topRight(),
                    r_locked.bottomLeft(),
                    r_locked.bottomRight(),
                ):
                    painter.drawRect(QRectF(pt.x() - 3.5, pt.y() - 3.5, 7.0, 7.0))

            # Live rubber-band box while dragging
            if self._dragging_box and self._drag_start_pt is not None and self._drag_curr_pt is not None:
                rubber = QRectF(self._drag_start_pt, self._drag_curr_pt).normalized().intersected(img_rect)
                painter.fillRect(rubber, QColor(56, 189, 248, 36))
                painter.setPen(QPen(QColor("#38bdf8"), 2.0))
                painter.drawRect(rubber)
        else:
            painter.setFont(QFont("Arial", 11, QFont.Weight.Normal))
            painter.setPen(QColor("#94a3b8"))
            painter.drawText(
                self.rect(),
                Qt.AlignCenter,
                "Đang chờ luồng hình ảnh từ Intel RealSense D455...\n(Hoặc chọn dữ liệu mẫu ở cột bên phải để xem thử)",
            )

        # Sleek floating top instruction overlay bar (Arial Regular)
        pill_rect = QRectF(10.0, 8.0, max(120.0, self.width() - 20.0), 28.0)
        pill_path = QPainterPath()
        pill_path.addRoundedRect(pill_rect, 5.0, 5.0)
        painter.fillPath(pill_path, QColor(15, 23, 42, 190))
        painter.setFont(QFont("Arial", 9, QFont.Weight.Normal))
        painter.setPen(QColor("#f1f5f9"))
        painter.drawText(
            pill_rect.adjusted(12.0, 0.0, -12.0, 0.0),
            Qt.AlignVCenter | Qt.AlignLeft,
            self._status_hint,
        )

        # Bottom-right 24-sector 360° coverage ring (shown when sectors > 0)
        if self._covered_sectors:
            radar = QRectF(self.width() - 78, self.height() - 78, 62, 62)
            r_bg = QPainterPath()
            r_bg.addRoundedRect(radar.adjusted(-6, -6, 6, 6), 6.0, 6.0)
            painter.fillPath(r_bg, QColor(15, 23, 42, 205))
            painter.setPen(Qt.NoPen)
            for sec in range(24):
                painter.setBrush(QColor("#22c55e" if sec in self._covered_sectors else "#334155"))
                painter.drawPie(radar, sec * 15 * 16, 13 * 16)
            painter.setBrush(QColor("#0f172a"))
            painter.drawEllipse(radar.adjusted(16, 16, -16, -16))
            painter.setPen(QColor("#f8fafc"))
            painter.setFont(QFont("Arial", 8, QFont.Weight.Normal))
            pct = int(round(100.0 * len(self._covered_sectors) / 24.0))
            painter.drawText(radar, Qt.AlignCenter, f"{pct}%")

        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        img_rect = self._compute_image_rect()
        pos = event.position()
        if img_rect.isEmpty() or not img_rect.contains(pos):
            return

        if event.button() == Qt.RightButton and self.selected_bbox is not None:
            self._painting_bg = True
            self._apply_brush(pos, img_rect, is_fg=False)
            return

        if event.button() == Qt.LeftButton:
            if self.tool_mode == "box":
                self._dragging_box = True
                self._drag_start_pt = pos
                self._drag_curr_pt = pos
                self._frozen_draw_rect = img_rect
                self._frozen_pkt = self._latest_pkt
                self.update()
            elif self.tool_mode == "fg_brush":
                self._painting_fg = True
                self._apply_brush(pos, img_rect, is_fg=True)
            elif self.tool_mode == "bg_brush":
                self._painting_bg = True
                self._apply_brush(pos, img_rect, is_fg=False)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._dragging_box:
            self._drag_curr_pt = pos
            self.update()
        elif self._painting_fg:
            self._apply_brush(pos, self._compute_image_rect(), is_fg=True)
        elif self._painting_bg:
            self._apply_brush(pos, self._compute_image_rect(), is_fg=False)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging_box and event.button() == Qt.LeftButton:
            img_rect = self._frozen_draw_rect or self._compute_image_rect()
            rubber = QRectF(self._drag_start_pt, event.position()).normalized().intersected(img_rect)
            self._dragging_box = False

            if img_rect.width() > 5 and img_rect.height() > 5:
                sx = float(self._img_w) / img_rect.width()
                sy = float(self._img_h) / img_rect.height()
                bx = int(round((rubber.x() - img_rect.x()) * sx))
                by = int(round((rubber.y() - img_rect.y()) * sy))
                bw = int(round(rubber.width() * sx))
                bh = int(round(rubber.height() * sy))

                if bw >= 16 and bh >= 16:
                    self.selected_bbox = (bx, by, bw, bh)
                    self.fg_strokes.fill(0)
                    self.bg_strokes.fill(0)
                    self.boxSelected.emit((bx, by, bw, bh), self._frozen_pkt)
            self.update()

        elif (self._painting_fg or self._painting_bg) and event.button() in (
            Qt.LeftButton,
            Qt.RightButton,
        ):
            self._painting_fg = False
            self._painting_bg = False
            self.strokesUpdated.emit(self.fg_strokes.copy(), self.bg_strokes.copy())

    def _apply_brush(self, pos: QPointF, img_rect: QRectF, is_fg: bool) -> None:
        if img_rect.isEmpty():
            return
        ix, iy = self._widget_to_image_xy(pos, img_rect)
        if is_fg:
            cv2.circle(self.fg_strokes, (ix, iy), self.brush_radius_px, 255, -1)
            cv2.circle(self.bg_strokes, (ix, iy), self.brush_radius_px, 0, -1)
        else:
            cv2.circle(self.bg_strokes, (ix, iy), self.brush_radius_px, 255, -1)
            cv2.circle(self.fg_strokes, (ix, iy), self.brush_radius_px, 0, -1)
        self.update()
