"""Aspect-correct camera preview with rectangle selection on a frozen frame."""

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

import cv2


class LiveScanView(QWidget):
    selectionChosen = Signal(tuple, dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(380, 240)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self._image = None
        self._packet = None
        self._selecting = False
        self._start = None
        self._end = None
        self._frozen_rect = None
        self._coverage = set()

    def begin_selection(self):
        self._selecting = True
        self._start = self._end = self._frozen_rect = None
        self.setCursor(Qt.CrossCursor)
        self.update()

    def cancel_selection(self):
        self._selecting = False
        self._start = self._end = self._frozen_rect = None
        self.unsetCursor()
        self.update()

    def clear(self):
        self.cancel_selection()
        self._image = self._packet = None
        self.update()

    def set_packet(self, packet):
        if self._start is not None:
            return
        # Selection must refer to this exact frame, including its pose.
        self._packet = packet
        rgb = cv2.cvtColor(packet["rgb_vis"], cv2.COLOR_BGR2RGB)
        self._image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
        self.update()

    def set_coverage(self, covered):
        self._coverage = set(covered)
        self.update()

    def image_rect(self):
        if self._image is None:
            return QRectF()
        scale = min(self.width() / self._image.width(), self.height() / self._image.height())
        w, h = self._image.width() * scale, self._image.height() * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#111b26"))
        painter.setRenderHint(QPainter.Antialiasing)
        if self._image is not None:
            painter.drawImage(self._frozen_rect if self._start is not None else self.image_rect(), self._image)
        else:
            painter.setPen(QColor("#c7d5e2"))
            painter.drawText(self.rect(), Qt.AlignCenter, "Kết nối D455 để chọn và quét vật thể")
        if self._start is not None and self._end is not None:
            selected = QRectF(self._start, self._end).normalized().intersected(self._frozen_rect)
            painter.fillRect(selected, QColor(30, 210, 170, 35))
            painter.setPen(QPen(QColor("#35f1b6"), 2))
            painter.drawRect(selected)
        painter.setPen(QColor("#ffffff"))
        if self._selecting:
            painter.fillRect(8, 8, min(600, self.width() - 16), 30, QColor(0, 0, 0, 180))
            painter.drawText(18, 28, "Kéo khung từ đỉnh đến chân vật chạm bàn • Esc để hủy")
        radar = QRectF(self.width() - 87, self.height() - 87, 72, 72)
        painter.fillRect(radar.adjusted(-5, -5, 5, 5), QColor(10, 20, 30, 200))
        painter.setPen(Qt.NoPen)
        for sector in range(24):
            painter.setBrush(QColor("#28c99a" if sector in self._coverage else "#425466"))
            painter.drawPie(radar, sector * 15 * 16, 13 * 16)

    def mousePressEvent(self, event):
        if self._selecting and event.button() == Qt.LeftButton and self.image_rect().contains(event.position()):
            self._start = self._end = event.position()
            self._frozen_rect = self.image_rect()
            self.setFocus()
            self.update()

    def mouseMoveEvent(self, event):
        if self._start is not None:
            self._end = event.position()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.LeftButton or self._start is None:
            return
        rect = QRectF(self._start, event.position()).normalized().intersected(self._frozen_rect)
        image_rect = self._frozen_rect
        sx, sy = self._image.width() / image_rect.width(), self._image.height() / image_rect.height()
        chosen = (round((rect.x() - image_rect.x()) * sx), round((rect.y() - image_rect.y()) * sy),
                  round(rect.width() * sx), round(rect.height() * sy))
        packet = self._packet
        self.cancel_selection()
        if chosen[2] >= 12 and chosen[3] >= 12:
            self.selectionChosen.emit(chosen, packet)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.cancel_selection()
        else:
            super().keyPressEvent(event)
