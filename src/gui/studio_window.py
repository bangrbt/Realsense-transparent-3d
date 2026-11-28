"""RealSense Studio for single-frame previews and calibrated multi-view scans."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import open3d as o3d

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.board_pose import ArucoRingBoard
from src.d455_stream import CameraIntrinsics, check_realsense_devices
from src.gui.analysis_tabs import (
    DepthChartsTab,
    FeaturesAnalysisTab,
    bgr_to_qpixmap,
)
from src.gui.gl_viewport import GL3DViewport
from src.gui.interactive_cam_view import InteractiveCameraCanvas
from src.gui.workers import (
    CameraStreamWorker,
    CapturedSample,
    ProcessingWorker,
    make_turntable_pose,
    load_scan_samples,
)
from src.object_selector import SelectedObjectTarget, build_selected_object_target
from src.scan_session import ScanSessionWriter


FONT_STACK = '"Arial"'


def _make_studio_card(step_num: str, title: str) -> tuple[QFrame, QVBoxLayout]:
    """Create a sleek Studio workflow card using Arial Regular."""
    card = QFrame()
    card.setObjectName("StudioCard")
    card.setStyleSheet(
        """
        QFrame#StudioCard {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 7px;
        }
        """
    )
    lay = QVBoxLayout(card)
    lay.setContentsMargins(11, 9, 11, 10)
    lay.setSpacing(6)

    hdr_row = QHBoxLayout()
    hdr_row.setContentsMargins(0, 0, 0, 3)
    hdr_row.setSpacing(8)

    badge = QLabel(step_num)
    badge.setFixedSize(20, 20)
    badge.setAlignment(Qt.AlignCenter)
    badge.setStyleSheet(
        f"font-family: {FONT_STACK}; font-weight: normal; font-size: 11px; "
        "background-color: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; border-radius: 10px;"
    )

    hdr_lbl = QLabel(title)
    hdr_lbl.setStyleSheet(
        f"font-family: {FONT_STACK}; font-weight: normal; font-size: 12px; color: #0f172a; border: none;"
    )

    hdr_row.addWidget(badge)
    hdr_row.addWidget(hdr_lbl, 1)
    lay.addLayout(hdr_row)

    sep = QFrame()
    sep.setFixedHeight(1)
    sep.setStyleSheet("background-color: #f1f5f9; border: none;")
    lay.addWidget(sep)
    return card, lay


def _make_inspector_panel(title: str, content: QWidget) -> QFrame:
    outer = QFrame()
    outer.setObjectName("InspectorBox")
    outer.setStyleSheet(
        "QFrame#InspectorBox { background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 7px; }"
    )
    lay = QVBoxLayout(outer)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)

    hdr = QLabel(f"   {title}")
    hdr.setFixedHeight(27)
    hdr.setStyleSheet(
        f"background-color: #f8fafc; color: #0f172a; font-family: {FONT_STACK}; "
        "font-size: 11.5px; font-weight: normal; border-bottom: 1px solid #e2e8f0; "
        "border-top-left-radius: 7px; border-top-right-radius: 7px;"
    )
    lay.addWidget(hdr)
    lay.addWidget(content, 1)
    return outer


class Transparent3DStudioWindow(QMainWindow):
    """
    Production 3D Transparent Object Studio (Arial Regular Typography):
      - Seamless Dual-Camera Switching: Intel RealSense D455 (95mm) <-> D435i (50mm)
      - RGB silhouette fusion with multi-view raw-depth validation
      - Markerless (No ArUco Required) & ArUco Ring 360° Scanning
    """

    def __init__(self, root_dir: Path, cfg: Dict) -> None:
        super().__init__()
        self.root_dir = root_dir
        self.cfg = cfg

        self.setWindowTitle(
            "RealSense 3D Studio (D455 / D435i) — Quét & Tái tạo Vật thể Trong suốt"
        )
        self.resize(1550, 920)
        self.setMinimumSize(1280, 780)
        self.setStyleSheet(
            f"""
            QMainWindow {{
                background-color: #f1f5f9;
                font-family: {FONT_STACK};
                font-weight: normal;
            }}
            QWidget {{
                font-family: {FONT_STACK};
                font-weight: normal;
            }}
            QLabel {{
                font-family: {FONT_STACK};
                font-size: 11px;
                font-weight: normal;
                color: #334155;
            }}
            QCheckBox {{
                font-family: {FONT_STACK};
                font-size: 11px;
                font-weight: normal;
                color: #334155;
                spacing: 6px;
            }}
            QComboBox, QSpinBox {{
                background-color: #ffffff;
                color: #1e293b;
                border: 1px solid #cbd5e1;
                border-radius: 5px;
                padding: 3px 7px;
                font-family: {FONT_STACK};
                font-size: 11px;
                font-weight: normal;
                min-height: 21px;
            }}
            QComboBox:hover, QSpinBox:hover {{
                border-color: #94a3b8;
            }}
            QPushButton {{
                background-color: #ffffff;
                color: #1e293b;
                border: 1px solid #cbd5e1;
                border-radius: 5px;
                padding: 5px 9px;
                font-family: {FONT_STACK};
                font-size: 11px;
                font-weight: normal;
            }}
            QPushButton:hover {{
                background-color: #f8fafc;
                border-color: #2563eb;
                color: #1d4ed8;
            }}
            QPushButton:pressed {{
                background-color: #eff6ff;
            }}
            QPushButton:checked {{
                background-color: #2563eb;
                color: #ffffff;
                border: 1px solid #1d4ed8;
            }}
            QPushButton:disabled {{
                background-color: #f1f5f9;
                color: #94a3b8;
                border-color: #e2e8f0;
            }}
            QSlider::groove:horizontal {{
                border: none;
                height: 4px;
                background: #e2e8f0;
                border-radius: 2px;
            }}
            QSlider::sub-page:horizontal {{
                background: #2563eb;
                border-radius: 2px;
            }}
            QSlider::handle:horizontal {{
                background: #ffffff;
                border: 2px solid #2563eb;
                width: 12px;
                height: 12px;
                margin: -5px 0;
                border-radius: 7px;
            }}
            QSplitter::handle {{
                background-color: transparent;
                width: 6px;
                height: 6px;
            }}
            """
        )

        self.cam_worker: Optional[CameraStreamWorker] = None
        self.proc_worker: Optional[ProcessingWorker] = None
        self.latest_live_packet: Optional[Dict] = None
        self.selected_target: Optional[SelectedObjectTarget] = None
        self._pending_camera_restart: bool = False

        self.intrinsics = CameraIntrinsics(
            width=848,
            height=480,
            fx=419.84,
            fy=419.35,
            cx=424.21,
            cy=240.30,
            coeffs=[0.0] * 5,
            depth_scale=0.001,
        )

        self.samples: List[CapturedSample] = []
        self.selected_sample_idx: int = 0
        self.covered_360_bins: Set[int] = set()
        self.auto_scan_360: bool = False
        self.last_autosave_ts: float = 0.0
        self.current_scan_path: Path = self.root_dir / "data" / "scans"
        self.scan_writer: Optional[ScanSessionWriter] = None
        self._last_capture_number: Optional[int] = None
        self._turntable_reference: Optional[CapturedSample] = None

        self.current_mesh: Optional[o3d.geometry.TriangleMesh] = None
        self.current_pcd: Optional[o3d.geometry.PointCloud] = None
        self.current_scene_pcd_restored: Optional[o3d.geometry.PointCloud] = None
        self.current_scene_pcd_raw: Optional[o3d.geometry.PointCloud] = None

        self._turntable_timer = QTimer(self)
        self._turntable_timer.timeout.connect(self._on_turntable_interval_tick)

        self._build_ui()
        self._setup_shortcuts()

        self._log_cmd("Khởi tạo RealSense 3D Studio")
        QTimer.singleShot(120, self._initial_startup)

    # ------------------------------------------------------------------
    # Sleek Studio UI Construction (Arial Regular)
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_vbox = QVBoxLayout(central)
        root_vbox.setContentsMargins(0, 0, 0, 0)
        root_vbox.setSpacing(0)

        root_vbox.addWidget(self._build_top_studio_header())

        body_split = QSplitter(Qt.Horizontal)
        body_split.setContentsMargins(10, 8, 10, 8)

        body_split.addWidget(self._build_left_workflow_sidebar())
        body_split.addWidget(self._build_center_stage())
        body_split.addWidget(self._build_right_inspector_dock())

        body_split.setStretchFactor(0, 0)
        body_split.setStretchFactor(1, 1)
        body_split.setStretchFactor(2, 0)
        body_split.setSizes([344, 902, 284])

        root_vbox.addWidget(body_split, 1)
        root_vbox.addWidget(self._build_bottom_statusbar())

    def _build_top_studio_header(self) -> QFrame:
        bar = QFrame()
        bar.setFixedHeight(48)
        bar.setStyleSheet("background-color: #0f172a; border-bottom: 1px solid #1e293b;")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 6, 16, 6)
        lay.setSpacing(12)

        self.lbl_brand = QLabel("REALSENSE 3D STUDIO")
        self.lbl_brand.setStyleSheet(
            f"font-family: {FONT_STACK}; font-size: 12px; font-weight: normal; "
            "color: #f8fafc; letter-spacing: 0.8px; padding-right: 6px;"
        )
        lay.addWidget(self.lbl_brand)

        seg_frame = QFrame()
        seg_frame.setStyleSheet(
            "background-color: #1e293b; border: 1px solid #334155; border-radius: 6px;"
        )
        seg_lay = QHBoxLayout(seg_frame)
        seg_lay.setContentsMargins(3, 3, 3, 3)
        seg_lay.setSpacing(3)

        self.top_step_group = QButtonGroup(self)
        self.top_step_group.setExclusive(True)
        steps = [
            ("1. Quét && Chọn Vật Thể", 0),
            ("2. Đặc Trưng XLA (6 Kênh)", 1),
            ("3. Độ Sâu Stereo/ML && Đồ Thị", 2),
            ("4. Mô Hình 3D && Xuất Tệp", 3),
        ]
        tab_css = f"""
            QPushButton {{
                background-color: transparent;
                color: #cbd5e1;
                border: none;
                border-radius: 4px;
                padding: 5px 14px;
                font-family: {FONT_STACK};
                font-size: 11.5px;
                font-weight: normal;
            }}
            QPushButton:hover {{
                background-color: #334155;
                color: #ffffff;
            }}
            QPushButton:checked {{
                background-color: #2563eb;
                color: #ffffff;
            }}
        """
        self._step_btns: List[QPushButton] = []
        for title, idx in steps:
            b = QPushButton(title)
            b.setCheckable(True)
            b.setStyleSheet(tab_css)
            if idx == 0:
                b.setChecked(True)
            b.clicked.connect(lambda _=False, i=idx: self._switch_stage_tab(i))
            self.top_step_group.addButton(b)
            self._step_btns.append(b)
            seg_lay.addWidget(b)

        lay.addWidget(seg_frame)
        lay.addStretch(1)

        self.lbl_dist_badge = QLabel("Z = -- m  •  Chờ tín hiệu camera")
        self.lbl_dist_badge.setAlignment(Qt.AlignCenter)
        self.lbl_dist_badge.setMinimumWidth(265)
        self.lbl_dist_badge.setStyleSheet(
            f"font-family: {FONT_STACK}; font-size: 11px; font-weight: normal; "
            "background: #1e293b; color: #e2e8f0; border: 1px solid #475569; "
            "border-radius: 5px; padding: 4px 12px;"
        )
        lay.addWidget(self.lbl_dist_badge)
        return bar

    def _build_left_workflow_sidebar(self) -> QWidget:
        sidebar = QWidget()
        sidebar.setFixedWidth(344)
        lay = QVBoxLayout(sidebar)
        lay.setContentsMargins(0, 0, 2, 0)
        lay.setSpacing(7)

        # ---- CARD 1: CHỌN & KẾT NỐI CAMERA (D455 <-> D435i) ----
        c1, l1 = _make_studio_card("1", "Chọn Camera (D455 / D435i) & Cảm biến")

        dev_row = QHBoxLayout()
        dev_row.setSpacing(5)
        self.combo_camera_dev = QComboBox()
        self.combo_camera_dev.setToolTip(
            "Chuyển đổi trực tiếp giữa Intel RealSense D455 (quét tầm trung 0.48–0.92m) và D435i (quét cận cảnh 0.24–0.62m)"
        )
        self._populate_camera_selector_items(initial=True)
        self.combo_camera_dev.currentIndexChanged.connect(self._on_camera_selector_changed)
        btn_refresh_cam = QPushButton("Tìm Cam")
        btn_refresh_cam.setToolTip("Quét lại danh sách camera D455 / D435i đang cắm vào máy")
        btn_refresh_cam.clicked.connect(lambda: self._populate_camera_selector_items(initial=False))
        dev_row.addWidget(self.combo_camera_dev, 1)
        dev_row.addWidget(btn_refresh_cam)
        l1.addLayout(dev_row)

        row_cam = QHBoxLayout()
        row_cam.setSpacing(5)
        self.btn_stream = QPushButton("Kết nối Camera")
        self.btn_stream.clicked.connect(self._toggle_camera_stream)
        self.combo_preset = QComboBox()
        self.combo_preset.addItems(["Default", "High Accuracy", "High Density", "Medium Density"])
        self.combo_preset.currentTextChanged.connect(self._on_preset_changed)
        row_cam.addWidget(self.btn_stream, 3)
        row_cam.addWidget(self.combo_preset, 2)
        l1.addLayout(row_cam)

        row_opt1 = QHBoxLayout()
        self.chk_emitter = QCheckBox("Tia chiếu IR")
        self.chk_emitter.setChecked(True)
        self.chk_emitter.toggled.connect(self._on_emitter_toggled)
        self.chk_grid = QCheckBox("Lưới căn khung")
        self.chk_grid.toggled.connect(self._sync_worker_flags)
        self.chk_auto_exp = QCheckBox("Phơi sáng Auto")
        self.chk_auto_exp.setChecked(True)
        self.chk_auto_exp.toggled.connect(self._on_exposure_changed)
        row_opt1.addWidget(self.chk_emitter)
        row_opt1.addWidget(self.chk_grid)
        row_opt1.addWidget(self.chk_auto_exp)
        l1.addLayout(row_opt1)

        row_exp = QHBoxLayout()
        row_exp.addWidget(QLabel("Độ sáng:"))
        self.slider_exp = QSlider(Qt.Horizontal)
        self.slider_exp.setRange(5, 100)
        self.slider_exp.setValue(65)
        self.slider_exp.setEnabled(False)
        self.slider_exp.valueChanged.connect(self._on_exposure_changed)
        row_exp.addWidget(self.slider_exp, 1)
        l1.addLayout(row_exp)
        lay.addWidget(c1)

        # ---- CARD 2: KHOANH CHỌN ĐÚNG VẬT THỂ ----
        c2, l2 = _make_studio_card("2", "Khoanh chọn vật thể cần quét")
        lbl_hint2 = QLabel(
            "Kéo khung trực tiếp trên màn hình để khóa đúng vật thể (kết hợp tự động với SAM 2.1 bám sát viền kính):"
        )
        lbl_hint2.setWordWrap(True)
        lbl_hint2.setStyleSheet(
            f"font-family: {FONT_STACK}; font-weight: normal; color: #64748b; font-size: 10.5px; border: none;"
        )
        l2.addWidget(lbl_hint2)

        self.tool_btn_group = QButtonGroup(self)
        self.tool_btn_group.setExclusive(True)
        self.btn_tool_box = QPushButton("Kéo khung chọn vật thể")
        self.btn_tool_box.setCheckable(True)
        self.btn_tool_box.setChecked(True)
        self.btn_tool_fg = QPushButton("+ Cọ thêm vùng vật")
        self.btn_tool_fg.setCheckable(True)
        self.btn_tool_bg = QPushButton("- Cọ xóa nền thừa")
        self.btn_tool_bg.setCheckable(True)

        for b, mode in [
            (self.btn_tool_box, "box"),
            (self.btn_tool_fg, "fg_brush"),
            (self.btn_tool_bg, "bg_brush"),
        ]:
            b.clicked.connect(lambda _=False, m=mode: self._set_selection_tool(m))
            self.tool_btn_group.addButton(b)

        l2.addWidget(self.btn_tool_box)
        brush_row = QHBoxLayout()
        brush_row.setSpacing(5)
        brush_row.addWidget(self.btn_tool_fg)
        brush_row.addWidget(self.btn_tool_bg)
        l2.addLayout(brush_row)

        util_row = QHBoxLayout()
        util_row.setSpacing(5)
        btn_clear_sel = QPushButton("Đặt lại khung")
        btn_clear_sel.clicked.connect(self._clear_object_selection)
        btn_bg_ref = QPushButton("Chụp nền trống")
        btn_bg_ref.setToolTip("Chụp mặt bàn khi chưa đặt vật để tách bóng kính trong suốt sạch hơn")
        btn_bg_ref.clicked.connect(self._on_capture_bg_ref)
        util_row.addWidget(btn_clear_sel)
        util_row.addWidget(btn_bg_ref)
        l2.addLayout(util_row)

        self.lbl_sel_info = QLabel("Chưa khóa vật — Kéo chuột trái bao quanh vật trên màn hình")
        self.lbl_sel_info.setWordWrap(True)
        self.lbl_sel_info.setStyleSheet(
            f"font-family: {FONT_STACK}; font-weight: normal; "
            "background-color: #f0f9ff; color: #0369a1; border: 1px solid #bae6fd; "
            "border-radius: 5px; padding: 5px 8px; font-size: 10.5px;"
        )
        l2.addWidget(self.lbl_sel_info)
        lay.addWidget(c2)

        # ---- CARD 3: PHƯƠNG THỨC QUÉT (KHÔNG CẦN ARUCO HOẶC CÓ ARUCO) ----
        c3, l3 = _make_studio_card("3", "Phương thức quét & Thu nhận ảnh")
        self.combo_scan_mode = QComboBox()
        self.combo_scan_mode.addItems(
            [
                "1. Quét nhanh 1 góc nhìn (Không cần giấy ArUco)",
                "2. Cam cố định - Xoay vật theo nấc 360°",
                "3. Xoay vật cùng ArUco Ring 360° (Khuyên dùng)",
            ]
        )
        self.combo_scan_mode.currentIndexChanged.connect(self._on_scan_mode_changed)
        l3.addWidget(self.combo_scan_mode)

        self.chk_dual_ir_shot = QCheckBox("Chụp Dual-IR sạch (Tự tắt đốm laser trên kính)")
        self.chk_dual_ir_shot.setChecked(True)
        self.chk_dual_ir_shot.setToolTip(
            "Giữ độ sâu mặt bàn bằng tia IR chủ động đồng thời tự nháy tắt đốm laser 65ms để lấy cặp ảnh Stereo IR trong trẻo trên kính"
        )
        l3.addWidget(self.chk_dual_ir_shot)

        self.tt_options_widget = QWidget()
        tt_lay = QGridLayout(self.tt_options_widget)
        tt_lay.setContentsMargins(0, 1, 0, 1)
        tt_lay.setSpacing(4)
        tt_count_label = QLabel("Số góc 360°")
        tt_lay.addWidget(tt_count_label, 0, 0)
        self.spin_tt_steps = QSpinBox()
        self.spin_tt_steps.setRange(4, 36)
        self.spin_tt_steps.setValue(24)
        tt_lay.addWidget(self.spin_tt_steps, 0, 1)
        self.combo_tt_dir = QComboBox()
        self.combo_tt_dir.addItems(["Cùng kim ĐH", "Ngược kim ĐH"])
        tt_lay.addWidget(self.combo_tt_dir, 0, 2)

        tt_timer_label = QLabel("Chu kỳ tự chụp (s)")
        tt_lay.addWidget(tt_timer_label, 1, 0)
        self.spin_timer = QSpinBox()
        self.spin_timer.setRange(0, 15)
        self.spin_timer.setValue(3)
        tt_lay.addWidget(self.spin_timer, 1, 1)
        self.btn_autoscan = QPushButton("Tự chụp: Tắt")
        self.btn_autoscan.setCheckable(True)
        self.btn_autoscan.toggled.connect(self._toggle_autoscan_360)
        tt_lay.addWidget(self.btn_autoscan, 1, 2)
        self.indexed_turntable_controls = (
            tt_count_label, self.spin_tt_steps, self.combo_tt_dir, tt_timer_label, self.spin_timer,
        )
        self.tt_options_widget.setVisible(False)
        l3.addWidget(self.tt_options_widget)

        self.btn_capture = QPushButton("Chụp khung hình (Phím Space)")
        self.btn_capture.setStyleSheet(
            f"""
            QPushButton {{
                font-family: {FONT_STACK}; font-weight: normal; font-size: 11.5px;
                background-color: #0284c7; color: #ffffff; border: 1px solid #0369a1;
                padding: 7px 10px; border-radius: 5px;
            }}
            QPushButton:hover {{ background-color: #0369a1; color: #ffffff; }}
            """
        )
        self.btn_capture.clicked.connect(self._trigger_capture)
        l3.addWidget(self.btn_capture)
        lay.addWidget(c3)

        # Reconstruction and export
        c4, l4 = _make_studio_card("4", "Tái tạo và xuất 3D")
        self.chk_use_dl = QCheckBox("Tách đường bao bằng SAM 2.1")
        self.chk_use_dl.setToolTip("Chế độ một góc cũng dùng mô hình ước lượng depth khi bật.")
        self.chk_use_dl.setChecked(True)
        self.chk_use_stereo = QCheckBox("Ước lượng depth cặp IR cho một góc")
        self.chk_use_stereo.setChecked(True)
        l4.addWidget(self.chk_use_dl)
        l4.addWidget(self.chk_use_stereo)

        shape_row = QHBoxLayout()
        shape_row.setSpacing(5)
        shape_row.addWidget(QLabel("Kiểu dáng 1 góc:"))
        self.combo_1view_shape = QComboBox()
        self.combo_1view_shape.addItems(
            [
                "Tự động (Ly rỗng / Chai kín)",
                "Chai / Lọ đặc kín",
                "Bất đối xứng (Quai / Vuông)",
            ]
        )
        self.combo_1view_shape.currentIndexChanged.connect(self._on_1view_shape_changed)
        shape_row.addWidget(self.combo_1view_shape, 1)
        l4.addLayout(shape_row)

        # Hidden synced checkbox kept for backwards compatibility with existing scripts/tests
        self.chk_hollow = QCheckBox()
        self.chk_hollow.setChecked(True)
        self.chk_hollow.setVisible(False)

        self.btn_reconstruct = QPushButton("Chạy tái tạo mô hình 3D")
        self.btn_reconstruct.setStyleSheet(
            f"""
            QPushButton {{
                font-family: {FONT_STACK}; font-weight: normal; font-size: 12px;
                background-color: #1d4ed8; color: #ffffff; border: 1px solid #1e40af;
                padding: 8px 12px; border-radius: 5px;
            }}
            QPushButton:hover {{ background-color: #1e40af; color: #ffffff; }}
            QPushButton:disabled {{ background-color: #94a3b8; border-color: #94a3b8; color: #f8fafc; }}
            """
        )
        self.btn_reconstruct.clicked.connect(lambda: self._run_pipeline(reconstruct_3d=True))
        l4.addWidget(self.btn_reconstruct)

        sub_exec_row = QHBoxLayout()
        sub_exec_row.setSpacing(5)
        self.btn_analyze = QPushButton("Phân tích XLA")
        self.btn_analyze.clicked.connect(lambda: self._run_pipeline(reconstruct_3d=False))
        self.btn_export = QPushButton("Xuất PLY / OBJ / PNG")
        self.btn_export.setStyleSheet(
            f"QPushButton {{ font-family: {FONT_STACK}; font-weight: normal; "
            "background-color: #059669; color: #ffffff; border: 1px solid #047857; border-radius: 5px; }"
            "QPushButton:hover { background-color: #047857; color: #ffffff; }"
        )
        self.btn_export.clicked.connect(self._export_outputs)
        sub_exec_row.addWidget(self.btn_analyze)
        sub_exec_row.addWidget(self.btn_export)
        l4.addLayout(sub_exec_row)
        lay.addWidget(c4)

        lay.addStretch(1)
        return sidebar

    def _build_center_stage(self) -> QFrame:
        stage_frame = QFrame()
        stage_frame.setObjectName("CenterStage")
        stage_frame.setStyleSheet(
            "QFrame#CenterStage { background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 7px; }"
        )
        stage_lay = QVBoxLayout(stage_frame)
        stage_lay.setContentsMargins(0, 0, 0, 0)
        stage_lay.setSpacing(0)

        self.stack = QStackedWidget()

        # ---- PAGE 0: FULL-WIDTH 16:9 INTERACTIVE CAMERA + BOTTOM MONITOR DOCK ----
        cam_page = QWidget()
        cp_lay = QVBoxLayout(cam_page)
        cp_lay.setContentsMargins(12, 10, 12, 10)
        cp_lay.setSpacing(8)

        cam_split = QSplitter(Qt.Vertical)

        rgb_box = QWidget()
        rgb_v = QVBoxLayout(rgb_box)
        rgb_v.setContentsMargins(0, 0, 0, 2)
        rgb_v.setSpacing(5)
        rgb_hdr = QHBoxLayout()
        lbl_m = QLabel("Khung ngắm Camera RGB tương tác — Giữ chuột trái kéo bao quanh vật thể")
        lbl_m.setStyleSheet(
            f"font-family: {FONT_STACK}; font-weight: normal; color: #0f172a; font-size: 12px;"
        )
        self.chk_cage = QCheckBox("Hiển thị lồng trụ 3D")
        self.chk_cage.setChecked(True)
        self.chk_cage.toggled.connect(self._sync_worker_flags)
        rgb_hdr.addWidget(lbl_m)
        rgb_hdr.addStretch(1)
        rgb_hdr.addWidget(self.chk_cage)
        rgb_v.addLayout(rgb_hdr)

        self.cam_canvas = InteractiveCameraCanvas()
        self.cam_canvas.boxSelected.connect(self._on_user_box_drawn)
        self.cam_canvas.strokesUpdated.connect(self._on_user_strokes_updated)
        rgb_v.addWidget(self.cam_canvas, 1)
        cam_split.addWidget(rgb_box)

        bottom_strip = QFrame()
        bottom_strip.setObjectName("CamBottomStrip")
        bottom_strip.setStyleSheet(
            "QFrame#CamBottomStrip { background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; }"
        )
        bs_lay = QHBoxLayout(bottom_strip)
        bs_lay.setContentsMargins(10, 8, 10, 8)
        bs_lay.setSpacing(14)

        sec_left = QVBoxLayout()
        sec_left.setSpacing(5)
        sec_hdr = QHBoxLayout()
        lbl_s = QLabel("Màn hình kiểm tra Mặt nạ / Stereo IR:")
        lbl_s.setStyleSheet(f"font-family: {FONT_STACK}; font-weight: normal; color: #0f172a;")
        self.combo_depth_view = QComboBox()
        self.combo_depth_view.addItems(
            [
                "Mặt nạ vật đã chọn",
                "Cặp mắt Stereo IR (Trái | Phải)",
                "Raw Depth (Turbo)",
                "Raw Depth (Xám)",
                "Kênh hồng ngoại IR Trái",
            ]
        )
        self.combo_depth_view.currentIndexChanged.connect(self._sync_worker_flags)
        sec_hdr.addWidget(lbl_s)
        sec_hdr.addStretch(1)
        sec_hdr.addWidget(self.combo_depth_view)
        sec_left.addLayout(sec_hdr)

        self.lbl_sec_feed = QLabel("Chưa có tín hiệu")
        self.lbl_sec_feed.setAlignment(Qt.AlignCenter)
        self.lbl_sec_feed.setMinimumSize(320, 172)
        self.lbl_sec_feed.setStyleSheet(
            f"font-family: {FONT_STACK}; font-weight: normal; "
            "background-color: #0f172a; color: #94a3b8; border: 1px solid #cbd5e1; border-radius: 5px;"
        )
        sec_left.addWidget(self.lbl_sec_feed, 1)
        bs_lay.addLayout(sec_left, 5)

        sec_right = QVBoxLayout()
        sec_right.setSpacing(6)
        clip_row = QHBoxLayout()
        self.chk_clip = QCheckBox("Giới hạn chiều sâu Z:")
        self.chk_clip.toggled.connect(self._sync_worker_flags)
        self.slider_clip = QSlider(Qt.Horizontal)
        self.slider_clip.setRange(35, 250)
        self.slider_clip.setValue(145)
        self.slider_clip.valueChanged.connect(self._sync_worker_flags)
        self.lbl_clip_val = QLabel("1.45 m")
        clip_row.addWidget(self.chk_clip)
        clip_row.addWidget(self.slider_clip, 1)
        clip_row.addWidget(self.lbl_clip_val)
        sec_right.addLayout(clip_row)

        quick_tip = QLabel(
            "Đặt camera cố định và xoay vật cùng bảng ArUco. Dừng bàn xoay rồi bấm Space ở mỗi góc.\n"
            "D455: bắt đầu ở khoảng 0,52–0,85 m. D435i: khoảng 0,28–0,55 m. "
            "Giữ trọn vật và các mã trong khung."
        )
        quick_tip.setWordWrap(True)
        quick_tip.setStyleSheet(
            f"font-family: {FONT_STACK}; font-weight: normal; "
            "background-color: #ffffff; color: #475569; border: 1px solid #e2e8f0; "
            "border-radius: 5px; padding: 8px 10px; font-size: 10.5px;"
        )
        sec_right.addWidget(quick_tip, 1)
        bs_lay.addLayout(sec_right, 6)

        cam_split.addWidget(bottom_strip)
        cam_split.setSizes([545, 235])

        cp_lay.addWidget(cam_split, 1)

        # ---- PAGE 1 & 2: XLA FEATURES & ML DEPTH CHARTS ----
        self.tab_features = FeaturesAnalysisTab()
        self.tab_depth = DepthChartsTab()

        # ---- PAGE 3: FULL-SIZE 3D VIEWPORT + STUDIO TOOLBAR ----
        page_3d = QWidget()
        p3d_lay = QVBoxLayout(page_3d)
        p3d_lay.setContentsMargins(0, 0, 0, 0)
        p3d_lay.setSpacing(0)

        bar_3d = QFrame()
        bar_3d.setFixedHeight(68)
        bar_3d.setObjectName("Bar3D")
        bar_3d.setStyleSheet(
            f"""
            QFrame#Bar3D {{
                background-color: #f8fafc;
                border-bottom: 1px solid #e2e8f0;
                border-top-left-radius: 7px;
                border-top-right-radius: 7px;
            }}
            QFrame#Bar3D QPushButton {{
                background-color: #ffffff;
                color: #334155;
                border: 1px solid #cbd5e1;
                border-radius: 5px;
                padding: 4px 10px;
                font-family: {FONT_STACK};
                font-size: 11px;
                font-weight: normal;
            }}
            QFrame#Bar3D QPushButton:hover {{
                background-color: #eff6ff;
                border-color: #2563eb;
                color: #1d4ed8;
            }}
            QFrame#Bar3D QPushButton:checked {{
                background-color: #2563eb;
                color: #ffffff;
                border: 1px solid #1d4ed8;
            }}
            """
        )
        b3_vbox = QVBoxLayout(bar_3d)
        b3_vbox.setContentsMargins(12, 5, 12, 5)
        b3_vbox.setSpacing(4)

        b3_row1 = QHBoxLayout()
        b3_row1.setSpacing(5)
        b3_row1.addWidget(QLabel("Hiển thị 3D:"))

        self.view_mode_group = QButtonGroup(self)
        self.view_mode_group.setExclusive(True)
        for txt, mk in [
            ("Bề mặt Parula", "parula_surf"),
            ("Khối đổ bóng", "solid_shaded"),
            ("Màu thực RGB", "textured_rgb"),
            ("Mây điểm Vật 3D", "point_cloud"),
            ("Mây điểm Ảnh chụp (Khôi phục)", "scene_point_cloud"),
            ("Mây điểm Ảnh chụp (Thô gốc)", "raw_scene_point_cloud"),
        ]:
            b = QPushButton(txt)
            b.setCheckable(True)
            if mk == "parula_surf":
                self.btn_show_surface = b
                b.setChecked(True)
            b.clicked.connect(lambda _=False, m=mk: self.gl_view.set_render_mode(m))
            self.view_mode_group.addButton(b)
            b3_row1.addWidget(b)
        b3_row1.addStretch(1)
        b3_vbox.addLayout(b3_row1)

        b3_row2 = QHBoxLayout()
        b3_row2.setSpacing(14)
        self.chk_scene_overlay = QCheckBox("Hiện kèm mây điểm ảnh chụp quanh mô hình vật 3D")
        self.chk_scene_overlay.setChecked(False)
        self.chk_scene_overlay.toggled.connect(self.gl_view_set_scene_overlay)
        self.chk_box_axes = QCheckBox("Khung trục tọa độ (cm)")
        self.chk_box_axes.setChecked(True)
        self.chk_box_axes.toggled.connect(
            lambda v: (setattr(self.gl_view, "show_axes_box", v), self.gl_view.update())
        )
        btn_rst_3d = QPushButton("Góc chuẩn")
        btn_rst_3d.clicked.connect(lambda: self.gl_view.set_preset_view("reset"))
        btn_back_cam = QPushButton("Về Camera")
        btn_back_cam.clicked.connect(lambda: self._switch_stage_tab(0))

        b3_row2.addWidget(self.chk_scene_overlay)
        b3_row2.addWidget(self.chk_box_axes)
        b3_row2.addStretch(1)
        b3_row2.addWidget(btn_rst_3d)
        b3_row2.addWidget(btn_back_cam)
        b3_vbox.addLayout(b3_row2)

        self.gl_view = GL3DViewport()
        p3d_lay.addWidget(bar_3d)
        p3d_lay.addWidget(self.gl_view, 1)

        self.stack.addWidget(cam_page)
        self.stack.addWidget(self.tab_features)
        self.stack.addWidget(self.tab_depth)
        self.stack.addWidget(page_3d)

        stage_lay.addWidget(self.stack, 1)
        return stage_frame

    def _build_right_inspector_dock(self) -> QSplitter:
        right_split = QSplitter(Qt.Vertical)

        # 1. Captured Frames & Sample Loader
        frm_body = QWidget()
        frm_lay = QVBoxLayout(frm_body)
        frm_lay.setContentsMargins(8, 8, 8, 8)
        frm_lay.setSpacing(6)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(5)
        self.combo_sample_preset = QComboBox()
        self.combo_sample_preset.addItems(
            [
                "Mẫu: Ly thủy tinh (0.84 m)",
                "Mẫu: Chai Pocari Sweat",
                "Mẫu: Quét 360° (16 góc)",
            ]
        )
        btn_load_p = QPushButton("Nạp")
        btn_load_p.clicked.connect(self._on_load_selected_preset)
        preset_row.addWidget(self.combo_sample_preset, 1)
        preset_row.addWidget(btn_load_p)
        frm_lay.addLayout(preset_row)

        self.tbl_frames = QTableWidget(0, 3)
        self.tbl_frames.setHorizontalHeaderLabels(["Khung hình", "Góc", "Z (m)"])
        self.tbl_frames.verticalHeader().setVisible(False)
        self.tbl_frames.setShowGrid(False)
        self.tbl_frames.setAlternatingRowColors(True)
        self.tbl_frames.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_frames.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tbl_frames.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_frames.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_frames.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_frames.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.tbl_frames.setStyleSheet(
            f"QTableWidget {{ font-family: {FONT_STACK}; font-weight: normal; font-size: 11px; "
            "border: 1px solid #e2e8f0; border-radius: 4px; background: #ffffff; color: #1e293b; }"
            f"QHeaderView::section {{ font-family: {FONT_STACK}; font-weight: normal; font-size: 11px; "
            "background: #f8fafc; color: #475569; border: none; border-bottom: 1px solid #e2e8f0; padding: 4px 6px; }"
        )
        self.tbl_frames.currentCellChanged.connect(self._on_frame_row_selected)
        frm_lay.addWidget(self.tbl_frames, 1)

        frm_btns = QHBoxLayout()
        frm_btns.setSpacing(5)
        btn_del_one = QPushButton("Xóa ảnh")
        btn_del_one.clicked.connect(self._delete_selected_frame)
        btn_clear_all = QPushButton("Làm mới")
        btn_clear_all.clicked.connect(self._clear_session)
        btn_open_dir = QPushButton("Mở thư mục...")
        btn_open_dir.clicked.connect(self._open_scan_directory)
        frm_btns.addWidget(btn_del_one)
        frm_btns.addWidget(btn_clear_all)
        frm_btns.addWidget(btn_open_dir)
        frm_lay.addLayout(frm_btns)

        right_split.addWidget(_make_inspector_panel("Danh sách ảnh đã chụp", frm_body))

        # 2. Workspace Measurements Table
        ws_body = QWidget()
        ws_lay = QVBoxLayout(ws_body)
        ws_lay.setContentsMargins(0, 0, 0, 0)
        self.tbl_workspace = QTableWidget(0, 2)
        self.tbl_workspace.setHorizontalHeaderLabels(["Thông số", "Giá trị đo"])
        self.tbl_workspace.verticalHeader().setVisible(False)
        self.tbl_workspace.setShowGrid(False)
        self.tbl_workspace.setAlternatingRowColors(True)
        self.tbl_workspace.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_workspace.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl_workspace.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.tbl_workspace.setStyleSheet(
            f"QTableWidget {{ font-family: {FONT_STACK}; font-weight: normal; font-size: 11px; "
            "border: none; background: #ffffff; color: #1e293b; }"
            f"QHeaderView::section {{ font-family: {FONT_STACK}; font-weight: normal; font-size: 11px; "
            "background: #f8fafc; color: #475569; border: none; border-bottom: 1px solid #e2e8f0; padding: 4px 8px; }"
        )
        ws_lay.addWidget(self.tbl_workspace)
        right_split.addWidget(_make_inspector_panel("Thông số đo lường 3D", ws_body))

        # 3. System Log + ArUco Export
        log_body = QWidget()
        log_lay = QVBoxLayout(log_body)
        log_lay.setContentsMargins(8, 8, 8, 8)
        log_lay.setSpacing(6)
        self.cmd_log = QPlainTextEdit()
        self.cmd_log.setReadOnly(True)
        self.cmd_log.setStyleSheet(
            f"QPlainTextEdit {{ font-family: {FONT_STACK}; font-weight: normal; font-size: 10.5px; "
            "background: #f8fafc; color: #334155; border: 1px solid #e2e8f0; border-radius: 4px; padding: 5px; }"
        )
        btn_aruco = QPushButton("Xuất bảng chuẩn ArUco A4 (Tùy chọn)")
        btn_aruco.clicked.connect(self._on_export_aruco_board)
        log_lay.addWidget(self.cmd_log, 1)
        log_lay.addWidget(btn_aruco)
        right_split.addWidget(_make_inspector_panel("Nhật ký hệ thống", log_body))

        right_split.setSizes([305, 285, 210])
        return right_split

    def _build_bottom_statusbar(self) -> QFrame:
        bar = QFrame()
        bar.setFixedHeight(28)
        bar.setStyleSheet(
            "background-color: #ffffff; border-top: 1px solid #e2e8f0; color: #334155;"
        )
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 3, 16, 3)
        lay.setSpacing(16)

        self.lbl_status = QLabel("Sẵn sàng — Hỗ trợ chuyển đổi trực tiếp D455 & D435i")
        self.lbl_status.setStyleSheet(
            f"font-family: {FONT_STACK}; font-weight: normal; font-size: 11px; color: #1e293b;"
        )
        self.lbl_sensor_meta = QLabel("Luồng video: Chờ kết nối")
        self.lbl_sensor_meta.setStyleSheet(
            f"font-family: {FONT_STACK}; font-weight: normal; font-size: 11px; color: #64748b;"
        )

        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedSize(200, 14)
        self.progress_bar.setValue(100)
        self.progress_bar.setStyleSheet(
            f"""
            QProgressBar {{
                font-family: {FONT_STACK}; font-weight: normal; font-size: 9.5px;
                border: 1px solid #cbd5e1; border-radius: 7px; background: #f1f5f9;
                text-align: center; color: #1e293b;
            }}
            QProgressBar::chunk {{
                background-color: #2563eb;
                border-radius: 6px;
            }}
            """
        )

        lay.addWidget(self.lbl_status)
        lay.addStretch(1)
        lay.addWidget(self.lbl_sensor_meta)
        lay.addWidget(self.progress_bar)
        return bar

    def _setup_shortcuts(self) -> None:
        sc_space = QShortcut(QKeySequence(Qt.Key_Space), self)
        sc_space.activated.connect(self._trigger_capture)
        sc_esc = QShortcut(QKeySequence(Qt.Key_Escape), self)
        sc_esc.activated.connect(self._clear_object_selection)

    # ------------------------------------------------------------------
    # Multi-Camera Selector (D455 <-> D435i Hot-Swap)
    # ------------------------------------------------------------------
    def _populate_camera_selector_items(self, initial: bool = False) -> None:
        self.combo_camera_dev.blockSignals(True)
        prev_data = self.combo_camera_dev.currentData() if self.combo_camera_dev.count() > 0 else None
        self.combo_camera_dev.clear()

        self.combo_camera_dev.addItem("Tự động nhận diện (D455 / D435i)", ("auto", None))

        detected = []
        if not initial:
            try:
                detected = check_realsense_devices()
            except Exception:
                detected = []
        else:
            try:
                detected = check_realsense_devices()
            except Exception:
                detected = []

        for d in detected:
            name = d.get("name", "RealSense")
            sn = d.get("serial", "")
            short_name = name.replace("Intel ", "")
            self.combo_camera_dev.addItem(f"{short_name} (SN: {sn})", ("serial", sn))

        # Always offer explicit model targets so user can switch & plug in D455 or D435i anytime
        has_455 = any("455" in d.get("name", "") for d in detected)
        has_435 = any("435" in d.get("name", "") for d in detected)
        if not has_455:
            self.combo_camera_dev.addItem("Chế độ RealSense D455 (0.48–0.92 m)", ("d455", None))
        if not has_435:
            self.combo_camera_dev.addItem("Chế độ RealSense D435i (0.24–0.62 m)", ("d435i", None))

        if prev_data is not None:
            for i in range(self.combo_camera_dev.count()):
                if self.combo_camera_dev.itemData(i) == prev_data:
                    self.combo_camera_dev.setCurrentIndex(i)
                    break

        self.combo_camera_dev.blockSignals(False)
        if not initial:
            n_cam = len(detected)
            self.lbl_status.setText(
                f"Đã quét cổng USB: Tìm thấy {n_cam} thiết bị Intel RealSense"
            )

    def _get_selected_camera_target(self) -> Tuple[str, Optional[str]]:
        data = self.combo_camera_dev.currentData()
        if isinstance(data, tuple) and len(data) == 2:
            mode, sn = data
            if mode == "serial":
                return ("auto", sn)
            return (mode, None)
        return ("auto", None)

    def _on_camera_selector_changed(self, _idx: int) -> None:
        # Clear locked target from previous camera geometry and hot-swap camera stream!
        self._clear_object_selection()
        if self.cam_worker is not None and self.cam_worker.isRunning():
            self._pending_camera_restart = True
            self.btn_stream.setEnabled(False)
            self.btn_stream.setText("Đang chuyển Cam...")
            self.cam_worker.request_stop()
        else:
            self._start_camera_stream(silent_on_fail=False)

    def _on_1view_shape_changed(self, idx: int) -> None:
        self.chk_hollow.setChecked(idx == 0)

    # ------------------------------------------------------------------
    # Stage Switching & Logging
    # ------------------------------------------------------------------
    def _switch_stage_tab(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        if 0 <= idx < len(self._step_btns):
            self._step_btns[idx].setChecked(True)

    _switch_figure_tab = _switch_stage_tab

    def gl_view_set_scene_overlay(self, enabled: bool) -> None:
        if hasattr(self.gl_view, "set_show_scene_overlay"):
            self.gl_view.set_show_scene_overlay(enabled)

    def _log_cmd(self, cmd_line: str, details: Optional[List[str]] = None) -> None:
        self.cmd_log.appendPlainText(f"• {cmd_line}")
        if details:
            for d in details:
                self.cmd_log.appendPlainText(f"   {d}")
        sb = self.cmd_log.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _update_workspace_table(self, rows: List[tuple[str, str]]) -> None:
        self.tbl_workspace.setRowCount(len(rows))
        for r, (k, v) in enumerate(rows):
            it0 = QTableWidgetItem(k)
            it1 = QTableWidgetItem(v)
            it0.setForeground(QColor("#1d4ed8"))
            self.tbl_workspace.setItem(r, 0, it0)
            self.tbl_workspace.setItem(r, 1, it1)

    # ------------------------------------------------------------------
    # Startup & Interactive Object Selection Handlers
    # ------------------------------------------------------------------
    def _initial_startup(self) -> None:
        self._start_camera_stream(silent_on_fail=True)

    def _set_selection_tool(self, mode: str) -> None:
        self.cam_canvas.set_tool_mode(mode)
        self._switch_stage_tab(0)

    def _on_user_box_drawn(self, bbox_xywh: Tuple[int, int, int, int], frozen_pkt: object) -> None:
        pkt = frozen_pkt if isinstance(frozen_pkt, dict) else self.latest_live_packet
        if pkt is None:
            if self.samples:
                s = self.samples[self.selected_sample_idx]
                depth_m = s.depth_raw_m
            else:
                return
        else:
            depth_m = pkt["raw_depth_m"]

        target = build_selected_object_target(
            depth_m=depth_m,
            K=self.intrinsics.K,
            bbox_xywh=bbox_xywh,
            fg_strokes=self.cam_canvas.fg_strokes,
            bg_strokes=self.cam_canvas.bg_strokes,
        )
        self.selected_target = target
        if self.cam_worker is not None:
            self.cam_worker.set_selected_target(target)

        self.lbl_sel_info.setText(
            f"Đã khóa vật thể: Cao ~{target.est_height_cm:.1f} cm × ĐK ~{target.est_diameter_cm:.1f} cm "
            f"(Z = {target.base_distance_m:.2f} m)"
        )
        self.lbl_sel_info.setStyleSheet(
            f"font-family: {FONT_STACK}; font-weight: normal; "
            "background-color: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; "
            "border-radius: 5px; padding: 5px 8px; font-size: 10.5px;"
        )
        self.lbl_status.setText(
            "Đã khóa đúng vật thể — Nhấn [Chụp khung hình (Space)] để chụp Dual-IR Stereo"
        )
        self._log_cmd(
            f"Đã khoanh vùng vật thể ({bbox_xywh[0]}, {bbox_xywh[1]}, {bbox_xywh[2]}×{bbox_xywh[3]} px)",
            [
                f"Tâm đế Z0 = {target.base_distance_m:.3f} m | Ước lượng: Cao {target.est_height_cm:.1f} cm, ĐK {target.est_diameter_cm:.1f} cm"
            ],
        )

        if (self.cam_worker is None or not self.cam_worker.isRunning()) and self.samples:
            s = self.samples[self.selected_sample_idx]
            if s.pose_source:
                s.user_box_xywh = target.bbox_xywh
                s.fg_strokes = target.fg_strokes.copy()
                s.bg_strokes = target.bg_strokes.copy()
                s.silhouette_mask = None
                return
            s.user_box_xywh = target.bbox_xywh
            s.fg_strokes = target.fg_strokes.copy()
            s.bg_strokes = target.bg_strokes.copy()
            s.pose_valid = True
            s.T_cam_from_world = target.T_cam_from_base
            s.roi_mask = target.cylinder_roi_mask
            s.plane_depth_m = target.plane_depth_m
            s.effective_radius_m = target.radius_m
            s.effective_z_max_m = target.height_m
            s.camera_distance_m = target.base_distance_m

    def _on_user_strokes_updated(self, fg_u8: np.ndarray, bg_u8: np.ndarray) -> None:
        if self.selected_target is not None:
            self.selected_target.fg_strokes = fg_u8
            self.selected_target.bg_strokes = bg_u8
        if self.cam_worker is not None:
            self.cam_worker.update_target_strokes(fg_u8, bg_u8)
        if self.samples and 0 <= self.selected_sample_idx < len(self.samples):
            self.samples[self.selected_sample_idx].fg_strokes = fg_u8.copy()
            self.samples[self.selected_sample_idx].bg_strokes = bg_u8.copy()
            self.samples[self.selected_sample_idx].silhouette_mask = None
        self.lbl_status.setText("Đã cập nhật nét cọ tinh chỉnh cho SAM 2.1")

    def _clear_object_selection(self) -> None:
        self.selected_target = None
        self.cam_canvas.clear_selection()
        self.btn_tool_box.setChecked(True)
        if self.cam_worker is not None:
            self.cam_worker.set_selected_target(None)
        self.lbl_sel_info.setText(
            "Chưa khóa vật — Kéo chuột trái bao quanh vật trên màn hình"
        )
        self.lbl_sel_info.setStyleSheet(
            f"font-family: {FONT_STACK}; font-weight: normal; "
            "background-color: #f0f9ff; color: #0369a1; border: 1px solid #bae6fd; "
            "border-radius: 5px; padding: 5px 8px; font-size: 10.5px;"
        )
        self.lbl_status.setText("Đã đặt lại khung chọn — Kéo khung mới bao quanh vật cần quét")

    def _on_scan_mode_changed(self, idx: int) -> None:
        self.tt_options_widget.setVisible(idx in (1, 2))
        for control in self.indexed_turntable_controls:
            control.setVisible(idx == 1)
        self.btn_autoscan.setChecked(False)
        self._sync_worker_flags()

    # ------------------------------------------------------------------
    # Camera Streaming & Hot-Swap Lifecycle
    # ------------------------------------------------------------------
    def _toggle_camera_stream(self) -> None:
        if self.cam_worker is not None and self.cam_worker.isRunning():
            self._pending_camera_restart = False
            self.cam_worker.request_stop()
            self.btn_stream.setEnabled(False)
            self.btn_stream.setText("Đang ngắt...")
        else:
            self._start_camera_stream(silent_on_fail=False)

    def _start_camera_stream(self, silent_on_fail: bool = False) -> None:
        if self.cam_worker is not None and self.cam_worker.isRunning():
            return
        pref_model, dev_serial = self._get_selected_camera_target()
        self.cam_worker = CameraStreamWorker(
            self.cfg,
            device_serial=dev_serial,
            preferred_model=pref_model,
            parent=self,
        )
        if self.selected_target is not None:
            self.cam_worker.set_selected_target(self.selected_target)
        self._sync_worker_flags()
        self.cam_worker.cameraConnected.connect(self._on_camera_connected)
        self.cam_worker.frameTick.connect(self._on_worker_frame_tick)
        self.cam_worker.cleanStereoCaptured.connect(self._on_clean_stereo_captured)
        self.cam_worker.bgCaptured.connect(self._on_bg_captured)
        self.cam_worker.cameraError.connect(
            lambda msg: self._on_camera_error(msg, silent=silent_on_fail)
        )
        self.cam_worker.cameraStopped.connect(self._on_camera_stopped)
        self.cam_worker.start()

    def _on_camera_connected(self, info: Dict) -> None:
        self.intrinsics = info["intrinsics"]
        self.btn_stream.setEnabled(True)
        self.btn_stream.setText("Tạm dừng Camera")
        short_m = "D435i" if self.intrinsics.is_d435_family else "D455"
        self.lbl_brand.setText(f"{short_m} 3D STUDIO")
        st_txt = "Stereo IR L+R: Bật" if info.get("stereo_ir") else "IR đơn kênh"
        z_lo, z_hi = self.intrinsics.optimal_z_range_m
        self._log_cmd(
            f"Đã kết nối {info['model']} (SN: {info['serial']}, Baseline {info['baseline_mm']:.0f} mm)",
            [f"{st_txt} | Vùng quét tối ưu: {z_lo:.2f} – {z_hi:.2f} m"],
        )

    def _on_bg_captured(self) -> None:
        self._log_cmd("Đã lưu ảnh nền trống tham chiếu")
        self.lbl_status.setText(
            "Đã lưu nền trống — Hãy đặt vật trong suốt vào và kéo khung chọn vật thể"
        )

    def _on_capture_bg_ref(self) -> None:
        if self.cam_worker is None or not self.cam_worker.isRunning():
            QMessageBox.information(self, "Camera chưa chạy", "Hãy kết nối camera trước khi chụp nền trống.")
            return
        self.cam_worker.request_capture_bg()

    def _on_camera_error(self, msg: str, silent: bool = False) -> None:
        self._pending_camera_restart = False
        self.btn_stream.setEnabled(True)
        self.btn_stream.setText("Kết nối Camera")
        if not silent:
            QMessageBox.warning(self, "Không mở được Camera RealSense", msg)

    def _on_camera_stopped(self) -> None:
        self._turntable_timer.stop()
        self.btn_stream.setEnabled(True)
        self.btn_stream.setText("Kết nối Camera")
        self.lbl_sensor_meta.setText("Luồng video: Tạm dừng")
        if self._pending_camera_restart:
            self._pending_camera_restart = False
            QTimer.singleShot(150, lambda: self._start_camera_stream(silent_on_fail=False))

    def _sync_worker_flags(self) -> None:
        clip_m = self.slider_clip.value() / 100.0
        self.lbl_clip_val.setText(f"{clip_m:.2f} m")
        if self.cam_worker is None:
            return
        self.cam_worker.show_grid = self.chk_grid.isChecked()
        self.cam_worker.show_3d_cage = self.chk_cage.isChecked()
        self.cam_worker.clip_enabled = self.chk_clip.isChecked()
        self.cam_worker.clip_max_m = clip_m
        self.cam_worker.pose_mode = (
            "aruco_ring" if self.combo_scan_mode.currentIndex() == 2 else "single_or_turntable"
        )
        d_idx = self.combo_depth_view.currentIndex()
        self.cam_worker.depth_view_mode = [
            "mask_preview",
            "stereo_ir",
            "turbo",
            "gray",
            "ir",
        ][d_idx]

    def _on_exposure_changed(self) -> None:
        auto_exp = self.chk_auto_exp.isChecked()
        self.slider_exp.setEnabled(not auto_exp)
        if self.cam_worker is not None:
            self.cam_worker.set_exposure(auto_exp, self.slider_exp.value())

    def _on_emitter_toggled(self, checked: bool) -> None:
        if self.cam_worker is not None:
            self.cam_worker.set_emitter(checked)

    def _on_preset_changed(self, text: str) -> None:
        if self.cam_worker is not None:
            self.cam_worker.set_preset(text)

    def _on_worker_frame_tick(self) -> None:
        if self.cam_worker is None:
            return
        pkt = self.cam_worker.consume_latest_packet()
        if pkt is None:
            return

        self.latest_live_packet = pkt
        self.cam_canvas.update_live_frame(pkt["rgb_vis"], pkt)
        self.lbl_sec_feed.setPixmap(
            bgr_to_qpixmap(
                pkt["sec_vis"],
                max(220, self.lbl_sec_feed.width() - 4),
                max(150, self.lbl_sec_feed.height() - 4),
            )
        )

        dist = pkt["dist_m"]
        fps = pkt["fps"]
        self._update_distance_badge(dist)
        cam_tag = "D435i" if self.intrinsics.is_d435_family else "D455"
        st_flag = "Stereo IR" if pkt.get("stereo_ir_active") else "RGB-D"
        self.lbl_sensor_meta.setText(
            f"{cam_tag} ({st_flag}): {fps:4.1f} FPS   •   848×480   •   B = {self.intrinsics.ir_baseline_m*1000:.0f} mm"
        )

        z_lo, z_hi = self.intrinsics.optimal_z_range_m
        if (
            self.auto_scan_360
            and self.combo_scan_mode.currentIndex() == 2
            and pkt["is_aruco"]
            and pkt["pose_ok"]
        ):
            az_360 = (pkt["azimuth_deg"] + 360.0) % 360.0
            sector = int(az_360 // 15.0) % 24
            now = time.time()
            if (
                sector not in self.covered_360_bins
                and z_lo <= dist <= (z_hi + 0.18)
                and (now - self.last_autosave_ts) > 0.45
            ):
                self.last_autosave_ts = now
                self._commit_live_capture(tag=f"Az{az_360:.0f}")

    def _update_distance_badge(self, dist_m: float) -> None:
        cam_tag = "D435i" if self.intrinsics.is_d435_family else "D455"
        z_lo, z_hi = self.intrinsics.optimal_z_range_m
        if dist_m <= 0.05:
            self.lbl_dist_badge.setText(f"{cam_tag}: Z = -- m  •  Đưa vật vào khung ngắm")
            return

        if dist_m < z_lo:
            state = f"Quá gần (< {z_lo:.2f} m — Lùi ra)"
            bg, fg, bd = "#450a0a", "#fecaca", "#ef4444"
        elif dist_m <= z_hi:
            state = "Khoảng cách tối ưu"
            bg, fg, bd = "#064e3b", "#d1fae5", "#10b981"
        elif dist_m <= z_hi + 0.25:
            state = "Khoảng cách đạt"
            bg, fg, bd = "#1e3a8a", "#dbeafe", "#3b82f6"
        else:
            state = f"Hơi xa (> {z_hi+0.25:.2f} m — Đưa gần hơn)"
            bg, fg, bd = "#451a03", "#fef3c7", "#f59e0b"

        self.lbl_dist_badge.setText(f"{cam_tag}: Z = {dist_m:.2f} m   •   {state}")
        self.lbl_dist_badge.setStyleSheet(
            f"font-family: {FONT_STACK}; font-size: 11px; font-weight: normal; "
            f"background: {bg}; color: {fg}; border: 1px solid {bd}; "
            f"border-radius: 5px; padding: 4px 12px;"
        )

    # ------------------------------------------------------------------
    # Capture, Dual-IR Burst, Turntable Stepping & Preset Loading
    # ------------------------------------------------------------------
    def _trigger_capture(self) -> None:
        if self.latest_live_packet is None:
            QMessageBox.information(
                self, "Camera chưa kết nối", "Hãy kết nối D455 / D435i trước khi chụp hoặc nạp dữ liệu mẫu ở cột phải."
            )
            return

        scan_mode = self.combo_scan_mode.currentIndex()
        if scan_mode in (0, 1) and self.selected_target is None:
            QMessageBox.information(
                self,
                "Chưa chọn vật thể cần quét",
                "Hãy giữ chuột trái kéo khung bao quanh đúng vật thể cần quét trên màn hình Camera trước khi chụp.",
            )
            self._switch_stage_tab(0)
            return

        if scan_mode == 0:
            self.scan_writer = None
            self._last_capture_number = None
            self._turntable_reference = None
            self.spin_tt_steps.setEnabled(True)
            self.combo_tt_dir.setEnabled(True)
            self.samples.clear()
            self.covered_360_bins.clear()

        # If camera worker is actively streaming and Dual-IR Clean Stereo is enabled, request emitter-off burst!
        if (
            scan_mode == 0
            and self.cam_worker is not None
            and self.cam_worker.isRunning()
            and self.chk_dual_ir_shot.isChecked()
            and self.latest_live_packet.get("stereo_ir_active", False)
        ):
            self.lbl_status.setText("Đang chụp cặp Stereo IR sạch (tự nháy tắt đốm laser 65 ms)...")
            self.cam_worker.request_clean_stereo_capture(tag="")
        else:
            self._commit_live_capture()

    def _on_clean_stereo_captured(self, clean_pkt: Dict, tag: str) -> None:
        self.latest_live_packet = clean_pkt
        if self.combo_scan_mode.currentIndex() == 0:
            self._commit_live_capture(tag=tag, pkt_override=clean_pkt)

    def _on_turntable_interval_tick(self) -> None:
        tt_count = len(self.scan_writer.records) if self.scan_writer is not None else len(self.samples)
        n_target = self.spin_tt_steps.value()
        if tt_count >= n_target:
            self._turntable_timer.stop()
            self.btn_autoscan.setChecked(False)
            self.lbl_status.setText(f"Đã chụp đủ {n_target}/{n_target} góc xoay — Đang dựng mô hình 3D...")
            self._run_pipeline(reconstruct_3d=True)
            return
        self._commit_live_capture()

    def _commit_live_capture(self, tag: str = "", pkt_override: Optional[Dict] = None) -> None:
        pkt = pkt_override if pkt_override is not None else self.latest_live_packet
        if pkt is None:
            return
        idx = len(self.samples)
        scan_mode = self.combo_scan_mode.currentIndex()

        is_tt = scan_mode == 1 and self.selected_target is not None
        is_aruco = scan_mode == 2 and bool(pkt["is_aruco"])
        pose_source = ""
        if is_tt:
            pose_source = "indexed_turntable"
        elif is_aruco:
            pose_source = "aruco"
        if scan_mode == 1 and not is_tt:
            return
        if scan_mode == 2 and not is_aruco:
            self.lbl_status.setText("Chưa định vị được bảng ArUco. Giữ bàn xoay đứng yên và để lộ các mã.")
            return
        if self.samples and pose_source and (any(s.pose_source != pose_source for s in self.samples)
                                              or (self.scan_writer is None and self.cam_worker is not None
                                                  and self.cam_worker.isRunning())):
            self.lbl_status.setText("Nhấn Làm mới để bắt đầu phiên quét với hệ tọa độ mới.")
            return

        frame_number = pkt.get("frame_number")
        if pose_source and frame_number is not None and frame_number == self._last_capture_number:
            return
        tt_angle = 0.0
        T_cw = pkt["T_cw"].copy()
        user_box = self.selected_target.bbox_xywh if self.selected_target is not None else None
        fg_s = self.selected_target.fg_strokes.copy() if self.selected_target is not None else None
        bg_s = self.selected_target.bg_strokes.copy() if self.selected_target is not None else None
        if is_tt:
            step_k = len(self.scan_writer.records) if self.scan_writer is not None else idx
            n_steps = self.spin_tt_steps.value()
            if step_k >= n_steps:
                self.lbl_status.setText("Đã đủ góc theo nấc. Nhấn Chạy tái tạo mô hình 3D.")
                return
            sign = -1.0 if self.combo_tt_dir.currentIndex() == 0 else 1.0
            tt_angle = sign * step_k * (360.0 / n_steps)
            reference = self._turntable_reference
            base = reference.T_cam_from_world if reference is not None else self.selected_target.T_cam_from_base
            T_cw = make_turntable_pose(base, tt_angle)
            if reference is not None:
                user_box = reference.user_box_xywh
                fg_s = bg_s = None
            lbl = f"buoc_{step_k + 1:02d}_{abs(tt_angle):.0f}deg"
        else:
            lbl = f"anh_{idx + 1:02d}" + (f"_{tag}" if tag else "")
            if is_aruco:
                user_box = fg_s = bg_s = None
                direction = -T_cw[:3, :3].T @ T_cw[:3, 3]
                direction /= np.linalg.norm(direction)
                for old in self.samples:
                    previous = -old.T_cam_from_world[:3, :3].T @ old.T_cam_from_world[:3, 3]
                    if direction @ previous / np.linalg.norm(previous) > np.cos(np.deg2rad(7)):
                        self.lbl_status.setText("Góc này đã có ảnh. Xoay cả bàn và vật sang góc khác.")
                        return

        ir_r = pkt.get("raw_ir_right")
        sample = CapturedSample(
            index=idx,
            label=lbl,
            color_bgr=pkt["raw_color_bgr"].copy(),
            depth_raw_m=pkt["raw_depth_m"].copy(),
            ir_left=pkt["raw_ir"].copy() if pkt["raw_ir"] is not None else None,
            ir_right=ir_r.copy() if ir_r is not None else None,
            sample_intrinsics=pkt.get("intrinsics", self.intrinsics),
            bg_color_bgr=pkt["bg_color_bgr"].copy() if pkt["bg_color_bgr"] is not None else None,
            user_box_xywh=user_box,
            fg_strokes=fg_s,
            bg_strokes=bg_s,
            pose_valid=is_tt or bool(pkt["pose_ok"]),
            is_aruco_pose=is_aruco,
            is_turntable_pose=is_tt,
            turntable_angle_deg=tt_angle,
            pose_source=pose_source,
            reprojection_error_px=pkt.get("reprojection_error_px"),
            T_cam_from_world=T_cw,
            azimuth_deg=tt_angle if is_tt else float(pkt["azimuth_deg"]),
            camera_distance_m=float(pkt["dist_m"]),
            roi_mask=pkt["roi_mask"].copy() if pkt["roi_mask"] is not None else None,
            plane_depth_m=pkt["plane_depth"].copy() if pkt["plane_depth"] is not None else None,
            effective_radius_m=float(pkt["eff_r"]),
            effective_z_max_m=float(pkt["eff_zmax"]),
        )
        if pose_source and self.cam_worker is not None and self.cam_worker.isRunning():
            try:
                if self.scan_writer is None:
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    self.scan_writer = ScanSessionWriter(
                        self.current_scan_path / f"scan_{stamp}", sample.sample_intrinsics, pose_source,
                    )
                    self._log_cmd(f"Đã mở phiên quét {self.scan_writer.directory}")
                if sample.sample_intrinsics.to_dict() != self.scan_writer.intrinsics_dict:
                    raise ValueError("Hiệu chuẩn camera đã đổi. Nhấn Làm mới để bắt đầu phiên mới.")
                sample.pose_frame_id = self.scan_writer.directory.name
                self.scan_writer.append(sample)
            except (OSError, ValueError) as exc:
                self.lbl_status.setText(str(exc))
                return
        if pose_source:
            azimuth = abs(tt_angle) if is_tt else sample.azimuth_deg
            self.covered_360_bins.add(int((azimuth % 360.0) // 15.0))
            self.cam_canvas.set_coverage_sectors(self.covered_360_bins)
            self._last_capture_number = frame_number
        if is_tt and self._turntable_reference is None:
            self._turntable_reference = sample
            self.spin_tt_steps.setEnabled(False)
            self.combo_tt_dir.setEnabled(False)
        self.samples.append(sample)
        self.selected_sample_idx = len(self.samples) - 1
        self._refresh_frames_table()

        st_badge = "Dual-IR Stereo" if ir_r is not None else "RGB-D"
        if is_tt:
            n_steps = self.spin_tt_steps.value()
            done = len(self.scan_writer.records) if self.scan_writer is not None else len(self.samples)
            deg_inc = 360.0 / n_steps
            self.lbl_status.setText(
                f"Đã lưu bước {done}/{n_steps} ({abs(tt_angle):.0f}°, {st_badge}) — Xoay vật thêm {deg_inc:.0f}° rồi nhấn Space"
            )
        else:
            self.lbl_status.setText(
                f"Đã chụp [{lbl}] ({st_badge}) — Nhấn [Chạy tái tạo mô hình 3D] ở cột trái để dựng khối 3D"
            )
        self._log_cmd(f"Đã lưu '{lbl}' ({st_badge}, Z = {pkt['dist_m']:.2f} m)")

    def _toggle_autoscan_360(self, checked: bool) -> None:
        self.auto_scan_360 = checked
        self.btn_autoscan.setText(f"Tự chụp: {'Bật' if checked else 'Tắt'}")
        if checked:
            if self.combo_scan_mode.currentIndex() == 1:
                if self.selected_target is None:
                    self.btn_autoscan.setChecked(False)
                    QMessageBox.information(
                        self, "Chưa chọn vật", "Hãy kéo khung chọn vật thể trước khi bật Tự chụp bàn xoay."
                    )
                    return
                interval_s = max(1, self.spin_timer.value())
                self._turntable_timer.start(interval_s * 1000)
        else:
            self._turntable_timer.stop()

    def _on_load_selected_preset(self) -> None:
        idx = self.combo_sample_preset.currentIndex()
        if idx in (0, 1):
            scan_dir = self.root_dir / "data" / "scans" / "test_live"
            stem = "0002" if idx == 0 else "0001"
            label = "ly_thuy_tinh_084m" if idx == 0 else "chai_pocari_sweat"
            preset_box = (370, 200, 53, 84) if idx == 0 else (454, 82, 80, 236)

            c_path = scan_dir / "color" / f"{stem}.png"
            d_path = scan_dir / "depth_raw" / f"{stem}.png"
            intr_path = scan_dir / "intrinsics.json"
            if not c_path.exists() or not d_path.exists():
                QMessageBox.warning(self, "Thiếu tệp mẫu", f"Không tìm thấy {c_path}")
                return
            sample_intr = self.intrinsics
            if intr_path.exists():
                sample_intr = CameraIntrinsics.from_dict(
                    json.loads(intr_path.read_text(encoding="utf-8"))
                )
                self.intrinsics = sample_intr
            color = cv2.imread(str(c_path), cv2.IMREAD_COLOR)
            depth_m = cv2.imread(str(d_path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0

            target = build_selected_object_target(depth_m, sample_intr.K, preset_box)
            self._clear_session()
            self.samples = [
                CapturedSample(
                    index=0,
                    label=label,
                    color_bgr=color,
                    depth_raw_m=depth_m,
                    sample_intrinsics=sample_intr,
                    user_box_xywh=preset_box,
                    pose_valid=True,
                    T_cam_from_world=target.T_cam_from_base,
                    camera_distance_m=target.base_distance_m,
                    roi_mask=target.cylinder_roi_mask,
                    plane_depth_m=target.plane_depth_m,
                    effective_radius_m=target.radius_m,
                    effective_z_max_m=target.height_m,
                )
            ]
            self.selected_sample_idx = 0
            self.combo_1view_shape.setCurrentIndex(0 if idx == 0 else 1)
            self._refresh_frames_table()
            self._run_pipeline(reconstruct_3d=True)
        else:
            scan_dir = self.root_dir / "data" / "scans" / "demo_360_glass"
            if (scan_dir / "frames.json").exists():
                self._load_scan_from_path(scan_dir)
                self._run_pipeline(reconstruct_3d=True)

    def _open_scan_directory(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "Chọn thư mục phiên quét RGB-D", str(self.current_scan_path)
        )
        if chosen:
            self._load_scan_from_path(Path(chosen))

    def _load_scan_from_path(self, scan_dir: Path) -> None:
        try:
            intr, _, loaded = load_scan_samples(scan_dir, self.cfg)
            if not loaded:
                raise ValueError("Phiên quét chưa có khung hình.")
        except (OSError, KeyError, ValueError) as exc:
            QMessageBox.warning(self, "Không mở được phiên quét", str(exc))
            return
        self._clear_session()
        self.intrinsics = intr
        self.covered_360_bins = {int((s.azimuth_deg % 360.0) // 15.0) for s in loaded if s.pose_valid and s.pose_source}
        self.cam_canvas.set_coverage_sectors(self.covered_360_bins)
        self.samples = loaded
        self.selected_sample_idx = 0
        self._refresh_frames_table()
        if self.cam_worker is None or not self.cam_worker.isRunning():
            self.cam_canvas.update_live_frame(loaded[0].color_bgr)

    def _refresh_frames_table(self) -> None:
        self.tbl_frames.blockSignals(True)
        self.tbl_frames.setRowCount(len(self.samples))
        for r, s in enumerate(self.samples):
            ang = f"{s.azimuth_deg:+.0f}°" if s.pose_source else "Đơn"
            self.tbl_frames.setItem(r, 0, QTableWidgetItem(s.label))
            self.tbl_frames.setItem(r, 1, QTableWidgetItem(ang))
            self.tbl_frames.setItem(r, 2, QTableWidgetItem(f"{s.camera_distance_m:.2f}"))
        if 0 <= self.selected_sample_idx < len(self.samples):
            self.tbl_frames.selectRow(self.selected_sample_idx)
        self.tbl_frames.blockSignals(False)

    def _delete_selected_frame(self) -> None:
        if 0 <= self.selected_sample_idx < len(self.samples):
            self.samples.pop(self.selected_sample_idx)
            if self.scan_writer is not None:
                self.lbl_status.setText("Đã bỏ ảnh khỏi lần dựng này. Ảnh nguồn vẫn nằm trong phiên đã lưu.")
            self.selected_sample_idx = max(0, min(self.selected_sample_idx, len(self.samples) - 1))
            self._refresh_frames_table()

    def _on_frame_row_selected(self, row: int, _col: int, _pr: int, _pc: int) -> None:
        if 0 <= row < len(self.samples):
            self.selected_sample_idx = row
            s = self.samples[row]
            if s.features is not None and s.restoration is not None:
                self._populate_analysis_views(s)
            if self.cam_worker is None or not self.cam_worker.isRunning():
                self.cam_canvas.update_live_frame(
                    s.rgb_overlay if s.rgb_overlay is not None else s.color_bgr
                )

    # ------------------------------------------------------------------
    # Reconstruction
    # ------------------------------------------------------------------
    def _run_pipeline(self, reconstruct_3d: bool = True) -> None:
        if not self.samples:
            if self.latest_live_packet is not None and self.selected_target is not None:
                self._commit_live_capture(tag="auto")
            else:
                QMessageBox.information(
                    self,
                    "Chưa có khung hình vật thể",
                    "Hãy kéo khung chọn vật thể trên màn hình Camera rồi nhấn [Chụp khung hình] trước.",
                )
                self._switch_stage_tab(0)
                return

        if self.proc_worker is not None and self.proc_worker.isRunning():
            return

        self.btn_reconstruct.setEnabled(False)
        self.btn_analyze.setEnabled(False)
        self.progress_bar.setValue(10)
        self._t_start = time.time()

        shape_idx = self.combo_1view_shape.currentIndex()
        is_hollow = shape_idx == 0 and self.chk_hollow.isChecked()
        is_asym_1v = shape_idx == 2

        self.proc_worker = ProcessingWorker(
            cfg=self.cfg,
            samples=list(self.samples),
            intrinsics=self.samples[self.selected_sample_idx].sample_intrinsics or self.intrinsics,
            selected_idx=self.selected_sample_idx,
            use_deep_model=self.chk_use_dl.isChecked(),
            use_sam2=self.chk_use_dl.isChecked(),
            use_stereo_ir=self.chk_use_stereo.isChecked(),
            run_3d_reconstruction=reconstruct_3d,
            hollow_glass=is_hollow,
            asymmetric_1view=is_asym_1v,
            parent=self,
        )
        self.proc_worker.progressUpdated.connect(self._on_proc_progress)
        self.proc_worker.finishedSuccess.connect(
            lambda res: self._on_proc_finished(res, switch_to_3d=reconstruct_3d)
        )
        self.proc_worker.failedError.connect(self._on_proc_failed)
        self.proc_worker.start()

    def _on_proc_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.lbl_status.setText(msg)

    def _on_proc_finished(self, res: Dict, switch_to_3d: bool) -> None:
        elapsed = time.time() - getattr(self, "_t_start", time.time())
        self.btn_reconstruct.setEnabled(True)
        self.btn_analyze.setEnabled(True)

        active: CapturedSample = res["active_sample"]
        self._populate_analysis_views(active)

        n_v, n_f = 0, 0
        if res["mesh"] is not None or res["pcd"] is not None:
            self.current_mesh = res["mesh"]
            self.current_pcd = res["pcd"]
            self.current_scene_pcd_restored = res.get("scene_pcd_restored")
            self.current_scene_pcd_raw = res.get("scene_pcd_raw")
            self.gl_view.set_geometry_data(
                mesh=self.current_mesh,
                pcd=self.current_pcd,
                scene_pcd_restored=self.current_scene_pcd_restored,
                scene_pcd_raw=self.current_scene_pcd_raw,
                height_cm=res["height_cm"],
                diameter_cm=res["diameter_cm"],
                title=res["title_3d"],
                auto_fit=True,
            )
            n_v = self.gl_view.num_vertices
            n_f = self.gl_view.num_faces

        assert active.features is not None and active.restoration is not None
        roi_n = max(
            int(np.count_nonzero(active.roi_mask))
            if active.roi_mask is not None
            else active.depth_raw_m.size,
            1,
        )
        hole_pct = 100.0 * np.count_nonzero(active.features.hole_mask) / roi_n
        bleed_pct = 100.0 * np.count_nonzero(active.features.refraction_bleed_mask) / roi_n
        mask_px = int(np.count_nonzero(active.features.transparent_mask))
        s_intr = active.sample_intrinsics or self.intrinsics

        self._update_workspace_table(
            [
                ("Thiết bị cảm biến", s_intr.model.replace("Intel ", "")),
                ("Phương pháp Depth", active.restoration.mode_used[:26]),
                ("Số góc tích hợp", f"{len(res['used_views'])}/{len(self.samples)}"),
                ("Khoảng cách Z0", f"{active.camera_distance_m:.3f} m"),
                ("Chiều cao mesh", f"{self.gl_view.height_cm:.2f} cm"),
                ("Chiều rộng mesh", f"{self.gl_view.diameter_cm:.2f} cm"),
                ("Lỗ hổng tia IR", f"{hole_pct:.1f} %"),
                ("Khúc xạ xuyên bàn", f"{bleed_pct:.1f} %"),
                ("Diện tích mặt nạ", f"{mask_px:,} px"),
                ("Số đỉnh 3D", f"{n_v:,}"),
                ("Số mặt lưới", f"{n_f:,}"),
                ("Thời gian xử lý", f"{elapsed:.2f} s"),
            ]
        )

        self._log_cmd(
            f"Hoàn tất tái tạo 3D ({elapsed:.2f} s) [{active.restoration.mode_used}]",
            [
                f"Đỉnh: {n_v:,}, Mặt: {n_f:,} | Cao {self.gl_view.height_cm:.1f} cm × ĐK {self.gl_view.diameter_cm:.1f} cm"
            ],
        )
        self.lbl_status.setText(
            f"Hoàn tất tái tạo 3D ({elapsed:.2f} s) — Cao {self.gl_view.height_cm:.1f} cm × ĐK {self.gl_view.diameter_cm:.1f} cm"
        )
        quality = res["diagnostics"]
        if quality.get("method", "").startswith("visual_hull"):
            self._log_cmd(
                f"Dùng {len(res['used_views'])}/{len(self.samples)} ảnh. "
                f"Khoảng trống góc lớn nhất {quality['max_azimuth_gap_deg']:.0f}°. "
                f"IoU đường bao {quality['median_silhouette_iou']:.0%}. "
                f"Depth tinh chỉnh {quality['voxels_carved_by_depth']:,} voxel.",
                [f"{label} — {reason}" for label, reason in res["rejected_views"].items()],
            )
            if not quality["passes_silhouette_check"]:
                self.lbl_status.setText("Chưa đủ độ phủ góc hoặc đường bao chưa khớp. Xem chi tiết trong nhật ký.")
            if quality["workspace_edge_touched"]:
                self.lbl_status.setText("Mesh chạm biên thể tích quét. Kiểm tra kích thước vùng đặt vật.")
            self.chk_scene_overlay.setChecked(False)
            self.btn_show_surface.click()
        self._switch_stage_tab(3 if switch_to_3d else 1)

    def _on_proc_failed(self, err_msg: str) -> None:
        self.btn_reconstruct.setEnabled(True)
        self.btn_analyze.setEnabled(True)
        QMessageBox.critical(self, "Lỗi xử lý", err_msg[:850])

    def _populate_analysis_views(self, s: CapturedSample) -> None:
        if s.features is None or s.restoration is None:
            return
        z_ref = s.camera_distance_m if s.camera_distance_m > 0.1 else 0.75
        d_min = max(0.18, z_ref - 0.28)
        d_max = z_ref + 0.45

        self.tab_features.update_analysis(
            rgb_overlay=s.rgb_overlay if s.rgb_overlay is not None else s.color_bgr,
            depth_raw_m=s.depth_raw_m,
            features=s.features,
            roi_mask=s.roi_mask,
            plane_z_m=s.camera_distance_m,
            d_min=d_min,
            d_max=d_max,
        )
        self.tab_depth.update_depth_charts(
            depth_raw_m=s.depth_raw_m,
            dl_metric_m=(
                s.restoration.stereo_ir_depth_m
                if s.restoration.stereo_ir_depth_m is not None
                else s.restoration.dl_metric_depth_m
            ),
            depth_restored_m=s.restoration.depth_restored_m,
            transparent_mask=s.features.transparent_mask,
            plane_depth_m=s.plane_depth_m,
            inlier_ratio=s.restoration.inlier_ratio,
            mode_used=s.restoration.mode_used,
            d_min=d_min,
            d_max=d_max,
        )

    # ------------------------------------------------------------------
    # Reset & Export
    # ------------------------------------------------------------------
    def _clear_session(self) -> None:
        self._turntable_timer.stop()
        self.btn_autoscan.setChecked(False)
        self.samples.clear()
        self.scan_writer = None
        self._last_capture_number = None
        self._turntable_reference = None
        self.spin_tt_steps.setEnabled(True)
        self.combo_tt_dir.setEnabled(True)
        self.covered_360_bins.clear()
        self.cam_canvas.set_coverage_sectors(set())
        self.selected_sample_idx = 0
        self.current_mesh = None
        self.current_pcd = None
        self.current_scene_pcd_restored = None
        self.current_scene_pcd_raw = None
        self.gl_view.clear_geometry()
        self._refresh_frames_table()
        self.tbl_workspace.setRowCount(0)
        self._switch_stage_tab(0)

    def _on_export_aruco_board(self) -> None:
        board = ArucoRingBoard.from_config(self.cfg)
        sheet = board.render_a4_sheet(dpi=300)
        default_path = str(self.root_dir / "data" / "boards" / "aruco_ring_A4_300dpi.png")
        save_path, _ = QFileDialog.getSaveFileName(
            self, "Xuất bảng chuẩn ArUco Ring khổ A4 (300 DPI)", default_path, "PNG Image (*.png)"
        )
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(save_path, sheet)
            self._log_cmd(f"Đã lưu bảng chuẩn ArUco A4 tại '{save_path}'")

    def _export_outputs(self) -> None:
        if self.current_mesh is None and self.current_pcd is None:
            QMessageBox.information(
                self, "Chưa có mô hình 3D", "Hãy nhấn [Chạy tái tạo mô hình 3D] trước khi xuất tệp."
            )
            return

        out_folder = QFileDialog.getExistingDirectory(
            self, "Chọn thư mục lưu kết quả (.ply, .obj, .png)", str(self.root_dir / "outputs")
        )
        if not out_folder:
            return

        out_p = Path(out_folder)
        saved = []
        if self.current_mesh is not None and len(self.current_mesh.vertices) > 0:
            ply_f = out_p / "transparent_object_mesh.ply"
            obj_f = out_p / "transparent_object_mesh.obj"
            o3d.io.write_triangle_mesh(str(ply_f), self.current_mesh)
            o3d.io.write_triangle_mesh(str(obj_f), self.current_mesh)
            saved.extend([ply_f.name, obj_f.name])

        if self.current_pcd is not None and len(self.current_pcd.points) > 0:
            pcd_f = out_p / "transparent_object_pointcloud.ply"
            o3d.io.write_point_cloud(str(pcd_f), self.current_pcd)
            saved.append(pcd_f.name)

        if self.current_scene_pcd_restored is not None and len(self.current_scene_pcd_restored.points) > 0:
            sc_rest_f = out_p / "captured_scene_restored_pointcloud.ply"
            o3d.io.write_point_cloud(str(sc_rest_f), self.current_scene_pcd_restored)
            saved.append(sc_rest_f.name)

        if self.current_scene_pcd_raw is not None and len(self.current_scene_pcd_raw.points) > 0:
            sc_raw_f = out_p / "captured_scene_raw_pointcloud.ply"
            o3d.io.write_point_cloud(str(sc_raw_f), self.current_scene_pcd_raw)
            saved.append(sc_raw_f.name)

        vp_f = out_p / "figure_3d_model.png"
        self.gl_view.grab().save(str(vp_f))
        saved.append(vp_f.name)

        chart_f = out_p / "figure_depth_charts.png"
        self.tab_depth.fig.savefig(str(chart_f), dpi=150)
        saved.append(chart_f.name)

        QMessageBox.information(
            self, "Xuất tệp hoàn tất", f"Đã lưu tại {out_p}:\n- " + "\n- ".join(saved)
        )

    def closeEvent(self, event) -> None:
        self._turntable_timer.stop()
        if self.cam_worker is not None and self.cam_worker.isRunning():
            self.cam_worker.request_stop()
            self.cam_worker.wait(2000)
        super().closeEvent(event)
