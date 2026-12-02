"""Small project-authored GUI: calibrated capture, mask annotation, local models."""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import copy

import cv2
import numpy as np
import torch  # Before Qt on this environment.
from PySide6.QtCore import Qt, QTimer, Signal, QThread, QPointF, QRectF
from PySide6.QtGui import QImage, QPainter, QColor, QPolygonF, QShortcut, QKeySequence
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QPushButton, QLabel, QLineEdit, QComboBox, QTabWidget, QListWidget,
                               QFileDialog, QMessageBox, QSpinBox, QDoubleSpinBox, QProgressBar, QScrollArea)

from transparent3d.config import ROOT, FitConfig
from transparent3d.camera import RealSenseCamera
from transparent3d.calibration import RingBoard, align_empty_board
from transparent3d.geometry import workspace_roi
from transparent3d.scene import read_json, write_json, intrinsics_matrix, load_scene
from transparent3d.segmentation import classical_segment, LearnedSegmenter


class ImageCanvas(QWidget):
    roiSelected = Signal(tuple)
    edited = Signal()

    def __init__(self):
        super().__init__()
        self.image = None; self.mask = None; self.mode = 'view'; self.anchor = None; self.cursor = None
        self.setMinimumSize(360, 280)

    def set_image(self, image, mask=None):
        self.image = image.copy(); self.mask = mask.copy() if mask is not None else None
        self.update()

    def image_rect(self):
        if self.image is None: return QRectF()
        h, w = self.image.shape[:2]; ratio = min(self.width()/w, self.height()/h)
        return QRectF((self.width()-w*ratio)/2, (self.height()-h*ratio)/2, w*ratio, h*ratio)

    def point(self, event):
        rect = self.image_rect()
        if self.image is None or not rect.contains(event.position()): return None
        return (int((event.position().x()-rect.x())*self.image.shape[1]/rect.width()),
                int((event.position().y()-rect.y())*self.image.shape[0]/rect.height()))

    def paintEvent(self, event):
        painter = QPainter(self); painter.fillRect(self.rect(), QColor('#17202c'))
        if self.image is None:
            painter.setPen(Qt.GlobalColor.white); painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'RGB / mặt nạ')
            return
        display = self.image.copy()
        if self.mask is not None:
            selected = self.mask > 0
            display[selected] = (.55*display[selected]+.45*np.array([20, 220, 250])).astype(np.uint8)
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888)
        painter.drawImage(self.image_rect(), image)
        if self.mode == 'roi' and self.anchor and self.cursor:
            h, w = self.image.shape[:2]; rect = self.image_rect()
            a = QPointF(rect.x()+self.anchor[0]*rect.width()/w, rect.y()+self.anchor[1]*rect.height()/h)
            b = QPointF(rect.x()+self.cursor[0]*rect.width()/w, rect.y()+self.cursor[1]*rect.height()/h)
            painter.setPen(QColor('#ffd34d')); painter.drawRect(QRectF(a, b).normalized())

    def brush(self, point):
        if point is None or self.mode not in ('fg', 'bg'): return
        if self.mask is None: self.mask = np.zeros(self.image.shape[:2], np.uint8)
        radius = max(2, round(6*self.image.shape[1]/max(self.image_rect().width(), 1)))
        cv2.circle(self.mask, point, radius, 255 if self.mode == 'fg' else 0, -1)
        self.edited.emit(); self.update()

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton: return
        point = self.point(event)
        self.anchor = point; self.cursor = point; self.brush(point)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.cursor = self.point(event); self.brush(self.cursor); self.update()

    def mouseReleaseEvent(self, event):
        end = self.point(event)
        if self.mode == 'roi' and self.anchor and end:
            x, y = min(self.anchor[0], end[0]), min(self.anchor[1], end[1])
            width, height = abs(self.anchor[0]-end[0]), abs(self.anchor[1]-end[1])
            if min(width, height) >= 10: self.roiSelected.emit((x, y, width, height))
        self.anchor = None; self.cursor = None; self.update()


class MeshCanvas(QWidget):
    """Project's own shaded orthographic view; metric camera fitting is separate."""
    def __init__(self):
        super().__init__(); self.vertices = None; self.faces = None; self.angle = .6; self.anchor = None
        self.setMinimumSize(360, 280)

    def set_mesh(self, mesh):
        self.vertices = np.asarray(mesh.vertices).copy(); self.faces = np.asarray(mesh.triangles).copy(); self.update()

    def paintEvent(self, event):
        painter = QPainter(self); painter.fillRect(self.rect(), QColor('#17202c'))
        if self.vertices is None: return
        vertices = self.vertices-(self.vertices.min(0)+self.vertices.max(0))/2
        c, s = np.cos(self.angle), np.sin(self.angle)
        rotation = np.array([[c, -s, 0], [.35*s, .35*c, -.94], [.94*s, .94*c, .35]])
        rotated = vertices@rotation.T
        scale = .8*min(self.width(), self.height())/max(np.ptp(rotated[:, 0]), np.ptp(rotated[:, 1]), 1e-6)
        pixels = rotated[:, :2]*scale+[self.width()/2, self.height()/2]
        triangles = rotated[self.faces]
        normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
        brightness = .3+.7*np.abs(normals[:, 2])/np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
        painter.setPen(Qt.PenStyle.NoPen)
        for i in np.argsort(triangles[:, :, 2].mean(1)):
            painter.setBrush(QColor(*map(int, np.array([90, 190, 225])*brightness[i])))
            painter.drawPolygon(QPolygonF([QPointF(*point) for point in pixels[self.faces[i]]]))

    def mousePressEvent(self, event): self.anchor = event.position().x()
    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton and self.anchor is not None:
            self.angle += (event.position().x()-self.anchor)*.01; self.anchor = event.position().x(); self.update()


class ReconstructionThread(QThread):
    status = Signal(int, str)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, directory, config, device, output, checkpoint):
        super().__init__(); self.directory = directory; self.config = copy.deepcopy(config)
        self.device = device; self.output = output; self.checkpoint = checkpoint

    def run(self):
        try:
            from transparent3d.reconstruction import reconstruct
            self.status.emit(0, 'Đang phân đoạn từng view bằng mã của dự án...')
            scene = load_scene(self.directory, self.config, checkpoint=self.checkpoint,
                               device=self.device, artifacts=self.output)
            result = reconstruct(scene, FitConfig.from_dict(self.config['reconstruction']), self.device, self.output,
                                 progress=lambda i, total, score: self.status.emit(round(100*i/total), f'{i}/{total} · IoU huấn luyện {score:.1%}'),
                                 cancelled=self.isInterruptionRequested)
            self.completed.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class Studio(QMainWindow):
    def __init__(self, config):
        super().__init__(); self.config = copy.deepcopy(config); self.camera = None; self.frame = None
        self.pose = None; self.intrinsics = None; self.records = []; self.background = None; self.worker = None
        self.session_directory = None
        self.background_pose = None
        self.box = None; self.label_name = None; self.label_edited = False
        self.board = RingBoard(config['board'])
        stamp = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).strftime('%Y%m%d_%H%M%S')
        self.setWindowTitle('Transparent 3D · Mô hình tự xây · Xử lý ảnh và Thị giác robot'); self.resize(1280, 820)
        main = QWidget(); self.setCentralWidget(main); layout = QHBoxLayout(main)
        side = QWidget(); controls = QVBoxLayout(side)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(side)
        scroll.setMinimumWidth(300); scroll.setMaximumWidth(330); layout.addWidget(scroll)
        self.path = QLineEdit(str(ROOT/'data/scans'/f'scratch_{stamp}'))
        controls.addWidget(QLabel('Phiên quét')); controls.addWidget(self.path)
        self.device = QComboBox(); self.device.addItems(['cuda', 'cpu']); self.device.setCurrentText(config['device']); controls.addWidget(self.device)
        self.button(controls, 'Kết nối / ngắt D455', self.connect_camera)
        self.button(controls, 'Xuất bảng ArUco A4', self.export_board)
        self.button(controls, 'Chụp nền trống', self.capture_background)
        self.button(controls, 'Khoanh ROI ảnh', lambda: setattr(self.live, 'mode', 'roi'))
        self.button(controls, 'Chụp view có pose (Space)', self.capture)
        self.button(controls, 'Phiên mới', self.new_session)
        self.button(controls, 'Mở phiên đã lưu', self.open_session)
        controls.addWidget(QLabel('ROI vật lý: bán kính / chiều cao (cm)'))
        self.radius = QDoubleSpinBox(); self.radius.setRange(1, 20); self.radius.setValue(config['workspace']['radius_m']*100)
        self.height = QDoubleSpinBox(); self.height.setRange(2, 50); self.height.setValue(config['workspace']['height_m']*100)
        controls.addWidget(self.radius); controls.addWidget(self.height)
        checkpoint_label = QLabel('Checkpoint GlassMaskNet do nhóm tự huấn luyện (tùy chọn)')
        checkpoint_label.setWordWrap(True); controls.addWidget(checkpoint_label)
        self.checkpoint = QLineEdit(); controls.addWidget(self.checkpoint)
        self.button(controls, 'Chọn checkpoint của nhóm', self.choose_checkpoint)
        self.steps = QSpinBox(); self.steps.setRange(1, 20000); self.steps.setValue(config['reconstruction']['iterations'])
        controls.addWidget(QLabel('Số bước tối ưu ObjectSDF')); controls.addWidget(self.steps)
        self.run_button = self.button(controls, 'Tái tạo từ các view đã chụp', self.run_reconstruction)
        self.button(controls, 'Dừng tối ưu', self.cancel)
        self.progress = QProgressBar(); controls.addWidget(self.progress)
        self.info = QLabel('Cố định cam, quay vật cùng bảng. Không dùng mạng hoặc trọng số tải sẵn.')
        self.info.setWordWrap(True); controls.addWidget(self.info); controls.addStretch()
        self.tabs = QTabWidget(); layout.addWidget(self.tabs, 1)
        self.live = ImageCanvas(); self.tabs.addTab(self.live, '1 · RGB và pose ArUco')
        self.live.roiSelected.connect(self.select_roi)
        tab = QWidget(); row = QHBoxLayout(tab); self.frames = QListWidget(); self.frames.setMaximumWidth(140)
        self.frames.currentTextChanged.connect(self.select_view); row.addWidget(self.frames)
        right = QVBoxLayout(); row.addLayout(right, 1); self.annotation = ImageCanvas(); right.addWidget(self.annotation, 1)
        tools = QHBoxLayout(); right.addLayout(tools)
        for title, mode in [('Xem', 'view'), ('Tô vật', 'fg'), ('Xóa nền', 'bg')]:
            button = QPushButton(title); button.clicked.connect(lambda checked=False, m=mode: setattr(self.annotation, 'mode', m)); tools.addWidget(button)
        button = QPushButton('Tách bằng XLA'); button.clicked.connect(self.segment_selected); tools.addWidget(button)
        button = QPushButton('Lưu nhãn đã kiểm tra'); button.clicked.connect(self.save_label); tools.addWidget(button)
        self.annotation.edited.connect(lambda: setattr(self, 'label_edited', True))
        self.tabs.addTab(tab, '2 · Phân đoạn và gán nhãn')
        self.mesh_view = MeshCanvas(); self.tabs.addTab(self.mesh_view, '3 · Mô hình 3D tự học')
        self.timer = QTimer(self); self.timer.timeout.connect(self.update_frame)
        self.shortcut = QShortcut(QKeySequence('Space'), self); self.shortcut.activated.connect(self.capture)

    def button(self, layout, text, callback):
        button = QPushButton(text); button.clicked.connect(callback); layout.addWidget(button); return button

    def message(self, text):
        self.info.setText(text)

    def connect_camera(self):
        if self.camera is not None:
            self.timer.stop(); self.camera.stop(); self.camera = None; return
        try:
            self.frame = None; self.pose = None
            self.camera = RealSenseCamera(self.config['camera']); self.intrinsics = self.camera.start()
            self.timer.start(40); self.message('Đã kết nối. Cần thấy ≥4 marker để lưu pose chính xác.')
        except Exception as exc:
            self.camera = None; self.message(str(exc))

    def update_frame(self):
        try:
            self.frame = self.camera.read(); K = intrinsics_matrix(self.intrinsics)
            self.pose, report, overlay = self.board.estimate(self.frame['color'], K, self.intrinsics.get('coeffs'))
            self.pose_report = report
            self.live.set_image(overlay)
            self.statusBar().showMessage(f"ArUco {report.get('markers', 0)} marker · lỗi chiếu {report.get('reprojection_px', 0):.2f} px · {len(self.records)} view")
        except Exception as exc: self.message(str(exc))

    def export_board(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Lưu bảng A4; in đúng 100%', str(ROOT/'outputs/aruco_a4.png'), 'PNG (*.png)')
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(path, self.board.sheet())

    def select_roi(self, box):
        self.box = box; self.live.mode = 'view'; self.message(f'Đã khoanh vùng RGB {box}; raw depth không dùng làm hình học vật.')

    def capture_background(self):
        if self.frame is None: self.message('Kết nối camera và đưa vật ra khỏi vùng quét trước.'); return
        self.background = self.frame['color'].copy()
        self.background_pose = self.pose.copy() if self.pose is not None else None
        self.message('Đã lấy nền trống với pose bảng; sẽ đăng ký nền khi bảng quay.' if self.background_pose is not None
                     else 'Đã lấy nền nhưng chưa có pose bảng. Nên chụp lại khi thấy đủ marker.')

    def capture(self):
        if self.frame is None or self.pose is None:
            self.message('Chưa có RGB và pose ArUco hợp lệ. Không lưu view để tránh dựng sai.'); return
        directory = Path(self.path.text())
        if self.records and self.session_directory is not None and directory.resolve() != self.session_directory:
            self.message('Chọn Phiên mới trước khi đổi thư mục, không ghép nhầm ảnh/pose.'); return
        if not self.records and (directory/'frames.json').exists():
            self.message('Thư mục đã có phiên. Mở phiên đó hoặc chọn thư mục mới trước khi chụp.'); return
        if self.records and (directory/'intrinsics.json').exists():
            previous_intrinsics = read_json(directory/'intrinsics.json')
            if any(not np.isclose(previous_intrinsics[key], self.intrinsics[key])
                   for key in ('width', 'height', 'fx', 'fy', 'cx', 'cy')):
                self.message('Camera hoặc nội tại đã đổi. Hãy tạo phiên mới, không ghép lẫn hiệu chuẩn.'); return
        if self.records:
            previous = self.records[-1]
            if previous.get('frame_number') == self.frame['frame_number']: return
            last = np.asarray(previous['T_cam_from_world']); a = -last[:3, :3].T@last[:3, 3]
            b = -self.pose[:3, :3].T@self.pose[:3, 3]
            if a@b/(np.linalg.norm(a)*np.linalg.norm(b)) > np.cos(np.radians(5)):
                self.message('Góc quá gần view trước. Quay vật cùng bảng thêm khoảng 10–15°.'); return
        name = f'{len(self.records):04d}'
        for folder in ('color', 'depth_raw', 'roi', 'labels'): (directory/folder).mkdir(parents=True, exist_ok=True)
        try:
            roi = workspace_roi(self.frame['color'].shape[:2], self.pose, intrinsics_matrix(self.intrinsics), self.radius.value()/100, self.height.value()/100)
            reference = self.background
            if reference is not None and self.background_pose is not None:
                reference = align_empty_board(reference, self.background_pose, self.pose,
                                               intrinsics_matrix(self.intrinsics), self.intrinsics.get('coeffs'))
        except ValueError as exc:
            self.message(str(exc)); return
        if self.box:
            x, y, w, h = self.box; selected = np.zeros_like(roi); selected[y:y+h, x:x+w] = 255; roi &= selected
        cv2.imwrite(str(directory/'color'/f'{name}.png'), self.frame['color'])
        cv2.imwrite(str(directory/'depth_raw'/f'{name}.png'), self.frame['depth'])
        cv2.imwrite(str(directory/'roi'/f'{name}.png'), roi)
        if self.background is not None:
            cv2.imwrite(str(directory/'background.png'), self.background)
            if self.background_pose is not None:
                write_json(directory/'background_pose.json', self.background_pose.tolist())
            (directory/'background').mkdir(exist_ok=True)
            cv2.imwrite(str(directory/'background'/f'{name}.png'), reference)
        self.records.append({'stem': name, 'pose_valid': True, 'pose_source': 'aruco',
                             'pose_frame_id': str(directory.resolve()),
                             'T_cam_from_world': self.pose.tolist(), 'frame_number': self.frame['frame_number'],
                             'reprojection_px': self.pose_report.get('reprojection_px')})
        write_json(directory/'frames.json', self.records); write_json(directory/'intrinsics.json', self.intrinsics)
        write_json(directory/'workspace.json', {'radius_m': self.radius.value()/100, 'height_m': self.height.value()/100})
        self.session_directory = directory.resolve(); self.path.setReadOnly(True)
        self.frames.addItem(name); self.message(f'Đã lưu view {name}. RGB và pose là dữ liệu chính; depth chỉ đối chứng.')

    def new_session(self):
        if self.worker is not None and self.worker.isRunning():
            self.message('Dừng tối ưu hoặc chờ hoàn tất trước khi đổi phiên.'); return
        self.timer.stop()
        if self.camera: self.camera.stop(); self.camera = None
        self.records = []; self.frame = None; self.pose = None; self.intrinsics = None
        self.background = None; self.background_pose = None; self.box = None; self.label_name = None; self.session_directory = None
        stamp = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).strftime('%Y%m%d_%H%M%S_%f')
        self.path.setReadOnly(False); self.path.setText(str(ROOT/'data/scans'/f'scratch_{stamp}'))
        self.frames.clear(); self.annotation.image = None; self.annotation.mask = None; self.annotation.update()
        self.live.image = None; self.live.mask = None; self.live.update()
        self.mesh_view.vertices = None; self.mesh_view.update(); self.progress.setValue(0)
        self.message('Đã tạo phiên mới; dữ liệu phiên cũ vẫn được giữ. Kết nối camera để bắt đầu.')

    def open_session(self):
        if self.worker is not None and self.worker.isRunning():
            self.message('Dừng tối ưu hoặc chờ hoàn tất trước khi mở phiên khác.'); return
        path = QFileDialog.getExistingDirectory(self, 'Mở phiên RGB + pose', str(ROOT/'data/scans'))
        if not path: return
        try:
            records = read_json(Path(path)/'frames.json'); intrinsics = read_json(Path(path)/'intrinsics.json')
            if self.camera: self.timer.stop(); self.camera.stop(); self.camera = None
            self.frame = None; self.path.setText(path); self.records = records; self.intrinsics = intrinsics
            self.session_directory = Path(path).resolve(); self.path.setReadOnly(True)
            self.frames.clear(); self.frames.addItems([r['stem'] for r in records])
            if (Path(path)/'workspace.json').exists():
                volume = read_json(Path(path)/'workspace.json'); self.radius.setValue(volume['radius_m']*100); self.height.setValue(volume['height_m']*100)
            if records: self.frames.setCurrentRow(0)
        except Exception as exc: self.message(str(exc))

    def select_view(self, name):
        if not name: return
        directory = Path(self.path.text()); image = cv2.imread(str(directory/'color'/f'{name}.png'))
        if image is None: self.message('Không đọc được RGB.'); return
        mask = None
        if (directory/'labels.json').exists():
            labels = read_json(directory/'labels.json')
            if name in labels and labels[name].get('source') in ('manual', 'synthetic_ground_truth'):
                mask = cv2.imread(str(directory/labels[name]['path']), 0)
        self.label_name = name; self.label_edited = False; self.annotation.set_image(image, mask)

    def segment_selected(self):
        if not self.label_name: self.message('Chọn một view trong danh sách.'); return
        try:
            directory = Path(self.path.text()); image = self.annotation.image
            record = next(r for r in self.records if r['stem'] == self.label_name)
            roi_path = directory/'roi'/f'{self.label_name}.png'
            roi = cv2.imread(str(roi_path), 0) if roi_path.exists() else workspace_roi(image.shape[:2], np.asarray(record['T_cam_from_world']), intrinsics_matrix(self.intrinsics), self.radius.value()/100, self.height.value()/100)
            bg_path = directory/'background'/f'{self.label_name}.png'
            if not bg_path.is_file(): bg_path = directory/'background.png'
            background = cv2.imread(str(bg_path)) if bg_path.exists() else None
            if self.checkpoint.text():
                result, _ = LearnedSegmenter(self.checkpoint.text(), self.device.currentText()).segment(image, roi, background)
            else:
                result = classical_segment(image, roi, self.config['segmentation'], background).mask
            self.annotation.set_image(image, result); self.label_edited = False
            self.message('Kiểm tra thân vật và lỗ quai, tô/xóa nếu cần rồi lưu nhãn.')
        except Exception as exc: self.message(str(exc))

    def save_label(self):
        if not self.label_name or self.annotation.mask is None or not self.annotation.mask.any():
            self.message('Chưa có mask để lưu.'); return
        directory = Path(self.path.text()); (directory/'labels').mkdir(exist_ok=True)
        cv2.imwrite(str(directory/'labels'/f'{self.label_name}.png'), self.annotation.mask)
        labels = read_json(directory/'labels.json') if (directory/'labels.json').exists() else {}
        labels[self.label_name] = {'source': 'manual', 'path': f'labels/{self.label_name}.png',
                                  'human_reviewed': True, 'brush_edited': self.label_edited,
                                  'pretrained_weights_used': False}
        write_json(directory/'labels.json', labels); self.message('Đã lưu nhãn do người dùng kiểm tra, có thể dùng huấn luyện mạng của nhóm.')

    def choose_checkpoint(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Checkpoint GlassMaskNet tự huấn luyện', str(ROOT/'models'), 'PyTorch (*.pt)')
        if path: self.checkpoint.setText(path)

    def run_reconstruction(self):
        if self.worker is not None and self.worker.isRunning(): return
        if len(self.records) < 3:
            self.message('Cần ít nhất 3 view có pose khác nhau. Quét đủ vòng cho kết quả đáng tin cậy hơn.'); return
        config = copy.deepcopy(self.config); config['reconstruction']['iterations'] = self.steps.value()
        config['workspace'].update(radius_m=self.radius.value()/100, height_m=self.height.value()/100)
        output = Path(self.path.text())/'reconstruction'
        self.worker = ReconstructionThread(Path(self.path.text()), config, self.device.currentText(), output, self.checkpoint.text() or None)
        self.worker.status.connect(lambda value, text: (self.progress.setValue(value), self.message(text)))
        self.worker.failed.connect(self.failed); self.worker.completed.connect(self.completed)
        self.run_button.setEnabled(False); self.worker.start()

    def completed(self, result):
        mesh, report = result; self.mesh_view.set_mesh(mesh); self.tabs.setCurrentIndex(2); self.run_button.setEnabled(True)
        self.message(f"Hoàn tất trên {report['device']} · {report['object_count']} thành phần · IoU {report['median_iou']:.1%}. Kích thước mm cần mẫu chuẩn kiểm chứng.")

    def failed(self, text): self.run_button.setEnabled(True); self.message(text)
    def cancel(self):
        if self.worker is not None and self.worker.isRunning(): self.worker.requestInterruption()

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.worker.requestInterruption()
            if not self.worker.wait(2500): self.message('Đang dừng tối ưu...'); event.ignore(); return
        self.timer.stop()
        if self.camera: self.camera.stop()
        event.accept()


def launch(config):
    import os
    os.environ.pop('QT_QPA_PLATFORM_PLUGIN_PATH', None)
    os.environ.pop('QT_PLUGIN_PATH', None)
    application = QApplication.instance() or QApplication([])
    window = Studio(config); window.show()
    return application.exec()
