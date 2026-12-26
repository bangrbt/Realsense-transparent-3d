"""Small project-authored GUI: calibrated capture, mask annotation, local models."""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import copy

import cv2
import numpy as np
import torch  # Before Qt on this environment.
from PySide6.QtCore import Qt, QTimer, Signal, QThread, QPointF, QRectF
from PySide6.QtGui import QImage, QPainter, QColor, QPolygonF, QShortcut, QKeySequence, QPalette
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QPushButton, QLabel, QLineEdit, QComboBox, QTabWidget, QListWidget,
                               QFileDialog, QMessageBox, QSpinBox, QListWidgetItem, QDoubleSpinBox, QProgressBar, QScrollArea, QCheckBox)

from transparent3d.config import ROOT, FitConfig
from transparent3d.camera import RealSenseCamera
from transparent3d.calibration import table_frame
from transparent3d.tracking import BackgroundTracker, pose_distance, read_robot_packet
import time
from transparent3d.geometry import workspace_roi
from transparent3d.quality import capture_quality
from transparent3d.scene import read_json, write_json, intrinsics_matrix, load_scene, write_image
from transparent3d.annotations import AnnotationSession, cached_prediction, predict_session, prediction_index,display_prediction


class ImageCanvas(QWidget):
    roiSelected = Signal(tuple)
    edited = Signal()
    pointSelected = Signal(tuple)

    def __init__(self):
        super().__init__()
        self.image = None; self.mask = None; self.mode = 'view'; self.anchor = None; self.cursor = None
        self.preview_limit=None;self.preview_rgb=None
        self.setMinimumSize(360, 280)

    def set_image(self, image, mask=None):
        self.image = image.copy(); self.mask = mask.copy() if mask is not None else None
        self.preview_rgb=None
        if self.preview_limit and mask is None:
            h,w=image.shape[:2];ratio=min(1.,self.preview_limit/max(h,w))
            small=cv2.resize(image,(max(1,round(w*ratio)),max(1,round(h*ratio))),interpolation=cv2.INTER_AREA) if ratio<1 else image
            self.preview_rgb=cv2.cvtColor(small,cv2.COLOR_BGR2RGB)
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
        if self.preview_rgb is not None and self.mode in ('view','origin'):
            rgb=self.preview_rgb;image=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888)
            painter.drawImage(self.image_rect(),image);return
        display = self.image.copy()
        if self.mask is not None:
            from transparent3d.foundation_segmentation import mask_overlay
            display = mask_overlay(display, self.mask)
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
        if self.mode == "origin" and point is not None:
            self.pointSelected.emit(point); return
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
        self.preview=None;self.preview_key=None;self.preview_image=None
        self.setMinimumSize(360, 280)

    def set_mesh(self, mesh):
        from transparent3d.mesh_preview import OrthographicPreview
        vertices=np.asarray(mesh.vertices).copy();faces=np.asarray(mesh.triangles).copy()
        self.preview=OrthographicPreview(vertices,faces)
        self.vertices=vertices;self.faces=faces;self.preview_key=None;self.preview_image=None;self.update()

    def paintEvent(self, event):
        painter = QPainter(self); painter.fillRect(self.rect(), QColor('#17202c'))
        if self.vertices is None: return
        if self.preview is None:return
        # Bound the display raster only. All original mesh faces participate in
        # visibility; the source geometry and exported mesh stay unchanged.
        factor=min(1.,1000/max(self.width(),self.height()))
        width=max(1,round(self.width()*factor));height=max(1,round(self.height()*factor))
        key=(width,height,self.angle)
        if self.preview_key!=key:
            array=self.preview.render(width,height,self.angle)
            self.preview_image=QImage(array.data,width,height,array.strides[0],QImage.Format.Format_RGB888).copy()
            self.preview_key=key
        painter.drawImage(self.rect(),self.preview_image)

    def mousePressEvent(self, event): self.anchor = event.position().x()
    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton and self.anchor is not None:
            self.angle += (event.position().x()-self.anchor)*.01; self.anchor = event.position().x(); self.update()


class SegmentationThread(QThread):
    status = Signal(int, str)
    viewReady = Signal(str)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self,directory,config,device,checkpoint,selected_name=None):
        super().__init__(); self.directory = directory; self.config = copy.deepcopy(config)
        self.device = device; self.checkpoint = checkpoint
        self.selected_name=selected_name

    def run(self):
        try:
            from transparent3d.pose_refinement import prepare_scene_poses
            from transparent3d.foundation_segmentation import enabled
            from transparent3d.segmentation import resolve_mask_checkpoint
            resolved=resolve_mask_checkpoint(self.directory,self.checkpoint,self.config['segmentation'])
            if enabled(self.config['segmentation'],resolved):
                pose_file=None  # Image segmentation does not require metric camera calibration.
            else:
                pose_file,_=prepare_scene_poses(self.directory,self.directory/'processing/pose_refinement',self.config,self.checkpoint,
                    progress=lambda i,n,phase:self.status.emit(0,f'Hiệu chỉnh pose nền · {phase} {i}/{n}'),
                    cancelled=self.isInterruptionRequested)
            def progress(index,total,name):
                self.status.emit(round(100*index/max(total,1)),f'Phân đoạn {index}/{total} · ảnh {name}')
                self.viewReady.emit(name)
            if self.selected_name is None:
                report = predict_session(self.directory,self.config,self.checkpoint,self.device,
                                         progress=progress,cancelled=self.isInterruptionRequested,pose_file=pose_file)
            else:
                session=AnnotationSession(self.directory,self.config,self.checkpoint,self.device,
                    progress=progress,cancelled=self.isInterruptionRequested,pose_file=pose_file)
                record=next(r for r in session.records if r['stem']==self.selected_name)
                _,metadata=session.predict(record,force=True);self.viewReady.emit(self.selected_name)
                report={'predicted':1,'reviewed_preserved':0,'needs_review':int(bool(metadata['needs_review_reasons'])),
                        'failed':{},'cancelled':False}
            if self.config['segmentation'].get('export_geometric_features',False):
                from transparent3d.zero_label import export_features
                export_features(self.directory,self.directory/'processing/geometric_features',pose_file)
            if self.config.get('auto_qc',{}).get('enabled',False) and (self.directory/'reconstruction/mesh.ply').is_file():
                self.status.emit(99,'Đã lưu mask · đang đối chiếu với mesh lần trước...')
                inspected=load_scene(self.directory,self.config,checkpoint=self.checkpoint,device=self.device,pose_file=pose_file,qc_report_only=True)
                report['auto_qc']=inspected.auto_qc
                if not inspected.auto_qc.get('safe_to_optimize',True):
                    report['warnings']=['Mask đã lưu; mesh lần trước chưa qua kiểm tra với mask hiện tại.']+inspected.auto_qc.get('warnings',[])
            if self.selected_name is None and not report['cancelled'] and self.config.get('pose_consistency',{}).get('enabled',True):
                from transparent3d.pose_consistency import check_session,message
                self.status.emit(99,'Đã lưu mask · đang kiểm tra độ khớp mask–pose giữa các góc...')
                try:
                    consistency=check_session(self.directory,self.config,pose_file,cancelled=self.isInterruptionRequested)
                    write_json(self.directory/'processing/pose_consistency.json',consistency)
                    warning=message(consistency)
                    if warning and pose_file is None:warning+=' Đo trên pose lúc quét, chưa qua hiệu chỉnh.'
                    if warning:report['warnings']=[warning]+report.get('warnings',[])
                except InterruptedError:report['cancelled']=True
                except (OSError,ValueError,KeyError,cv2.error) as exc:  # Saved masks stay usable when this diagnostic cannot run.
                    report['warnings']=[f'Chưa kiểm tra được độ khớp mask–pose: {exc}']+report.get('warnings',[])
            self.completed.emit(report)
        except torch.cuda.OutOfMemoryError:
            self.failed.emit('Không đủ VRAM CUDA. Lưu và đóng tác vụ GPU khác rồi chạy lại; ảnh/depth gốc vẫn được giữ.')
        except Exception as exc: self.failed.emit(str(exc))


class SceneTrainingThread(QThread):
    status = Signal(int,str)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self,directory,device):
        super().__init__();self.directory=directory;self.device=device

    def run(self):
        try:
            from transparent3d.scene_training import train_scene_mask
            report=train_scene_mask(self.directory,self.device,
                progress=lambda step,total,score:self.status.emit(round(100*step/total),f'Học {step}/{total} · IoU validation {score:.1%}'),
                cancelled=self.isInterruptionRequested)
            self.completed.emit(report)
        except Exception as exc: self.failed.emit(str(exc))


class ReconstructionThread(QThread):
    status = Signal(int, str)
    viewReady = Signal(str)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, directory, config, device, output, checkpoint):
        super().__init__(); self.directory = directory; self.config = copy.deepcopy(config)
        self.device = device; self.output = output; self.checkpoint = checkpoint

    def run(self):
        try:
            from transparent3d.reconstruction_service import run_reconstruction
            result = run_reconstruction(self.directory,self.config,self.device,self.output,self.checkpoint,
                progress=lambda i,n,q:self.status.emit(20+round(79*i/max(n,1)),f'{i}/{n} · IoU huấn luyện {q:.1%}'),
                segmentation_progress=lambda i,n,name:(self.status.emit(round(20*i/max(n,1)),f'Phân đoạn {i}/{n}'),self.viewReady.emit(name)),
                cancelled=self.isInterruptionRequested)
            self.completed.emit(result)
        except torch.cuda.OutOfMemoryError:
            self.failed.emit('Không đủ VRAM CUDA. Lưu và đóng tác vụ GPU khác rồi chạy lại; ảnh/depth gốc vẫn được giữ.')
        except Exception as exc:
            self.failed.emit(str(exc))


from transparent3d.scan_controller import ScanStudioMixin


class Studio(ScanStudioMixin,QMainWindow):
    def __init__(self, config):
        super().__init__(); self.config = copy.deepcopy(config)
        cv2.setNumThreads(max(1,min(4,int(config.get('live_scan',{}).get('opencv_threads',2)))))
        self.camera = None; self.frame = None
        self.pose = None; self.intrinsics = None; self.records = []; self.background = None; self.worker = None
        self.scan_engine=None;self.scan_sequence=0;self.rgb_sequence=0;self.scan_inspecting=False
        self.scan_after_stop=None;self.scan_close_pending=False;self.scan_shutdown_started=None;self.scan_last_error=None
        self.scan_thumbnail_rows=[]
        self.segmentation_worker = None
        self.training_worker = None; self.pending_resegment = False
        self.session_directory = None
        self.background_pose = None
        self.box = None; self.label_name = None; self.label_edited = False
        self.tracker = None; self.pose_report = {}; self.origin_evidence = None
        self.empty_active=False;self.empty_records=[];self.observed_frames=0;self.phase_observed={'empty':0,'object':0}
        from transparent3d.acquisition import CapturePolicy
        self.capture_policy=CapturePolicy(config.get('capture',{}));self.auto_capture_armed=False
        stamp = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).strftime('%Y%m%d_%H%M%S')
        self.setWindowTitle('Transparent 3D · Mô hình tự xây · Xử lý ảnh và Thị giác robot'); self.resize(1280, 820)
        main = QWidget(); self.setCentralWidget(main); layout = QHBoxLayout(main)
        side = QWidget(); controls = QVBoxLayout(side)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(side)
        scroll.setMinimumWidth(300); scroll.setMaximumWidth(330); layout.addWidget(scroll)
        self.path = QLineEdit(str(ROOT/'data/scans'/f'scene_{stamp}'))
        controls.addWidget(QLabel('Phiên quét')); controls.addWidget(self.path)
        self.device = QComboBox(); self.device.addItems(['cuda', 'cpu']); self.device.setCurrentText(config['device']); controls.addWidget(self.device)
        self.button(controls, 'Kết nối / ngắt D455', self.connect_camera)
        self.pose_mode = QComboBox(); self.pose_mode.addItems(['D455 cầm tay · nền đục', 'UR3 · tay–mắt'])
        self.pose_mode.currentIndexChanged.connect(self.change_pose_mode); controls.addWidget(self.pose_mode)
        self.origin_button = self.button(controls, 'Chọn tâm trên bàn TRỐNG', self.request_origin)
        self.robot_calibration = QLineEdit(); self.robot_calibration.setPlaceholderText('Đường dẫn hiệu chuẩn UR3 JSON')
        self.robot_packet = QLineEdit(); self.robot_packet.setPlaceholderText('Đường dẫn robot_pose.json đang cập nhật')
        controls.addWidget(self.robot_calibration); controls.addWidget(self.robot_packet)
        self.robot_calibration.setVisible(False); self.robot_packet.setVisible(False)
        self.empty_button=self.button(controls, 'Chụp nền trống', self.capture_background)
        self.button(controls, 'Khoanh ROI ảnh', lambda: setattr(self.live, 'mode', 'roi'))
        self.button(controls, 'Chụp view có pose (Space)', self.capture)
        self.button(controls, 'Phiên mới', self.new_session)
        self.button(controls, 'Mở phiên đã lưu', self.open_session)
        controls.addWidget(QLabel('ROI vật lý: bán kính / chiều cao (cm)'))
        self.radius = QDoubleSpinBox(); self.radius.setRange(1, 20); self.radius.setValue(config['workspace']['radius_m']*100)
        self.height = QDoubleSpinBox(); self.height.setRange(2, 50); self.height.setValue(config['workspace']['height_m']*100)
        controls.addWidget(self.radius); controls.addWidget(self.height)
        checkpoint_label = QLabel('Checkpoint Transparent3DMaskNet do nhóm tự huấn luyện (tùy chọn)')
        checkpoint_label.setWordWrap(True); controls.addWidget(checkpoint_label)
        self.checkpoint = QLineEdit(); controls.addWidget(self.checkpoint)
        self.button(controls, 'Chọn checkpoint của nhóm', self.choose_checkpoint)
        self.steps = QSpinBox(); self.steps.setRange(1, 20000); self.steps.setValue(config['reconstruction']['iterations'])
        controls.addWidget(QLabel('Số bước tối ưu Transparent3DSDF')); controls.addWidget(self.steps)
        self.run_button = self.button(controls, 'Tái tạo từ các view đã chụp', self.run_reconstruction)
        self.button(controls, 'Dừng xử lý', self.cancel)
        self.progress = QProgressBar(); controls.addWidget(self.progress)
        self.info = QLabel('Giữ vật và nền cố định; di chuyển D455 quanh vật. Chọn tâm bàn trống trước, rồi đặt vật. Pose cầm tay là ước lượng.')
        self.info.setWordWrap(True); controls.addWidget(self.info); controls.addStretch()
        self.tabs = QTabWidget(); layout.addWidget(self.tabs, 1)
        self.live = ImageCanvas();self.live.preview_limit=640
        from transparent3d.scan_widgets import ScanTab
        self.scan_tab=ScanTab(self.live);self.tabs.addTab(self.scan_tab,'1 · Thu dữ liệu RGB-D đa góc')
        self.scan_tab.action.connect(self.scan_action)
        self.live.roiSelected.connect(self.select_roi)
        self.live.pointSelected.connect(self.initialise_origin)
        tab = QWidget(); row = QHBoxLayout(tab); self.frames = QListWidget(); self.frames.setMaximumWidth(140)
        self.frames.currentTextChanged.connect(self.select_view); row.addWidget(self.frames)
        right = QVBoxLayout(); row.addLayout(right, 1); self.annotation = ImageCanvas(); right.addWidget(self.annotation, 1)
        batch_row = QHBoxLayout(); right.addLayout(batch_row)
        self.batch_button = QPushButton('Tự phân đoạn toàn bộ ảnh'); self.batch_button.clicked.connect(self.segment_all)
        batch_row.addWidget(self.batch_button)
        self.annotation_status = QLabel('Chọn ảnh hoặc phân đoạn toàn bộ phiên.'); self.annotation_status.setWordWrap(True)
        batch_row.addWidget(self.annotation_status,1)
        training_row=QHBoxLayout();right.addLayout(training_row)
        self.scene_model=QCheckBox('Dùng mạng đã học của phiên');self.scene_model.setChecked(config['segmentation'].get('use_scene_model',True))
        training_row.addWidget(self.scene_model)
        self.learn_button=QPushButton('Học từ nhãn đã sửa');self.learn_button.clicked.connect(self.train_from_labels)
        training_row.addWidget(self.learn_button)
        self.manual_debug=QCheckBox('Sửa tay / debug');self.manual_debug.setChecked(False)
        training_row.addWidget(self.manual_debug)
        tools = QHBoxLayout(); right.addLayout(tools)
        self.edit_buttons = []
        for title, mode in [('Xem', 'view'), ('Tô vật', 'fg'), ('Xóa nền', 'bg')]:
            button = QPushButton(title); button.clicked.connect(lambda checked=False, m=mode: setattr(self.annotation, 'mode', m)); tools.addWidget(button)
            self.edit_buttons.append(button)
        self.segment_button = QPushButton('Phân đoạn ảnh này'); self.segment_button.clicked.connect(self.segment_selected); tools.addWidget(self.segment_button)
        self.save_button = QPushButton('Lưu nhãn đã kiểm tra'); self.save_button.clicked.connect(self.save_label); tools.addWidget(self.save_button)
        self.debug_map=QComboBox();self.debug_map.addItems(['RGB / mask','homography_residual','signed_plane_diff','hole_flag','confidence'])
        tools.addWidget(self.debug_map);self.debug_map.currentIndexChanged.connect(lambda:self.select_view(self.label_name) if self.label_name else None)
        self.manual_debug.toggled.connect(self.toggle_manual_debug);self.toggle_manual_debug(False)
        self.annotation.edited.connect(lambda: setattr(self, 'label_edited', True))
        self.tabs.addTab(tab, '2 · Phân đoạn và gán nhãn')
        self.mesh_view = MeshCanvas(); self.tabs.addTab(self.mesh_view, '3 · Mô hình 3D tự học')
        self.timer = QTimer(self); self.timer.timeout.connect(self.update_frame)
        self.shortcut = QShortcut(QKeySequence('Space'), self); self.shortcut.activated.connect(self.capture)
        self.auto_shortcut=QShortcut(QKeySequence('A'),self);self.auto_shortcut.activated.connect(self.toggle_auto_capture)

    def button(self, layout, text, callback):
        button = QPushButton(text); button.clicked.connect(callback); layout.addWidget(button); return button

    def message(self, text):
        self.info.setText(text)

    def processing(self):
        return any(worker is not None and worker.isRunning() for worker in (self.worker,self.segmentation_worker,self.training_worker))

    def pause_capture(self):
        self.auto_capture_armed=False
        self.timer.stop()
        if self.camera is not None: self.camera.stop(); self.camera = None
        self.frame = None; self.pose = None
        self.statusBar().showMessage('Xử lý phiên ảnh đã lưu · camera đã dừng')

    def set_processing(self,active):
        if active:self.auto_capture_armed=False
        for button in (self.run_button,self.batch_button,self.segment_button,self.save_button,self.learn_button,self.scene_model,*self.edit_buttons):
            button.setEnabled(not active)
        self.annotation.setEnabled(not active)
        self.checkpoint.setEnabled(not active); self.device.setEnabled(not active)
        if active: self.annotation.mode = 'view'

    def processing_finished(self):
        # Finished workers return CPU meshes/reports. Release unused CUDA cache
        # so the desktop does not keep nearly all laptop VRAM between scans.
        if not self.processing() and torch.cuda.is_initialized():torch.cuda.empty_cache()
        self.set_processing(False)
        if self.pending_resegment:
            self.pending_resegment=False
            QTimer.singleShot(0,self.segment_all)

    def annotation_config(self):
        config = copy.deepcopy(self.config)
        config['allow_estimated_poses']=self.pose_mode.currentIndex()==0
        config['workspace'].update(radius_m=self.radius.value()/100,height_m=self.height.value()/100)
        config['segmentation']['use_scene_model']=self.scene_model.isChecked()
        config['segmentation']['export_geometric_features']=self.manual_debug.isChecked()
        if not self.manual_debug.isChecked():
            config['segmentation']['rgb_refinement']='geometric'
        return config

    def toggle_manual_debug(self,enabled):
        for widget in [*self.edit_buttons,self.save_button,self.learn_button,self.scene_model,self.debug_map]:widget.setVisible(enabled)
        if not enabled:
            self.annotation.mode='view';self.debug_map.setCurrentIndex(0)

    def connect_camera(self):
        if self.scan_engine is not None:
            self.request_scan_stop();return
        if self.processing(): self.message('Chờ xử lý hoàn tất hoặc bấm Dừng xử lý.'); return
        if self.camera is not None:
            self.auto_capture_armed=False;self.capture_policy.reset()
            self.timer.stop(); self.camera.stop(); self.camera = None; self.pose = None; self.frame = None; return
        try:
            if self.records and self.pose_mode.currentIndex() == 0:
                raise ValueError("Phiên cầm tay đã dừng: tạo phiên mới để khởi tạo tracking, không ghép hai world frame.")
            self.frame = None; self.pose = None; self.tracker = None
            self.camera = RealSenseCamera(self.config['camera'])
            if self.pose_mode.currentIndex()==0 and getattr(self.camera,'background_streaming',False) is True:
                from transparent3d.scan_runtime import ScanEngine
                config=copy.deepcopy(self.config)
                config['workspace'].update(radius_m=self.radius.value()/100,height_m=self.height.value()/100)
                self.scan_engine=ScanEngine(config,Path(self.path.text()),camera=self.camera)
                self.scan_sequence=self.rgb_sequence=0;self.scan_tracking_sequence=0;self.scan_tab.latest_tracking=None;self.scan_inspecting=False;self.scan_thumbnail_rows=[]
                self.scan_tab.thumbnails.clear();self.scan_engine.start();self.timer.start(33)
                self.path.setReadOnly(True);self.message('Đang mở D455 và warm-up trong worker; preview chờ dữ liệu sensor...');return
            self.intrinsics = self.camera.start()
            self.timer.start(100)
            camera_mode = (f"USB {self.intrinsics.get('usb') or '?'} · "
                           f"{self.intrinsics['width']}×{self.intrinsics['height']} · {self.intrinsics['fps']} fps")
            self.message(f'Đã kết nối · {camera_mode}. Dọn bàn trống và chọn tâm đặt vật; sau đó giữ vật cố định, di chuyển camera.')
        except Exception as exc:
            self.camera = None; self.message(str(exc))

    def change_pose_mode(self):
        if self.scan_engine is not None:
            self.pose_mode.blockSignals(True);self.pose_mode.setCurrentIndex(0);self.pose_mode.blockSignals(False)
            self.message('Dừng live scan trước khi đổi nguồn pose.');return
        if self.records:
            self.pose_mode.blockSignals(True)
            self.pose_mode.setCurrentIndex(0 if self.records[0]['pose_source'] == 'rgbd_background_estimated' else 1)
            self.pose_mode.blockSignals(False)
            self.message('Tạo phiên mới để đổi nguồn pose; không trộn hệ tọa độ.'); return
        robot = self.pose_mode.currentIndex() == 1
        self.robot_calibration.setVisible(robot); self.robot_packet.setVisible(robot); self.origin_button.setEnabled(not robot)
        self.tracker = None; self.pose = None; self.background = None; self.background_pose = None; self.origin_evidence = None
        self.radius.setEnabled(True); self.height.setEnabled(True)

    def request_origin(self):
        if self.records or self.empty_records:
            self.message('Tạo phiên mới trước khi đặt lại tâm/world frame.'); return
        if self.pose_mode.currentIndex() != 0:
            self.message('UR3 lấy world frame từ T_base_from_world trong tệp hiệu chuẩn.'); return
        self.live.mode = 'origin'
        self.message('Dọn vật khỏi vùng quét; bấm tâm đặt vật trên mặt bàn đục phẳng, thấy được nền có họa tiết xung quanh.')

    def initialise_origin(self, pixel):
        if self.scan_engine is not None:
            if self.frame is None:return
            self.scan_engine.command('origin',frame=self.frame,pixel=pixel,radius=self.radius.value()/100,height=self.height.value()/100)
            self.live.mode='view';return
        if self.frame is None or self.intrinsics is None or self.records or self.pose_mode.currentIndex() != 0: return
        if self.config.get('capture',{}).get('paired_empty_pass',False) and ((Path(self.path.text())/'empty/frames.json').exists() or (Path(self.path.text())/'frames.json').exists()):
            self.message('Đường dẫn đã có phiên thu; chọn phiên mới để bảo toàn world frame và raw.');return
        try:
            K = intrinsics_matrix(self.intrinsics); distortion = self.intrinsics.get('coeffs',[0.]*5)
            tracking_depth=self.frame.get('depth_filtered',self.frame['depth'])
            pose_options=self.config.get('capture_pose',{})
            if pose_options.get('backend','background')=='aruco_board':
                from transparent3d.fiducial_pose import ArucoBoardPose
                from transparent3d.config import ROOT
                layout=Path(pose_options['layout'])
                if not layout.is_absolute():layout=ROOT/layout
                tracker=ArucoBoardPose(layout,self.intrinsics,pose_options)
                tracker.radius=self.radius.value()/100;tracker.height=self.height.value()/100
                pose,report=tracker.initialize(self.frame['color'],pixel)
            elif pose_options.get('backend','background')=='background':
                model=self.intrinsics.get('distortion_model','brown_conrady')
                pose, report = table_frame(tracking_depth,K,self.intrinsics['depth_scale'],pixel,distortion,distortion_model=model)
                tracker = BackgroundTracker(K,distortion,self.intrinsics['depth_scale'],self.radius.value()/100,self.height.value()/100,distortion_model=model)
                tracker.initialise(self.frame['color'],tracking_depth,pose)
            else:raise ValueError('capture_pose.backend phải là background hoặc aruco_board.')
            normal=pose[:3,2]
            report['table_plane_camera']={'normal':normal.tolist(),'d_m':float(-normal@pose[:3,3]),
                                           'equation':'n.T @ X_camera + d_m = 0'}
            report['input_depth_processing']=copy.deepcopy(self.frame.get('depth_filter_metadata',{'method':'raw'}))
            if pose_options.get('backend','background')=='background' and self.config.get('pose_refinement',{}).get('masknet_exclusion',True):
                from transparent3d.zero_label import live_mask_provider
                live_config=self.annotation_config();live_config['workspace'].update(radius_m=self.radius.value()/100,height_m=self.height.value()/100)
                tracker.mask_provider=live_mask_provider(Path(self.path.text()),live_config,self.intrinsics,self.checkpoint.text() or None,self.device.currentText())
            self.tracker = tracker; self.pose = pose; self.pose_report = report
            self.origin_evidence = {'color':self.frame['color'].copy(), 'depth':self.frame['depth'].copy(),
                                    'T_cam_from_world':pose.tolist(), 'report':report}
            self.live.mode = 'view'; self.radius.setEnabled(False); self.height.setEnabled(False)
            self.message('Đã tạo world frame từ bàn trống. Đặt vật ở tâm; giữ nguyên vật và nền, di chuyển D455 chậm quanh vật.')
        except (ValueError,cv2.error) as exc: self.message(str(exc))

    def update_frame(self):
        if self.scan_engine is not None:
            self.poll_scan_engine();return
        if self.camera is None: return
        try:
            self.frame = self.camera.read(); self.frame['host_timestamp_unix'] = time.time()
            self.pose = None; self.pose_report = {}
            overlay = self.frame['color'].copy()
            if self.pose_mode.currentIndex() == 0:
                if self.tracker is not None:
                    self.pose, self.pose_report = self.tracker.track(self.frame['color'], self.frame.get('depth_filtered',self.frame['depth']))
            elif self.robot_calibration.text() and self.robot_packet.text():
                self.pose, self.pose_report = read_robot_packet(read_json(self.robot_packet.text()),
                    read_json(self.robot_calibration.text()),self.frame['host_timestamp_unix'])
            if self.pose is not None:
                r = cv2.Rodrigues(self.pose[:3,:3])[0]
                cv2.drawFrameAxes(overlay,intrinsics_matrix(self.intrinsics),np.array(self.intrinsics.get('coeffs',[0.]*5)),r,self.pose[:3,3],.04)
                roi = workspace_roi(overlay.shape[:2],self.pose,intrinsics_matrix(self.intrinsics),self.radius.value()/100,self.height.value()/100)
                contours,_ = cv2.findContours(roi,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay,contours,-1,(0,220,255),1)
            self.live.set_image(overlay)
            self.statusBar().showMessage(f"{len(self.records)} view · pose {'hợp lệ' if self.pose is not None else 'chưa có'} · nền: {self.pose_report.get('inliers',0)} inlier · lỗi {self.pose_report.get('reprojection_rms_px',0):.2f} px")
            if self.config.get('capture',{}).get('paired_empty_pass',False) and self.tracker is not None:
                self.log_capture_observation()
                if self.empty_active and self.pose is not None:self.save_empty_keyframe()
            if self.auto_capture_armed and not self.empty_active and self.records and self.pose is not None:
                if len(self.records)>=self.config.get('capture',{}).get('max_views',80):
                    self.auto_capture_armed=False;self.message('Đã đủ số góc tự quét. Kiểm tra phủ góc rồi bấm Tái tạo; A để bật lại.')
                else:
                    scan_roi=workspace_roi(self.frame['color'].shape[:2],self.pose,intrinsics_matrix(self.intrinsics),
                        self.radius.value()/100,self.height.value()/100) if self.pose is not None else None
                    ready,reason=self.capture_policy.consider(self.frame['color'],self.pose,self.frame['host_timestamp_unix'],
                        [np.asarray(r['T_cam_from_world']) for r in self.records],self.height.value()/100,scan_roi)
                    if ready:self.capture(automatic=True)
                    else:self.statusBar().showMessage(f'Tự quét · {len(self.records)} view · {reason} · A: tạm dừng')
            if self.pose_mode.currentIndex()==0 and self.pose_report.get('tracking_warnings'):
                self.statusBar().showMessage(' · '.join(self.pose_report['tracking_warnings']))
        except Exception as exc:
            self.capture_policy.last=None;self.capture_policy.stable=0;self.capture_policy.stable_since=None
            self.pose = None; self.pose_report = {}
            if self.frame is not None: self.live.set_image(self.frame['color'])
            self.statusBar().showMessage('Không lưu view khi mất pose')
            if self.config.get('capture',{}).get('paired_empty_pass',False) and self.tracker is not None:self.log_capture_observation()
            self.message(str(exc))

    def capture_identity(self,phase='object'):
        from transparent3d.capture_metadata import manifest
        root=Path(self.path.text());ids=self.config.get('capture_identity',{})
        return manifest(ids.get('object_id',root.name),ids.get('scene_id',root.name),str(root.resolve()),
            ids.get('background_id','unknown'),ids.get('lighting_id','unknown'),self.config,phase)

    def log_capture_observation(self):
        import json
        from transparent3d.capture_metadata import frame_metadata
        self.observed_frames+=1
        self.phase_observed['empty' if self.empty_active else 'object']+=1
        folder=Path(self.path.text())/('empty' if self.empty_active else 'object_observations')
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/'capture_observations.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(**frame_metadata(self.frame,'tracked' if self.pose is not None else 'lost'),pose_quality=self.pose_report))+'\n')

    def save_empty_keyframe(self):
        from transparent3d.capture_metadata import frame_metadata,save_native_depth
        root=Path(self.path.text());folder=root/'empty'
        if not self.empty_records and (folder/'frames.json').exists():
            self.empty_active=False;self.message('Đã có phiên nền; dùng phiên mới để giữ raw cũ.');return
        roi=workspace_roi(self.frame['color'].shape[:2],self.pose,intrinsics_matrix(self.intrinsics),self.radius.value()/100,self.height.value()/100)
        ready,_=self.capture_policy.consider(self.frame['color'],self.pose,self.frame['host_timestamp_unix'],
            [np.asarray(r['T_cam_from_world']) for r in self.empty_records],self.height.value()/100,roi)
        if not ready:return
        name=f'{len(self.empty_records):04d}'
        for field,array in (('color',self.frame['color']),('depth_raw',self.frame['depth']),('roi',roi)):
            path=folder/field/(name+'.png')
            if path.exists():raise ValueError('Refusing to overwrite empty-pass sensor data')
            write_image(path,array)
        save_native_depth(folder,name,self.frame)
        self.empty_records.append(dict(stem=name,sequence_index=len(self.empty_records),pose_valid=True,
            pose_source=self.pose_report.get('pose_source','rgbd_background_estimated'),pose_frame_id=str(root.resolve()),T_cam_from_world=self.pose.tolist(),
            pose_quality=copy.deepcopy(self.pose_report),**frame_metadata(self.frame)))
        if not (folder/'intrinsics.json').exists():
            write_json(folder/'intrinsics.json',self.intrinsics)
            write_json(folder/'workspace.json',dict(radius_m=self.radius.value()/100,height_m=self.height.value()/100))
            write_json(folder/'capture_manifest.json',self.capture_identity('empty'))
        write_json(folder/'frames.json',self.empty_records)
        write_json(folder/'keyframes.json',dict(keyframes=[r['stem'] for r in self.empty_records],raw_frames_observed=self.phase_observed['empty']))
        self.capture_policy.saved(self.frame['host_timestamp_unix'])

    def select_roi(self, box):
        self.box = box; self.live.mode = 'view'; self.message(f'Đã khoanh vùng RGB {box}; raw depth không dùng làm hình học vật.')

    def capture_background(self):
        if self.scan_engine is not None:
            if self.empty_active:self.scan_engine.command('pause');self.empty_active=False
            else:self.scan_action('background',None)
            return
        if self.config.get('capture',{}).get('paired_empty_pass',False):
            if self.records:
                self.message('Nền phải thu trước khi đặt vật; tạo phiên mới nếu cần thu lại nền.');return
            if self.pose is None or self.origin_evidence is None:
                self.message('Dọn bàn trống và khởi tạo tâm trước khi thu nền.');return
            self.empty_active=not self.empty_active
            self.capture_policy.reset()
            self.message('Đang thu vòng nền trống, di chuyển chậm; bấm Chụp nền trống lần nữa để kết thúc.' if self.empty_active else
                         'Đã dừng thu nền. Giữ camera nhìn nền có họa tiết, đặt vật; Space bắt đầu lưu góc vật.')
            return
        if self.frame is None or self.pose is None:
            self.message('Cần RGB và pose hợp lệ để chụp nền trống cùng góc.'); return
        self.background = self.frame['color'].copy(); self.background_pose = self.pose.copy()
        self.message('Đã lấy nền cho góc hiện tại. Đặt lại vật đúng vị trí và giữ camera; nền không dùng lại cho góc khác.')

    def toggle_auto_capture(self):
        if self.scan_engine is not None:
            self.scan_engine.command('resume' if self.scan_engine.paused else 'pause');return
        if self.processing() or self.camera is None or not self.records:
            self.message('Khởi tạo bàn trống, đặt vật và chụp view đầu bằng Space trước khi bật tự quét.');return
        self.auto_capture_armed=not self.auto_capture_armed;self.capture_policy.reset()
        self.message('Đã bật tự quét; di chuyển camera chậm, đổi độ cao. A để tạm dừng.' if self.auto_capture_armed else 'Đã tạm dừng tự quét; Space vẫn chụp từng view.')

    def capture(self,automatic=False):
        if self.scan_engine is not None:
            if self.scan_engine.phase=='preview':self.scan_engine.command('phase',phase='object')
            self.scan_engine.command('manual');return
        count=len(self.records)
        try:
            self.capture_checked()
            if len(self.records)>count:
                self.capture_policy.saved(self.frame['host_timestamp_unix'])
                if not automatic and count==0 and self.config.get('capture',{}).get('auto_after_first_view',False):
                    self.auto_capture_armed=True;self.message('Đã chụp view đầu và bật tự quét. Giữ vật cố định, di chuyển camera chậm; A để tạm dừng.')
        except (OSError, ValueError, cv2.error) as exc: self.message(str(exc))

    def capture_checked(self):
        if self.processing(): self.message('Đang xử lý ảnh đã lưu; chờ hoàn tất trước khi chụp.'); return
        if self.frame is None or self.pose is None:
            self.message('Chưa có RGB và pose nền/robot hợp lệ. Khởi tạo tâm hoặc quay lại góc còn theo dõi được.'); return
        if time.time()-self.frame.get('host_timestamp_unix',0) > 1:
            self.message('Ảnh/pose đã cũ. Kết nối và cập nhật camera trước khi lưu.'); return
        if self.pose_mode.currentIndex() == 0 and self.tracker is not None:
            if not np.allclose([self.tracker.radius,self.tracker.height],[self.radius.value()/100,self.height.value()/100]):
                self.message('Kích thước vùng quét đã đổi. Tạo phiên mới và chọn tâm lại để không lấy nhầm depth vật làm nền.'); return
        if self.pose_report.get('loop_consistency_ok') is False:
            self.message('Khép vòng không nhất quán: nền đã đổi hoặc tracking trôi. Tạo phiên mới, quét chậm và quay lại view đầu thường xuyên.'); return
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
        if self.records and self.pose_mode.currentIndex() == 1:
            if self.records[0].get('pose_quality',{}).get('calibration') != self.pose_report.get('calibration'):
                self.message('Hiệu chuẩn robot đã đổi. Tạo phiên mới để giữ một world frame.'); return
        if self.records:
            previous = self.records[-1]
            if previous.get('frame_number') == self.frame['frame_number']: return
            last = np.asarray(previous['T_cam_from_world']); a = -last[:3, :3].T@last[:3, 3]
            b = -self.pose[:3, :3].T@self.pose[:3, 3]
            if a@b/(np.linalg.norm(a)*np.linalg.norm(b)) > np.cos(np.radians(5)):
                self.message('Góc quá gần view trước. Giữ vật cố định, di chuyển camera thêm khoảng 10–15°.'); return
        if self.empty_active:
            self.message('Kết thúc thu nền trước khi bắt đầu thu vật.');return
        name = f'{len(self.records):04d}'
        if (directory/'color'/f'{name}.png').exists() or (directory/'depth_raw'/f'{name}.png').exists():
            self.message('Tên frame đã tồn tại; tạo phiên mới để bảo toàn raw.');return
        for folder in ('color', 'depth_raw', 'roi', 'labels'): (directory/folder).mkdir(parents=True, exist_ok=True)
        try:
            roi = workspace_roi(self.frame['color'].shape[:2], self.pose, intrinsics_matrix(self.intrinsics), self.radius.value()/100, self.height.value()/100)
            reference = None
            if self.background is not None and self.background_pose is not None:
                distance, angle = pose_distance(self.background_pose,self.pose)
                if distance <= .002 and angle <= 1.: reference = self.background
        except ValueError as exc:
            self.message(str(exc)); return
        if self.box:
            x, y, w, h = self.box; selected = np.zeros_like(roi); selected[y:y+h, x:x+w] = 255; roi &= selected
        if np.count_nonzero(roi)<100:
            self.message('ROI vật không nằm trong ảnh. Chỉnh hướng camera trước khi chụp.');return
        write_image(str(directory/'color'/f'{name}.png'), self.frame['color'])
        write_image(str(directory/'depth_raw'/f'{name}.png'), self.frame['depth'])
        from transparent3d.capture_metadata import frame_metadata,save_native_depth
        save_native_depth(directory,name,self.frame)
        if 'depth_filtered' in self.frame:
            write_image(str(directory/'depth_filtered'/f'{name}.png'),self.frame['depth_filtered'])
        write_image(str(directory/'roi'/f'{name}.png'), roi)
        if reference is not None:
            (directory/'background').mkdir(exist_ok=True)
            write_image(str(directory/'background'/f'{name}.png'), reference)
        source = self.pose_report.get('pose_source','rgbd_background_estimated') if self.pose_mode.currentIndex() == 0 else 'robot_hand_eye'
        pending_records = self.records + [{'stem':name, 'pose_valid':True, 'pose_source':source,
                             'pose_frame_id':str(directory.resolve()), 'T_cam_from_world':self.pose.tolist(),
                             'frame_number':self.frame['frame_number'],
                             'host_timestamp_unix':self.frame['host_timestamp_unix'],
                             'pose_quality':copy.deepcopy(self.pose_report),
                             'background_same_view':reference is not None}]
        pending_records[-1].update(frame_metadata(self.frame))
        pending_records[-1]['user_box_xywh']=list(self.box) if self.box else None
        from transparent3d.acquisition import frame_quality
        pending_records[-1]['capture_image_quality']=frame_quality(self.frame['color'],roi)
        if 'capture_controls' in self.frame:
            pending_records[-1]['capture_controls']=copy.deepcopy(self.frame['capture_controls'])
        if 'depth_filter_metadata' in self.frame:
            pending_records[-1]['depth_processing']=copy.deepcopy(self.frame['depth_filter_metadata'])
        if self.origin_evidence is not None and not (directory/'initialization/frame.json').exists():
            evidence = directory/'initialization'; evidence.mkdir(exist_ok=True)
            write_image(str(evidence/'empty_table_color.png'),self.origin_evidence['color'])
            write_image(str(evidence/'empty_table_depth.png'),self.origin_evidence['depth'])
            write_json(evidence/'frame.json',{k:v for k,v in self.origin_evidence.items() if k not in ('color','depth')})
        if not (directory/'capture_manifest.json').exists():write_json(directory/'capture_manifest.json',self.capture_identity())
        write_json(directory/'keyframes.json',dict(keyframes=[r['stem'] for r in pending_records],raw_frames_observed=self.phase_observed['object']))
        write_json(directory/'intrinsics.json', self.intrinsics)
        write_json(directory/'workspace.json', {'radius_m': self.radius.value()/100, 'height_m': self.height.value()/100})
        quality = capture_quality([r['T_cam_from_world'] for r in pending_records],self.height.value()/100,self.config.get('capture',{}))
        write_json(directory/'capture_quality.json',quality)
        write_json(directory/'frames.json',pending_records)
        self.records = pending_records
        self.session_directory = directory.resolve(); self.path.setReadOnly(True)
        self.radius.setEnabled(False); self.height.setEnabled(False)
        self.frames.addItem(name)
        plan=quality['capture_plan'];target=plan['suggested_next_view']
        advice=(f"Thêm vòng {target['elevation_deg']:.0f}°, phương vị tương đối {target['relative_azimuth_deg']:.0f}°." if target else
            'Đủ ba vòng; quay lại góc đầu kiểm tra khép vòng rồi tái tạo.')
        self.message(f"Đã lưu {len(self.records)} view · phủ {plan['covered_cells']}/{plan['target_cells']} ô góc. {advice}")

    def new_session(self):
        if self.scan_engine is not None:
            if self.defer_scan_stop(self.new_session):return
        if self.processing():
            self.message('Dừng tối ưu hoặc chờ hoàn tất trước khi đổi phiên.'); return
        self.empty_active=False;self.empty_records=[];self.observed_frames=0;self.phase_observed={'empty':0,'object':0}
        self.scan_tab.viewer.packet=None;self.scan_tab.viewer.update();self.scan_tab.packet=None
        self.scan_tab.thumbnails.clear();self.scan_tab.coverage.set_coverage(None)
        self.timer.stop()
        self.auto_capture_armed=False;self.capture_policy.reset()
        self.clear_scene_checkpoint()
        if self.camera: self.camera.stop(); self.camera = None
        self.records = []; self.frame = None; self.pose = None; self.intrinsics = None
        self.background = None; self.background_pose = None; self.tracker = None; self.origin_evidence = None; self.box = None; self.label_name = None; self.session_directory = None
        stamp = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).strftime('%Y%m%d_%H%M%S_%f')
        self.path.setReadOnly(False); self.path.setText(str(ROOT/'data/scans'/f'scene_{stamp}'))
        self.radius.setEnabled(True); self.height.setEnabled(True)
        self.frames.clear(); self.annotation.image = None; self.annotation.mask = None; self.annotation.update()
        self.live.image = None; self.live.mask = None; self.live.update()
        self.mesh_view.vertices = None; self.mesh_view.update(); self.progress.setValue(0)
        self.annotation_status.setText('Chọn ảnh hoặc phân đoạn toàn bộ phiên.')
        self.message('Đã tạo phiên mới; dữ liệu phiên cũ vẫn được giữ. Kết nối camera để bắt đầu.')

    def open_session(self):
        if self.scan_engine is not None:
            if self.defer_scan_stop(self.open_session):return
        if self.processing():
            self.message('Dừng tối ưu hoặc chờ hoàn tất trước khi mở phiên khác.'); return
        path = QFileDialog.getExistingDirectory(self, 'Mở phiên RGB + pose', str(ROOT/'data/scans'))
        if not path:self.scan_open_replay=False;return
        self.auto_capture_armed=False;self.capture_policy.reset()
        if self.session_directory is not None and Path(path).resolve()!=self.session_directory:self.clear_scene_checkpoint()
        try:
            records = read_json(Path(path)/'frames.json'); intrinsics = read_json(Path(path)/'intrinsics.json')
            if self.camera: self.timer.stop(); self.camera.stop(); self.camera = None
            self.empty_active=False;self.empty_records=[];self.observed_frames=0;self.phase_observed={'empty':0,'object':0}
            self.frame = None; self.path.setText(path); self.records = records; self.intrinsics = intrinsics
            self.session_directory = Path(path).resolve(); self.path.setReadOnly(True)
            scene_model_path=Path(path)/'segmentation_model.json'
            scene_model_note=''
            if scene_model_path.is_file() and not self.checkpoint.text():
                manifest=read_json(scene_model_path)
                if manifest.get('default_for_session') is True:
                    # A derived session can explicitly record its own selected model.
                    # Validate its format and SHA before applying that preference.
                    from transparent3d.segmentation import resolve_mask_checkpoint
                    resolve_mask_checkpoint(path,None,dict(self.config['segmentation'],use_scene_model=True))
                    self.scene_model.setChecked(True)
                    scene_model_note=' Đang dùng mạng riêng đã học vật của phiên này; không phải test vật mới.'
            self.pose_mode.blockSignals(True)
            handheld_sources={'rgbd_background_estimated','rgbd_background_pose_graph_estimated','silhouette_joint_estimated'}
            self.pose_mode.setCurrentIndex(0 if any(r.get('pose_source') in handheld_sources for r in records) else 1)
            self.pose_mode.blockSignals(False)
            robot = self.pose_mode.currentIndex() == 1
            self.robot_calibration.setVisible(robot); self.robot_packet.setVisible(robot); self.origin_button.setEnabled(not robot)
            self.radius.setEnabled(False); self.height.setEnabled(False)
            self.pose = None; self.tracker = None
            self.background = None; self.background_pose = None; self.origin_evidence = None; self.box = None
            self.frames.clear(); self.frames.addItems([r['stem'] for r in records])
            if (Path(path)/'workspace.json').exists():
                volume = read_json(Path(path)/'workspace.json')
                radius_cm=float(volume['radius_m'])*100;height_cm=float(volume['height_m'])*100
                # Imported calibrated scenes can exceed live-capture defaults.
                # Display their actual workspace instead of silently clipping it.
                self.radius.setMaximum(max(self.radius.maximum(),float(np.ceil(radius_cm))))
                self.height.setMaximum(max(self.height.maximum(),float(np.ceil(height_cm))))
                self.radius.setValue(radius_cm);self.height.setValue(height_cm)
            if records: self.frames.setCurrentRow(0)
            self.refresh_annotation_states()
            self.mesh_view.vertices=None;self.mesh_view.faces=None;self.mesh_view.update()
            mesh_path=Path(path)/'reconstruction/mesh.ply'
            has_result=False
            if mesh_path.is_file():
                import open3d as o3d
                mesh=o3d.io.read_triangle_mesh(str(mesh_path))
                if mesh.has_triangles() and np.isfinite(np.asarray(mesh.vertices)).all():
                    self.mesh_view.set_mesh(mesh);has_result=True
            result_text=' Tab 3 hiển thị kết quả lần chạy trước; tái tạo lại nếu đã sửa nhãn.' if has_result else ''
            report_path=Path(path)/'reconstruction/report.json'
            if has_result and report_path.is_file():
                saved_report=read_json(report_path);quality=saved_report.get('quality',{})
                if saved_report.get('iterations') is not None:
                    result_text+=f" Mesh đang xem được lưu từ lượt {saved_report['iterations']} bước."
                if quality.get('status')=='needs_review':
                    result_text+=' Cần kiểm tra: '+' '.join(quality.get('reasons',[]))
            self.message(f'Đã mở {len(records)} ảnh. Tab 2 hiển thị mask đã lưu.'+scene_model_note+result_text)
            if getattr(self,'scan_open_replay',False):
                self.scan_open_replay=False;self.start_scan_replay(Path(path))
        except Exception as exc: self.message(str(exc))

    def clear_scene_checkpoint(self):
        if not self.checkpoint.text():return
        try:
            state=torch.load(self.checkpoint.text(),map_location='cpu',weights_only=True)
            if 'scene_specific' in state.get('data_origin','') or 'scene_training' in state:self.checkpoint.clear()
        except (OSError,ValueError,RuntimeError):self.checkpoint.clear()

    def refresh_annotation_states(self):
        directory = Path(self.path.text())
        labels = read_json(directory/'labels.json') if (directory/'labels.json').exists() else {}
        predictions = prediction_index(directory)
        qc_path=directory/'processing/auto_qc.json';qc=read_json(qc_path).get('views',{}) if qc_path.is_file() else {}
        light = self.frames.palette().color(QPalette.ColorRole.Base).lightness()>128
        for index in range(self.frames.count()):
            item = self.frames.item(index); name = item.text(); label = labels.get(name,{})
            if label.get('source')=='manual' and label.get('human_reviewed'):
                color,text = ('#17834d' if light else '#63d69c'),'Nhãn đã được người dùng kiểm tra'
            elif name in predictions:
                issues = predictions[name].get('needs_review_reasons',[])
                color,text = (('#b52e1e' if light else '#ff8d75'),'; '.join(issues)) if issues else (('#806000' if light else '#f0cc68'),'Mask tự động · chưa kiểm tra')
            else: color,text = self.frames.palette().color(QPalette.ColorRole.Text),'Chưa có mask'
            if name in qc and qc[name].get('source_context_sha256') and qc[name]['source_context_sha256']==predictions.get(name,{}).get('context_sha256'):
                status=qc[name]['status'];text+=f" · Auto-QC {status} · IoU {qc[name]['iou']:.3f}"
                if status=='auto_drop':color='#ff8d75'
            item.setForeground(QColor(color)); item.setToolTip(text)

    def select_view(self,name):
        if not name: return
        try:
            directory = Path(self.path.text()); image = cv2.imread(str(directory/'color'/f'{name}.png'))
            if image is None: raise ValueError('Không đọc được RGB.')
            mask = None; status = 'Chưa có mask · bấm Tự phân đoạn toàn bộ ảnh.'
            labels = read_json(directory/'labels.json') if (directory/'labels.json').exists() else {}
            if name in labels and labels[name].get('source') in ('manual','synthetic_ground_truth'):
                mask = cv2.imread(str(directory/labels[name]['path']),0)
                if mask is None: raise ValueError(f'Không đọc được nhãn {name}.')
                status = 'Nhãn đã kiểm tra' if labels[name]['source']=='manual' else 'Mask chuẩn tổng hợp'
            elif (directory/'predictions.json').exists():
                cached = display_prediction(directory,name,image)
                if cached is not None:
                    mask,metadata = cached
                    issues = metadata.get('needs_review_reasons',[])
                    method=('Grounding DINO + SAM 2.1' if metadata.get('method')=='grounded_sam2' else 'RGB-D đa góc' if metadata.get('method')=='own_RGBD_multiview_graphcut' else
                        ('mạng học của phiên' if metadata.get('data_origin','').startswith('scene_specific') else
                        ('Transparent3DMaskNet' if metadata.get('method') in ('own_Transparent3DMaskNet', 'own_GlassMaskNet') else 'XLA')))
                    status = f'Mask đã lưu · {method} · chưa kiểm tra'+(' · '+'; '.join(issues) if issues else '')
                else: status = 'Mask cũ không khớp ảnh/ROI/phương pháp · phân đoạn lại.'
            self.label_name = name; self.label_edited = False; self.annotation.set_image(image,mask)
            if self.manual_debug.isChecked() and self.debug_map.currentIndex()>0:
                path=directory/'processing/geometric_features'/name/f'{self.debug_map.currentText()}.png'
                debug=cv2.imread(str(path)) if path.is_file() else None
                if debug is not None:self.annotation.set_image(debug);status=f'Bản đồ debug: {self.debug_map.currentText()}'
            self.annotation_status.setText(f'{name} · {status}')
        except Exception as exc: self.message(str(exc))

    def segment_selected(self):
        if self.scan_engine is not None:
            if self.defer_scan_stop(self.segment_selected):return
        if self.processing(): return
        if not self.label_name: self.message('Chọn một view trong danh sách.'); return
        if self.label_edited: self.message('Lưu nhãn đang chỉnh sửa trước khi phân đoạn lại.'); return
        options=self.annotation_config()['segmentation']
        if (options.get('automatic_rgbd',False) or options.get('backend')=='grounded_sam2') and not self.checkpoint.text():
            self.pause_capture();self.set_processing(True);self.progress.setValue(0)
            self.segmentation_worker=SegmentationThread(Path(self.path.text()),self.annotation_config(),
                self.device.currentText(),None,selected_name=self.label_name)
            self.segmentation_worker.status.connect(lambda value,text:(self.progress.setValue(value),self.message(text)))
            self.segmentation_worker.viewReady.connect(self.prediction_ready)
            self.segmentation_worker.completed.connect(self.segmentation_completed)
            self.segmentation_worker.failed.connect(self.failed);self.segmentation_worker.finished.connect(self.processing_finished)
            self.segmentation_worker.start();return
        try:
            self.pause_capture()
            session = AnnotationSession(Path(self.path.text()),self.annotation_config(),self.checkpoint.text() or None,self.device.currentText())
            record = next(r for r in session.records if r['stem']==self.label_name)
            image,_,_ = session.inputs(record); mask,metadata = session.predict(record,force=True)
            self.annotation.set_image(image,mask); self.label_edited = False
            self.annotation_status.setText(f'{self.label_name} · Mask tự động · chưa kiểm tra')
            self.refresh_annotation_states()
            self.message('Đã lưu mask dự đoán. Có thể tái tạo ngay; sửa mask khi cần rồi lưu nhãn đã kiểm tra.')
        except Exception as exc: self.message(str(exc))

    def segment_all(self):
        if self.scan_engine is not None:
            if self.defer_scan_stop(self.segment_all):return
        if self.processing(): return
        if not self.records: self.message('Chụp hoặc mở phiên ảnh trước khi phân đoạn.'); return
        if self.label_edited: self.message('Lưu nhãn đang chỉnh sửa trước khi phân đoạn toàn bộ.'); return
        self.pause_capture(); self.set_processing(True); self.progress.setValue(0)
        self.segmentation_worker = SegmentationThread(Path(self.path.text()),self.annotation_config(),
                                                       self.device.currentText(),self.checkpoint.text() or None)
        self.segmentation_worker.status.connect(lambda value,text:(self.progress.setValue(value),self.message(text)))
        self.segmentation_worker.viewReady.connect(self.prediction_ready)
        self.segmentation_worker.completed.connect(self.segmentation_completed)
        self.segmentation_worker.failed.connect(self.failed)
        self.segmentation_worker.finished.connect(self.processing_finished)
        self.segmentation_worker.start()

    def prediction_ready(self,name):
        self.refresh_annotation_states()
        if not self.label_edited and self.label_name==name: self.select_view(name)

    def segmentation_completed(self,report):
        self.progress.setValue(100)
        self.refresh_annotation_states()
        if self.label_name and not self.label_edited: self.select_view(self.label_name)
        previous_mesh=Path(self.path.text())/'reconstruction/mesh.ply'
        mesh_note=' Mesh ở tab 3 thuộc lượt trước; chưa được dựng lại từ các mask vừa xử lý.' if previous_mesh.is_file() else ''
        self.message(f"{'Đã dừng' if report['cancelled'] else 'Hoàn tất phân đoạn'}: {report['predicted']} mask tự động, "
                     f"giữ {report['reviewed_preserved']} nhãn đã kiểm tra, {report['needs_review']} mask có cảnh báo, {len(report['failed'])} ảnh lỗi. "
                     +(' '.join(report['warnings']) if report.get('warnings') else
                       '100% là tiến trình, chưa xác nhận chất lượng. Không cần sửa tay: bấm Tái tạo, hệ thống tự nhận, sửa hoặc bỏ từng mask theo độ khớp giữa các góc. Mask tự động không được tính là nhãn đã kiểm tra.')+mesh_note)

    def train_from_labels(self):
        if self.scan_engine is not None:
            if self.defer_scan_stop(self.train_from_labels):return
        if self.processing(): return
        if self.label_edited: self.message('Lưu nhãn đang sửa trước khi huấn luyện.');return
        labels_path=Path(self.path.text())/'labels.json'
        labels=read_json(labels_path) if labels_path.is_file() else {}
        count=sum(v.get('source')=='manual' and v.get('human_reviewed') is True for v in labels.values())
        if count<6: self.message(f'Cần ít nhất 6 nhãn đã sửa và kiểm tra; hiện có {count}.');return
        self.pause_capture();self.set_processing(True);self.progress.setValue(0)
        self.training_worker=SceneTrainingThread(Path(self.path.text()),self.device.currentText())
        self.training_worker.status.connect(lambda value,text:(self.progress.setValue(value),self.message(text)))
        self.training_worker.completed.connect(self.scene_training_completed)
        self.training_worker.failed.connect(self.failed)
        self.training_worker.finished.connect(self.processing_finished)
        self.training_worker.start()

    def scene_training_completed(self,report):
        if report['registered']:
            self.scene_model.setChecked(True);self.checkpoint.clear();self.pending_resegment=True
            self.message(f"Đã học model của phiên · validation IoU {report['validation_iou']:.1%}. Đang phân đoạn lại các ảnh chưa xác nhận.")
        else:
            self.message(f"Model mới chưa đạt kiểm tra (IoU {report['validation_iou']:.1%}); chưa thay model đang dùng. Cần thêm nhãn đúng ở nhiều góc.")

    def save_label(self):
        if self.debug_map.currentIndex()>0:
            self.message('Chuyển về RGB / mask trước khi sửa hoặc lưu nhãn.');return
        if self.processing(): return
        if not self.label_name or self.annotation.mask is None or not self.annotation.mask.any():
            self.message('Chưa có mask để lưu.'); return
        directory = Path(self.path.text()); (directory/'labels').mkdir(exist_ok=True)
        write_image(str(directory/'labels'/f'{self.label_name}.png'), self.annotation.mask)
        labels = read_json(directory/'labels.json') if (directory/'labels.json').exists() else {}
        origin = labels.get(self.label_name,{}) if labels.get(self.label_name,{}).get('source')=='manual' else prediction_index(directory).get(self.label_name,{})
        labels[self.label_name] = {'source': 'manual', 'path': f'labels/{self.label_name}.png',
                                  'human_reviewed': True, 'brush_edited': self.label_edited,
                                  'pretrained_weights_used': bool(origin.get('pretrained_weights_used',False))}
        if origin.get('pretrained_weights_used'):
            labels[self.label_name]['annotation_assistance'] = origin.get('annotation_assistance') or {
                'method': origin.get('method'), 'model_signature': origin.get('model_signature'),
                'models': origin.get('models'), 'source_context_sha256': origin.get('context_sha256')}
        write_json(directory/'labels.json', labels)
        self.label_edited = False; self.refresh_annotation_states()
        self.annotation_status.setText(f'{self.label_name} · Nhãn đã kiểm tra')
        self.message('Đã lưu nhãn do người dùng kiểm tra, có thể dùng huấn luyện mạng của nhóm.')

    def choose_checkpoint(self):
        if self.processing(): return
        path, _ = QFileDialog.getOpenFileName(self, 'Checkpoint Transparent3DMaskNet tự huấn luyện', str(ROOT/'models'), 'PyTorch (*.pt)')
        if path: self.checkpoint.setText(path)

    def run_reconstruction(self):
        if self.scan_engine is not None:
            if self.defer_scan_stop(self.run_reconstruction):return
        if self.processing(): return
        if self.label_edited: self.message('Lưu nhãn đang chỉnh sửa trước khi tái tạo.'); return
        if len(self.records) < 3:
            self.message('Cần ít nhất 3 view có pose khác nhau. Quét đủ vòng cho kết quả đáng tin cậy hơn.'); return
        self.pause_capture()
        config = self.annotation_config(); config['reconstruction']['iterations'] = self.steps.value()
        config['allow_estimated_poses'] = self.pose_mode.currentIndex() == 0
        config['workspace'].update(radius_m=self.radius.value()/100, height_m=self.height.value()/100)
        output = Path(self.path.text())/'reconstruction'
        if output.exists() and any(output.iterdir()):output=Path(self.path.text())/('reconstruction_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        self.worker = ReconstructionThread(Path(self.path.text()), config, self.device.currentText(), output, self.checkpoint.text() or None)
        self.worker.status.connect(lambda value, text: (self.progress.setValue(value), self.message(text)))
        self.worker.viewReady.connect(self.prediction_ready)
        self.worker.failed.connect(self.failed); self.worker.completed.connect(self.completed)
        self.worker.finished.connect(self.processing_finished)
        self.set_processing(True); self.worker.start()

    def completed(self, result):
        self.progress.setValue(100)
        mesh, report = result; self.mesh_view.set_mesh(mesh); self.tabs.setCurrentIndex(2)
        quality=report.get('quality',{})
        state='Cần kiểm tra hình học' if quality.get('status')=='needs_review' else 'Đã xuất mesh'
        held=report.get('heldout_mean_iou')
        validation=f' · IoU góc giữ lại {held:.1%}' if held is not None else ''
        self.message(f"{state} trên {report['device']} · {report['object_count']} thành phần{validation}. "
                     +(quality.get('reasons') or ['Kích thước mm cần mẫu chuẩn kiểm chứng.'])[0])

    def failed(self,text): self.message(text)
    def cancel(self):
        for worker in (self.worker,self.segmentation_worker,self.training_worker):
            if worker is not None and worker.isRunning(): worker.requestInterruption()

    def closeEvent(self,event):
        if self.scan_engine is not None and not self.scan_engine.is_alive():self.scan_engine=None;self.camera=None
        if self.scan_engine is not None and self.scan_engine.is_alive():
            self.scan_close_pending=True;self.request_scan_stop();event.ignore();return
        self.cancel()
        for worker in (self.worker,self.segmentation_worker,self.training_worker):
            if worker is not None and worker.isRunning() and not worker.wait(2500):
                self.message('Đang dừng xử lý...'); event.ignore(); return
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
