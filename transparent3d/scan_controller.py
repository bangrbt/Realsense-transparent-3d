"""Studio integration only; widgets stay on GUI thread and workers own sensors."""
from pathlib import Path
from queue import Empty
import time
import copy
import cv2
import numpy as np
from PySide6.QtCore import QTimer,Qt
from PySide6.QtWidgets import QFileDialog,QListWidgetItem
from PySide6.QtGui import QIcon,QPixmap,QImage


class ScanStudioMixin:
    def request_scan_stop(self):
        engine=self.scan_engine
        if engine is None:return
        engine.stop_event.set()
        if engine.acquisition:engine.acquisition.stop_event.set()
        if self.scan_shutdown_started is None:self.scan_shutdown_started=time.monotonic()
        self.timer.start(33)
        self.message('Đang dừng sensor và ghi hết keyframe đã nhận; dữ liệu cũ được giữ.')

    def defer_scan_stop(self,callback):
        engine=self.scan_engine
        if engine is None:return False
        if not engine.replay_path and (engine.phase in ('empty','object') or engine.pending_finish or getattr(engine,'finishing',False)):
            self.message('Bấm Kết thúc scan và chờ báo cáo trước khi xử lý hoặc đổi phiên.');return True
        self.scan_after_stop=callback;self.request_scan_stop();return True

    def start_scan_replay(self,path):
        from transparent3d.scan_runtime import ScanEngine
        self.scan_sequence=self.rgb_sequence=0;self.scan_tracking_sequence=0;self.scan_tab.latest_tracking=None;self.scan_inspecting=False;self.scan_thumbnail_rows=[];self.scan_last_error=None;self.scan_inspection_sequence=0
        self.scan_tab.thumbnails.clear();self.scan_tab.viewer.packet=None
        self.scan_engine=ScanEngine(self.config,Path(path),replay=Path(path));self.scan_engine.start();self.timer.start(33)
        self.statusBar().showMessage('Đang mở Replay Scan; ảnh/depth/pose gốc chỉ đọc.')

    def scan_action(self,action,value):
        engine=self.scan_engine
        if action=='connect':self.connect_camera();return
        if action=='open':self.scan_open_replay=True;self.open_session();return
        if action=='preview':
            self.scan_inspecting=False
            if engine is None:self.connect_camera()
            return
        if action=='reset':
            self.scan_tab.viewer.preset('reset');self.scan_inspecting=False
            if engine:engine.command('reset_preview')
            return
        if engine is None and action=='play' and self.records:
            self.scan_replay_autoplay=True;self.start_scan_replay(Path(self.path.text()));return
        if engine is None:
            self.message('Kết nối D455 hoặc Mở phiên đã lưu để Replay Scan.');return
        if action in ('background','object'):
            if engine.replay_path:self.message('Replay chỉ đọc; dùng phiên mới để thu.');return
            phase='empty' if action=='background' else 'object'
            if engine.phase==phase:engine.command('resume')
            else:engine.command('phase',phase=phase)
        elif action in ('previous','next'):
            if engine.replay:engine.command('seek',index=max(0,engine.index+(-1 if action=='previous' else 1)))
        elif action=='seek':
            if engine.replay:engine.command('seek',index=int(value))
            elif 0<=int(value)<len(self.scan_thumbnail_rows):
                row=self.scan_thumbnail_rows[int(value)];self.scan_inspecting=True
                engine.command('inspect',path=row['path'],name=row['record']['stem'])
        elif action=='review':
            index=self.scan_tab.thumbnails.currentRow()
            if index<0:self.message('Chọn thumbnail cần xem lại trước.');return
            if engine.replay:engine.command('review',name=engine.replay.records[index]['stem'],phase='object')
            elif index<len(self.scan_thumbnail_rows):
                row=self.scan_thumbnail_rows[index];engine.command('review',name=row['record']['stem'],phase=row['phase'])
        elif action=='poses':
            if not engine.replay_path:self.message('Nạp pose hiệu chỉnh chỉ trong Replay; worker sẽ dựng lại map.');return
            path,_=QFileDialog.getOpenFileName(self,'Pose đã hiệu chỉnh cùng frame IDs',str(self.path.text()),'JSON (*.json)')
            if path:engine.command('poses',path=path)
        elif action=='speed':engine.command('speed',value=value)
        elif action in ('manual','additional') and engine.phase=='preview' and not engine.replay_path:
            engine.command('phase',phase='object');engine.command(action)
        else:
            if not engine.command(action):self.message('Hàng đợi điều khiển bận; thao tác chưa được nhận.')

    def scan_icon(self,bgr):
        rgb=cv2.cvtColor(cv2.resize(bgr,(128,72)),cv2.COLOR_BGR2RGB)
        image=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888).copy()
        return QIcon(QPixmap.fromImage(image))

    def poll_scan_engine(self):
        engine=self.scan_engine
        if engine is None:return
        for _ in range(32):
            try:event=engine.events.get_nowait()
            except Empty:break
            kind=event['type']
            if kind=='connected':
                self.intrinsics=event['intrinsics'];intr=self.intrinsics
                self.message(f"Đã kết nối · USB {intr.get('usb','?')} · {intr['width']}×{intr['height']} · {intr.get('fps','?')} fps. Dọn bàn và chọn tâm.")
            elif kind=='origin':
                self.pose=event['pose'];self.pose_report=event['report'];self.origin_evidence=engine.origin
                self.radius.setEnabled(False);self.height.setEnabled(False);self.scan_tab.cloud_mode.setCurrentIndex(0)
                self.scan_tab.viewer.packet=None;self.scan_tab.viewer.fit_scene()
                self.message('World frame từ bàn trống đã có. Thu nền đa góc, sau đó Thu vật; giữ nguyên bàn và đèn.')
            elif kind=='phase':
                self.empty_active=event['phase']=='empty';self.auto_capture_armed=True
                self.message('Đang thu nền trống đa góc; tracking liên tục.' if self.empty_active else 'Đang thu vật cố định; coverage chỉ tăng sau khi lưu keyframe đạt.')
            elif kind=='saved':
                self.scan_thumbnail_rows.append(event);row=event['record']
                if event['phase']=='object':
                    self.records.append(row);self.frames.addItem(row['stem']);self.session_directory=Path(self.path.text()).resolve()
                else:self.empty_records.append(row)
                item=QListWidgetItem(event['phase']+' '+row['stem'])
                thumbnail=cv2.imread(event['thumbnail'])
                if thumbnail is not None:item.setIcon(self.scan_icon(thumbnail))
                item.setToolTip(f"Đã ghi: {row['stem']} · az/el {row.get('azimuth_deg',0):.1f}/{row.get('elevation_deg',0):.1f}°\nSector {row.get('coverage_sector')} · {event['write_ms']:.1f} ms ghi")
                self.scan_tab.thumbnails.addItem(item)
                self.message(f"Đã lưu keyframe {event['phase']}/{row['stem']}. Chỉ thumbnail này đã được writer xác nhận.")
            elif kind=='capture_busy':self.message(event['reason'])
            elif kind=='replay_thumbnail':
                item=self.scan_tab.thumbnails.item(event['index'])
                if item is not None:item.setIcon(self.scan_icon(event['image']))
            elif kind=='reviewed':
                self.message('Đã đánh dấu cần xem lại: '+event['phase']+'/'+event['name']+'; raw giữ nguyên.')
            elif kind=='replay_open':
                if getattr(self,'scan_replay_autoplay',False):self.scan_replay_autoplay=False;engine.command('play')
                self.intrinsics=event['intrinsics'];self.scan_tab.timeline.setRange(0,event['count']-1)
                self.scan_tab.thumbnails.blockSignals(True)
                for record in engine.replay.records:self.scan_tab.thumbnails.addItem(record['stem'])
                self.scan_tab.thumbnails.blockSignals(False)
            elif kind=='finished':
                self.empty_active=False;self.auto_capture_armed=False
                self.message('Hoàn tất scan · '+event.get('status','needs_review')+' · báo cáo: '+event['report_path']+' · kiểm tra trước Tab 2.')
            elif kind in ('error','disconnected'):
                self.scan_last_error=event['error'];self.message(event['error']);self.scan_tab.guidance.setText(event['error'])
                if kind=='disconnected':self.pose=None;self.request_scan_stop();self.message(event['error'])
            elif kind=='paused':self.auto_capture_armed=False;self.message('Tạm dừng lưu; RGB/depth và tracking vẫn chạy.')
            elif kind=='resumed':self.auto_capture_armed=True;self.message('Đã tiếp tục lưu; world frame không thay đổi.')
        sequence,frame=engine.rgb.get(self.rgb_sequence)
        if frame is not None and engine.intr is not None:
            self.rgb_sequence=sequence;self.intrinsics=engine.intr
            aligned=engine.tracker is not None and not engine.replay_path and self.scan_tab.latest_tracking is not None and self.scan_tab.latest_tracking.get('pose') is not None
            if not aligned:
                self.frame=frame
                if not self.scan_inspecting:self.scan_tab.show_rgbd(frame,engine.intr,None)
        sequence,tracking=engine.tracking_output.get(getattr(self,'scan_tracking_sequence',0))
        if tracking is not None:
            self.scan_tracking_sequence=sequence;self.pose=tracking['pose'];self.pose_report=tracking['pose_quality']
            if not self.scan_inspecting:
                self.scan_tab.set_tracking(tracking)
                if tracking['pose'] is not None:
                    self.frame=tracking['frame'];self.scan_tab.show_rgbd(self.frame,engine.intr,tracking)
                else:
                    _,raw=engine.rgb.get(0)
                    if raw is not None:self.frame=raw;self.scan_tab.show_rgbd(raw,engine.intr,None)
        sequence,packet=engine.output.get(self.scan_sequence)
        if packet is not None:
            self.scan_sequence=sequence
            if engine.replay:self.pose=packet['pose'];self.pose_report=packet['pose_quality']
            if not self.scan_inspecting:
                if packet['world_id'] is None and self.scan_tab.viewer.packet is None:self.scan_tab.cloud_mode.setCurrentIndex(1)
                self.scan_tab.set_packet(packet)
                if engine.replay:
                    self.scan_tab.show_rgbd(packet['frame'],engine.intr,packet)
                    index=packet['replay_index'];item=self.scan_tab.thumbnails.item(index)
                    if item is not None:item.setIcon(self.scan_icon(packet['frame']['color']))
                    self.scan_tab.thumbnails.blockSignals(True);self.scan_tab.thumbnails.setCurrentRow(index);self.scan_tab.thumbnails.blockSignals(False)
        if self.scan_inspecting:
            seq,packet=engine.inspection.get(getattr(self,'scan_inspection_sequence',0))
            if packet is not None:
                self.scan_inspection_sequence=seq;self.scan_tab.set_packet(packet);self.scan_tab.show_rgbd(packet['frame'],engine.intr,packet)
                self.scan_tab.guidance.setText('Đang xem keyframe đã lưu; Live preview để trở lại. Sensor/tracking vẫn tiếp tục.')
        if not engine.is_alive():
            engine.join(0);self.scan_engine=None;self.camera=None;self.pose=None;self.timer.stop();self.scan_shutdown_started=None
            self.scan_tab.camera_info.setText('Đã dừng sensor / replay · map cuối được giữ')
            if self.scan_last_error:self.message('Đã dừng: '+self.scan_last_error)
            callback=self.scan_after_stop;self.scan_after_stop=None
            if self.scan_close_pending:self.scan_close_pending=False;QTimer.singleShot(0,self.close)
            elif callback:QTimer.singleShot(0,callback)
        elif self.scan_shutdown_started and time.monotonic()-self.scan_shutdown_started>8:
            self.scan_tab.guidance.setText('Đang chờ worker đóng và ghi hết dữ liệu; chưa thoát cưỡng bức.')
