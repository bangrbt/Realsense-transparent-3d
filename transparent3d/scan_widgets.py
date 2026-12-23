"""Qt-only scan controls and bounded point/line raster view, embedded in Tab 1."""
import time
from collections import deque
import cv2
import numpy as np
from PySide6.QtCore import Qt,Signal,QPointF,QSize,QTimer
from PySide6.QtGui import QPainter,QColor,QImage,QPen,QIcon,QPixmap,QPolygonF
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QGridLayout,QLabel,QPushButton,
    QComboBox,QDoubleSpinBox,QCheckBox,QSplitter,QListWidget,QListView,QSlider,QToolTip)
from transparent3d.live_scan import camera_center,frustum
from transparent3d.capture_feedback import workspace_box,workspace_vertices,BOX_EDGES

COLORS=dict(good='#43c58b',missing='#6d7788',observing='#419df5',low='#f7c65f',recapture='#ef606e',next='#c797ff')


def draw_image(painter,image,rect):
    rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB);q=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888)
    painter.drawImage(rect,q)


class DepthCanvas(QWidget):
    def __init__(self):
        super().__init__();self.depth=None;self.scale=None;self.image=None;self.near=.15;self.far=2.
        self.setMinimumSize(240,140);self.setMouseTracking(True)
    def set_depth(self,depth,scale):
        if depth is self.depth and scale==self.scale and getattr(self,'_range',None)==(self.near,self.far):return
        self._range=(self.near,self.far)
        now=time.monotonic()
        if depth is not None and getattr(self,'last_color_time',0)>now-1/15 and getattr(self,'colored_range',None)==(self.near,self.far):return
        self.last_color_time=now;self.colored_range=(self.near,self.far)
        self.depth=depth;self.scale=scale
        if depth is None or scale is None or not np.isfinite(scale) or scale<=0:self.image=None;self.update();return
        h,w=depth.shape;ratio=min(1.,640/max(h,w))
        display=cv2.resize(depth,(max(1,round(w*ratio)),max(1,round(h*ratio))),interpolation=cv2.INTER_NEAREST) if ratio<1 else depth
        z=display.astype('f')*scale;valid=np.isfinite(z)&(z>0)
        normalized=np.uint8(np.clip((z-self.near)/max(.001,self.far-self.near),0,1)*255)
        self.image=cv2.applyColorMap(255-normalized,cv2.COLORMAP_TURBO);self.image[~valid]=[100,20,100];self.update()
    def image_rect(self):
        from PySide6.QtCore import QRectF
        if self.image is None:return QRectF()
        h,w=self.image.shape[:2];s=min(self.width()/w,self.height()/h)
        return QRectF((self.width()-w*s)/2,(self.height()-h*s)/2,w*s,h*s)
    def paintEvent(self,event):
        p=QPainter(self);p.fillRect(self.rect(),QColor('#101a28'))
        if self.image is not None:draw_image(p,self.image,self.image_rect())
        p.setPen(QColor('#e0e8f4'));p.drawText(10,20,'DEPTH · mét · tím = invalid · chưa kiểm chứng bề mặt kính')
    def mouseMoveEvent(self,event):
        if self.depth is None or self.scale is None:return
        r=self.image_rect()
        if r.contains(event.position()):
            x=int((event.position().x()-r.x())*self.depth.shape[1]/r.width());y=int((event.position().y()-r.y())*self.depth.shape[0]/r.height())
            value=float(self.depth[y,x])*self.scale
            QToolTip.showText(event.globalPosition().toPoint(),f'({x}, {y}) · {value:.4f} m' if value>0 else 'Invalid depth',self)


class CoverageCanvas(QWidget):
    def __init__(self):super().__init__();self.coverage=None;self.setMinimumHeight(94);self.setMaximumHeight(125)
    def set_coverage(self,value):self.coverage=value;self.update()
    def paintEvent(self,event):
        p=QPainter(self);p.fillRect(self.rect(),QColor('#182333'))
        if self.coverage is None:
            p.setPen(QColor('white'));p.drawText(12,30,'Chưa có world pose · độ phủ bề mặt kính: chưa xác nhận');return
        states=self.coverage['states'];plan=self.coverage['plan'];left=110;top=7;row_h=max(17,(self.height()-28)/max(1,len(states)))
        for i,row in enumerate(states):
            p.setPen(QColor('#d8e4f4'));p.drawText(8,int(top+i*row_h+13),f'{plan["elevation_levels_deg"][i]:g}° · {sum(n=="good" for n in row)}/{len(row)}')
            cw=(self.width()-left-8)/len(row)
            for j,status in enumerate(row):
                p.fillRect(int(left+j*cw),int(top+i*row_h),max(1,int(cw)-3),int(row_h)-4,QColor(COLORS[status]))
        p.setPen(QColor('#ccd8e7'));p.drawText(8,self.height()-7,
            f'Góc đã lưu đạt: {plan["covered_cells"]}/{plan["target_cells"]} ({self.coverage["percent"]:.1f}%) · xanh: đạt; vàng: yếu; đỏ: thu lại · KHÔNG phải % mô hình 3D')


class Scan3DCanvas(QWidget):
    def __init__(self):
        super().__init__();self.setMinimumSize(300,240);self.packet=None;self.mode='world';self.yaw=.7;self.pitch=.55
        self.zoom=1.;self.pan=np.zeros(2);self.target=np.array([0.,0.,.15]);self.extent=.75
        self.last_render_request=0.;self.raster_cache=None;self.raster_state=None;self.last_raster_time=0.
        self.render_timer=QTimer(self);self.render_timer.setSingleShot(True);self.render_timer.timeout.connect(self.update)
        self.layers=dict(points=True,trajectory=True,frustums=True,coverage=True,axes=True,roi=True)
        self.follow=False;self.freeze=False;self.perspective=False;self.anchor=None;self.render_ms=None;self.times=deque(maxlen=30)
        self.setToolTip('Kéo trái: orbit · kéo phải/Shift: pan · con lăn: zoom · đúp: fit scene')
    def set_packet(self,packet):
        if self.freeze:return
        first=self.packet is None;self.packet=packet
        if first:self.fit_scene()
        if self.follow and packet.get('pose') is not None:self.target=camera_center(packet['pose']).copy()
        now=time.monotonic()
        if not self.render_timer.isActive():self.render_timer.start(max(0,int(1000*(1/8-(now-self.last_raster_time)))))
    def fit_scene(self):
        if self.packet is not None:
            p=self.packet['environment'][0] if self.mode=='world' else self.packet['current_cloud'][0]
            if len(p):
                lo,hi=np.quantile(p,[.02,.98],axis=0);self.target=(lo+hi)/2;self.extent=max(.2,float(np.max(hi-lo)))
        self.zoom=1.;self.pan[:]=0;self.update()
    def preset(self,name):
        if name=='fit':self.fit_scene();return
        self.perspective=name=='perspective'
        self.yaw,self.pitch={'top':(0.,np.pi/2),'front':(0.,0.),'side':(np.pi/2,0.),'perspective':(.7,.55),'reset':(.7,.55)}.get(name,(.7,.55))
        self.zoom=1.;self.pan[:]=0;self.update()
    def rotation(self):
        c,s=np.cos(self.yaw),np.sin(self.yaw);e,f=np.cos(self.pitch),np.sin(self.pitch)
        return np.array([[c,-s,0],[f*s,f*c,-e],[e*s,e*c,f]])
    def project(self,points,width,height):
        a=(np.asarray(points)-self.target)@self.rotation().T;scale=.75*min(width,height)/max(.01,self.extent)*self.zoom
        if self.perspective:
            d=max(.2,self.extent*2);factor=d/np.maximum(.05,d-a[:,2]);xy=a[:,:2]*factor[:,None]
        else:xy=a[:,:2]
        return xy*scale+np.array([width/2,height/2])+self.pan,a[:,2]
    def paintEvent(self,event):
        now=time.monotonic()
        state=(self.width(),self.height(),self.yaw,self.pitch,self.zoom,tuple(self.pan),tuple(self.target),self.mode,self.perspective,tuple(self.layers.values()))
        if self.raster_cache is None or state!=self.raster_state or now-self.last_raster_time>=1/8:
            self.raster_cache=QImage(self.size(),QImage.Format.Format_RGB32)
            painter=QPainter(self.raster_cache);self.render_scene(painter);painter.end()
            self.raster_state=state;self.last_raster_time=now
        painter=QPainter(self);painter.drawImage(0,0,self.raster_cache)

    def render_scene(self,painter):
        start=time.monotonic();painter.fillRect(self.rect(),QColor('#101a28'));packet=self.packet
        if packet is None:
            painter.setPen(QColor('#b7c9de'));painter.drawText(18,40,'Kết nối D455 hoặc mở Replay Scan');return
        w,h=self.width(),self.height();world=self.mode=='world'
        points,colors=packet['environment'] if world else packet['current_cloud']
        if self.layers['points'] and len(points):
            # Bound render load independently of sensor/pose/writer threads.
            if len(points)>12000:
                ids=np.linspace(0,len(points)-1,12000).astype(int);points,colors=points[ids],colors[ids]
            xy,z=self.project(points,w,h);xy=np.rint(xy).astype(int)
            valid=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h);xy,z,color=xy[valid],z[valid],colors[valid]
            raster=np.empty((h,w,3),'uint8');raster[:]=[40,26,16]
            if len(xy):
                flat=xy[:,1]*w+xy[:,0];buffer=np.full(h*w,-np.inf,'f');np.maximum.at(buffer,flat,z)
                visible=z>=buffer[flat];raster[xy[visible,1],xy[visible,0]]=color[visible]
            rgb=cv2.cvtColor(raster,cv2.COLOR_BGR2RGB);image=QImage(rgb.data,w,h,rgb.strides[0],QImage.Format.Format_RGB888)
            painter.drawImage(0,0,image)
        def lines(points,edges,color,width=1):
            xy,_=self.project(points,w,h);painter.setPen(QPen(QColor(color),width))
            for a,b in edges:painter.drawLine(QPointF(*xy[a]),QPointF(*xy[b]))
        if self.layers['axes'] and (not world or packet.get('world_id')):
            for axis,color in (([.1,0,0],'#ef606e'),([0,.1,0],'#43c58b'),([0,0,.1],'#419df5')):lines(np.array([[0,0,0],axis]),[(0,1)],color,2)
        if world and packet.get('world_id'):
            if self.layers['trajectory'] and packet['trajectory']:
                trajectory=packet['trajectory'];a=np.array([v[0] for v in trajectory])
                lines(a,[(i,i+1) for i in range(len(a)-1) if trajectory[i][1]==trajectory[i+1][1]],'#419df5',2)
            if self.layers['frustums']:
                for camera in packet['keyframes'][-100:]:
                    a,e=frustum(packet['intrinsics'],camera['pose'],.035);lines(a,e,COLORS['good'])
                if packet['pose'] is not None:
                    a,e=frustum(packet['intrinsics'],packet['pose']);lines(a,e,COLORS['low'] if packet['reasons'] else '#419df5',2)
                    axis=np.array([[0,0,0],[0,0,.15]])
                    from transparent3d.live_scan import camera_to_world
                    lines(camera_to_world(axis,packet['pose']),[(0,1)],'#419df5',2)
            if self.layers['roi']:
                lines(workspace_vertices(packet['radius'],packet['height']),BOX_EDGES,'#72b4dd',2)
            if self.layers['coverage']:
                coverage=packet['coverage'];plan=coverage['plan'];anchor=plan['anchor_world_azimuth_deg'];radius=max(.3,packet['radius']*3)
                origin=np.array([0,0,0 if plan['elevation_reference']=='table_origin' else packet['height']/2])
                for i,row in enumerate(coverage['states']):
                    el=np.radians(plan['elevation_levels_deg'][i]);n=len(row)
                    for j,state in enumerate(row):
                        az=np.radians(np.linspace(anchor+(j-.45)*360/n,anchor+(j+.45)*360/n,5))
                        a=origin+radius*np.column_stack((np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.full(len(az),np.sin(el))))
                        lines(a,[(k,k+1) for k in range(len(a)-1)],COLORS[state],2)
                if packet['target'] is not None and packet['pose'] is not None:lines(np.array([camera_center(packet['pose']),packet['target']]),[(0,1)],COLORS['next'],3)
        painter.setPen(QColor('#e5edf7'))
        label='ĐÁM MÂY ĐIỂM MÔI TRƯỜNG · world (m) · loại ROI vật' if world else 'RAW RGB-D · camera (m) · DEPTH CHƯA KIỂM CHỨNG'
        painter.drawText(10,20,label);painter.drawText(10,h-12,'Bề mặt vật đã kiểm chứng: chưa có · Hình học ước lượng: chưa bật')
        if world and packet['pose'] is None:
            painter.setPen(QColor('#ef606e'));painter.drawText(12,45,'Không có pose hợp lệ — giữ map, không tích lũy hoặc nối trajectory')
        self.render_ms=1000*(time.monotonic()-start);self.times.append(time.monotonic())
    def mousePressEvent(self,event):self.anchor=event.position()
    def mouseMoveEvent(self,event):
        if self.anchor is None:return
        delta=event.position()-self.anchor;self.anchor=event.position()
        if event.buttons() & Qt.MouseButton.RightButton or event.modifiers() & Qt.KeyboardModifier.ShiftModifier:self.pan+=np.array([delta.x(),delta.y()])
        else:self.yaw+=delta.x()*.008;self.pitch=float(np.clip(self.pitch+delta.y()*.008,-np.pi/2,np.pi/2))
        self.update()
    def mouseReleaseEvent(self,event):self.anchor=None
    def mouseDoubleClickEvent(self,event):self.fit_scene()
    def wheelEvent(self,event):self.zoom=float(np.clip(self.zoom*np.exp(event.angleDelta().y()/1200),.05,30));self.update()


class ScanTab(QWidget):
    action=Signal(str,object)
    def __init__(self,rgb):
        super().__init__();self.rgb=rgb;self.latest_rgbd=None;self.latest_tracking=None;self.last_displayed_frame=None;self.packet=None;self.rgb_frames=deque(maxlen=60);self.last_rgb_number=None
        layout=QVBoxLayout(self);layout.setContentsMargins(5,5,5,5)
        row=QHBoxLayout();layout.addLayout(row)
        for label,action in [('Kết nối','connect'),('Live preview','preview'),('Thu nền','background'),('Thu vật','object'),('Tạm dừng','pause'),('Tiếp tục','resume'),('Kết thúc','finish'),('Reset preview','reset'),('Mở phiên','open')]:
            button=QPushButton(label);button.clicked.connect(lambda checked=False,a=action:self.action.emit(a,None));row.addWidget(button)
        splitter=QSplitter(Qt.Orientation.Horizontal);layout.addWidget(splitter,1);self.splitter=splitter
        left=QWidget();col=QVBoxLayout(left);col.setContentsMargins(0,0,3,0);self.left=left
        tools=QHBoxLayout();col.addLayout(tools)
        self.display=QComboBox();self.display.addItems(['RGB + Depth','Chỉ RGB','Chỉ Depth']);tools.addWidget(self.display)
        self.overlay=QCheckBox('Overlay RGB');self.overlay.setChecked(True);tools.addWidget(self.overlay)
        self.camera_info=QLabel('Chưa kết nối');self.camera_info.setWordWrap(True);col.addWidget(self.camera_info)
        self.images=QSplitter(Qt.Orientation.Vertical);rgb.setMinimumSize(240,150);self.depth=DepthCanvas()
        self.images.addWidget(rgb);self.images.addWidget(self.depth);col.addWidget(self.images,1)
        depth_row=QHBoxLayout();col.addLayout(depth_row)
        depth_row.addWidget(QLabel('Depth gần/xa (m)'))
        self.near=QDoubleSpinBox();self.far=QDoubleSpinBox()
        for spin,value in ((self.near,.15),(self.far,2.)):
            spin.setRange(.01,10);spin.setSingleStep(.1);spin.setValue(value);depth_row.addWidget(spin);spin.valueChanged.connect(self.change_range)
        self.display.currentIndexChanged.connect(self.change_display)
        right=QWidget();rcol=QVBoxLayout(right);rcol.setContentsMargins(3,0,0,0);self.right=right
        bar=QHBoxLayout();rcol.addLayout(bar);self.cloud_mode=QComboBox();self.cloud_mode.addItems(['Môi trường tích lũy','Raw frame · camera']);bar.addWidget(self.cloud_mode)
        self.viewer=Scan3DCanvas();self.cloud_mode.currentIndexChanged.connect(lambda i:self.set_cloud_mode(i))
        presets=QComboBox();presets.addItems(['Góc nhìn','Fit','Top','Front','Side','Perspective','Reset']);bar.addWidget(presets)
        presets.currentIndexChanged.connect(lambda i:self.viewer.preset(['reset','fit','top','front','side','perspective','reset'][i]))
        self.follow=QCheckBox('Bám camera');self.follow.toggled.connect(lambda v:setattr(self.viewer,'follow',v));bar.addWidget(self.follow)
        self.freeze=QCheckBox('Đóng băng 3D');self.freeze.toggled.connect(lambda v:setattr(self.viewer,'freeze',v));bar.addWidget(self.freeze)
        rcol.addWidget(self.viewer,1);layers=QHBoxLayout();rcol.addLayout(layers)
        for name,label in [('points','Điểm'),('trajectory','Quỹ đạo'),('frustums','Camera'),('coverage','Góc'),('axes','XYZ'),('roi','ROI')]:
            check=QCheckBox(label);check.setChecked(True);check.toggled.connect(lambda v,k=name:self.set_layer(k,v));layers.addWidget(check)
        splitter.addWidget(left);splitter.addWidget(right);splitter.setSizes([400,600]);splitter.setStretchFactor(0,4);splitter.setStretchFactor(1,6)
        self.pose_info=QLabel('Pose: unavailable');self.pose_info.setWordWrap(True);layout.addWidget(self.pose_info)
        self.guidance=QLabel('Bàn trống → chọn tâm → thu nền → đặt vật → thu vật');self.guidance.setWordWrap(True)
        self.guidance.setStyleSheet('font-size:17px; font-weight:600; color:#d1b1ff; padding:4px');layout.addWidget(self.guidance)
        self.capture_status=QLabel('Chưa thu · khối bao là vùng workspace, không phải hình dạng kính');self.capture_status.setWordWrap(True);layout.addWidget(self.capture_status)
        self.coverage=CoverageCanvas();layout.addWidget(self.coverage)
        controls=QHBoxLayout();layout.addLayout(controls)
        for label,act in [('Chụp tay','manual'),('Thêm góc','additional'),('Cần xem lại','review'),('Play','play'),('Pause replay','pause'),('Stop replay','stop_replay'),('◀','previous'),('▶','next'),('Pose hiệu chỉnh','poses')]:
            button=QPushButton(label);button.clicked.connect(lambda checked=False,a=act:self.action.emit(a,None));controls.addWidget(button)
        self.speed=QComboBox();self.speed.addItems(['0.25x','0.5x','1x','2x','4x']);self.speed.setCurrentIndex(2)
        self.speed.currentIndexChanged.connect(lambda i:self.action.emit('speed',[.25,.5,1.,2.,4.][i]));controls.addWidget(self.speed)
        self.focus=QComboBox();self.focus.addItems(['RGB + 3D','Phóng 3D','Phóng RGB']);controls.addWidget(self.focus)
        self.focus.currentIndexChanged.connect(lambda i:(self.left.setVisible(i!=1),self.right.setVisible(i!=2)))
        self.timeline=QSlider(Qt.Orientation.Horizontal);self.timeline.setRange(0,0);self.timeline.sliderReleased.connect(lambda:self.action.emit('seek',self.timeline.value()));layout.addWidget(self.timeline)
        self.thumbnails=QListWidget();self.thumbnails.setViewMode(QListView.ViewMode.IconMode);self.thumbnails.setFlow(QListView.Flow.LeftToRight)
        self.thumbnails.setWrapping(False);self.thumbnails.setIconSize(QSize(96,54));self.thumbnails.setGridSize(QSize(112,76));self.thumbnails.setMaximumHeight(88)
        self.thumbnails.currentRowChanged.connect(lambda i:self.action.emit('seek',i) if i>=0 else None);layout.addWidget(self.thumbnails)
        self.stats=QLabel('RGB/depth FPS: unavailable · 3D FPS: unavailable');self.stats.setWordWrap(True);layout.addWidget(self.stats)
    def change_display(self,index):
        self.rgb.setVisible(index!=2);self.depth.setVisible(index!=1)
        if self.latest_rgbd is not None:self.show_rgbd(*self.latest_rgbd)
    def change_range(self):
        if self.near.value()>=self.far.value():return
        self.depth.near,self.depth.far=self.near.value(),self.far.value();self.depth.set_depth(self.depth.depth,self.depth.scale)
    def set_cloud_mode(self,index):self.viewer.mode='world' if index==0 else 'camera';self.viewer.fit_scene()
    def set_layer(self,name,value):self.viewer.layers[name]=value;self.viewer.update()
    def show_rgbd(self,frame,intr,packet=None):
        self.latest_rgbd=(frame,intr,packet)
        image=frame['color'];draw_rgb=self.display.currentIndex()!=2
        display=image.copy() if draw_rgb and self.overlay.isChecked() else image
        # Latest RGB may be newer than the completed pose job. Never overlay a
        # previous frame's inliers/ROI/guidance as if measured on this image.
        if packet is not None and packet['frame'].get('frame_number')!=frame.get('frame_number'):packet=None
        if draw_rgb and self.overlay.isChecked():
            for uv in (packet or {}).get('pose_quality',{}).get('inlier_pixels',[])[:256]:
                cv2.circle(display,tuple(np.rint(uv).astype(int)),2,(80,230,80),-1)
            h,w=display.shape[:2];cv2.drawMarker(display,(w//2,h//2),(100,220,255),cv2.MARKER_CROSS,18,1)
            if packet is not None and packet.get('pose') is not None:
                box=workspace_box(packet['pose'],intr,packet['radius'],packet['height'])
                if box is not None:
                    points=np.rint(np.clip(box,-100000,100000)).astype(int)
                    color=(70,220,90) if not packet.get('reasons') and packet.get('capture_state') not in ('blocked','paused') else (0,190,255)
                    for a,b in BOX_EDGES:
                        visible,p1,p2=cv2.clipLine((0,0,w,h),tuple(points[a]),tuple(points[b]))
                        if visible:cv2.line(display,p1,p2,color,2,cv2.LINE_AA)
            if packet is not None and packet.get('roi') is not None:
                cv2.drawContours(display,cv2.findContours(packet['roi'],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(0,220,255),1)
                if packet.get('target') is not None and packet.get('pose') is not None:
                    from transparent3d.scene import intrinsics_matrix
                    T=packet['pose'];C=-T[:3,:3].T@T[:3,3];direction=(packet['target']-C)@T[:3,:3].T
                    if np.linalg.norm(direction[:2])>1e-6:
                        vector=direction[:2]/np.linalg.norm(direction[:2])*60;cv2.arrowedLine(display,(w//2,h//2),tuple((np.array([w//2,h//2])+vector).astype(int)),(255,150,210),3)
        if draw_rgb:self.rgb.set_image(display)
        if self.display.currentIndex()!=1:self.depth.set_depth(frame.get('depth'),intr.get('depth_scale'))
        key=(frame.get('frame_number'),frame.get('timestamp_ms'),frame.get('host_timestamp_unix'))
        if key!=self.last_displayed_frame:self.rgb_frames.append(time.monotonic());self.last_displayed_frame=key
        self.camera_info.setText(f'{intr.get("name","Replay / SDK")} · {intr.get("serial","serial unavailable")}\n{image.shape[1]}×{image.shape[0]} · profile {intr.get("fps","?")} FPS')
    def set_tracking(self,packet):
        self.latest_tracking=packet
        reasons=packet.get('reasons',[])
        guide=packet.get('guidance') or (reasons[0] if reasons else 'Giữ vật trong khối bao; di chuyển camera chậm')
        self.guidance.setText(guide)
        state=packet.get('capture_state','preview');reason=packet.get('capture_reason','Đang xem pose')
        color='#d34b4b' if packet.get('pose') is None else '#25834e' if state in ('saved','ready') else '#986800'
        self.capture_status.setStyleSheet('font-size:13px; font-weight:600; color:'+color)
        self.capture_status.setText(reason+' · Khối bao workspace; pose bám nền, chưa phải bề mặt vật')
        if packet['pose'] is not None:
            T=packet['pose'];C=camera_center(T);r=cv2.Rodrigues(T[:3,:3])[0].ravel();cov=packet['coverage'];q=packet['pose_quality']
            self.pose_info.setText(f'Camera world XYZ = {C[0]:.3f}, {C[1]:.3f}, {C[2]:.3f} m · rvec(cam←world) = {np.array2string(r,precision=2)} rad · khoảng cách tâm bàn {np.linalg.norm(C):.3f} m · az/el {cov["azimuth_deg"]:.1f}/{cov["elevation_deg"]:.1f}° · matches/inliers {q.get("matches","?")}/{q.get("inliers","?")} · RMS {round(q["reprojection_rms_px"],2) if q.get("reprojection_rms_px") is not None else "?"} px')
        else:self.pose_info.setText('POSE UNAVAILABLE · RGB/depth tiếp tục; world map giữ nguyên, trajectory ngắt đoạn')

    def set_packet(self,packet):
        self.packet=packet;self.viewer.set_packet(packet);self.coverage.set_coverage(packet['coverage'])
        latest=self.latest_tracking
        old_number=latest['frame'].get('frame_number',-1) if latest else -1
        new_number=packet['frame'].get('frame_number',-1)
        if latest is None or packet.get('replay_index') is not None or (isinstance(new_number,int) and isinstance(old_number,int) and new_number>=old_number):
            self.set_tracking(packet)
        if packet.get('replay_index') is not None:
            self.timeline.setMaximum(packet['replay_count']-1)
            if not self.timeline.isSliderDown():self.timeline.setValue(packet['replay_index'])
        fps=lambda value:f'{value:.1f}' if value is not None else 'unavailable'
        renderfps=(len(self.viewer.times)-1)/(self.viewer.times[-1]-self.viewer.times[0]) if len(self.viewer.times)>1 and self.viewer.times[-1]-self.viewer.times[0]>=.8 else None
        rgbfps=(len(self.rgb_frames)-1)/(self.rgb_frames[-1]-self.rgb_frames[0]) if len(self.rgb_frames)>1 and self.rgb_frames[-1]-self.rgb_frames[0]>=.8 else None
        depth_valid=packet['quality'].get('depth_valid_fraction')
        depth_text=f'{100*depth_valid:.1f}%' if depth_valid is not None else 'unavailable'
        gap=packet['coverage'].get('max_azimuth_gap_deg');gap_text=f'{gap:.1f}°' if gap is not None else 'unavailable'
        rejected=sum(packet.get('rejected',{}).values())
        tracking=f'{fps(packet.get("tracking_fps"))} FPS / {fps(packet.get("tracking_ms"))} ms' if packet.get('tracking_ms') is not None else 'chưa khởi tạo'
        visual=fps(packet.get('visualization_ms'))
        self.stats.setText(f'{packet["phase"]} · RGB/depth hiển thị {fps(rgbfps)} FPS · acquisition {fps(packet["acquisition_fps"])} FPS · 3D {fps(renderfps)} FPS · tracking {tracking} · dựng preview {visual} ms · xử lý {packet["processing_ms"]:.1f} ms · latency {fps(packet["latency_ms"])} ms\nFrames nhận {packet["acquisition_frames"]} · keyframes lưu {packet["saved_count"]} · SDK dropped {packet["device_drops"] if packet["device_drops"] is not None else "unavailable"} · bỏ frame preview/tracking cũ {packet["preview_skipped"]} · {packet["elapsed_s"]:.0f} s · alignment {packet["alignment"]} · depth valid raster {depth_text} (không phải độ phủ bề mặt kính) · loại {rejected} · gap góc lớn nhất {gap_text}')
