"""Acquisition, tracking/preview and durable writing, with bounded handoffs.

GUI polls latest immutable snapshots. Only the writer acknowledges a saved
keyframe; preview dropping cannot increment coverage or discard an accepted job.
"""
import copy
from collections import Counter,deque
from pathlib import Path
from queue import Queue,Empty,Full,SimpleQueue
import threading
import time
import uuid
import hashlib
import numpy as np
import cv2
from transparent3d.live_scan import (Coverage,PreviewMap,Guidance,ReplaySource,rgbd_cloud,
    assess_frame,camera_center,frustum,PILOT_PLAN)
from transparent3d.capture_feedback import live_capture_options
from transparent3d.acquisition import CapturePolicy
from transparent3d.scene import write_image,write_json,intrinsics_matrix,read_json
from transparent3d.geometry import workspace_roi
from transparent3d.capture_metadata import manifest,frame_metadata,save_native_depth


class Latest:
    def __init__(self):self.lock=threading.Condition();self.sequence=0;self.value=None;self.replaced=0
    def put(self,value):
        with self.lock:
            self.value=value;self.sequence+=1;self.lock.notify_all()
    def get(self,after=0,timeout=0.):
        with self.lock:
            if self.sequence<=after and timeout:self.lock.wait(timeout)
            return (self.sequence,self.value) if self.sequence>after else (after,None)


class PreviewWorker(threading.Thread):
    """Expensive visualization may drop stale jobs; tracking never waits for it."""
    def __init__(self,output,completed,max_points=6000):
        super().__init__(name='D455-visualization',daemon=False)
        self.input=Latest();self.output=output;self.completed=completed;self.max_points=max_points
        self.stop_event=threading.Event();self.sequence=0;self.env=(np.empty((0,3),'f'),np.empty((0,3),'uint8'))
        self.revision=None;self.skipped=0
    def run(self):
        while not self.stop_event.is_set():
            sequence,job=self.input.get(self.sequence,.05)
            if job is None:continue
            self.skipped+=max(0,sequence-self.sequence-1);self.sequence=sequence
            packet,clouds,revision,point_cap=job;start=time.monotonic()
            packet['quality']=dict(packet.get('quality',{}))
            depth=packet['frame'].get('depth')
            if depth is not None:packet['quality']['depth_valid_fraction']=float((np.isfinite(depth)&(depth>0)).mean())
            try:packet['current_cloud']=rgbd_cloud(packet['frame']['color'],packet['frame'].get('depth'),packet['intrinsics'],step=8,max_points=self.max_points)
            except ValueError as exc:
                packet['current_cloud']=(np.empty((0,3),'f'),np.empty((0,3),'uint8'));packet['reasons']=[str(exc)]+packet['reasons']
            if revision!=self.revision:
                snapshot=PreviewMap(max_points=point_cap);snapshot.clouds=deque(clouds)
                self.env=snapshot.cloud();self.revision=revision
            packet['environment']=self.env;packet['visualization_ms']=1000*(time.monotonic()-start)
            packet['visualization_skipped']=self.skipped
            if not packet['frame'].get('replay'):
                packet['latency_ms']=1000*max(0,time.time()-packet['frame'].get('host_timestamp_unix',time.time()))
            self.completed(packet);self.output.put(packet)


class SessionRecorder:
    def __init__(self,root,intr,config,world_id,origin,radius,height):
        self.root=Path(root);self.intr=copy.deepcopy(intr);self.config=copy.deepcopy(config)
        self.world_id=world_id;self.origin=origin;self.radius=radius;self.height=height
        self.records={'empty':[],'object':[]};self.failed=False;self.root_initialized=False

    def save(self,job):
        if self.failed:raise ValueError('Writer failed earlier; use a fresh session to preserve partial raw data')
        phase=job['phase'];folder=self.root/'empty' if phase=='empty' else self.root
        records=self.records[phase]
        if not records and (folder/'frames.json').exists():raise ValueError('Session already exists; do not overwrite saved frames')
        if len(records)>=self.config.get('capture',{}).get('max_views',120):raise ValueError('Reached configured maximum saved keyframes')
        if not self.root_initialized:
            # Do not mix world frames or append to any old scan.
            if (self.root/'frames.json').exists() or (self.root/'empty/frames.json').exists():raise ValueError('Use a new session path/world frame')
            self.root_initialized=True
        name=f'{len(records):04d}';frame=job['frame'];pose=job['pose']
        for sub in ('color','depth_raw','roi','depth_native_raw'):
            if (folder/sub/(name+'.png')).exists():raise ValueError('Raw frame path already exists')
        try:
            for sub,image in (('color',frame['color']),('depth_raw',frame['depth']),('roi',job['roi'])):
                write_image(folder/sub/(name+'.png'),image)
            save_native_depth(folder,name,frame)
            if 'depth_filtered' in frame:write_image(folder/'depth_filtered'/(name+'.png'),frame['depth_filtered'])
            if not (folder/'intrinsics.json').exists():
                write_json(folder/'intrinsics.json',self.intr)
                write_json(folder/'workspace.json',dict(radius_m=self.radius,height_m=self.height))
                ids=self.config.get('capture_identity',{})
                meta=manifest(ids.get('object_id',self.root.name),ids.get('scene_id',self.root.name),self.world_id,
                    ids.get('background_id','unknown'),ids.get('lighting_id','unknown'),self.config,phase)
                write_json(folder/'capture_manifest.json',meta)
            if self.origin is not None and not (folder/'initialization/frame.json').exists():
                write_image(folder/'initialization/empty_table_color.png',self.origin['color'])
                write_image(folder/'initialization/empty_table_depth.png',self.origin['depth'])
                write_json(folder/'initialization/frame.json',{k:v for k,v in self.origin.items() if k not in ('color','depth')})
            row=dict(stem=name,sequence_index=len(records),pose_valid=True,pose_source=job['pose_quality'].get('pose_source','rgbd_background_estimated'),
                pose_frame_id=self.world_id,T_cam_from_world=pose.tolist(),pose_quality={k:v for k,v in job['pose_quality'].items() if k!='inlier_pixels'},
                capture_image_quality=job['quality'],azimuth_deg=job['azimuth'],elevation_deg=job['elevation'],
                coverage_sector=job['cell'],capture_acceptance='saved_after_quality_checks',capture_mode=job['mode'],
                **frame_metadata(frame))
            next_records=records+[row];write_json(folder/'frames.json',next_records)
            self.records[phase]=next_records
            write_json(folder/'keyframes.json',dict(keyframes=[r['stem'] for r in next_records],count=len(next_records)))
            thumb=cv2.resize(frame['color'],(160,90));write_image(folder/'thumbnails'/(name+'.jpg'),thumb)
            return dict(record=row,phase=phase,path=str(folder),thumbnail=str(folder/'thumbnails'/(name+'.jpg')))
        except Exception:
            self.failed=True;raise

    def finish(self,summary):
        from transparent3d.capture_report import audit_capture
        from transparent3d.config import ROOT
        stamp=time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
        out=ROOT/'outputs/diagnostics'/('scan_'+self.root.name+'_'+stamp)
        out.mkdir(parents=True,exist_ok=False);statuses={}
        for phase,records in self.records.items():
            if not records:continue
            source=self.root/'empty' if phase=='empty' else self.root
            result=audit_capture(source,out/phase,self.config);statuses[phase]=result['status']
        status='recapture_required' if 'recapture_required' in statuses.values() else 'needs_review' if not statuses or 'needs_review' in statuses.values() or summary.get('operator_review_flags') else 'ready'
        summary=dict(summary,status=status,phase_status=statuses)
        write_json(out/'live_scan_summary.json',summary)
        export_overview(summary,out)
        return str(out)


def export_overview(summary,out):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    out=Path(out);fig=Figure(figsize=(10,5));FigureCanvasAgg(fig)
    ax=fig.add_subplot(121,projection='3d');trajectory=summary.get('trajectory',[])
    for segment in sorted(set(row['segment'] for row in trajectory)):
        p=np.array([r['center_m'] for r in trajectory if r['segment']==segment])
        if len(p):ax.plot(p[:,0],p[:,1],p[:,2],color='#36a2eb')
    ax.set(xlabel='X (m)',ylabel='Y (m)',zlabel='Z (m)',title='Pose trajectory; gaps remain disconnected')
    ax=fig.add_subplot(122);coverage=summary.get('coverage',{});counts=coverage.get('plan',{}).get('counts',[])
    for i,row in enumerate(counts):
        for j,n in enumerate(row):ax.scatter(j*360/len(row),i,c='#42ba76' if n else '#888888',s=80)
    ax.set(xlabel='Relative azimuth (deg)',ylabel='Elevation ring',title='Angular cells only; not surface completeness')
    fig.tight_layout();fig.savefig(out/'trajectory_coverage.png',dpi=140)
    write_json(out/'missing_views.json',coverage.get('plan',{}).get('missing_views',[]))


class DurableWriter(threading.Thread):
    def __init__(self,recorder,acks):
        super().__init__(name='D455-writer',daemon=False);self.recorder=recorder;self.acks=acks
        self.jobs=Queue(maxsize=8);self.observation_drops=0
    def submit(self,job):
        try:self.jobs.put_nowait(job);return True
        except Full:return False
    def run(self):
        while True:
            job=self.jobs.get()
            try:
                if job is None:return
                start=time.monotonic()
                if job['type']=='save':result=self.recorder.save(job)
                elif job['type']=='finish':
                    report_path=self.recorder.finish(job['summary'])
                    result=dict(report_path=report_path,status=read_json(Path(report_path)/'live_scan_summary.json')['status'])
                elif job['type']=='review':
                    path=self.recorder.root/'capture_review.json';data=read_json(path) if path.is_file() else {}
                    data[job['phase']+'/'+job['name']]=dict(needs_review=True,reason='operator_flagged',timestamp_unix=time.time())
                    write_json(path,data);continue
                else:
                    phase=job['phase'];folder=self.recorder.root/'empty' if phase=='empty' else self.recorder.root/'object_observations'
                    folder.mkdir(parents=True,exist_ok=True)
                    import json
                    with (folder/'capture_observations.jsonl').open('a') as stream:stream.write(json.dumps(job['row'],allow_nan=False)+'\n')
                    continue
                self.acks.put(dict(type=job['type'],ok=True,result=result,job=job,write_ms=1000*(time.monotonic()-start)))
            except Exception as exc:self.acks.put(dict(type=job['type'] if job else 'stop',ok=False,error=str(exc),job=job))
            finally:self.jobs.task_done()


class Acquisition(threading.Thread):
    def __init__(self,camera,slot,rgb,events):
        super().__init__(name='D455-acquisition',daemon=False);self.camera=camera;self.slot=slot;self.rgb=rgb;self.events=events
        self.stop_event=threading.Event();self.intr=None;self.received=0;self.device_drops=0;self.times=deque(maxlen=60)
    def run(self):
        try:
            self.intr=self.camera.start();self.events.put(dict(type='connected',intrinsics=self.intr))
            previous=None
            while not self.stop_event.is_set():
                frame=self.camera.read();self.received+=1;now=time.monotonic();self.times.append(now)
                number=frame.get('frame_number')
                if number is not None and previous is not None and number>previous:self.device_drops+=max(0,number-previous-1)
                previous=number;self.rgb.put(frame);self.slot.put(frame)
        except Exception as exc:self.events.put(dict(type='disconnected',error=str(exc)))
        finally:self.camera.stop()
    @property
    def fps(self):return (len(self.times)-1)/max(1e-6,self.times[-1]-self.times[0]) if len(self.times)>1 else None


class ScanEngine(threading.Thread):
    """Owns online tracker, preview map and policies. No Qt widgets here."""
    def __init__(self,config,path,camera=None,replay=None):
        super().__init__(name='D455-processing',daemon=False);self.config=copy.deepcopy(config);self.path=Path(path)
        self.camera=camera;self.replay_path=replay;self.input=Latest();self.rgb=Latest();self.output=Latest();self.tracking_output=Latest();self.inspection=Latest()
        self.events=Queue(maxsize=256);self.commands=Queue(maxsize=32);self.acks=SimpleQueue();self.stop_event=threading.Event()
        self.acquisition=None;self.visualizer=None;self.writer=None;self.tracker=None;self.origin=None;self.world_id=uuid.uuid4().hex
        self.radius=config['workspace']['radius_m'];self.height=config['workspace']['height_m']
        capture=live_capture_options(config)
        self.options=dict(capture) if 'elevation_levels_deg' in capture else dict(PILOT_PLAN,**capture)
        self.policy=CapturePolicy(self.options)
        self.phase='preview';self.paused=False;self.manual=None;self.pending=False;self.capture_state='preview';self.capture_reason='Chọn tâm bàn trống trước khi thu';self.pending_finish=False;self.finishing=False
        self.preview_options=config.get('live_scan',{})
        self.next_visualization=0.;self.tracking_times=deque(maxlen=60);self.last_tracking_ms=None
        self.model=PreviewMap(max_points=int(self.preview_options.get('map_points',30000)));self.coverage=Coverage(self.height,self.options);self.saved_poses=[];self.seen_hashes=set()
        self.guidance=Guidance();self.rejected=Counter();self.processed=0;self.preview_skipped=0;self.last_sequence=0
        self.intr=None;self.current_pose=None;self.last_frame=None;self.last_packet=None;self.start_time=time.monotonic()
        self.replay=None;self.playing=False;self.index=-1;self.speed=1.;self.next_replay=0.
        self.cached_revision=-1;self.env=(np.empty((0,3),'f'),np.empty((0,3),'uint8'));self.phase_counts=Counter();self.thumbnail_index=0;self.reviewed_names=set()
    def command(self,action,**kwargs):
        try:self.commands.put_nowait(dict(action=action,**kwargs));return True
        except Full:return False
    def event(self,**kwargs):self.events.put(kwargs)
    def run(self):
        try:
            if self.replay_path:
                self.replay=ReplaySource(self.replay_path);self.intr=self.replay.intr
                self.radius=self.replay.volume['radius_m'];self.height=self.replay.volume['height_m']
                self.coverage=Coverage(self.height,self.options);self.world_id=self.replay.world_id
                self.event(type='replay_open',count=len(self.replay.records),intrinsics=self.intr)
                self.seek(0)
            else:
                self.visualizer=PreviewWorker(self.output,lambda packet:setattr(self,'last_packet',packet),int(self.preview_options.get('current_points',6000)));self.visualizer.start()
                self.acquisition=Acquisition(self.camera,self.input,self.rgb,self.events);self.acquisition.start()
            while not self.stop_event.is_set():
                self.drain_acks();self.handle_commands()
                if self.replay:
                    if self.playing and time.monotonic()>=self.next_replay:
                        if self.index+1<len(self.replay.records):self.replay_step(self.index+1);self.next_replay=time.monotonic()+self.replay_interval()/self.speed
                        else:self.playing=False;self.event(type='playback',playing=False)
                    if not self.playing and self.thumbnail_index<len(self.replay.records) and self.events.qsize()<100:
                        row=self.replay.records[self.thumbnail_index]
                        image=cv2.imread(str(self.replay.path/'color'/(row['stem']+'.png')))
                        if image is not None:self.event(type='replay_thumbnail',index=self.thumbnail_index,image=cv2.resize(image,(128,72)))
                        self.thumbnail_index+=1
                    time.sleep(.005);continue
                if self.acquisition and self.acquisition.intr is not None:self.intr=self.acquisition.intr
                seq,frame=self.input.get(self.last_sequence,.04)
                if frame is None:
                    if self.acquisition and not self.acquisition.is_alive():
                        self.model.track(None,self.world_id)
                        if self.last_packet:
                            packet=dict(self.last_packet,pose=None,reasons=['Camera đã ngắt; không tích lũy map']);self.output.put(packet)
                        break
                    continue
                self.preview_skipped+=max(0,seq-self.last_sequence-1);self.last_sequence=seq
                # A frame may arrive while get() waits after the startup check.
                # Acquisition publishes calibration before its first frame.
                self.intr=self.acquisition.intr
                if self.intr is None:raise ValueError('Camera supplied a frame before valid calibration')
                self.process_frame(frame)
        except Exception as exc:self.event(type='error',error=str(exc))
        finally:
            if self.acquisition:
                self.acquisition.stop_event.set();self.acquisition.join()
            if self.writer:
                # FIFO drain: accepted raw jobs are never replaced by preview traffic.
                self.writer.jobs.put(None);self.writer.join();self.drain_acks()
            if self.visualizer:
                self.visualizer.stop_event.set();self.visualizer.join()
            self.event(type='stopped')

    def stop(self,timeout=25.):
        self.stop_event.set()
        if self.acquisition:self.acquisition.stop_event.set()
        if self.is_alive():self.join(timeout)
        return not self.is_alive()

    def handle_commands(self):
        while True:
            try:cmd=self.commands.get_nowait()
            except Empty:break
            action=cmd['action']
            try:
                if action=='origin':
                    if self.writer or self.pending:raise ValueError('World frame locked; create a new session')
                    from transparent3d.calibration import table_frame
                    from transparent3d.tracking import BackgroundTracker
                    frame=cmd['frame']
                    self.radius=cmd['radius'];self.height=cmd['height']
                    self.config['workspace'].update(radius_m=self.radius,height_m=self.height)
                    pose_options=self.config.get('capture_pose',{})
                    if pose_options.get('backend','background')=='aruco_board':
                        from transparent3d.fiducial_pose import ArucoBoardPose
                        from transparent3d.config import ROOT
                        layout=Path(pose_options['layout'])
                        if not layout.is_absolute():layout=ROOT/layout
                        tracker=ArucoBoardPose(layout,self.intr,pose_options)
                        tracker.radius=self.radius;tracker.height=self.height
                        pose,report=tracker.initialize(frame['color'],cmd['pixel'])
                    elif pose_options.get('backend','background')=='background':
                        model=self.intr.get('distortion_model','brown_conrady')
                        pose,report=table_frame(frame['depth'],intrinsics_matrix(self.intr),self.intr['depth_scale'],cmd['pixel'],self.intr.get('coeffs'),distortion_model=model)
                        tracker=BackgroundTracker(intrinsics_matrix(self.intr),self.intr.get('coeffs',[0.]*5),self.intr['depth_scale'],self.radius,self.height,online_options=self.preview_options.get('tracking',{}),distortion_model=model)
                        tracker.initialise(frame['color'],frame['depth'],pose)
                    else:raise ValueError('capture_pose.backend phải là background hoặc aruco_board.')
                    self.tracker=tracker
                    normal=pose[:3,2];report['table_plane_camera']=dict(normal=normal.tolist(),d_m=float(-normal@pose[:3,3]))
                    self.origin=dict(color=frame['color'],depth=frame['depth'],T_cam_from_world=pose.tolist(),report=report)
                    self.model=PreviewMap(max_points=int(self.preview_options.get('map_points',30000)));self.coverage=Coverage(self.height,self.options);self.current_pose=pose
                    self.event(type='origin',pose=pose,report=report)
                elif action=='phase':
                    if self.replay:raise ValueError('Replay is read-only')
                    if self.tracker is None:raise ValueError('Chọn tâm bàn trống trước khi thu')
                    phase=cmd['phase']
                    if phase not in ('empty','object'):raise ValueError('Unknown scan phase')
                    if self.pending or self.pending_finish or self.finishing:raise ValueError('Đợi keyframe/report được ghi xong')
                    if self.phase_counts[phase]:raise ValueError('Dùng Tiếp tục để thu cùng pass; không tạo lại phase đã có dữ liệu')
                    if phase=='empty' and self.phase_counts['object']:raise ValueError('Nền phải thu trước vật trong cùng world frame')
                    if self.writer is None:
                        cfg=copy.deepcopy(self.config);cfg['capture']=self.options
                        self.writer=DurableWriter(SessionRecorder(self.path,self.intr,cfg,self.world_id,self.origin,self.radius,self.height),self.acks);self.writer.start()
                    if hasattr(self.tracker,'set_phase'):self.tracker.set_phase(phase)
                    self.phase=phase;self.paused=False;self.saved_poses=[];self.coverage=Coverage(self.height,self.options);self.policy.reset()
                    self.event(type='phase',phase=phase)
                elif action=='pause':
                    self.paused=True;self.playing=False
                    if hasattr(self.tracker,'set_learning_enabled'):self.tracker.set_learning_enabled(False)
                    self.event(type='paused')
                elif action=='resume':
                    self.paused=False;self.playing=bool(self.replay)
                    if hasattr(self.tracker,'set_learning_enabled'):self.tracker.set_learning_enabled(True)
                    self.event(type='resumed')
                elif action in ('manual','additional'):self.manual=action
                elif action=='reset_preview':self.model.clear_visualization();self.cached_revision=-1;self.event(type='preview_reset')
                elif action=='finish':
                    if not self.finishing:self.paused=True;self.pending_finish=True;self.finishing=True
                elif action=='seek' and self.replay:self.playing=False;self.seek(int(cmd['index']))
                elif action=='play' and self.replay:self.playing=True;self.next_replay=0.
                elif action=='stop_replay' and self.replay:self.playing=False;self.seek(0)
                elif action=='speed':self.speed=float(np.clip(cmd['value'],.1,8.))
                elif action=='review':
                    name=cmd['name'];phase=cmd.get('phase','object')
                    if self.writer and not self.writer.submit(dict(type='review',phase=phase,name=name)):
                        raise ValueError('Writer bận; đánh dấu chưa được nhận, thử lại sau')
                    self.reviewed_names.add((phase,name))
                    if self.coverage.flag(phase+'/'+name if not self.replay else name):
                        self.saved_poses=[p for key,p in self.coverage.accepted.items()]
                    key=name if self.replay else phase+'/'+name
                    self.model.clouds=deque((c for c in self.model.clouds if c['name']!=key),maxlen=self.model.clouds.maxlen);self.model.revision+=1
                    self.event(type='reviewed',name=name,phase=phase)
                elif action=='inspect':
                    source=ReplaySource(cmd['path']);names=[r['stem'] for r in source.records];frame,pose,q,world=source.read(names.index(cmd['name']))
                    packet=dict(self.last_packet) if self.last_packet else None
                    if packet is not None:
                        cov=copy.deepcopy(packet['coverage'])
                        if pose is not None:
                            _,az,el=self.coverage.locate(pose);cov.update(azimuth_deg=az,elevation_deg=el)
                        packet.update(frame=frame,pose=pose,pose_quality=q,coverage=cov,current_cloud=rgbd_cloud(frame['color'],frame.get('depth'),source.intr),roi=None,target=None)
                        self.inspection.put(packet)
                elif action=='poses':
                    if not self.replay:raise ValueError('Load revised poses in read-only replay only')
                    replacement=ReplaySource(self.replay.path,cmd['path'])
                    if [r['stem'] for r in replacement.records]!=[r['stem'] for r in self.replay.records]:raise ValueError('Pose revision frame IDs differ')
                    self.replay=replacement;self.seek(max(0,self.index))
            except Exception as exc:self.event(type='error',error=str(exc))
        if self.pending_finish and not self.pending:
            if self.writer:
                if self.writer.submit(dict(type='finish',summary=self.summary())):self.pending_finish=False;self.phase='preview'
            else:self.pending_finish=False;self.finishing=False;self.event(type='error',error='Chưa có keyframe được ghi; không tạo báo cáo phiên giả')

    def drain_acks(self):
        while not self.acks.empty():
            ack=self.acks.get();job=ack['job']
            if ack['type']=='save':self.pending=False
            if not ack['ok']:
                self.paused=True;self.finishing=False;self.pending_finish=False;self.event(type='error',error=ack['error']);continue
            if ack['type']=='save':
                result=ack['result'];name=job['phase']+'/'+result['record']['stem']
                self.phase_counts[job['phase']]+=1
                if self.phase==job['phase']:
                    self.saved_poses.append(job['pose']);self.coverage.commit(name,job['pose']);self.policy.saved(time.time())
                self.seen_hashes.add(job['hash']);self.model.commit(name,job['cloud'][0],job['cloud'][1],job['pose'],self.world_id)
                self.capture_state='saved';self.capture_reason='Đã lưu keyframe '+result['record']['stem']
                self.event(type='saved',**result,write_ms=ack['write_ms'])
            elif ack['type']=='finish':self.finishing=False;self.event(type='finished',**ack['result'])

    def process_frame(self,frame):
        self.last_frame=frame;pose=None;quality={};start=time.monotonic()
        if self.tracker is not None:
            try:pose,quality=self.tracker.track(frame['color'],frame['depth'])
            except (ValueError,cv2.error) as exc:
                quality=dict(getattr(exc,'metrics',{}),reason=str(exc),pose_verified_for_mapping=False);self.policy.reset()
        self.last_tracking_ms=1000*(time.monotonic()-start) if self.tracker is not None else None
        if self.tracker is not None:self.tracking_times.append(time.monotonic())
        if quality.get('loop_consistency_ok') is False or quality.get('pose_verified_for_mapping') is False:pose=None
        if pose is None:
            # No keyframe can be accepted without pose. Avoid a full-resolution
            # Laplacian/QC pass at camera rate while only displaying preview.
            good=False;metrics={'capture_ready':False,'quality_status':'unavailable_without_pose'}
            reasons=[quality.get('reason') or 'Mất tracking; quay lại góc nền vừa thấy'];roi=None
        else:
            good,metrics,reasons,roi=assess_frame(frame,pose,self.intr,quality,self.radius,self.height,self.options,phase=self.phase)
        if self.tracker is None and pose is None:
            reasons=['Chưa khởi tạo world pose; chọn tâm trên bàn trống']+[r for r in reasons if not r.startswith('Mất tracking')]
        self.current_pose=pose;self.model.track(pose,self.world_id);self.coverage.observe(pose,good)
        self.processed+=1
        self.capture_state='blocked' if not good else 'preview'
        self.capture_reason=reasons[0] if reasons else 'Pose và ảnh hợp lệ'
        manual=self.manual;self.manual=None
        if self.pending:
            self.capture_state='writing';self.capture_reason='Đang ghi ảnh trước; chưa nhận ảnh mới'
            if manual:self.event(type='capture_busy',reason=self.capture_reason)
        elif self.paused:self.capture_state='paused';self.capture_reason='Đang tạm dừng lưu'
        if manual and self.paused:reasons=['Đang tạm dừng lưu; bấm Tiếp tục trước khi chụp']+reasons
        if not self.paused and self.phase in ('empty','object') and not self.pending:
            ready,reason=self.policy.consider(frame['color'],pose,time.time(),self.saved_poses,self.height,roi,quality=metrics,coverage=self.coverage)
            if manual and good:
                ready=True;reason='Manual additional view' if manual=='additional' else 'Manual capture'
            if good and ready:
                digest=hashlib.sha256(frame['color'].tobytes()).hexdigest()
                if digest not in self.seen_hashes:
                    cell,az,el=self.coverage.locate(pose)
                    if self.phase_counts[self.phase]>=self.options.get('max_views',120):reasons=['Đã đạt giới hạn keyframe cấu hình'];self.paused=True
                    else:
                        cloud=rgbd_cloud(frame['color'],frame['depth'],self.intr,step=12,exclude=roi,max_points=3000)
                        job=dict(type='save',phase=self.phase,frame=frame,pose=pose.copy(),pose_quality=quality,
                            quality=metrics,roi=roi,cell=cell,azimuth=az,elevation=el,hash=digest,cloud=cloud,mode=manual or 'auto')
                        if self.writer.submit(job):
                            self.pending=True;self.capture_state='writing';self.capture_reason='Đã nhận ảnh; đang ghi nguyên bản'
                        else:
                            self.capture_state='blocked';self.capture_reason='Writer bận; chưa nhận ảnh';reasons=[self.capture_reason]
                else:
                    reasons=['Frame trùng; không tăng coverage'];self.capture_reason=reasons[0]
            elif not good or not ready:
                reason=reasons[0] if reasons else reason;self.rejected[reason]+=1
                if not reasons:reasons=[reason]
                self.capture_reason=reason
        self.tracking_output.put(dict(frame=frame,intrinsics=self.intr,pose=pose,pose_quality=quality,quality=metrics,roi=roi,
            radius=self.radius,height=self.height,coverage=self.coverage.snapshot(pose),reasons=list(reasons),
            capture_state=self.capture_state,capture_reason=self.capture_reason,phase=self.phase))
        if self.writer and self.phase in ('empty','object'):
            row=dict(**frame_metadata(frame,'tracked' if pose is not None else 'lost'),pose_quality={k:v for k,v in quality.items() if k!='inlier_pixels'},
                quality=metrics,reasons=list(reasons),paused=self.paused,keyframe_pending=self.pending,
                T_cam_from_world=pose.tolist() if pose is not None else None)
            if not self.writer.submit(dict(type='observation',phase=self.phase,row=row)):self.writer.observation_drops+=1
        self.publish(frame,pose,quality,metrics,reasons,roi,start)

    def publish(self,frame,pose,pose_quality,quality,reasons,roi,start):
        if self.visualizer is not None:
            now=time.monotonic()
            if now<self.next_visualization:return
            self.next_visualization=now+1/max(1.,float(self.preview_options.get('visualization_fps',8)))
            current=(np.empty((0,3),'f'),np.empty((0,3),'uint8'))
        else:
            try:current=rgbd_cloud(frame['color'],frame.get('depth'),self.intr,step=8,max_points=int(self.preview_options.get('current_points',6000)))
            except ValueError as exc:current=(np.empty((0,3),'f'),np.empty((0,3),'uint8'));reasons=[str(exc)]+reasons
            if self.model.revision!=self.cached_revision:self.env=self.model.cloud();self.cached_revision=self.model.revision
        coverage=self.coverage.snapshot(pose);guide,target=self.guidance.suggest(coverage,pose,reasons)
        trajectory=[(p.copy(),s) for p,s in self.model.trajectory]
        cams=[dict(name=c['name'],pose=c['pose'].copy()) for c in self.model.clouds]
        packet=dict(frame=frame,intrinsics=self.intr,pose=pose,pose_quality=pose_quality,quality=quality,reasons=reasons,
            capture_state=self.capture_state,capture_reason=self.capture_reason,roi=roi,current_cloud=current,environment=self.env,trajectory=trajectory,keyframes=cams,
            coverage=coverage,guidance=guide,target=target,phase=self.phase,paused=self.paused,
            radius=self.radius,height=self.height,processed=self.processed,preview_skipped=self.preview_skipped,
            acquisition_frames=self.acquisition.received if self.acquisition else self.index+1,
            acquisition_fps=self.acquisition.fps if self.acquisition else None,
            device_drops=self.acquisition.device_drops if self.acquisition else None,
            tracking_ms=self.last_tracking_ms,tracking_fps=(len(self.tracking_times)-1)/(self.tracking_times[-1]-self.tracking_times[0]) if len(self.tracking_times)>1 and self.tracking_times[-1]>self.tracking_times[0] else None,
            processing_ms=1000*(time.monotonic()-start),latency_ms=1000*max(0,time.time()-frame.get('host_timestamp_unix',time.time())) if not self.replay else None,
            elapsed_s=time.monotonic()-self.start_time,replay_index=self.index if self.replay else None,
            replay_count=len(self.replay.records) if self.replay else None,world_id=self.model.world_id,
            rejected=dict(self.rejected),saved_count=self.index+1 if self.replay else sum(self.phase_counts.values()),alignment=self.intr.get('depth_alignment','legacy_assumed_color'))
        if self.visualizer is not None:
            clouds=[dict(c,pose=c['pose'].copy()) for c in self.model.clouds]
            self.visualizer.input.put((packet,clouds,(id(self.model),self.model.revision),self.model.max_points))
        else:self.last_packet=packet;self.output.put(packet)

    def replay_step(self,index,publish=True):
        frame,pose,q,world=self.replay.read(index);self.index=index
        self.capture_state='replay';self.capture_reason='Replay chỉ đọc · không thu hoặc ghi ảnh mới'
        good,metrics,reasons,roi=assess_frame(frame,pose,self.intr,q,self.radius,self.height,self.options)
        if pose is not None and q.get('loop_consistency_ok') is False:pose=None
        if self.model.world_id is not None and self.model.world_id!=world:self.coverage=Coverage(self.height,self.options)
        self.model.track(pose,world)
        good=good and ('object',frame['stem']) not in self.reviewed_names
        if pose is not None:
            self.coverage.commit(frame['stem'],pose,good)
            try:points,colors=rgbd_cloud(frame['color'],frame.get('depth'),self.intr,step=12,exclude=roi,max_points=3000)
            except ValueError:points,colors=np.empty((0,3),'f'),np.empty((0,3),'uint8')
            self.model.commit(frame['stem'],points,colors,pose,world,good=good)
        self.rgb.put(frame);self.processed+=1
        if publish:self.publish(frame,pose,q,metrics,reasons,roi,time.monotonic())
    def seek(self,index):
        self.model=PreviewMap(max_points=int(self.preview_options.get('map_points',30000)));self.coverage=Coverage(self.height,self.options);self.cached_revision=-1
        index=max(0,min(index,len(self.replay.records)-1))
        for i in range(index+1):
            if self.stop_event.is_set():return
            self.replay_step(i,publish=i==index)
    def replay_interval(self):
        if self.index+1>=len(self.replay.records):return .2
        a=self.replay.records[self.index];b=self.replay.records[self.index+1]
        for key,scale in (('rgb_timestamp_ms',.001),('timestamp_ms',.001),('host_timestamp_unix',1.)):
            if key in a and key in b:
                interval=(float(b[key])-float(a[key]))*scale
                if np.isfinite(interval) and interval>0:return interval
        return .2
    def summary(self):
        return dict(source='saved_replay' if self.replay else 'D455_live',world_frame=self.world_id,
            frames_received=self.acquisition.received if self.acquisition else self.processed,processed=self.processed,
            preview_skipped=self.preview_skipped,device_drops=self.acquisition.device_drops if self.acquisition else None,
            observation_log_dropped=self.writer.observation_drops if self.writer else 0,
            saved=dict(self.phase_counts),rejected=dict(self.rejected),coverage=self.coverage.snapshot(self.current_pose),
            trajectory=[dict(center_m=p.tolist(),segment=s) for p,s in self.model.trajectory],
            operator_review_flags=[dict(phase=p,name=n) for p,n in sorted(self.reviewed_names)],scene_surface_accuracy_verified=False,validated_object_depth_available=False)
