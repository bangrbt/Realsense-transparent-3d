"""Two D455 passes in one camera connection and one markerless world frame."""
import argparse
from pathlib import Path
import time
import uuid
import json
import cv2
import numpy as np

from transparent3d.camera import RealSenseCamera
from transparent3d.calibration import table_frame
from transparent3d.tracking import BackgroundTracker
from transparent3d.geometry import workspace_roi
from transparent3d.scene import write_json,write_image,intrinsics_matrix


class DepthControls:
    def __init__(self,sensor,options):
        self.sensor,self.options=sensor,options
        self.saved={}
        for key in ('enable_auto_exposure','exposure','gain','emitter_enabled','laser_power'):
            opt=getattr(options,key,None)
            if opt is not None and sensor.supports(opt) and not sensor.is_option_read_only(opt):
                self.saved[key]=float(sensor.get_option(opt))

    def lock(self,emitter):
        if 'emitter_enabled' not in self.saved:raise ValueError('Emitter control unavailable')
        if 'enable_auto_exposure' in self.saved:
            self.sensor.set_option(self.options.enable_auto_exposure,0.)
        for name in ('exposure','gain','laser_power'):
            if name in self.saved:self.sensor.set_option(getattr(self.options,name),self.saved[name])
        self.sensor.set_option(self.options.emitter_enabled,float(emitter))
        return dict(self.saved,enable_auto_exposure=0. if 'enable_auto_exposure' in self.saved else None,
                    emitter_enabled=float(emitter),hardware_verification='SDK readback',
                    emitter_readback=float(self.sensor.get_option(self.options.emitter_enabled)))

    def restore(self):
        for name in ('exposure','gain','emitter_enabled','laser_power','enable_auto_exposure'):
            if name in self.saved:
                try:self.sensor.set_option(getattr(self.options,name),self.saved[name])
                except RuntimeError:pass


def wait_space(camera,message,observe=None):
    while True:
        frame=camera.read()
        if observe:observe(frame)
        preview=frame['color'].copy()
        cv2.putText(preview,message,(20,40),0,.7,(0,220,255),2)
        cv2.imshow('D455 table pair',preview)
        key=cv2.waitKey(1)&255
        if key in (27,ord('q')):raise InterruptedError('Capture cancelled')
        if key==32:return frame


def capture(out,object_id,origin,empty_seconds=30.,object_seconds=60.,interval=1.,
            radius=.12,height=.25,emitter=1,config_path=None,scene_id=None,background_id=None,lighting_id=None):
    if min(empty_seconds,object_seconds,interval,radius,height)<=0:raise ValueError('Positive capture settings required')
    if not object_id.strip():raise ValueError('Declare physical object identity')
    from transparent3d.config import load_config
    from transparent3d.capture_metadata import manifest,frame_metadata,save_native_depth
    from transparent3d.acquisition import CapturePolicy,frame_quality
    cfg=load_config(config_path);scene_id=scene_id or object_id+'_scene01'
    background_id=background_id or 'unknown';lighting_id=lighting_id or 'unknown'
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    camera=RealSenseCamera(dict(cfg['camera'],warmup_frames=240,lock_color_controls=True,spatial_depth_filter=False))
    depth_controls=None;session_id=uuid.uuid4().hex
    try:
        intr=camera.start()
        locked=intr.get('capture_controls',{})
        if not all(locked.get(k) for k in ('exposure_locked','white_balance_locked','gain_locked')):
            raise ValueError('Cannot lock color AE/AWB/gain')
        import pyrealsense2 as rs
        sensor=camera.pipeline.get_active_profile().get_device().first_depth_sensor()
        depth_controls=DepthControls(sensor,rs.option)
        intr['depth_capture_controls']=depth_controls.lock(emitter)
        frame=wait_space(camera,'Clear table. SPACE initializes table origin and starts empty pass.')
        pose,report=table_frame(frame['depth'],intrinsics_matrix(intr),intr['depth_scale'],origin,intr.get('coeffs'))
        normal=pose[:3,2]
        report['table_plane_camera']=dict(normal=normal.tolist(),d_m=float(-normal@pose[:3,3]),equation='n.T @ X_camera + d_m = 0')
        tracker=BackgroundTracker(intrinsics_matrix(intr),intr.get('coeffs',[0.]*5),intr['depth_scale'],radius,height)
        tracker.initialise(frame['color'],frame['depth'],pose)
        write_json(out/'pair.json',dict(object_id=object_id,world_frame=session_id,controls=intr.get('capture_controls'),
                    depth_controls=intr['depth_capture_controls'],source='D455_self_capture',
                    original_depth_preserved=True,hardware_run=True))
        initial_frame=frame;initial_pose=pose.copy()
        def observe_wait(frame):
            try:tracker.track(frame['color'],frame['depth'])
            except ValueError:pass  # Next saved frame still requires a newly validated pose.
        for phase,duration in (('empty',empty_seconds),('object',object_seconds)):
            folder=out/phase;folder.mkdir()
            write_json(folder/'intrinsics.json',intr)
            write_json(folder/'workspace.json',dict(radius_m=radius,height_m=height))
            metadata=manifest(object_id,scene_id,session_id,background_id,lighting_id,cfg,phase)
            metadata['world_frame']=session_id
            write_json(folder/'capture_manifest.json',metadata)
            write_image(folder/'initialization/empty_table_color.png',initial_frame['color'])
            write_image(folder/'initialization/empty_table_depth.png',initial_frame['depth'])
            write_json(folder/'initialization/frame.json',dict(T_cam_from_world=initial_pose.tolist(),report=report,**frame_metadata(initial_frame)))
            if phase=='object':
                wait_space(camera,'Keep camera on textured table while placing target. SPACE starts object pass.',observe_wait)
            records=[];start=time.monotonic();last=-interval;policy=CapturePolicy(dict(cfg.get('capture',{}),interval_s=interval))
            observations=0
            while time.monotonic()-start<duration:
                frame=camera.read();now=time.monotonic()
                try:
                    pose,quality=tracker.track(frame['color'],frame['depth'])
                    valid=quality.get('loop_consistency_ok') is not False
                except ValueError as exc:
                    valid=False;quality=dict(reason=str(exc))
                observations+=1
                with (folder/'capture_observations.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(**frame_metadata(frame,'tracked' if valid else 'lost'),pose_quality=quality))+'\n')
                preview=frame['color'].copy()
                cv2.putText(preview,f'{phase}: {len(records)} saved / tracking {valid}',(20,35),0,.7,(0,220,255),2)
                cv2.imshow('D455 table pair',preview)
                if cv2.waitKey(1)&255 in (27,ord('q')):raise InterruptedError('Capture cancelled; saved frames preserved')
                if not valid:
                    policy.reset();continue
                roi=workspace_roi(frame['color'].shape[:2],pose,intrinsics_matrix(intr),radius,height)
                accepted,reason=policy.consider(frame['color'],pose,now,[np.asarray(r['T_cam_from_world']) for r in records],height,roi)
                if not accepted:continue
                name=f'{len(records):06d}'
                write_image(folder/'color'/(name+'.png'),frame['color'])
                write_image(folder/'depth_raw'/(name+'.png'),frame['depth'])
                save_native_depth(folder,name,frame)
                write_image(folder/'roi'/(name+'.png'),roi)
                records.append(dict(stem=name,sequence_index=len(records),pose_valid=True,
                    pose_source='rgbd_background_estimated',pose_frame_id=session_id,T_cam_from_world=pose.tolist(),
                    pose_quality=quality,capture_image_quality=frame_quality(frame['color'],roi),**frame_metadata(frame)))
                write_json(folder/'frames.json',records);last=now;policy.saved(now)
                write_json(folder/'keyframes.json',dict(raw_frames_observed=observations,keyframes=[r['stem'] for r in records]))
            if len(records)<3:raise ValueError('Too few tracked views; capture is incomplete')
    finally:
        if depth_controls:depth_controls.restore()
        camera.stop();cv2.destroyAllWindows()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--object-id',required=True)
    p.add_argument('--origin',nargs=2,type=int,required=True,metavar=('U','V'))
    p.add_argument('--empty-seconds',type=float,default=30);p.add_argument('--object-seconds',type=float,default=60)
    p.add_argument('--interval',type=float,default=1);p.add_argument('--radius',type=float,default=.12)
    p.add_argument('--height',type=float,default=.25);p.add_argument('--emitter',type=int,choices=[0,1],default=1)
    p.add_argument('--config',dest='config_path',type=Path)
    p.add_argument('--scene-id');p.add_argument('--background-id');p.add_argument('--lighting-id')
    capture(**vars(p.parse_args()))
