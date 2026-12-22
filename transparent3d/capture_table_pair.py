"""Two D455 passes in one camera connection and one markerless world frame."""
import argparse
from pathlib import Path
import time
import uuid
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


def wait_space(camera,message):
    while True:
        frame=camera.read()
        preview=frame['color'].copy()
        cv2.putText(preview,message,(20,40),0,.7,(0,220,255),2)
        cv2.imshow('D455 table pair',preview)
        key=cv2.waitKey(1)&255
        if key in (27,ord('q')):raise InterruptedError('Capture cancelled')
        if key==32:return frame


def capture(out,object_id,origin,empty_seconds=30.,object_seconds=60.,interval=1.,
            radius=.12,height=.25,emitter=1):
    if min(empty_seconds,object_seconds,interval,radius,height)<=0:raise ValueError('Positive capture settings required')
    if not object_id.strip():raise ValueError('Declare physical object identity')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    camera=RealSenseCamera(dict(width=1280,height=720,fps=30,auto_usb_profile=True,
        usb2_profile=dict(width=640,height=480,fps=15),warmup_frames=240,
        lock_color_controls=True,spatial_depth_filter=False))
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
        tracker=BackgroundTracker(intrinsics_matrix(intr),intr.get('coeffs',[0.]*5),intr['depth_scale'],radius,height)
        tracker.initialise(frame['color'],frame['depth'],pose)
        write_json(out/'pair.json',dict(object_id=object_id,world_frame=session_id,controls=intr.get('capture_controls'),
                    depth_controls=intr['depth_capture_controls'],source='D455_self_capture',
                    original_depth_preserved=True,hardware_run=True))
        for phase,duration in (('empty',empty_seconds),('object',object_seconds)):
            folder=out/phase;folder.mkdir()
            write_json(folder/'intrinsics.json',intr)
            write_json(folder/'workspace.json',dict(radius_m=radius,height_m=height))
            write_json(folder/'capture_manifest.json',dict(object_id=object_id,phase=phase,world_frame=session_id))
            if phase=='object':
                wait_space(camera,'Place only the target at the origin. SPACE starts object pass.')
            records=[];start=time.monotonic();last=-interval
            while time.monotonic()-start<duration:
                frame=camera.read();now=time.monotonic()
                try:
                    pose,quality=tracker.track(frame['color'],frame['depth'])
                    valid=quality.get('loop_consistency_ok') is not False
                except ValueError as exc:
                    valid=False;quality=dict(reason=str(exc))
                preview=frame['color'].copy()
                cv2.putText(preview,f'{phase}: {len(records)} saved / tracking {valid}',(20,35),0,.7,(0,220,255),2)
                cv2.imshow('D455 table pair',preview)
                if cv2.waitKey(1)&255 in (27,ord('q')):raise InterruptedError('Capture cancelled; saved frames preserved')
                if not valid or now-last<interval:continue
                roi=workspace_roi(frame['color'].shape[:2],pose,intrinsics_matrix(intr),radius,height)
                name=f'{len(records):06d}'
                write_image(folder/'color'/(name+'.png'),frame['color'])
                write_image(folder/'depth_raw'/(name+'.png'),frame['depth'])
                write_image(folder/'roi'/(name+'.png'),roi)
                records.append(dict(stem=name,sequence_index=len(records),pose_valid=True,
                    pose_source='rgbd_background_estimated',pose_frame_id=session_id,T_cam_from_world=pose.tolist(),
                    pose_quality=quality,timestamp_ms=frame['timestamp_ms'],frame_number=frame['frame_number']))
                write_json(folder/'frames.json',records);last=now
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
    capture(**vars(p.parse_args()))
