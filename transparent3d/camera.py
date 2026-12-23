"""A small camera interface; RealSense supplies measurements, not glass geometry."""
import numpy as np
import time


class ColorControlLock:
    """Lock measured exposure/WB after warm-up; restore the previous controls."""
    def __init__(self,sensor,options):
        self.sensor=sensor;self.options=options;self.saved={}
        for name in ['enable_auto_exposure','exposure','gain','enable_auto_white_balance','white_balance']:
            option=getattr(options,name,None)
            if option is not None and sensor.supports(option) and not sensor.is_option_read_only(option):
                self.saved[name]=float(sensor.get_option(option))

    def warmup(self):
        for name in ['enable_auto_exposure','enable_auto_white_balance']:
            if name in self.saved:self.sensor.set_option(getattr(self.options,name),1.)

    def lock(self):
        report={}
        # RealSense RGB auto-exposure also controls gain; snapshot both before
        # disabling it. There is no assumed separate auto-gain SDK option.
        gain=float(self.sensor.get_option(self.options.gain)) if 'gain' in self.saved else None
        for automatic,value,key in [('enable_auto_exposure','exposure','color_exposure_sdk_value'),
                                     ('enable_auto_white_balance','white_balance','white_balance_kelvin')]:
            locked=automatic in self.saved and value in self.saved
            if locked:
                measured=float(self.sensor.get_option(getattr(self.options,value)))
                self.sensor.set_option(getattr(self.options,automatic),0.)
                self.sensor.set_option(getattr(self.options,value),measured);report[key]=measured
            report[value+'_locked']=locked
        report['gain_locked']=gain is not None and 'enable_auto_exposure' in self.saved
        if report['gain_locked']:
            self.sensor.set_option(self.options.gain,gain)
            report['color_gain_sdk_value']=gain
        report['exposure_unit']='native SDK control units; not assumed to be microseconds'
        return report

    def restore(self):
        for automatic,value in [('enable_auto_exposure','exposure'),('enable_auto_white_balance','white_balance')]:
            try:
                if value in self.saved:
                    if automatic in self.saved:self.sensor.set_option(getattr(self.options,automatic),0.)
                    self.sensor.set_option(getattr(self.options,value),self.saved[value])
                if value=='exposure' and 'gain' in self.saved:
                    self.sensor.set_option(self.options.gain,self.saved['gain'])
                if automatic in self.saved:self.sensor.set_option(getattr(self.options,automatic),self.saved[automatic])
            except RuntimeError:pass  # Device may already be disconnected.


def devices():
    import pyrealsense2 as rs
    result = []
    for device in rs.context().query_devices():
        result.append({key: device.get_info(field) if device.supports(field) else ''
                       for key, field in [('name', rs.camera_info.name), ('serial', rs.camera_info.serial_number),
                                          ('usb', rs.camera_info.usb_type_descriptor)]})
    return result


def select_stream_config(rs, pipeline, device, options):
    """Choose matching RGB/depth streams using the negotiated USB link."""
    requested = {key: int(options[key]) for key in ('width', 'height', 'fps')}
    automatic = options.get('auto_usb_profile', True)
    usb2 = dict(width=640, height=480, fps=15)
    usb2.update(options.get('usb2_profile', {}))
    usb2 = {key: int(usb2[key]) for key in requested}
    try:
        usb_major = int(device.get('usb', '').split('.')[0])
    except (ValueError, AttributeError):
        usb_major = None
    candidates = [('configured', requested)]
    if automatic:
        if usb_major in (1, 2):
            candidates = [('usb2', usb2)]
        elif usb2 != requested:
            candidates.append(('compatible_fallback', usb2))
    wrapper = rs.pipeline_wrapper(pipeline)
    for source, selected in candidates:
        config = rs.config(); config.enable_device(device['serial'])
        width, height, fps = (selected[key] for key in ('width', 'height', 'fps'))
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        if config.can_resolve(wrapper):
            return config, dict(source=source, requested=requested, selected=selected)
    attempted = ', '.join(f"{p['width']}×{p['height']} @ {p['fps']} fps" for _, p in candidates)
    raise RuntimeError(f"D455 USB {device.get('usb') or 'không rõ'} không hỗ trợ cặp RGB-D: {attempted}. "
                       'Kiểm tra dây/cổng USB hoặc cấu hình camera.')


class RealSenseCamera:
    background_streaming = True  # Adapters without this capability retain the synchronous API.
    def __init__(self, options):
        self.options = options; self.pipeline = None; self.intrinsics = None
        self.depth_filters=None
        self.color_controls=None;self.capture_controls={};self.depth_controls=None

    def start(self):
        import pyrealsense2 as rs
        choices = devices()
        if not choices:
            raise RuntimeError('Không thấy RealSense. Kiểm tra dây/cổng USB và quyền truy cập camera.')
        preferred = next((d for d in choices if '455' in d['name']), choices[0])
        pipeline = rs.pipeline()
        config, selection = select_stream_config(rs, pipeline, preferred, self.options)
        try:
            profile = pipeline.start(config)
            sensor = profile.get_device().first_depth_sensor()
            color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
            intrinsics = color_profile.get_intrinsics()
            self.intrinsics = dict(width=intrinsics.width, height=intrinsics.height,
                                   fx=intrinsics.fx, fy=intrinsics.fy, cx=intrinsics.ppx, cy=intrinsics.ppy,
                                   coeffs=list(intrinsics.coeffs), distortion_model=str(intrinsics.model).split('.')[-1],
                                   depth_scale=sensor.get_depth_scale(), fps=color_profile.fps(),
                                   depth_alignment='color', coordinate_units='meters',
                                   stream_selection=selection, **preferred)
            # Extrinsics are sensor calibration, distinct from world-camera pose.
            try:
                dp=profile.get_stream(rs.stream.depth).as_video_stream_profile()
                di=dp.get_intrinsics();ex=dp.get_extrinsics_to(color_profile)
                self.intrinsics['native_depth_intrinsics']=dict(width=di.width,height=di.height,fx=di.fx,fy=di.fy,
                    cx=di.ppx,cy=di.ppy,coeffs=list(di.coeffs),distortion_model=str(di.model))
                self.intrinsics['depth_to_color_extrinsics']=dict(rotation_column_major=list(ex.rotation),
                    translation_m=list(ex.translation),convention='p_color = R_depth_to_color @ p_depth + t_m')
            except (AttributeError,RuntimeError,TypeError) as exc:
                self.intrinsics['sensor_calibration_status']='unavailable: '+str(exc)
            self.align = rs.align(rs.stream.color); self.pipeline = pipeline
            if self.options.get('spatial_depth_filter',True):
                spatial=rs.spatial_filter()
                spatial.set_option(rs.option.filter_magnitude,2)
                spatial.set_option(rs.option.filter_smooth_alpha,.5)
                spatial.set_option(rs.option.filter_smooth_delta,20)
                spatial.set_option(rs.option.holes_fill,0)
                self.depth_filters=(rs.disparity_transform(True),spatial,rs.disparity_transform(False))
            if self.options.get('lock_color_controls',False):
                self.color_controls=ColorControlLock(profile.get_device().first_color_sensor(),rs.option)
                self.color_controls.warmup()
            for _ in range(int(self.options.get('warmup_frames',8))):pipeline.wait_for_frames(5000)
            if self.color_controls:
                self.capture_controls=self.color_controls.lock()
                for _ in range(8):pipeline.wait_for_frames(5000)
                self.intrinsics['capture_controls']=dict(self.capture_controls)
            if self.options.get('lock_depth_controls',False):
                from transparent3d.capture_table_pair import DepthControls
                self.depth_controls=DepthControls(sensor,rs.option)
                self.intrinsics['depth_capture_controls']=self.depth_controls.lock(self.options.get('emitter',1))
        except Exception:
            if self.pipeline is not None:self.stop()
            else:
                try:pipeline.stop()
                except RuntimeError:pass
            raise
        return self.intrinsics

    def read(self):
        if self.pipeline is None:
            raise RuntimeError('Camera chưa kết nối.')
        native=self.pipeline.wait_for_frames(1000)
        native_depth=native.get_depth_frame()
        frame = self.align.process(native)
        color, depth = frame.get_color_frame(), frame.get_depth_frame()
        if not color or not depth:
            raise RuntimeError('Chưa nhận đủ RGB và depth.')
        raw=np.asanyarray(depth.get_data()).copy()
        result={'color': np.asanyarray(color.get_data()).copy(),'depth':raw,
                'frame_number': int(color.get_frame_number()), 'timestamp_ms': float(color.get_timestamp())}
        timestamp_depth=native_depth if native_depth else depth
        result.update(rgb_timestamp_ms=float(color.get_timestamp()),depth_timestamp_ms=float(timestamp_depth.get_timestamp()),
            depth_frame_number=int(timestamp_depth.get_frame_number()),host_timestamp_unix=time.time(),host_monotonic_s=time.monotonic())
        for prefix,sensor_frame in (('rgb',color),('depth',timestamp_depth)):
            result[prefix+'_timestamp_domain']=(str(sensor_frame.get_frame_timestamp_domain())
                if hasattr(sensor_frame,'get_frame_timestamp_domain') else None)
        if native_depth:result['depth_native_raw']=np.asanyarray(native_depth.get_data()).copy()
        if self.capture_controls:result['capture_controls']=dict(self.capture_controls)
        if self.depth_filters:
            filtered=depth
            for operation in self.depth_filters:filtered=operation.process(filtered)
            clean=np.asanyarray(filtered.get_data()).copy();clean[raw==0]=0
            result.update(depth_filtered=clean,depth_filter_metadata={
                'method':'RealSense_disparity_spatial_depth','holes_filled':0,'temporal_reuse':False,
                'raw_depth_preserved':True})
        return result

    def stop(self):
        if self.depth_controls:self.depth_controls.restore();self.depth_controls=None
        if self.color_controls:self.color_controls.restore();self.color_controls=None
        self.capture_controls={}
        self.depth_filters=None
        if self.pipeline is not None:
            pipeline, self.pipeline = self.pipeline, None
            try: pipeline.stop()
            except RuntimeError: pass  # A USB disconnect may have already stopped streaming.
