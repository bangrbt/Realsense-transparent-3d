"""A small camera interface; RealSense supplies measurements, not glass geometry."""
import numpy as np


def devices():
    import pyrealsense2 as rs
    result = []
    for device in rs.context().query_devices():
        result.append({key: device.get_info(field) if device.supports(field) else ''
                       for key, field in [('name', rs.camera_info.name), ('serial', rs.camera_info.serial_number),
                                          ('usb', rs.camera_info.usb_type_descriptor)]})
    return result


class RealSenseCamera:
    def __init__(self, options):
        self.options = options; self.pipeline = None; self.intrinsics = None
        self.depth_filters=None

    def start(self):
        import pyrealsense2 as rs
        choices = devices()
        if not choices:
            raise RuntimeError('Không thấy RealSense. Kiểm tra USB 3 và quyền truy cập camera.')
        preferred = next((d for d in choices if '455' in d['name']), choices[0])
        pipeline = rs.pipeline(); config = rs.config(); config.enable_device(preferred['serial'])
        width, height, fps = self.options['width'], self.options['height'], self.options['fps']
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        try:
            profile = pipeline.start(config)
            sensor = profile.get_device().first_depth_sensor()
            intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            self.intrinsics = dict(width=intrinsics.width, height=intrinsics.height,
                                   fx=intrinsics.fx, fy=intrinsics.fy, cx=intrinsics.ppx, cy=intrinsics.ppy,
                                   coeffs=list(intrinsics.coeffs), distortion_model=str(intrinsics.model).split('.')[-1],
                                   depth_scale=sensor.get_depth_scale(), **preferred)
            self.align = rs.align(rs.stream.color); self.pipeline = pipeline
            if self.options.get('spatial_depth_filter',True):
                spatial=rs.spatial_filter()
                spatial.set_option(rs.option.filter_magnitude,2)
                spatial.set_option(rs.option.filter_smooth_alpha,.5)
                spatial.set_option(rs.option.filter_smooth_delta,20)
                spatial.set_option(rs.option.holes_fill,0)
                self.depth_filters=(rs.disparity_transform(True),spatial,rs.disparity_transform(False))
            for _ in range(8): pipeline.wait_for_frames(5000)
        except Exception:
            try: pipeline.stop()
            except RuntimeError: pass
            raise
        return self.intrinsics

    def read(self):
        if self.pipeline is None:
            raise RuntimeError('Camera chưa kết nối.')
        frame = self.align.process(self.pipeline.wait_for_frames(1000))
        color, depth = frame.get_color_frame(), frame.get_depth_frame()
        if not color or not depth:
            raise RuntimeError('Chưa nhận đủ RGB và depth.')
        raw=np.asanyarray(depth.get_data()).copy()
        result={'color': np.asanyarray(color.get_data()).copy(),'depth':raw,
                'frame_number': int(color.get_frame_number()), 'timestamp_ms': float(color.get_timestamp())}
        if self.depth_filters:
            filtered=depth
            for operation in self.depth_filters:filtered=operation.process(filtered)
            clean=np.asanyarray(filtered.get_data()).copy();clean[raw==0]=0
            result.update(depth_filtered=clean,depth_filter_metadata={
                'method':'RealSense_disparity_spatial_depth','holes_filled':0,'temporal_reuse':False,
                'raw_depth_preserved':True})
        return result

    def stop(self):
        self.depth_filters=None
        if self.pipeline is not None:
            pipeline, self.pipeline = self.pipeline, None
            try: pipeline.stop()
            except RuntimeError: pass  # A USB disconnect may have already stopped streaming.
