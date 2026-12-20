"""USB negotiation must choose a supported RGB-D pair and retain calibration."""
import copy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from transparent3d.camera import RealSenseCamera, select_stream_config
from transparent3d.config import load_config


HIGH = (1280, 720, 30)
LOW = (640, 480, 15)


class FakeSDK:
    stream = SimpleNamespace(color='color', depth='depth')
    format = SimpleNamespace(bgr8='bgr8', z16='z16')

    def __init__(self, supported):
        self.supported = supported
        self.configs = []
        self.pipeline_wrapper = lambda pipeline: pipeline

    def config(self):
        sdk = self

        class Config:
            def __init__(self): self.streams = []
            def enable_device(self, serial): self.serial = serial
            def enable_stream(self, stream, width, height, fmt, fps):
                self.streams.append((stream, width, height, fmt, fps))
            def can_resolve(self, wrapper):
                return all((w, h, fps) in sdk.supported for _, w, h, _, fps in self.streams)

        config = Config(); self.configs.append(config)
        return config


class CameraProfilesTests(unittest.TestCase):
    def setUp(self):
        self.options = load_config()['camera']

    def select(self, usb, supported=(HIGH, LOW), options=None):
        sdk = FakeSDK(supported)
        config, report = select_stream_config(sdk, object(),
            dict(serial='our-d455', usb=usb), options if options is not None else self.options)
        return config, report, sdk

    def test_negotiated_link_selects_matching_color_and_depth(self):
        for usb, expected, source in [('2.1', LOW, 'usb2'), ('3.0', HIGH, 'configured'),
                                      ('3.2', HIGH, 'configured')]:
            with self.subTest(usb=usb):
                config, report, _ = self.select(usb)
                w, h, fps = expected
                self.assertEqual(config.streams, [('color', w, h, 'bgr8', fps),
                                                  ('depth', w, h, 'z16', fps)])
                self.assertEqual(config.serial, 'our-d455')
                self.assertEqual(report['source'], source)

    def test_reconnecting_with_a_faster_cable_reselects_high_without_mutating_options(self):
        original = copy.deepcopy(self.options)
        self.select('2.1')
        _, report, _ = self.select('3.2')
        self.assertEqual(report['selected'], dict(width=1280, height=720, fps=30))
        self.assertEqual(self.options, original)

    def test_unknown_link_and_unsupported_high_profile_use_sdk_resolution(self):
        for usb in ('', 'unknown', '3.2'):
            with self.subTest(usb=usb):
                _, report, sdk = self.select(usb, supported=(LOW,))
                self.assertEqual(report['source'], 'compatible_fallback')
                self.assertEqual(report['selected'], dict(width=640, height=480, fps=15))
                self.assertEqual(len(sdk.configs), 2)
        _, report, _ = self.select('')
        self.assertEqual(report['source'], 'configured')

    def test_explicit_configuration_can_disable_automatic_selection(self):
        self.options['auto_usb_profile'] = False
        _, report, _ = self.select('2.1')
        self.assertEqual(report['source'], 'configured')
        with self.assertRaisesRegex(RuntimeError, '1280×720 @ 30 fps'):
            self.select('2.1', supported=(LOW,))

    def test_usb2_profile_is_configurable(self):
        self.options['usb2_profile'] = dict(width=640, height=480, fps=30)
        _, report, _ = self.select('2.1', supported=((640, 480, 30),))
        self.assertEqual(report['selected']['fps'], 30)

    def test_unsupported_pair_has_actionable_error(self):
        with self.assertRaisesRegex(RuntimeError, 'USB 2.1.*640×480 @ 15 fps'):
            self.select('2.1', supported=())

    def test_start_uses_native_calibration_and_saves_actual_mode(self):
        sdk = FakeSDK((LOW,))
        native = SimpleNamespace(width=640, height=480, fx=381.5, fy=382.5,
                                 ppx=319.2, ppy=240.3, coeffs=[0.] * 5, model='distortion.none')
        color = Mock()
        color.get_intrinsics.return_value = native
        color.fps.return_value = 15
        profile = Mock()
        profile.get_stream.return_value.as_video_stream_profile.return_value = color
        profile.get_device.return_value.first_depth_sensor.return_value.get_depth_scale.return_value = .001
        pipeline = Mock(); pipeline.start.return_value = profile
        sdk.pipeline = Mock(return_value=pipeline)
        sdk.align = Mock()
        options = dict(self.options, spatial_depth_filter=False, lock_color_controls=False, warmup_frames=0)
        camera = RealSenseCamera(options)
        device = dict(name='RealSense D455', serial='our-d455', usb='2.1')
        with patch.dict(sys.modules, pyrealsense2=sdk), patch('transparent3d.camera.devices', return_value=[device]):
            intrinsics = camera.start()
        self.assertEqual((intrinsics['width'], intrinsics['height'], intrinsics['fps']), LOW)
        self.assertEqual((intrinsics['fx'], intrinsics['fy'], intrinsics['cx'], intrinsics['cy']),
                         (381.5, 382.5, 319.2, 240.3))
        self.assertEqual(intrinsics['stream_selection']['requested']['width'], 1280)
        self.assertEqual(intrinsics['stream_selection']['source'], 'usb2')
        pipeline.start.assert_called_once_with(sdk.configs[0])
        camera.stop(); pipeline.stop.assert_called_once()


if __name__ == '__main__':
    unittest.main()
