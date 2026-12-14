import unittest
from types import SimpleNamespace
from transparent3d.camera import ColorControlLock


class CameraControlsTests(unittest.TestCase):
    def test_measured_controls_lock_and_restore_without_affecting_depth(self):
        names=['enable_auto_exposure','exposure','enable_auto_white_balance','white_balance']
        options=SimpleNamespace(**{n:n for n in names})
        class Sensor:
            values=dict(zip(names,[1.,10000.,1.,4500.]))
            def supports(self,opt):return opt in self.values
            def is_option_read_only(self,opt):return False
            def get_option(self,opt):return self.values[opt]
            def set_option(self,opt,value):self.values[opt]=value
        sensor=Sensor();original=dict(sensor.values);control=ColorControlLock(sensor,options)
        control.warmup();sensor.values.update(exposure=18000.,white_balance=4700.)
        report=control.lock()
        self.assertTrue(report['exposure_locked']);self.assertEqual(report['color_exposure_sdk_value'],18000.)
        self.assertEqual(sensor.values['enable_auto_exposure'],0.)
        self.assertEqual(sensor.values['white_balance'],4700.)
        control.restore();self.assertEqual(sensor.values,original)
