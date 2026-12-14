import unittest
import numpy as np
from transparent3d.geometry import orbit_pose
from transparent3d.quality import capture_plan,capture_quality
from transparent3d.acquisition import CapturePolicy,frame_quality


def camera(azimuth,elevation,height=.2):
    angle=np.radians(elevation)
    return orbit_pose(np.radians(azimuth),.65*np.cos(angle),height/2+.65*np.sin(angle),height/2)


class CapturePlanTests(unittest.TestCase):
    def test_auto_capture_waits_for_a_stationary_dwell(self):
        image=np.repeat((np.uint8(np.indices((80,100)).sum(0)%2)*255)[:,:,None],3,2)
        policy=CapturePolicy({'stationary_dwell_s':.25,'interval_s':0});pose=camera(0,20)
        self.assertFalse(policy.consider(image,pose,0,[],.2)[0])
        self.assertFalse(policy.consider(image,pose,.1,[],.2)[0])
        self.assertTrue(policy.consider(image,pose,.26,[],.2)[0])
        policy.saved(.26)
        self.assertFalse(policy.consider(image,pose,.3,[],.2)[0])
        self.assertTrue(policy.consider(image,pose,.56,[],.2)[0])
    def test_many_duplicate_images_do_not_fake_spherical_coverage(self):
        repeated=[camera(0,20)]*100
        report=capture_plan(repeated,.2)
        self.assertEqual(report['covered_cells'],1);self.assertFalse(report['complete'])
        full=[camera(a,e) for e in [20,40,60] for a in range(0,360,15)]
        report=capture_plan(full,.2)
        self.assertEqual(report['ring_covered_cells'],[24,24,24]);self.assertTrue(report['complete'])
        self.assertIsNone(report['suggested_next_view']);self.assertFalse(report['accuracy_probability'])

    def test_half_orbit_is_reported_as_missing_even_with_three_heights(self):
        poses=[camera(a,e) for e in [20,40,60] for a in range(0,180,15)]
        report=capture_quality(poses,.2)
        self.assertFalse(report['azimuth_coverage_adequate'])
        self.assertLess(report['capture_plan']['covered_cells'],72)
        self.assertGreater(report['max_azimuth_gap_deg'],170)

    def test_roi_blur_cannot_be_hidden_by_sharp_background(self):
        board=np.uint8(np.indices((120,160)).sum(0)%2)*255
        image=np.repeat(board[:,:,None],3,2);image[20:100,30:130]=100
        roi=np.zeros(board.shape,np.uint8);roi[30:90,40:120]=255
        quality=frame_quality(image,roi)
        self.assertGreater(quality['global_laplacian_variance'],20)
        self.assertEqual(quality['roi_laplacian_variance'],0)
        policy=CapturePolicy({'min_sharpness':20})
        pose=camera(30,20);saved=[camera(0,20)]
        policy.consider(image,pose,0,saved,.2,roi)
        self.assertFalse(policy.consider(image,pose,1,saved,.2,roi)[0])
        self.assertTrue(policy.consider(image,pose,2,saved,.2)[0])
        empty=np.zeros_like(roi)
        self.assertFalse(policy.consider(image,pose,3,saved,.2,empty)[0])

    def test_auto_capture_prefers_new_angular_cells(self):
        image=np.repeat((np.uint8(np.indices((80,100)).sum(0)%2)*255)[:,:,None],3,2)
        policy=CapturePolicy({'prefer_coverage_cells':True,'min_angle_deg':0,'interval_s':0})
        saved=[camera(0,20)];near=camera(3,20)
        policy.consider(image,near,0,saved,.2)
        self.assertFalse(policy.consider(image,near,1,saved,.2)[0])
        new=camera(15,20);policy.consider(image,new,2,saved,.2)
        self.assertTrue(policy.consider(image,new,3,saved,.2)[0])
