import unittest
from types import SimpleNamespace
import numpy as np
from transparent3d.quality import reconstruction_quality, geometry_view_split
from transparent3d.geometry import orbit_pose


class ReconstructionQualityTests(unittest.TestCase):
    def test_high_iou_does_not_hide_missing_camera_coverage(self):
        views={'train':{'iou':.99,'split':'train'},'test':{'iou':.98,'split':'held_out_view'}}
        for capture in [{'azimuth_coverage_adequate':False,'multiple_elevations':True},
                        {'azimuth_coverage_adequate':True,'multiple_elevations':False}]:
            result=reconstruction_quality(views,False,False,capture_information=capture)
            self.assertEqual(result['status'],'needs_review');self.assertTrue(result['reasons'])
        result=reconstruction_quality(views,False,False,
            capture_information={'azimuth_coverage_adequate':True,'multiple_elevations':True})
        self.assertEqual(result['status'],'silhouette_checks_passed')
        self.assertFalse(result['metric_accuracy_verified'])

    def test_heldout_capture_ids_do_not_change_when_poses_or_validity_change(self):
        views=[SimpleNamespace(sequence_index=i,pose=orbit_pose(i*.3)) for i in range(20)]
        def test_ids(items):return [items[i].sequence_index for i in geometry_view_split(items,5)[1]]
        self.assertEqual(test_ids(views),[4,9,14,19])
        views.pop(2)
        views[8].pose=views[7].pose.copy()  # pose-dependent duplicate filtering changes
        self.assertEqual(test_ids(views),[4,9,14,19])

    def test_good_training_fit_does_not_hide_failed_unseen_views(self):
        views = {str(i): {'iou': .99, 'split': 'train'} for i in range(10)}
        views['test'] = {'iou': .2, 'split': 'held_out_view'}
        result = reconstruction_quality(views, False, True)
        self.assertEqual(result['status'], 'needs_review')
        self.assertIn('test', result['low_iou_views'])
        self.assertFalse(result['metric_accuracy_verified'])
        views['test']['iou'] = .95
        self.assertEqual(reconstruction_quality(views, False, True)['status'], 'silhouette_checks_passed')
        self.assertEqual(reconstruction_quality(views, True, True)['status'], 'needs_review')
        self.assertEqual(reconstruction_quality(views,False,True,True,True)['status'],'needs_review')
        self.assertEqual(reconstruction_quality(views,False,True,True,False,[-10,205])['status'],'needs_review')
