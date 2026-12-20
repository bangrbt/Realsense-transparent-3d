import unittest
import numpy as np
from scripts.test_keypose_bottle import metadata_roi,rgb_only_features,scores
from scripts.test_cleargrasp_cup import table_pose,TABLE,TARGET


class SingleObjectEvaluationTests(unittest.TestCase):
    def test_metadata_roi_ignores_other_projected_targets(self):
        target='kp_target { keypoints { u: 50 v: 40 } keypoints { u: 50 v: 80 } }'
        expected=metadata_roi(target,(200,300))
        other=' proj_targets { keypoints { u: 250 v: 180 } keypoints { u: 260 v: 190 } }'
        self.assertEqual(metadata_roi(target+other,(200,300)),expected)
        with self.assertRaises(ValueError):metadata_roi('kp_target {}',(200,300))

    def test_missing_geometry_is_channel_dropout_and_empty_predictions_fail(self):
        image=np.full((64,96,3),120,np.uint8);features=rgb_only_features(image)
        self.assertEqual(features.shape,(7,64,96));self.assertTrue(np.isfinite(features).all())
        self.assertFalse(features[4:].any())
        truth=np.zeros((64,96),np.uint8);truth[20:40,30:50]=255
        failed=scores(np.zeros_like(truth),truth)
        self.assertEqual(failed['iou'],0);self.assertEqual(failed['recall'],0)
        self.assertEqual(failed['false_negative_pixels'],400)
        self.assertEqual(scores(truth,truth)['iou'],1.)
        with self.assertRaises(ValueError):scores(truth,np.zeros_like(truth))

    def test_table_plane_never_uses_depth_inside_the_test_object_roi(self):
        K=np.array([[921.,0,642.],[0,921.,359.],[0,0,1.]])
        yy,xx=np.indices((720,1280));normal=np.array([0.,-.6,-.8]);d=.8
        denom=normal[0]*(xx-K[0,2])/K[0,0]+normal[1]*(yy-K[1,2])/K[1,1]+normal[2]
        depth=(-d/denom).astype(np.float32)
        pose,plane=table_pose(depth,K)
        np.testing.assert_allclose(plane['normal_camera'],normal,atol=1e-5)
        self.assertAlmostEqual(plane['camera_height_m'],d,places=5)
        x0,y0,x1,y1=TARGET;depth[y0:y1,x0:x1]=0
        other,other_plane=table_pose(depth,K)
        np.testing.assert_array_equal(other,pose)


if __name__=='__main__':unittest.main()
