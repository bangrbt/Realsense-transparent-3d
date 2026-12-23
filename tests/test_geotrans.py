"""Independent geometry, sensor preservation, leakage and rollback contracts."""
import copy
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import cv2
import numpy as np

from transparent3d.config import load_config, FitConfig
from transparent3d.geometry import orbit_pose
from transparent3d.geotrans import GeoTransOptions, refine_probability
from transparent3d.geotrans_calibration import fit_temperature, calibration_metrics, load_temperature
from transparent3d.geotrans_geometry import (validated_observation, soft_carve, lovo_feedback,
                                           camera_pixels, camera_rays)
from transparent3d.scene import read_json, write_json, load_scene
from transparent3d.annotations import AnnotationSession, predict_session
from transparent3d.geotrans_cli import export_session, protected_files
from transparent3d.segmentation import resolve_mask_checkpoint
from tests.test_annotations import annotation_fixture
from tests.test_foundation_segmentation import FakeFoundation


def sphere_observations(count=8):
    K = np.array([[130., 0, 40.], [0, 130., 32.], [0, 0, 1.]])
    yy, xx = np.mgrid[:64, :80]
    directions = np.stack(((xx-40)/130., (yy-32)/130., np.ones_like(xx)), -1)
    center = np.array([0, 0, .06])
    observations = []
    for i, angle in enumerate(np.linspace(0, 2*np.pi, count, endpoint=False)):
        pose = orbit_pose(angle, radius=.3, elevation=.14, target_z=.06)
        origin = -pose[:3, :3].T@pose[:3, 3]
        rays = directions@pose[:3, :3]
        oc = origin-center
        distance2 = oc@oc-(rays@oc)**2/(rays*rays).sum(-1)
        p = np.where(distance2 <= .03**2, .99, .01).astype(np.float32)
        observations.append(validated_observation(str(i), p, np.ones(p.shape, bool), pose))
    return K, observations


class GeoTransGeometryTests(unittest.TestCase):
    def test_soft_hull_uses_training_probabilities_only_and_metric_units(self):
        from transparent3d.scene import View, Scene
        from transparent3d.geotrans_initialization import soft_hull_target
        K, observations = sphere_observations()
        views = [View(v.name, np.zeros((*v.probability.shape, 3), np.uint8), np.uint8(v.probability > .5),
                      v.pose, {}, segmentation_probability=v.probability, probability_valid_mask=v.observed)
                 for v in observations]
        scene = Scene(K, views, .08, .16)
        axes = [np.linspace(-.08, .08, 17), np.linspace(-.08, .08, 17), np.linspace(0, .16, 17)]
        points = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
        first, report = soft_hull_target(scene, list(range(7)), points, (17,)*3, [.08]*3)
        self.assertLess(first.min(), 0)
        self.assertGreater(first.max(), 0)
        self.assertFalse(report['heldout_masks_used'])
        scene.views[7].segmentation_probability[:] = 1
        second, _ = soft_hull_target(scene, list(range(7)), points, (17,)*3, [.08]*3)
        np.testing.assert_array_equal(first, second)
        scaled_scene = copy.deepcopy(scene)
        for view in scaled_scene.views:
            view.pose[:3, 3] *= 2
        scaled, _ = soft_hull_target(scaled_scene, list(range(7)), points*2, (17,)*3, [.16]*3)
        np.testing.assert_allclose(first, scaled, atol=1e-7)

    def test_soft_sdf_reconstruction_runs_with_probability_initialization(self):
        from transparent3d.scene import View, Scene
        from transparent3d.reconstruction import reconstruct
        K, observations = sphere_observations()
        views = [View(v.name, np.zeros((*v.probability.shape, 3), np.uint8), np.uint8(v.probability > .5),
                      v.pose, {}, pose_source='synthetic_ground_truth',
                      segmentation_probability=v.probability, probability_valid_mask=v.observed)
                 for v in observations]
        scene = Scene(K, views, .08, .16)
        config = FitConfig(grid_resolution=12, image_size=64, iterations=3, batch_views=2,
            hull_initialization_steps=30, soft_hull_initialization=True, holdout_stride=0,
            workspace_bounds=True, learning_rate=.0001)
        with TemporaryDirectory() as folder:
            mesh,report=reconstruct(scene,config,'cpu',Path(folder))
        self.assertGreater(len(mesh.vertices), 0)
        self.assertEqual(report['initialization']['method'],'soft_weighted_carving_metric_EDT')
        self.assertFalse(report['initialization']['heldout_masks_used'])

    def test_lovo_is_unchanged_when_target_probability_changes(self):
        K, observations = sphere_observations()
        options = GeoTransOptions(feedback_size=64, ray_samples=48)
        bounds = [[-.07, -.07, 0], [.07, .07, .14]]
        g, c, info = lovo_feedback(observations[0], observations, K, bounds, options)
        self.assertEqual(info['status'], 'available')
        self.assertNotIn('0', info['donors'])
        self.assertGreater(g[32, 40], .9)
        self.assertGreater(c[32, 40], .9)
        observations[0].probability[:] = 1-observations[0].probability
        g2, c2, _ = lovo_feedback(observations[0], observations, K, bounds, options)
        np.testing.assert_array_equal(g, g2)
        np.testing.assert_array_equal(c, c2)

    def test_holdout_pixels_cannot_influence_any_geometry(self):
        K, observations = sphere_observations()
        observations[2].holdout = True
        options = GeoTransOptions(feedback_size=48, ray_samples=32)
        bounds = [[-.07, -.07, 0], [.07, .07, .14]]
        first, _, info = lovo_feedback(observations[0], observations, K, bounds, options)
        self.assertNotIn('2', info['donors'])
        observations[2].probability[:] = 1
        second, _, _ = lovo_feedback(observations[0], observations, K, bounds, options)
        np.testing.assert_array_equal(first, second)

    def test_outside_roi_abstains_instead_of_carving_background(self):
        K, observations = sphere_observations()
        for view in observations:
            view.observed[:] = False
        p, count, confidence = soft_carve(np.array([[0, 0, .06]]), observations, K)
        self.assertEqual(int(count[0]), 0)
        self.assertEqual(float(confidence[0]), 0)
        self.assertEqual(float(p[0]), 0)

    def test_duplicate_directions_are_not_independent_donors(self):
        K, observations = sphere_observations()
        for view in observations[1:]:
            view.pose = observations[1].pose.copy()
        _, c, info = lovo_feedback(observations[0], observations, K, [[-.1, -.1, 0], [.1, .1, .2]], GeoTransOptions())
        self.assertEqual(info['status'], 'insufficient_independent_views')
        self.assertFalse(c.any())

    def test_brown_and_inverse_brown_round_trip_and_unsupported_model(self):
        K, _ = sphere_observations()
        camera = np.array([[.06, .04, .4], [-.04, -.01, .3]], np.float64)
        distortion = np.array([-.12, .07, .001, -.002, -.01])
        for model in ('brown_conrady', 'inverse_brown_conrady'):
            pixels = camera_pixels(camera, K, distortion, model)
            rays = camera_rays(pixels.reshape(-1, 1, 2), K, distortion, model)
            np.testing.assert_allclose(rays, camera[:, :2]/camera[:, 2:], atol=1e-7)
        with self.assertRaises(ValueError):
            camera_pixels(camera, K, distortion, 'fisheye_unknown')

    def test_refinement_respects_unknown_pixels_and_rolls_back_large_changes(self):
        p = np.full((64, 80), .01, np.float32)
        p[20:45, 25:55] = .55
        image = np.zeros((64, 80, 3), np.uint8)
        observed = np.ones_like(p, bool)
        geometry, confidence = np.zeros_like(p), np.ones_like(p)
        options = GeoTransOptions(max_changed_fraction=.001, min_feedback_iou=.001)
        geometry[20:45, 25:40] = 1
        result, _, report = refine_probability(p, image, observed, geometry, confidence, options)
        np.testing.assert_array_equal(result > .5, p > .5)
        self.assertTrue(report['rounds'])
        self.assertFalse(report['rounds'][0]['accepted'])
        result, _, report = refine_probability(p, image, observed, geometry, np.zeros_like(p), GeoTransOptions())
        np.testing.assert_array_equal(result, p)
        self.assertEqual(report['changed_pixels'], 0)

    def test_validation_calibration_reduces_nll_and_rejects_object_leakage(self):
        logits = np.tile([-8., -8., 8., 8.], 100)
        labels = np.tile([0, 1, 1, 1], 100)
        result = fit_temperature(logits, labels, model_signature='sam2-pinned',
            validation_object_ids=['val-object'], excluded_object_ids=['train-object', 'test-object'])
        self.assertLess(result['after']['nll'], result['before']['nll'])
        with self.assertRaises(ValueError):
            fit_temperature(logits, labels, model_signature='sig', validation_object_ids=['same'], excluded_object_ids=['same'])
        with TemporaryDirectory() as folder:
            path = Path(folder)/'temperature.json'
            write_json(path, result)
            self.assertTrue(load_temperature(path, 'sam2-pinned')[1]['calibrated'])
            with self.assertRaises(ValueError):
                load_temperature(path, 'different-model')


class GeoTransIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)/'scan'
        self.records = annotation_fixture(self.root)
        self.config = load_config(Path(__file__).resolve().parents[1]/'configs/geotrans.yaml')
        self.config['segmentation']['foundation'] = {'test_case': str(self.root)}
        self.patch = patch('transparent3d.geotrans.FoundationSegmenter', FakeFoundation)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    def test_full_session_cache_scene_and_checkpoint_priority(self):
        before = protected_files(self.root)
        report = predict_session(self.root, self.config)
        self.assertFalse(report['failed'])
        self.assertEqual(report['predicted'], 3)
        scene = load_scene(self.root, self.config)
        self.assertEqual(len(scene.views), 3)
        self.assertTrue(all(v.provenance['method'] == 'geotrans_sam2' for v in scene.views))
        self.assertTrue(all(v.segmentation_probability is not None for v in scene.views))
        self.assertEqual(before, protected_files(self.root))
        self.assertFalse((self.root/'labels.json').exists())
        self.assertIsNone(resolve_mask_checkpoint(self.root, None, self.config['segmentation']))
        self.assertEqual(resolve_mask_checkpoint(self.root, 'own.pt', self.config['segmentation']), 'own.pt')
        with patch.object(FakeFoundation, 'segment', side_effect=AssertionError('cache required')):
            self.assertFalse(predict_session(self.root, self.config)['failed'])

    def test_donor_pixels_and_poses_invalidate_all_target_contexts(self):
        first = AnnotationSession(self.root, self.config).model_digest
        rgb = cv2.imread(str(self.root/'color/1.png'))
        rgb[0, 0] = 200
        cv2.imwrite(str(self.root/'color/1.png'), rgb)
        second = AnnotationSession(self.root, self.config).model_digest
        self.assertNotEqual(first, second)
        records = copy.deepcopy(self.records)
        records[1]['T_cam_from_world'][0][3] += .002
        write_json(self.root/'corrected.json', records)
        third = AnnotationSession(self.root, self.config, pose_file=self.root/'corrected.json').model_digest
        self.assertNotEqual(second, third)

    def test_export_keeps_reviewed_label_and_raw_source_unchanged(self):
        (self.root/'labels').mkdir()
        cv2.imwrite(str(self.root/'labels/0.png'), np.zeros((120, 160), np.uint8))
        write_json(self.root/'labels.json', {'0': {'source': 'manual', 'human_reviewed': True, 'path': 'labels/0.png'}})
        before = protected_files(self.root)
        out = Path(self.temp.name)/'experiment'
        report = export_session(self.root, out, self.config)
        self.assertTrue(report['inputs_preserved'])
        self.assertEqual(before, protected_files(self.root))
        self.assertFalse((self.root/'predictions.json').exists())
        self.assertEqual(report['predicted'], 3)
        self.assertTrue(all(not row['human_reviewed'] for row in read_json(out/'predictions.json').values()))
        with self.assertRaises(ValueError):
            export_session(self.root, out, self.config)
        with self.assertRaises(ValueError):
            export_session(self.root, self.root/'derived', self.config)

    def test_invalid_pose_falls_back_to_rgb_and_marks_geometry_unavailable(self):
        records = copy.deepcopy(self.records)
        for record in records:
            record['pose_valid'] = False
        write_json(self.root/'frames.json', records)
        session = AnnotationSession(self.root, self.config)
        _, meta = session.predict(records[0])
        self.assertFalse(meta['camera_used_for_segmentation'])
        self.assertEqual(meta['geotrans']['geometry']['status'], 'invalid_or_untrusted_pose')
        self.assertFalse(meta['confidence_calibrated'])

    def test_default_keeps_sam2_mask_and_exports_proposals_for_review(self):
        session = AnnotationSession(self.root, self.config)
        mask, metadata = session.predict(self.records[0])
        np.testing.assert_array_equal(mask > 0, session.predictor.auxiliary['initial_probability'] > .5)
        self.assertFalse(metadata['geotrans']['geometry_updates_applied'])
        self.assertEqual(metadata['geotrans']['changed_pixels'], 0)
        self.assertIn('proposal_probability', session.predictor.auxiliary)

    def test_cancellation_does_not_publish_partial_target_or_label(self):
        with self.assertRaises(InterruptedError):
            AnnotationSession(self.root, self.config, cancelled=lambda: True).predict(self.records[0])
        self.assertFalse((self.root/'predictions.json').exists())
        self.assertFalse((self.root/'labels.json').exists())

    def test_profile_and_input_validation(self):
        FitConfig.from_dict(self.config['reconstruction'])
        for values in ({'max_rounds': 4}, {'feedback_size': 0}, {'ray_samples': 1}, {'min_angle_deg': float('nan')}):
            with self.assertRaises(ValueError):
                GeoTransOptions.from_dict(values)


class GeoTransResearchModelTests(unittest.TestCase):
    def test_brtem_identity_initialization_and_trainable_cue_gradients(self):
        import torch
        from transparent3d.geotrans_models import GeoTransBRTem
        torch.manual_seed(17)
        model = GeoTransBRTem(channels=(16, 16), width=8)
        rgb = torch.rand(1, 3, 32, 40)
        features = (torch.randn(1, 16, 8, 10), torch.randn(1, 16, 4, 5), torch.randn(1, 16, 2, 3))
        result, cues = model(rgb, features)
        for old, new in zip(features, result):
            torch.testing.assert_close(old, new, rtol=0, atol=0)
        loss = sum(v.square().mean() for v in result)+cues['boundary_logits'].square().mean()+cues['reflection_logits'].square().mean()
        loss.backward()
        self.assertGreater(float(model.boundary_projection[0].weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.cues.boundary_branches[0].weight.grad.abs().sum()), 0)

    def test_abr_tile_selection_blends_without_seams_and_retains_gradients(self):
        import torch
        from transparent3d.geotrans_models import GeoTransABR, tiled_abr
        model = GeoTransABR(width=8)
        features = torch.rand(1, 9, 35, 43)
        active = torch.ones(35, 43, dtype=torch.bool)
        with torch.no_grad():
            model.head.bias.fill_(2.)
        delta, report = tiled_abr(model, features, active, tile_size=24, overlap=8)
        torch.testing.assert_close(delta, torch.full_like(delta, 2.))
        self.assertGreater(report['selected_tiles'], 1)
        delta.mean().backward()
        self.assertAlmostEqual(float(model.head.bias.grad), 1., places=5)
        none, report = tiled_abr(model, features, active & False, tile_size=24, overlap=8)
        self.assertFalse(bool(none.any()))
        self.assertEqual(report['selected_tiles'], 0)


if __name__ == '__main__':
    unittest.main()
