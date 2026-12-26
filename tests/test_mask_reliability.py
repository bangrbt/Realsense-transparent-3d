"""Automatic mask triage: accept, repair or drop without hand editing."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib
import sys
import unittest
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from test_pose_consistency import CUP, K, circle, render, views
from transparent3d.config import load_config
from transparent3d.mask_reliability import Candidate, iou, message, resolve_options, triage, triage_session
from transparent3d.scene import read_json, write_image, write_json

OTHER = [np.r_[circle(.02, 0, .13), circle(.02, .06, .13)]]  # A second object on the table.


def candidates(move=lambda i: (0, 0, 0), stride=5):
    return [Candidate(v.name, v.mask, v.pose, i % stride == stride-1, i) for i, v in enumerate(views(CUP, move))]


def smooth(mm):
    return lambda i: (mm/1000*np.sin(i/5), mm/1000*np.cos(i/7), 0)


def loader(name): return np.zeros((480, 640, 3), np.uint8), np.full((480, 640), 255, np.uint8), None


class MaskReliabilityTests(unittest.TestCase):
    def test_correct_masks_are_all_accepted_unchanged(self):
        report, repaired = triage(candidates(), K)
        self.assertEqual(report['status'], 'ready'); self.assertEqual(len(report['accepted']), report['training_views'])
        self.assertFalse(repaired); self.assertFalse(report['dropped']); self.assertFalse(report['masks_are_confirmed_labels'])

    def test_wrong_object_is_repaired_by_a_prompt_from_the_other_views(self):
        items = candidates(); bad = ('003', '011', '017')
        for v in items:
            if v.name in bad: v.mask = render(OTHER, v.pose)
        truth = {v.name: render(CUP, v.pose) for v in items}; asked = []
        def load(name): asked.append(name); return loader(name)
        def prompt(image, roi, body):
            name = asked[-1]; self.assertGreater(iou(truth[name], body), .85)
            return [(render(OTHER, next(v.pose for v in items if v.name == name)) > 0, dict(method='sam2_reprompt')), (truth[name] > 0, dict(method='sam2_reprompt'))]
        report, repaired = triage(items, K, load=load, prompt=prompt)
        self.assertEqual(set(report['repaired']), set(bad)); self.assertEqual(set(asked), set(bad))
        for name in bad: np.testing.assert_array_equal(repaired[name][0] > 0, truth[name] > 0)

    def test_extra_instance_is_removed_without_asking_the_network_again(self):
        items = candidates(); truth = items[6].mask.copy(); extra = render(OTHER, items[6].pose)
        self.assertFalse(np.any((truth > 0)&(extra > 0))); items[6].mask = truth|extra
        raster = np.where(truth > 0, 1, np.where(extra > 0, 2, 0))
        report, repaired = triage(items, K, load=lambda n: loader(n)[:2]+(raster,))
        self.assertEqual(report['repaired'], [items[6].name]); self.assertEqual(repaired[items[6].name][1]['method'], 'instance_selection')
        np.testing.assert_array_equal(repaired[items[6].name][0] > 0, truth > 0)

    def test_unrepairable_and_missing_masks_are_dropped_with_a_reason(self):
        items = candidates(); items[3].mask = render(OTHER, items[3].pose); items[11].mask = None
        report, repaired = triage(items, K, load=loader, prompt=lambda *a: [])
        self.assertEqual(set(report['dropped']), {'003', '011'}); self.assertFalse(repaired); self.assertEqual(report['status'], 'ready')
        self.assertTrue(all(report['per_view'][n]['reason'] for n in report['dropped'])); self.assertIn('bỏ 2', message(report))

    def test_heldout_views_are_never_repaired_removed_or_allowed_to_vote(self):
        items = candidates(); items[4].mask = render(OTHER, items[4].pose); items[9].mask = None
        clean, _ = triage(candidates(), K); report, repaired = triage(items, K, load=loader, prompt=lambda *a: self.fail('held-out view was sent to SAM2'))
        self.assertFalse(repaired); self.assertFalse(report['dropped']); self.assertEqual(report['disagreeing_heldout'], ['004']); self.assertEqual(report['missing_heldout'], ['009'])
        self.assertEqual(report['per_view']['000']['iou'], clean['per_view']['000']['iou'])

    def test_smooth_handheld_drift_is_compensated_and_height_is_untouched(self):
        items = candidates(smooth(18)); before = {v.name: v.pose.copy() for v in items}
        plain, _ = triage(items, K); report, _ = triage(items, K, estimated_poses=True)
        self.assertNotIn('poses', plain); self.assertNotIn('alignment', plain)  # Robot/calibrated poses are never moved.
        self.assertLess(report['trusted_before_alignment'], report['trusted_before']); self.assertGreaterEqual(len(report['accepted']), 17)
        for name, pose in report['poses'].items():
            pose = np.array(pose); np.testing.assert_allclose(pose[:3, :3], before[name][:3, :3], atol=1e-12)
            moved = before[name][:3, :3].T@(pose[:3, 3]-before[name][:3, 3]); self.assertAlmostEqual(moved[2], 0, places=9)
            self.assertLessEqual(np.linalg.norm(moved), .0301)

    def test_correct_estimated_poses_stay_put_and_real_drift_shrinks(self):
        report, _ = triage(candidates(), K, estimated_poses=True)
        self.assertFalse(report['alignment']['applied']); self.assertNotIn('poses', report)
        items = candidates(smooth(18)); report, _ = triage(items, K, estimated_poses=True)
        truth = np.array([smooth(18)(i)[:2] for i in range(len(items))])*1000; found = np.array([report['per_view'][v.name]['slide_mm'] for v in items])
        across = []; along = []
        for v, t, f in zip(items, truth-np.median(truth, axis=0), found-np.median(found-truth, axis=0)-np.median(truth, axis=0)):
            d = v.pose[2, :2]/np.linalg.norm(v.pose[2, :2]); side = np.array([-d[1], d[0]])
            across.append(((f-t)@side, t@side)); along.append(((f-t)@d, t@d))
        rms = lambda pairs: np.sqrt(np.mean(np.square(pairs), axis=0))
        self.assertLess(rms(across)[0], 1.5); self.assertGreater(rms(across)[1], 10)
        self.assertLess(rms(along)[0], .7*rms(along)[1])  # Only partly recovered along the line of sight.

    def test_few_low_cameras_are_not_outvoted_by_many_high_ones(self):
        items = candidates(); low = [v.name for i, v in enumerate(items) if i % 3 == 0]
        for i in (3, 12): items[i].mask = None  # Fewer low cameras than the tolerant vote can hear.
        report, _ = triage(items, K); self.assertGreater(report['vote_level'], .75); self.assertEqual(set(report['dropped']), {'003', '012'})
        self.assertGreaterEqual(len(set(low)&set(report['accepted'])), 4)

    def test_heldout_pose_comes_from_neighbours_not_from_its_own_mask(self):
        items = candidates(smooth(12)); report, _ = triage(items, K, estimated_poses=True)
        items = candidates(smooth(12)); items[9].mask = np.roll(items[9].mask, 25, axis=1)
        moved, _ = triage(items, K, estimated_poses=True)
        np.testing.assert_allclose(report['poses']['009'], moved['poses']['009'], atol=1e-12)

    def test_without_a_trusted_majority_nothing_is_changed(self):
        rng = np.random.default_rng(1); items = candidates()
        for v in items: v.mask = np.roll(v.mask, tuple(rng.integers(-70, 70, 2)), axis=(0, 1))
        report, repaired = triage(items, K, load=loader, prompt=lambda *a: self.fail('repair without a trusted body'))
        self.assertEqual(report['status'], 'no_trusted_majority'); self.assertFalse(repaired); self.assertNotIn('dropped', report)
        self.assertTrue(all(r['decision'] == 'unchanged' for r in report['per_view'].values())); self.assertIn('quét lại', message(report))

    def test_too_few_masks_and_cancellation(self):
        report, _ = triage(candidates()[:8], K); self.assertEqual(report['status'], 'unknown'); self.assertIsNone(message(report))
        with self.assertRaises(InterruptedError): triage(candidates(), K, cancelled=lambda: True)

    def test_uniform_scale_error_stays_invisible(self):
        items = candidates()
        for v in items: v.pose[:3, 3] *= 1.05
        self.assertFalse(triage(items, K)[0]['dropped'])

    def test_options_are_validated_and_configs_resolve(self):
        for bad in (dict(accept_iou=0), dict(vote=.4), dict(unknown=1), dict(max_offset_mm=0), dict(align=1), dict(align_limit_mm=90), dict(min_trusted_fraction=.2)):
            with self.assertRaises(ValueError): resolve_options(bad)
        for name in ('default', 'geotrans', 'geotrans_aruco'):
            self.assertTrue(resolve_options(load_config(Path(__file__).parents[1]/f'configs/{name}.yaml')['mask_reliability'])['enabled'])

    def session(self, root, items, pose_source, missing=()):
        records = []; index = {}
        for i, v in enumerate(items):
            write_image(root/'color'/f'{v.name}.png', np.full((480, 640, 3), 90, np.uint8)); write_image(root/'roi'/f'{v.name}.png', np.full((480, 640), 255, np.uint8))
            records.append(dict(stem=v.name, pose_valid=True, pose_source=pose_source, T_cam_from_world=v.pose.tolist(), sequence_index=i))
            if v.name in missing: continue
            write_image(root/'predictions'/f'{v.name}.png', v.mask)
            index[v.name] = dict(path=f'predictions/{v.name}.png', mask_sha256=hashlib.sha256(v.mask.tobytes()).hexdigest(), source='automatic_prediction', human_reviewed=False)
        write_json(root/'frames.json', records); write_json(root/'predictions.json', index); write_json(root/'intrinsics.json', dict(fx=450, fy=450, cx=320, cy=240))
        write_json(root/'workspace.json', dict(radius_m=.2, height_m=.2)); return records

    def test_session_writes_only_to_output_and_never_marks_masks_as_reviewed(self):
        for source, moved in (('rgbd_background_estimated', True), ('calibrated', False)):
            with self.subTest(source), TemporaryDirectory() as d:
                root = Path(d)/'scan'; items = candidates(smooth(8) if moved else lambda i: (0, 0, 0)); records = self.session(root, items, source, ('003',))
                digest = lambda: {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
                before = digest(); config = load_config(); config['mask_reliability']['repair'] = False
                result = triage_session(root, config, Path(d)/'out', records, failed={'003': 'lỗi'})
                self.assertEqual(before, digest()); self.assertTrue(result['report']['applied']); self.assertIn('003', result['excluded'])
                self.assertEqual(result['pose_file'] is not None, moved); self.assertNotIn('003', result['metadata'])
                for name, entry in result['metadata'].items():
                    raster = cv2.imread(str(result['masks_dir']/f'{name}.png'), 0)
                    self.assertEqual(entry['mask_sha256'], hashlib.sha256(raster.tobytes()).hexdigest())
                    self.assertFalse(entry['human_reviewed']); self.assertEqual(entry['source'], 'automatic_prediction')
                if moved:
                    saved = read_json(result['pose_file']); self.assertEqual(len(saved), len(records)); self.assertTrue(all('silhouette_alignment' in r for r in saved))

    def test_changed_mask_file_is_refused(self):
        with TemporaryDirectory() as d:
            root = Path(d)/'scan'; items = candidates(); records = self.session(root, items, 'calibrated'); write_image(root/'predictions/002.png', items[3].mask)
            with self.assertRaisesRegex(ValueError, '002'): triage_session(root, load_config(), Path(d)/'out', records)

    def service(self, d, items, missing, enabled=True):
        """Service with predict_session replaced by saved masks and fitting mocked."""
        from transparent3d.reconstruction_service import run_reconstruction
        root = Path(d)/'scan'; self.session(root, items, 'rgbd_background_estimated', missing); seen = {}
        config = load_config(); config['segmentation']['automatic_checkpoint'] = None; config['allow_estimated_poses'] = True
        config['mask_reliability'].update(repair=False, enabled=enabled)
        result = dict(predicted=len(items)-len(missing), reviewed_preserved=0, needs_review=0, failed={n: 'lỗi' for n in missing}, cancelled=False)
        def fit(scene, *a, **k): seen['scene'] = scene; return None, dict(quality=dict(status='silhouette_checks_passed', reasons=[]))
        with patch('transparent3d.annotations.predict_session', return_value=result), patch('transparent3d.pose_refinement.prepare_scene_poses', return_value=(None, {})), \
             patch('transparent3d.geometry_router.reconstruct_routed', side_effect=fit):
            return run_reconstruction(root, config, 'cpu', Path(d)/'result')[1], seen['scene']

    def test_service_continues_past_failed_masks_and_fits_the_corrected_poses(self):
        items = candidates(smooth(10))
        with TemporaryDirectory() as d:
            report, scene = self.service(d, items, ('003', '012')); names = {v.name for v in scene.views}
            self.assertFalse(names&{'003', '012'}); self.assertEqual(len(names), 22); self.assertTrue(report['mask_reliability']['applied'])
            aligned = {r['stem']: r['T_cam_from_world'] for r in read_json(report['service']['pose_file'])}
            for v in scene.views: np.testing.assert_allclose(v.pose, aligned[v.name], atol=1e-9)
            self.assertTrue(any('bỏ 2' in r for r in report['quality']['reasons'])); self.assertEqual(report['quality']['status'], 'needs_review')
            self.assertEqual({p.stem for p in (Path(d)/'result/predicted_masks').glob('*.png')}, names)

    def test_service_still_stops_on_failed_masks_when_triage_is_off(self):
        with TemporaryDirectory() as d, self.assertRaisesRegex(ValueError, 'failed masks'): self.service(d, candidates(), ('003',), enabled=False)


if __name__ == '__main__': unittest.main()
