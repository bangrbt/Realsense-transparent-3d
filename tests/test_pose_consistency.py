from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import contextlib
import hashlib
import io
import unittest
import cv2
import numpy as np

from transparent3d.config import load_config
from transparent3d.pose_consistency import Silhouette, check, check_session, message, resolve_options
from transparent3d.scene import read_json, write_image, write_json

K = np.array([[450., 0, 320], [0, 450, 240], [0, 0, 1]])


def circle(radius, z, x=0.):
    a = np.linspace(0, 2*np.pi, 90)
    return np.c_[x+radius*np.cos(a), radius*np.sin(a), np.full(90, z)]


CUP = [np.r_[circle(.033, 0), circle(.033, .118)]]
MUG = [np.r_[circle(.04, 0), circle(.04, .095)], np.r_[circle(.012, .02, .055), circle(.012, .08, .055)]]


def cameras(count=24):
    for i in range(count):
        azimuth = 2*np.pi*i/count; elevation = np.radians((20, 40, 60)[i % 3])
        centre = np.array([0, 0, .06])+.5*np.array([np.cos(azimuth)*np.cos(elevation), np.sin(azimuth)*np.cos(elevation), np.sin(elevation)])
        z = np.array([0, 0, .06])-centre; z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1]); x /= np.linalg.norm(x)
        pose = np.eye(4); pose[:3, :3] = [x, np.cross(z, x), z]; pose[:3, 3] = -pose[:3, :3]@centre
        yield pose


def render(parts, pose, shift=(0, 0, 0)):
    mask = np.zeros((480, 640), np.uint8)
    for part in parts:
        q = ((part+shift)@pose[:3, :3].T+pose[:3, 3])@K.T
        cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(q[:, :2]/q[:, 2:]).astype(np.int32)), 255)
    return mask


def views(parts, move=lambda i: (0, 0, 0)):
    """The object seen by view i sits at move(i): equivalent to an XY pose error."""
    return [Silhouette(f'{i:03d}', render(parts, p, move(i)), p) for i, p in enumerate(cameras())]


def drift(mm):
    rng = np.random.default_rng(5); angles = rng.uniform(0, 2*np.pi, 24)
    return lambda i: (mm/1000*np.cos(angles[i]), mm/1000*np.sin(angles[i]), 0)


class PoseConsistencyTests(unittest.TestCase):
    def test_correct_poses_pass_for_round_and_asymmetric_objects(self):
        for parts in (CUP, MUG):
            report = check(views(parts), K)
            self.assertEqual(report['status'], 'consistent', report['reasons']); self.assertIsNone(message(report))
            self.assertLess(report['offset_mm']['median'], 1.5); self.assertFalse(report['metric_accuracy_verified'])

    def test_horizontal_drift_invisible_to_support_plane_is_measured(self):
        for parts in (CUP, MUG):
            report = check(views(parts, drift(10)), K)
            self.assertEqual(report['status'], 'inconsistent'); self.assertIn('trôi', message(report))
            self.assertTrue(6 < report['offset_mm']['median'] < 12, report['offset_mm'])

    def test_object_moved_halfway_is_detected(self):
        self.assertEqual(check(views(CUP, lambda i: (.02*(i >= 12), 0, 0)), K)['status'], 'inconsistent')

    def test_few_bad_masks_are_named_instead_of_blamed_on_trajectory(self):
        items = views(CUP)
        for i in (4, 11, 18): items[i].mask = np.roll(items[i].mask, 45, axis=1)
        report = check(items, K); self.assertEqual(report['status'], 'suspect_views')
        self.assertEqual(set(report['suspect_views']), {'004', '011', '018'}); self.assertIn('mask các góc', message(report))

    def test_suspect_status_always_names_the_views_that_caused_it(self):
        items = views(CUP)
        for i in (4, 11, 18): items[i].mask = np.roll(items[i].mask, 10, axis=1)
        report = check(items, K); self.assertEqual(report['status'], 'suspect_views', report['offset_mm'])
        self.assertLess(report['offset_mm']["p90"], 12); self.assertEqual(set(report['suspect_views']), {'004', '011', '018'})

    def test_uniform_scale_error_stays_invisible_and_is_documented(self):
        items = views(CUP)
        for item in items: item.pose[:3, 3] *= 1.05
        report = check(items, K); self.assertEqual(report['status'], 'consistent'); self.assertIn('scale', report['scope'])

    def test_unknown_evidence_never_passes(self):
        items = views(CUP); items[0].mask[:] = 0; items[1].mask[0, :] = 255
        report = check(items[:8], K); self.assertEqual(report['status'], 'unknown')
        self.assertEqual(report['skipped'], {'000': 'empty_mask', '001': 'touches_image_edge'})

    def test_raw_distorted_rasters_use_the_recorded_camera_model(self):
        from transparent3d.geotrans_geometry import camera_pixels
        for model in ('brown_conrady', 'inverse_brown_conrady'):
            D = [-.055, .065, 0., 0., -.02]; items = []
            for i, pose in enumerate(cameras()):
                mask = np.zeros((480, 640), np.uint8); uv = camera_pixels(CUP[0]@pose[:3, :3].T+pose[:3, 3], K, np.array(D), model)
                cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(uv).astype(np.int32)), 255); items.append(Silhouette(str(i), mask, pose))
            self.assertEqual(check(items, K, D, model)['status'], 'consistent')

    def test_invalid_options_are_rejected(self):
        for bad in (dict(action='ignore'), dict(vote=.4), dict(unknown=1), dict(max_median_offset_mm=0)):
            with self.assertRaises(ValueError): resolve_options(bad)
        for name in ('default', 'geotrans', 'geotrans_aruco'):
            resolve_options(load_config(Path(__file__).parents[1]/f'configs/{name}.yaml')['pose_consistency'])

    def session(self, root, move=lambda i: (0, 0, 0)):
        records = []; index = {}
        for i, item in enumerate(views(CUP, move)):
            write_image(root/'predictions'/f'{item.name}.png', item.mask); index[item.name] = dict(path=f'predictions/{item.name}.png')
            records.append(dict(stem=item.name, pose_valid=True, pose_source='fiducial_board_estimated', T_cam_from_world=item.pose.tolist()))
        write_json(root/'frames.json', records); write_json(root/'predictions.json', index)
        write_json(root/'intrinsics.json', dict(fx=450, fy=450, cx=320, cy=240))

    def test_session_and_cli_are_read_only_and_protect_scan_folder(self):
        from transparent3d.cli import main
        with TemporaryDirectory() as d:
            root = Path(d)/'scan'; root.mkdir(); self.session(root, drift(12))
            digest = lambda: {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
            before = digest(); out = Path(d)/'report.json'
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(['pose-check', str(root), '--out', str(out)]), 0)
                try: code = main(['pose-check', str(root), '--out', str(root/'report.json')])
                except (ValueError, SystemExit): code = 1
            self.assertNotEqual(code, 0); self.assertEqual(before, digest())
            report = read_json(out); self.assertEqual(report['status'], 'inconsistent')
            self.assertEqual(report['mask_sources'], {'automatic_prediction': 24}); self.assertEqual(report['pose_sources'], ['fiducial_board_estimated'])

    def test_studio_segmentation_puts_the_warning_in_the_existing_message(self):
        from transparent3d.studio import SegmentationThread  # Loads torch before Qt.
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as d:
            root = Path(d); self.session(root, drift(12)); config = load_config(); config['auto_qc']['enabled'] = False
            worker = SegmentationThread(root, config, 'cpu', None); done = []; errors = []
            worker.completed.connect(done.append); worker.failed.connect(errors.append)
            result = dict(predicted=24, reviewed_preserved=0, needs_review=0, failed={}, cancelled=False)
            with patch('transparent3d.studio.predict_session', return_value=result), \
                 patch('transparent3d.pose_refinement.prepare_scene_poses', return_value=(None, {})): worker.run()
            self.assertFalse(errors); self.assertIn('trôi', done[0]['warnings'][0]); self.assertIn('pose lúc quét', done[0]['warnings'][0])
            self.assertEqual(read_json(root/'processing/pose_consistency.json')['status'], 'inconsistent')

    def test_service_reports_by_default_and_blocks_only_when_requested(self):
        from tests.test_annotations import annotation_fixture
        from transparent3d.reconstruction_service import run_reconstruction
        bad = check(views(CUP, drift(12)), K)
        with TemporaryDirectory() as d:
            root = Path(d); source = root/'scan'; source.mkdir(); annotation_fixture(source)
            config = load_config(); config['segmentation']['automatic_checkpoint'] = None
            routed = dict(quality=dict(status='silhouette_checks_passed', reasons=['khác']))
            with patch('transparent3d.pose_consistency.check_scene', return_value=bad), \
                 patch('transparent3d.geometry_router.reconstruct_routed', return_value=(None, routed)) as fit:
                _, report = run_reconstruction(source, config, 'cpu', root/'report')
                self.assertEqual(report['quality']['status'], 'needs_review'); self.assertIn('trôi', report['quality']['reasons'][0])
                self.assertEqual(report['quality']['reasons'][1], 'khác'); self.assertEqual(fit.call_count, 1)
                config['pose_consistency']['action'] = 'block'
                with self.assertRaisesRegex(ValueError, 'needs_review'): run_reconstruction(source, config, 'cpu', root/'block')
                self.assertEqual(fit.call_count, 1)
            self.assertEqual(read_json(root/'block/service.json')['status'], 'needs_review')
            self.assertEqual(read_json(root/'block/pose_consistency.json')['status'], 'inconsistent')


if __name__ == '__main__': unittest.main()
