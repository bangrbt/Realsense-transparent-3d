"""Geometry, provenance and integration contracts without downloading weights."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from transparent3d.foundation_segmentation import (choose_mask, compose_instances,
    enabled, file_digest, load_assets, mask_overlay, select_boxes, FoundationSegmenter)
from transparent3d.segmentation import resolve_mask_checkpoint
from transparent3d.config import load_config
from transparent3d.scene import read_json, write_json, load_scene
from transparent3d.annotations import AnnotationSession, predict_session
from tests.test_annotations import annotation_fixture


class FoundationGeometryTests(unittest.TestCase):
    def test_boxes_deduplicate_text_classes_and_reject_outside_roi(self):
        roi = np.zeros((100, 160), np.uint8); roi[10:90, 20:130] = 255
        boxes = [[30, 20, 60, 70], [29, 19, 61, 71], [85, 20, 115, 70], [132, 5, 159, 95]]
        result, scores, labels = select_boxes(boxes, [.8, .9, .7, .99], ['cup', 'glass', 'bottle', 'background'], roi)
        self.assertEqual(labels, ['glass', 'bottle']); self.assertEqual(len(result), 2)
        self.assertTrue(np.all(scores[:-1] >= scores[1:]))

    def test_compose_preserves_holes_native_coordinates_and_exact_union(self):
        roi = np.full((70, 100), 255, np.uint8); roi[:, 90:] = 0
        first = np.full(roi.shape, -8., np.float32); first[12:55, 15:65] = 8; first[24:40, 25:40] = -8
        second = np.full(roi.shape, -8., np.float32); second[35:60, 50:98] = 6
        mask, aux = compose_instances([first, second], [.85, .9], roi.shape, roi)
        expected = ((first > 0) | (second > 0)) & (roi > 0)
        np.testing.assert_array_equal(mask > 0, expected)
        self.assertFalse(np.any(mask[24:35, 25:40])); self.assertEqual(mask.shape, roi.shape)
        self.assertEqual(set(np.unique(aux['instances'])), {0, 1, 2})
        self.assertTrue(np.all(aux['boundary'][mask == 0] == 0))

    def test_full_image_proposal_is_rejected_even_with_high_detector_score(self):
        roi = np.full((100, 160), 255, np.uint8)
        boxes, _, labels = select_boxes([[0,0,160,100], [40,20,80,95]], [.99,.7], ['glass','bottle'], roi,
                                         max_image_fraction=.85)
        self.assertEqual(labels, ['bottle']); self.assertEqual(len(boxes), 1)

    def test_choose_mask_ignores_empty_nonfinite_and_retains_opening(self):
        masks = np.full((3, 32, 48), -8., np.float32)
        masks[1, 3:29, 5:42] = 8; masks[1, 12:20, 18:25] = -8
        masks[2] = np.nan
        plane, quality = choose_mask(masks, [.99, .8, .99])
        self.assertEqual(quality['candidate_index'], 1)
        self.assertTrue(np.all(plane[12:20, 18:25] < 0))
        self.assertIsNone(choose_mask(masks[:1], [.99]))

    def test_overlay_never_colors_pixels_outside_saved_mask(self):
        image = np.full((50, 80, 3), 97, np.uint8)
        mask = np.zeros((50, 80), np.uint8); mask[10:40, 20:60] = 255; mask[20:30, 30:40] = 0
        display = mask_overlay(image, mask)
        np.testing.assert_array_equal(display[mask == 0], image[mask == 0])
        np.testing.assert_array_equal(display[10, 20], [0, 220, 255])

    def test_explicit_own_checkpoint_and_scene_model_keep_priority(self):
        self.assertFalse(enabled({'backend': 'grounded_sam2'}, 'own.pt'))
        with TemporaryDirectory() as folder:
            root = Path(folder); model = root/'transparent3d_scene.pt'; model.write_bytes(b'own model')
            opts = {'backend': 'grounded_sam2', 'automatic_checkpoint': 'missing.pt', 'use_scene_model': False}
            self.assertIsNone(resolve_mask_checkpoint(root, None, opts))
            self.assertEqual(resolve_mask_checkpoint(root, str(model), opts), str(model))
            write_json(root/'segmentation_model.json', {'format': 'transparent3d-scene-mask-v1',
                'checkpoint': model.name, 'sha256': file_digest(model)})
            self.assertEqual(resolve_mask_checkpoint(root, None, dict(opts, use_scene_model=True)), str(model))

    def test_assets_detect_tampering_before_model_loading(self):
        with TemporaryDirectory() as folder:
            root = Path(folder); models = {}
            for role in ('detector', 'segmenter'):
                (root/role).mkdir(); (root/role/'model.safetensors').write_bytes(role.encode())
                models[role] = dict(path=role, revision='pinned-revision', repo_id='official/'+role,
                    files={'model.safetensors': file_digest(root/role/'model.safetensors')})
            path = root/'manifest.json'; write_json(path, dict(format='transparent3d-foundation-assets-v1', models=models))
            load_assets({'manifest': str(path)})
            (root/'segmenter/model.safetensors').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'thay đổi'):
                load_assets({'manifest': str(path)})

    def test_zoom_masks_return_to_exact_original_coordinates(self):
        image=np.zeros((100,180,3),np.uint8);roi=np.full((100,180),255,np.uint8)
        # Fixed expected mask with a genuine hole, well away from image origin.
        truth=np.full((100,180),-8.,np.float32);truth[30:70,90:130]=8;truth[45:55,105:115]=-8
        calls=[]
        def fake_sam(rgb,boxes):
            calls.append((rgb.shape,np.asarray(boxes).copy()))
            if len(calls)==1:
                plane=truth
            else:
                # 20% of a 40px box gives the known crop [82:138,22:78].
                plane=truth[22:78,82:138]
            return plane[None,None],np.array([[.96]],np.float32)
        assets={'models':{r:{'repo_id':r,'revision':'pinned'} for r in ('detector','segmenter')}}
        with patch('transparent3d.foundation_segmentation.load_assets',return_value=(assets,{})):
            predictor=FoundationSegmenter({'crop_refinement':True,'crop_padding':.2,'box_padding':0})
        with patch.object(predictor,'load'),patch.object(predictor,'activate'),patch.object(predictor,'sam_masks',side_effect=fake_sam):
            mask,metadata=predictor.segment(image,roi,boxes=[[90,30,130,70]])
        np.testing.assert_array_equal(mask>0,truth>0)
        np.testing.assert_allclose(calls[1][1],[[8,8,48,48]])
        self.assertEqual(calls[1][0][:2],(56,56))
        self.assertTrue(metadata['instances'][0]['crop_refined'])
        self.assertEqual(metadata['prompt_source'],'explicit_user_boxes')


class FakeFoundation:
    def __init__(self, options, device, cancelled=None):
        self.key = hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()
        self.auxiliary = {}; self.cancelled = cancelled

    def segment(self, image, roi):
        if self.cancelled and self.cancelled():
            raise InterruptedError()
        plane = np.full(roi.shape, -8., np.float32); plane[42:83, 66:94] = 8
        mask, self.auxiliary = compose_instances([plane], [.9], roi.shape, roi)
        return mask, {'method': 'grounded_sam2', 'pretrained_weights_used': True,
                      'human_reviewed': False, 'confidence_calibrated': False}


class FoundationIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(); self.root = Path(self.temp.name)
        self.records = annotation_fixture(self.root); self.config = load_config()
        self.config['segmentation'].update(backend='grounded_sam2', foundation={'text_prompt': 'glass.'})
        self.patch = patch('transparent3d.foundation_segmentation.FoundationSegmenter', FakeFoundation)
        self.patch.start()

    def tearDown(self):
        self.patch.stop(); self.temp.cleanup()

    def test_batch_cache_auxiliary_and_reconstruction_share_same_external_backend(self):
        with patch('transparent3d.automatic_rgbd.build_selector', side_effect=AssertionError('wrong backend')):
            report = predict_session(self.root, self.config)
            self.assertFalse(report['failed']); self.assertEqual(report['predicted'], 3)
            with patch.object(FakeFoundation, 'segment', side_effect=AssertionError('must use cache')):
                self.assertEqual(predict_session(self.root, self.config)['predicted'], 3)
                scene = load_scene(self.root, self.config)
        self.assertEqual(len(scene.views), 3)
        for view in scene.views:
            self.assertEqual(view.provenance['method'], 'grounded_sam2')
            self.assertFalse(view.provenance['human_reviewed']); self.assertIsNone(view.normal)
            self.assertIsNotNone(view.boundary); self.assertIsNotNone(view.feature_confidence)
        self.assertFalse((self.root/'labels.json').exists())
        with np.load(self.root/'predictions/auxiliary/0.npz', allow_pickle=False) as aux:
            self.assertEqual(aux['instances'].dtype, np.uint16)
            self.assertTrue(np.all(aux['confidence'] >= 0))

    def test_prompt_changes_invalidate_predictions(self):
        session = AnnotationSession(self.root, self.config)
        _, first = session.predict(self.records[0])
        self.config['segmentation']['foundation']['text_prompt'] = 'bottle.'
        session = AnnotationSession(self.root, self.config)
        _, second = session.predict(self.records[0])
        self.assertNotEqual(first['context_sha256'], second['context_sha256'])

    def test_batch_never_overwrites_reviewed_labels(self):
        (self.root/'labels').mkdir(); mask = np.zeros((120, 160), np.uint8); mask[40:80, 60:90] = 255
        cv2.imwrite(str(self.root/'labels/0.png'), mask)
        write_json(self.root/'labels.json', {'0': {'source': 'manual', 'human_reviewed': True, 'path': 'labels/0.png'}})
        before = file_digest(self.root/'labels/0.png'); index = (self.root/'labels.json').read_bytes()
        result = predict_session(self.root, self.config)
        self.assertEqual(result['reviewed_preserved'], 1); self.assertEqual(result['predicted'], 2)
        self.assertEqual(before, file_digest(self.root/'labels/0.png'))
        self.assertEqual(index, (self.root/'labels.json').read_bytes())

    def test_cancel_stops_without_promoting_predictions(self):
        progress = []
        result = predict_session(self.root, self.config, progress=lambda *v: progress.append(v),
                                 cancelled=lambda: bool(progress))
        self.assertTrue(result['cancelled']); self.assertEqual(result['predicted'], 1)
        self.assertFalse((self.root/'labels.json').exists())


if __name__ == '__main__':
    unittest.main()
