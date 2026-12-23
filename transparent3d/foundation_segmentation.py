"""Local Grounding DINO + SAM2 inference, independent of project-trained models.

No downloads in inference. Native pixel coordinates are retained through every
crop. Scores are model estimates, not calibrated correctness probabilities.
"""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from transparent3d.config import ROOT

VERSION = 'grounded-sam2-native-v2'


def enabled(options, checkpoint=None):
    backend = options.get('backend', 'project')
    if backend not in ('project', 'grounded_sam2', 'geotrans_sam2'):
        raise ValueError(f'Backend phân đoạn không được hỗ trợ: {backend}')
    return backend in ('grounded_sam2', 'geotrans_sam2') and not checkpoint


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_assets(options):
    path = Path(options.get('manifest', 'outputs/.cache/foundation_models/manifest.json'))
    if not path.is_absolute():
        path = ROOT/path
    if not path.is_file():
        raise ValueError('Chưa cài mô hình phân đoạn. Chạy scripts/setup_foundation_segmentation.py trước.')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('format') != 'transparent3d-foundation-assets-v1':
        raise ValueError('Manifest mô hình phân đoạn không hợp lệ.')
    directories = {}
    for role in ('detector', 'segmenter'):
        info = manifest.get('models', {}).get(role, {})
        directory = (path.parent/info.get('path', '')).resolve()
        if path.parent.resolve() not in directory.parents or not info.get('revision') or not info.get('files'):
            raise ValueError(f'Nguồn mô hình {role} không hợp lệ.')
        for name, expected in info['files'].items():
            target = (directory/name).resolve()
            if directory not in target.parents or not target.is_file() or file_digest(target) != expected:
                raise ValueError(f'Tệp mô hình thiếu hoặc thay đổi: {role}/{name}')
        directories[role] = directory
    return manifest, directories


def load_local_video_model(options, device='cpu'):
    """Load the video/memory branch from the same pinned local Meta assets."""
    from transparent3d.config import select_device
    from transformers import Sam2VideoModel, Sam2VideoProcessor
    select_device(device)
    manifest, paths = load_assets(options)
    processor = Sam2VideoProcessor.from_pretrained(str(paths['segmenter']), local_files_only=True)
    model, loading = Sam2VideoModel.from_pretrained(str(paths['segmenter']), local_files_only=True,
        trust_remote_code=False, use_safetensors=True, output_loading_info=True)
    if any(loading.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError('Checkpoint video SAM2 không khớp đầy đủ, không khởi tạo memory ngẫu nhiên.')
    return model.to(device).eval(), processor, manifest


def box_iou(box, others):
    others = np.asarray(others, dtype=np.float32).reshape(-1, 4)
    low = np.maximum(box[:2], others[:, :2]); high = np.minimum(box[2:], others[:, 2:])
    intersection = np.maximum(high-low, 0).prod(1)
    area = np.maximum(box[2:]-box[:2], 0).prod()
    areas = np.maximum(others[:, 2:]-others[:, :2], 0).prod(1)
    return intersection/np.maximum(area+areas-intersection, 1.)


def select_boxes(boxes, scores, labels, roi, threshold=.5, maximum=12, max_image_fraction=1.):
    """Class-agnostic NMS prevents duplicate glass/cup/bottle text proposals."""
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4).copy()
    scores = np.asarray(scores, np.float32)
    h, w = roi.shape
    if len(boxes) != len(scores) or len(labels) != len(boxes):
        raise ValueError('Số box, score và nhãn không khớp.')
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
    selected = []
    for i in np.argsort(-scores, kind='stable'):
        box = boxes[i]
        if not np.isfinite(box).all() or not np.isfinite(scores[i]) or min(box[2:]-box[:2]) < 4:
            continue
        if np.prod(box[2:]-box[:2]) > max_image_fraction*h*w:
            continue
        x0, y0 = np.floor(box[:2]).astype(int); x1, y1 = np.ceil(box[2:]).astype(int)
        if np.count_nonzero(roi[y0:y1, x0:x1]) < .5*max(1, (y1-y0)*(x1-x0)):
            continue
        if selected and np.any(box_iou(box, boxes[selected]) > threshold):
            continue
        selected.append(int(i))
        if len(selected) >= maximum:
            break
    return boxes[selected], scores[selected], [str(labels[i]) for i in selected]


def stability(logits, offset=1.):
    upper = np.count_nonzero(logits > offset)
    lower = np.count_nonzero(logits > -offset)
    return float(upper/max(lower, 1))


def choose_mask(logits, scores, minimum_pixels=100):
    """Choose among SAM proposals without holes filling or convexification."""
    logits = np.asarray(logits, np.float32)
    scores = np.asarray(scores, np.float32).reshape(-1)
    if logits.ndim != 3 or logits.shape[0] != len(scores):
        raise ValueError('SAM trả về mask/score không đúng kích thước.')
    candidates = []
    for index, (plane, predicted_iou) in enumerate(zip(logits, scores)):
        if not np.isfinite(plane).all() or not np.isfinite(predicted_iou):
            continue
        area = int(np.count_nonzero(plane > 0))
        if area < minimum_pixels:
            continue
        stable = stability(plane)
        candidates.append((.8*float(predicted_iou)+.2*stable, index, stable))
    if not candidates:
        return None
    _, index, stable = max(candidates)
    return logits[index], {'predicted_iou': float(scores[index]), 'stability': stable,
                           'candidate_index': int(index)}


def compose_instances(logits, qualities, shape, roi):
    """Preserve the exact union, disambiguate overlaps by model score and logit."""
    ids = np.zeros(shape, np.uint16); best = np.full(shape, -np.inf, np.float32)
    probability = np.zeros(shape, np.float32)
    for index, (plane, quality) in enumerate(zip(logits, qualities), 1):
        score = np.clip(plane, -20, 20)+float(quality)
        foreground = (plane > 0) & (roi > 0)
        update = foreground & (score > best)
        ids[update] = index; best[update] = score[update]
        probability = np.maximum(probability, 1/(1+np.exp(-np.clip(plane, -20, 20))))
    probability[roi == 0] = 0
    mask = np.uint8(ids > 0)*255
    boundary = (mask > 0) & (cv2.erode(mask, np.ones((3, 3), np.uint8)) == 0)
    return mask, {'instances': ids, 'probability': probability,
                   'boundary': boundary.astype(np.float32),
                   'confidence': (2*np.abs(probability-.5)).astype(np.float32)}


def mask_overlay(image, mask):
    """Display contour pixels from the saved raster, with no smoothing/offset."""
    display = image.copy(); selected = mask > 0
    display[selected] = (.72*display[selected]+.28*np.array([20, 220, 250])).astype(np.uint8)
    boundary = selected & (cv2.erode(np.uint8(selected), np.ones((3, 3), np.uint8)) == 0)
    display[boundary] = (0, 220, 255)
    return display


class FoundationSegmenter:
    multiview = False
    tta_mode = 'native_crop'

    def __init__(self, options, device='cpu', cancelled=None):
        self.options = dict(options)
        for key in ('box_threshold', 'text_threshold', 'box_nms_iou', 'min_predicted_iou', 'min_stability', 'max_image_box_fraction'):
            value = float(options.get(key, {'box_threshold': .25, 'text_threshold': .2,
                'box_nms_iou': .5, 'min_predicted_iou': .45, 'min_stability': .8, 'max_image_box_fraction': .85}[key]))
            if not 0 <= value <= 1:
                raise ValueError(f'{key} phải thuộc [0,1].')
        if not 1 <= int(options.get('max_objects', 12)) <= 64:
            raise ValueError('max_objects cần từ 1 đến 64.')
        if not 1 <= int(options.get('min_mask_pixels', 100)) <= 1000000:
            raise ValueError('min_mask_pixels phải từ 1 đến 1000000.')
        if not isinstance(options.get('text_prompt', ''), str):
            raise ValueError('text_prompt phải là chuỗi mô tả vật.')
        if not 0 <= float(options.get('crop_padding', .2)) <= 1 or not 0 <= float(options.get('box_padding', .025)) <= .25:
            raise ValueError('Padding của crop/box không hợp lệ.')
        self.manifest, self.paths = load_assets(options)
        self.key = hashlib.sha256(json.dumps({'version': VERSION, 'assets': self.manifest,
            'options': self.options}, sort_keys=True).encode()).hexdigest()
        self.device = str(device); self.cancelled = cancelled
        self.detector = None; self.sam = None
        self.detector_processor = None; self.sam_processor = None
        self.auxiliary = {}

    def check_cancelled(self):
        if self.cancelled and self.cancelled():
            raise InterruptedError('Đã dừng phân đoạn.')

    def load(self):
        if self.sam is not None:
            return
        from transparent3d.config import select_device
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, Sam2Config, Sam2Processor, Sam2Model
        select_device(self.device)
        self.detector_processor = AutoProcessor.from_pretrained(str(self.paths['detector']),
            local_files_only=True, trust_remote_code=False, use_fast=False)
        self.detector, detector_info = AutoModelForZeroShotObjectDetection.from_pretrained(str(self.paths['detector']),
            local_files_only=True, trust_remote_code=False, use_safetensors=True, output_loading_info=True)
        self.detector.eval()
        self.sam_processor = Sam2Processor.from_pretrained(str(self.paths['segmenter']), local_files_only=True)
        # Meta's unified checkpoint declares sam2_video. Its image SAM2 weights
        # are complete and names match Sam2Model; bind the image config explicitly.
        raw = json.loads((self.paths['segmenter']/'config.json').read_text())
        raw['model_type'] = 'sam2'; raw['architectures'] = ['Sam2Model']
        self.sam, sam_info = Sam2Model.from_pretrained(str(self.paths['segmenter']), config=Sam2Config.from_dict(raw),
            local_files_only=True, trust_remote_code=False, use_safetensors=True, output_loading_info=True)
        self.sam.eval()
        for role, info in (('detector', detector_info), ('segmenter', sam_info)):
            if any(info.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
                self.sam = None; self.detector = None
                raise ValueError(f'Trọng số {role} không tương thích đầy đủ với mã suy luận.')

    def activate(self, stage):
        import torch
        if self.options.get('offload_between_stages', True) and self.device == 'cuda':
            (self.sam if stage == 'detector' else self.detector).to('cpu')
            torch.cuda.empty_cache()
        model = self.detector if stage == 'detector' else self.sam
        model.to(self.device)
        return model

    def precision(self):
        # Float32 gives reproducible logits and also works on the CPU fallback.
        return nullcontext()

    def detect(self, rgb, roi):
        import torch
        self.check_cancelled(); model = self.activate('detector')
        text = self.options.get('text_prompt', 'glass cup. glass bottle. glass bowl. glass jar. glass block.')
        values = self.detector_processor(images=rgb, text=text, return_tensors='pt').to(self.device)
        with torch.inference_mode():
            output = model(**values)
        result = self.detector_processor.post_process_grounded_object_detection(output, values.input_ids,
            threshold=float(self.options.get('box_threshold', .25)),
            text_threshold=float(self.options.get('text_threshold', .20)), target_sizes=[rgb.shape[:2]])[0]
        boxes = result['boxes'].detach().cpu().numpy(); scores = result['scores'].detach().cpu().numpy()
        return select_boxes(boxes, scores, result['text_labels'], roi,
            float(self.options.get('box_nms_iou', .5)), int(self.options.get('max_objects', 12)),
            float(self.options.get('max_image_box_fraction', .85)))

    def sam_masks(self, rgb, boxes):
        import torch
        self.check_cancelled()
        values = self.sam_processor(images=rgb, input_boxes=[np.asarray(boxes).tolist()], return_tensors='pt')
        sizes = values.pop('original_sizes')
        values = values.to(self.device)
        with torch.inference_mode(), self.precision():
            output = self.sam(**values, multimask_output=True)
            masks = self.sam_processor.post_process_masks(output.pred_masks.float().cpu(), sizes,
                binarize=False, max_hole_area=0, max_sprinkle_area=0)[0].numpy()
        return masks, output.iou_scores.detach().float().cpu().numpy()[0]

    def segment(self, image, roi, background=None, geometric=None, *, boxes=None):
        self.check_cancelled(); start = time.monotonic(); self.auxiliary = {}
        if image.ndim != 3 or image.shape[2] != 3 or roi.shape != image.shape[:2] or not np.any(roi):
            raise ValueError('Cần RGB và ROI hợp lệ, cùng độ phân giải.')
        self.load(); rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if boxes is None:
            boxes, detection_scores, labels = self.detect(rgb, roi)
            prompt_source = 'automatic_text_detector'
        else:
            box_array = np.asarray(boxes, np.float32).reshape(-1, 4)
            boxes, detection_scores, labels = select_boxes(box_array, np.ones(len(box_array)),
                ['user_box']*len(box_array), roi, maximum=int(self.options.get('max_objects', 12)))
            prompt_source = 'explicit_user_boxes'
        if not len(boxes):
            raise ValueError('Không tìm thấy vật phù hợp trong ROI. Kiểm tra ROI hoặc cung cấp box vật; không tạo mask giả.')
        self.activate('segmenter')
        h, w = roi.shape; padded = boxes.copy()
        delta = (boxes[:, 2:]-boxes[:, :2])*float(self.options.get('box_padding', .025))
        padded[:, :2] -= delta; padded[:, 2:] += delta
        padded[:, [0, 2]] = np.clip(padded[:, [0, 2]], 0, w)
        padded[:, [1, 3]] = np.clip(padded[:, [1, 3]], 0, h)
        raw_masks, raw_scores = self.sam_masks(rgb, padded)
        accepted = []; planes = []; qualities = []; rejected = []
        minimum = int(self.options.get('min_mask_pixels', 100))
        for index, box in enumerate(padded):
            self.check_cancelled()
            chosen = choose_mask(raw_masks[index], raw_scores[index], minimum)
            if chosen is None:
                rejected.append({'box_xyxy': box.tolist(), 'reason': 'empty_or_invalid_mask'}); continue
            plane, quality = chosen; refined = False
            if self.options.get('crop_refinement', True):
                margin = (box[2:]-box[:2])*float(self.options.get('crop_padding', .2))
                low = np.maximum(np.floor(box[:2]-margin).astype(int), 0)
                high = np.minimum(np.ceil(box[2:]+margin).astype(int), (w, h))
                x0, y0 = low; x1, y1 = high
                local_box = box-np.array([x0, y0, x0, y0])
                candidates, scores = self.sam_masks(rgb[y0:y1, x0:x1], [local_box])
                candidate = choose_mask(candidates[0], scores[0], minimum)
                if candidate is not None:
                    local, local_quality = candidate
                    old = plane[y0:y1, x0:x1] > 0; new = local > 0
                    overlap = np.count_nonzero(old & new)/max(1, np.count_nonzero(old | new))
                    # Reject unstable zooms which switch to a reflection or another object.
                    if overlap >= .65 and local_quality['predicted_iou'] >= quality['predicted_iou']-.08:
                        plane = np.full((h, w), -20., np.float32)
                        plane[y0:y1, x0:x1] = local; quality = local_quality; refined = True
            mask = plane > 0
            coverage = np.count_nonzero(mask & (roi > 0))/max(1, np.count_nonzero(mask))
            if (quality['predicted_iou'] < float(self.options.get('min_predicted_iou', .45))
                    or quality['stability'] < float(self.options.get('min_stability', .8)) or coverage < .80):
                rejected.append({'box_xyxy': box.tolist(), 'reason': 'low_quality_or_roi_clipping',
                                  **quality, 'roi_coverage': float(coverage)}); continue
            # A second mask-overlap check catches nested duplicate detector boxes.
            if any(np.count_nonzero(mask & (other > 0))/max(1, np.count_nonzero(mask | (other > 0))) > .85 for other in planes):
                continue
            planes.append(plane); qualities.append(quality['predicted_iou'])
            accepted.append({'instance_id': len(planes), 'box_xyxy': box.tolist(), 'label': labels[index],
                'detector_score': float(detection_scores[index]), 'crop_refined': refined, **quality})
        if not planes:
            raise ValueError('Các mask đều chưa qua kiểm tra chất lượng/ROI. Không thay bằng toàn bộ box.')
        mask, self.auxiliary = compose_instances(planes, qualities, (h, w), roi)
        issues = []
        if rejected:
            issues.append(f'{len(rejected)} đề xuất bị loại, có thể còn vật bị bỏ sót')
        metadata = {'method': 'grounded_sam2', 'version': VERSION, 'pretrained_weights_used': True,
            'model_signature': self.key, 'models': {role: {'repo_id': info['repo_id'],
                'revision': info['revision']} for role, info in self.manifest['models'].items()},
            'prompt_source': prompt_source, 'text_prompt': self.options.get('text_prompt'),
            'instances': accepted, 'instance_count': len(accepted), 'rejected_proposals': rejected,
            'rgbd_selection_issues': issues, 'inference_seconds': time.monotonic()-start,
            'confidence_calibrated': False, 'human_reviewed': False, 'native_shape': [h, w],
            'normal_predicted': False, 'holes_filled': False, 'camera_used_for_segmentation': False}
        return mask, metadata


def main():
    import argparse
    from transparent3d.config import load_config
    from transparent3d.scene import write_json, write_image
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path); parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/foundation.yaml')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--roi', nargs=4, type=int, metavar=('X', 'Y', 'W', 'H'))
    parser.add_argument('--boxes', type=Path, help='JSON list of explicit XYXY boxes, optional')
    args = parser.parse_args(); image = cv2.imread(str(args.image))
    if image is None:
        raise ValueError('Không đọc được ảnh.')
    if args.out.resolve() == args.image.parent.resolve() or args.out.exists() and any(args.out.iterdir()):
        raise ValueError('Chọn thư mục kết quả mới, tách khỏi ảnh gốc.')
    options = load_config(args.config)['segmentation']['foundation']; roi = np.full(image.shape[:2], 255, np.uint8)
    if args.roi:
        x, y, width, height = args.roi
        if min(width, height) <= 0:
            raise ValueError('ROI phải có kích thước dương.')
        roi[:] = 0; roi[max(0, y):min(image.shape[0], y+height), max(0, x):min(image.shape[1], x+width)] = 255
    predictor = FoundationSegmenter(options, args.device)
    mask, metadata = predictor.segment(image, roi, boxes=json.loads(args.boxes.read_text()) if args.boxes else None)
    write_image(args.out/'mask.png', mask); write_image(args.out/'overlay.png', mask_overlay(image, mask))
    np.savez_compressed(args.out/'auxiliary.npz', **predictor.auxiliary)
    metadata.update(source_image=str(args.image.resolve()), image_sha256=file_digest(args.image),
        mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(), source='automatic_prediction')
    write_json(args.out/'prediction.json', metadata)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
