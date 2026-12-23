"""Frozen-SAM2 BR-TEM + ABR training from explicit object-disjoint manifests.

Labels are supervision only. Prompts are explicit boxes or detected independently
from RGB. Checkpoints contain project adapters only, never pretrained SAM weights.
"""
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from torch.nn import functional as F

from transparent3d.foundation_segmentation import FoundationSegmenter
from transparent3d.geotrans_adapter import GeoTransAdapter, FORMAT, prepare_rgb, frozen_fpn
from transparent3d.scene import read_json, write_json


def read_training_manifest(path):
    path = Path(path).resolve()
    specification = read_json(path)
    if specification.get('format') != 'transparent3d-geotrans-training-v1':
        raise ValueError('Sai định dạng dataset manifest GeoTrans.')
    rows, groups, fingerprints = [], {key: set() for key in ('train', 'validation', 'test')}, {}
    all_images = set()
    for item in specification['items']:
        split, identity = item['split'], str(item['object_id']).strip()
        if split not in groups or not identity:
            raise ValueError('Mỗi item cần split train/validation/test và object_id.')
        groups[split].add(identity)
        row = dict(item)
        # Test images/labels are neither loaded nor fingerprinted during fitting.
        if split == 'test':
            continue
        for key in ('image', 'mask'):
            target = Path(row[key])
            target = target if target.is_absolute() else path.parent/target
            row[key] = target.resolve()
            fingerprints[str(row[key])] = hashlib.sha256(row[key].read_bytes()).hexdigest()
        if row.get('label_role') not in ('human_reviewed', 'synthetic_ground_truth'):
            raise ValueError('Chỉ học từ nhãn đã xác nhận hoặc nhãn hình học tổng hợp.')
        if row['label_role'] == 'human_reviewed':
            if not row.get('label_index') or not row.get('stem'):
                raise ValueError('Nhãn human_reviewed cần label_index và stem để kiểm tra xác nhận.')
            index_path = Path(row['label_index'])
            index_path = index_path if index_path.is_absolute() else path.parent/index_path
            entry = read_json(index_path).get(str(row['stem']), {})
            if (entry.get('source') != 'manual' or entry.get('human_reviewed') is not True
                    or (index_path.parent/entry.get('path', '')).resolve() != row['mask']):
                raise ValueError('Label index chưa xác nhận nhãn này hoặc đường dẫn mask không khớp.')
            fingerprints[str(index_path.resolve())] = hashlib.sha256(index_path.read_bytes()).hexdigest()
        if row.get('geometry_run'):
            geometry_run = Path(row['geometry_run'])
            geometry_run = geometry_run if geometry_run.is_absolute() else path.parent/geometry_run
            run_path, index_path = geometry_run/'run.json', geometry_run/'predictions.json'
            run_record = read_json(run_path)
            metadata = read_json(index_path)[str(row['stem'])]
            geometry = metadata['geotrans']['geometry']
            if (run_record.get('human_labels_used_for_inference') is not False
                    or geometry.get('status') != 'available' or geometry.get('self_excluded') is not True
                    or geometry.get('heldout_donors_used') is not False
                    or str(row['stem']) in geometry.get('donors', [])
                    or geometry.get('donor_state') != 'immutable_initial_predictions'):
                raise ValueError('Geometry training phải có nguồn LOVO độc lập, không self/heldout/GT.')
            expected_image = Path(run_record['source'])/'color'/(str(row['stem'])+'.png')
            if expected_image.resolve() != row['image']:
                raise ValueError('Geometry bundle không khớp ảnh training.')
            auxiliary = (geometry_run/metadata['auxiliary_path']).resolve()
            if hashlib.sha256(auxiliary.read_bytes()).hexdigest() != metadata['auxiliary_sha256']:
                raise ValueError('Geometry auxiliary đã thay đổi.')
            row['geometry_auxiliary'] = auxiliary
            for target in (run_path, index_path, auxiliary):
                fingerprints[str(target.resolve())] = hashlib.sha256(target.read_bytes()).hexdigest()
        digest = fingerprints[str(row['image'])]
        if digest in all_images:
            raise ValueError('Ảnh trùng trong dataset; không được rò rỉ train/validation.')
        all_images.add(digest)
        rows.append(row)
    if not groups['train'] or not groups['validation'] or any(groups[a] & groups[b]
            for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test'))):
        raise ValueError('GeoTrans cần train/validation/test tách theo object_id.')
    if any('geometry_auxiliary' in r for r in rows) and not all('geometry_auxiliary' in r for r in rows):
        raise ValueError('Geometry training cần bundle cho toàn bộ train/validation; không trộn provenance thiếu.')
    return specification, rows, {key: sorted(value) for key, value in groups.items()}, fingerprints


def masked_losses(logits, labels, boundary_logits, reflection_logits, rgb, valid):
    valid = valid.to(logits)
    if not bool(valid.sum()):
        raise ValueError('Không có pixel quan sát để huấn luyện.')
    bce = (F.binary_cross_entropy_with_logits(logits, labels, reduction='none')*valid).sum()/valid.sum()
    p = logits.sigmoid()*valid
    y = labels*valid
    dice = 1-(2*(p*y).sum()+1)/((p*p).sum()+(y*y).sum()+1)
    boundary = F.max_pool2d(labels, 3, 1, 1)-(-F.max_pool2d(-labels, 3, 1, 1))
    edge_loss = (F.binary_cross_entropy_with_logits(boundary_logits, boundary, reduction='none')*valid).sum()/valid.sum()
    gray = (rgb*rgb.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
    contrast = (gray-F.avg_pool2d(gray, 7, 1, 3)).clamp_min(0)
    saturation = (rgb.amax(1, keepdim=True)-rgb.amin(1, keepdim=True))/rgb.amax(1, keepdim=True).clamp_min(1e-5)
    weak_reflection = (4*contrast).clamp(0, 1)*(1-saturation)*gray
    reflection_loss = (F.binary_cross_entropy_with_logits(reflection_logits, weak_reflection.detach(), reduction='none')*valid).sum()/valid.sum()
    # Reflection prior has intentionally small weight and is not a material label.
    return bce+dice+.2*edge_loss+.02*reflection_loss, {
        'bce': bce, 'dice': dice, 'boundary': edge_loss, 'weak_reflection': reflection_loss}


def binary_metrics(prediction, truth):
    p, y = prediction > .5, truth > .5
    intersection = int(np.count_nonzero(p & y))
    iou = intersection/max(1, np.count_nonzero(p | y))
    pe = p & (cv2.erode(np.uint8(p), np.ones((3, 3), np.uint8)) == 0)
    ye = y & (cv2.erode(np.uint8(y), np.ones((3, 3), np.uint8)) == 0)
    if not pe.any() or not ye.any():
        return {'iou': float(iou), 'bf2': 0.}
    precision = float((cv2.distanceTransform(np.uint8(~ye), cv2.DIST_L2, 5)[pe] <= 2).mean())
    recall = float((cv2.distanceTransform(np.uint8(~pe), cv2.DIST_L2, 5)[ye] <= 2).mean())
    return {'iou': float(iou), 'bf2': 2*precision*recall/max(precision+recall, 1e-9)}


def train_adapter(manifest, out, config, device='cuda', *, steps=200, image_size=192, width=8,
                  seed=17, learning_rate=.0003, progress=None, cancelled=None):
    from transparent3d.config import select_device
    select_device(device)
    if type(steps) is not int or not 1 <= steps <= 20000 or not 64 <= image_size <= 512 or not 0 < learning_rate <= .01:
        raise ValueError('Tham số training GeoTrans không hợp lệ.')
    out = Path(out)
    if out.exists():
        raise ValueError('Dùng output training mới; không ghi đè checkpoint.')
    specification, rows, groups, fingerprints = read_training_manifest(manifest)
    base = FoundationSegmenter(config['segmentation'].get('foundation', {}), device, cancelled)
    base.load()
    for model in (base.sam, base.detector):
        model.requires_grad_(False)
        model.eval()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    adapter = GeoTransAdapter(width=width, cue_size=image_size, abr_tile_size=128).to(device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=learning_rate, weight_decay=.0001)
    out.mkdir(parents=True)
    protocol = {'object_ids': groups, 'test_used_for_selection': False,
        'input_manifest_sha256': hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
        'input_sha256': fingerprints, 'pretrained_base_signature': base.key,
        'mask_raster': [image_size, image_size], 'seed': seed,
        'reflection_supervision': 'weak_luminance_contrast_prior_not_ground_truth',
        'prompt_sources': sorted(set(row.get('prompt_source', 'rgb_detector') for row in rows)),
        'evaluation_scope': specification.get('scope', 'declared_object_disjoint_validation'),
        'heldout_geometry_used': False,
        'geometry_training': 'independent_lovo_cached' if all('geometry_auxiliary' in r for r in rows) else 'disabled_no_independent_geometry_bundle',
        'supports_geometry_feedback': all('geometry_auxiliary' in r for r in rows)}
    write_json(out/'protocol.json', protocol)
    # A small, bounded feature cache avoids repeated Hiera and holds at most two
    # CPU FPNs (~170 MB). FPNs were created under no_grad, not inference_mode.
    from collections import OrderedDict
    features = OrderedDict()
    examples = {}
    def example(index):
        if cancelled and cancelled():
            raise InterruptedError('Đã dừng training GeoTrans.')
        row = rows[index]
        if index not in examples:
            image = cv2.imread(str(row['image']))
            mask = cv2.imread(str(row['mask']), 0)
            if image is None or mask is None or image.shape[:2] != mask.shape:
                raise ValueError('RGB/nhãn dataset thiếu hoặc không khớp raster.')
            roi = np.full(mask.shape, 255, np.uint8)
            boxes = row.get('boxes')
            rgb_np = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            if boxes is None:
                boxes, _, _ = base.detect(rgb_np, roi)
                if not len(boxes):
                    raise ValueError(f'Detector không tìm thấy vật: {row["image"]}; không lấy box từ GT.')
            boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
            if not len(boxes) or not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= boxes[:, :2]):
                raise ValueError('Box huấn luyện không hợp lệ.')
            values = base.sam_processor(images=rgb_np, input_boxes=[boxes.tolist()], return_tensors='pt')
            rgb = F.interpolate(prepare_rgb(image, 'cpu'), size=(image_size, image_size), mode='bilinear', align_corners=False)
            label = torch.from_numpy(cv2.resize(np.float32(mask > 0), (image_size, image_size), interpolation=cv2.INTER_NEAREST))[None, None]
            g, c = torch.zeros_like(label), torch.zeros_like(label)
            if row.get('geometry_auxiliary'):
                with np.load(row['geometry_auxiliary'], allow_pickle=False) as bundle:
                    if bundle['geometry'].shape != mask.shape or bundle['geometry_confidence'].shape != mask.shape:
                        raise ValueError('Raster geometry training không khớp RGB/nhãn.')
                    g = torch.from_numpy(cv2.resize(bundle['geometry'], (image_size, image_size), interpolation=cv2.INTER_LINEAR))[None, None]
                    c = torch.from_numpy(cv2.resize(bundle['geometry_confidence'], (image_size, image_size), interpolation=cv2.INTER_NEAREST))[None, None]
                if not torch.isfinite(g).all() or not torch.isfinite(c).all() or not ((g>=0)&(g<=1)&(c>=0)&(c<=1)).all():
                    raise ValueError('Geometry training không hữu hạn hoặc ngoài [0,1].')
            examples[index] = (values, rgb, label, g, c)
        values, rgb, label, g, c = examples[index]
        base.activate('segmenter')
        if index not in features:
            device_values = {key: value.to(device) if torch.is_tensor(value) else value for key, value in values.items()}
            maps = frozen_fpn(base.sam, device_values)
            features[index] = tuple(t.cpu() for t in maps)
            if len(features) > 2:
                features.popitem(last=False)
        else:
            features.move_to_end(index)
        device_values = {key: value.to(device) if torch.is_tensor(value) else value for key, value in values.items()}
        return device_values, rgb.to(device), label.to(device), tuple(t.to(device) for t in features[index]), g.to(device), c.to(device)
    train_ids = [i for i, row in enumerate(rows) if row['split'] == 'train']
    validation_ids = [i for i, row in enumerate(rows) if row['split'] == 'validation']
    def evaluate():
        adapter.eval()
        scores = []
        with torch.no_grad():
            for i in validation_ids:
                values, rgb, y, fpn, g, c = example(i)
                z, _ = adapter.decode(base.sam, values, rgb, fpn, (image_size, image_size), geometry=g, geometry_confidence=c, training=True)
                scores.append(binary_metrics(z.sigmoid()[0, 0].cpu().numpy(), y[0, 0].cpu().numpy()))
        return {key: float(np.mean([row[key] for row in scores])) for key in ('iou', 'bf2')}
    # Identity adapter baseline: zero BR projection and zero ABR residual.
    baseline = evaluate()
    best_score, best_state, best_step, best = -1., None, None, None
    history, start = [], time.monotonic()
    for step in range(steps):
        adapter.train()
        i = train_ids[int(rng.integers(len(train_ids)))]
        values, rgb, y, fpn, g, c = example(i)
        optimizer.zero_grad(set_to_none=True)
        z, cues = adapter.decode(base.sam, values, rgb, fpn, (image_size, image_size), geometry=g, geometry_confidence=c, training=True)
        loss, terms = masked_losses(z, y, cues['boundary_logits_native'], cues['reflection_logits_native'], rgb, torch.ones_like(y))
        if protocol['supports_geometry_feedback']:
            geometry_loss = ((z.sigmoid()-g).abs()*c).sum()/c.sum().clamp_min(1)
            loss = loss+.05*geometry_loss
            terms['geometry'] = geometry_loss
        if not bool(torch.isfinite(loss)):
            raise ValueError('Loss adapter không hữu hạn; không lưu checkpoint lỗi.')
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        item = {'step': step+1, 'loss': float(loss.detach()), 'gradient_norm': float(gradient),
                **{key: float(value.detach()) for key, value in terms.items()}}
        if step == steps-1 or (step+1) % max(1, steps//5) == 0:
            score = evaluate()
            item['validation'] = score
            objective = score['iou']+.25*score['bf2']
            if objective > best_score:
                best_score, best, best_step = objective, score, step+1
                best_state = {key: value.detach().cpu().clone() for key, value in adapter.state_dict().items()}
        history.append(item)
        if progress:
            progress(step+1, steps, item)
        write_json(out/'history.json', history)
    independent_real = (len(groups['validation']) >= 2 and len(validation_ids) >= 6
        and all(row['label_role'] == 'human_reviewed' for row in rows)
        and all('ground_truth' not in row.get('prompt_source', '') for row in rows))
    registered = bool(independent_real and best['iou'] > baseline['iou']+.001 and best['bf2'] >= baseline['bf2'])
    validation = {'baseline': baseline, 'best': best, 'selected_step': best_step,
        'registered_for_inference': registered, 'independent_real_validation': independent_real,
        'reason': 'passes_project_validation_gate' if registered else 'research_only_insufficient_independent_evidence_or_no_improvement'}
    checkpoint = out/'transparent3d_geotrans_adapter.pt'
    state = {'format': FORMAT, 'state_dict': best_state, 'architecture': adapter.architecture,
        'base_signature': base.key, 'trained_steps': best_step,
        'contains_external_backbone_weights': False, 'validation': validation, 'protocol': protocol}
    # Verify protected source bytes before publishing a trained artifact.
    if any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest for path, digest in fingerprints.items()):
        raise RuntimeError('Đầu vào huấn luyện đã đổi; từ chối xuất artifact.')
    torch.save(state, checkpoint)
    report = {'status': 'trained_and_registered' if registered else 'trained_research_only', 'steps': steps,
        'elapsed_seconds': time.monotonic()-start, 'device': device, 'validation': validation,
        'checkpoint': str(checkpoint), 'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'source_preserved': True, 'metric_accuracy_verified': False,
        'cuda_peak_allocated_mb': torch.cuda.max_memory_allocated()/1024**2 if device == 'cuda' else None}
    write_json(out/'report.json', report)
    return report
