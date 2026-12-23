"""Transactional Geo-MemGate for the pinned Transformers SAM2 video session.

Inference writes are provisional. Rejected frame outputs/pointers and tracking
flags are rolled back before the next frame can read memory. Geometry always
comes from immutable image predictions, never from these propagated outputs.
"""
import hashlib
from pathlib import Path
import cv2
import numpy as np
import torch

from transparent3d.scene import read_json, write_json, write_image
from transparent3d.geotrans_training import binary_metrics


def snapshot_state(session):
    # Tensors are treated as immutable outputs: copy containers, not GPU storage.
    return {'outputs': {obj: {key: dict(frames) for key, frames in store.items()}
                        for obj, store in session.output_dict_per_obj.items()},
            'tracked': {obj: dict(frames) for obj, frames in session.frames_tracked_per_obj.items()},
            'new_inputs': list(session.obj_with_new_inputs)}


def restore_state(session, snapshot):
    session.output_dict_per_obj = snapshot['outputs']
    session.frames_tracked_per_obj = snapshot['tracked']
    session.obj_with_new_inputs = snapshot['new_inputs']


def memory_gate(probability, geometry, confidence, pointer, reference_pointer, *, threshold=.75,
                object_score=None, forced_reject=False):
    mask = probability > .5
    geometric = geometry > .5
    known = confidence >= .75
    union = (mask | geometric) & known
    agreement = float(np.count_nonzero(mask & geometric & known)/max(1, np.count_nonzero(union))) if union.any() else None
    if pointer is not None and reference_pointer is not None:
        a, b = np.asarray(pointer).ravel(), np.asarray(reference_pointer).ravel()
        cosine = float(a@b/max(np.linalg.norm(a)*np.linalg.norm(b), 1e-8))
        similarity = float(np.clip((cosine+1)/2, 0, 1))
    else:
        similarity = None
    certainty = float(np.abs(2*probability[mask]-1).mean()) if mask.any() else 0.
    values = [(certainty, .3)]
    if agreement is not None:values.append((agreement, .5))
    if similarity is not None:values.append((similarity, .2))
    score = float(sum(value*weight for value, weight in values)/sum(weight for _, weight in values))
    # A convex average cannot let a strong pointer override a very poor geometry
    # match. The explicit object-presence score is also required when available.
    accepted = bool(mask.any() and score >= threshold and (agreement is None or agreement >= .65)
                    and (object_score is None or object_score > 0) and not forced_reject)
    return {'accepted': accepted, 'score': score, 'pointer_similarity_0_1': similarity,
            'geometry_iou': agreement, 'certainty_uncalibrated': certainty,
            'object_score_logit': object_score, 'forced_reject_heldout': bool(forced_reject),
            'threshold': threshold, 'missing_sources_renormalized': True}


def export_gated_video(source, geometry_run, out, config, device='cuda', *, gate_threshold=.75,
                       cancelled=None, progress=None):
    from transparent3d.foundation_segmentation import load_local_video_model, mask_overlay
    source, geometry_run, out = Path(source), Path(geometry_run), Path(out)
    if out.exists() or source.resolve() == out.resolve() or source.resolve() in out.resolve().parents:
        raise ValueError('Video experiment cần output mới ngoài phiên quét nguồn.')
    if not 0 <= gate_threshold <= 1:
        raise ValueError('Ngưỡng memory gate phải thuộc [0,1].')
    run = read_json(geometry_run/'run.json')
    if run['source'] != str(source.resolve()):
        raise ValueError('Geometry run không khớp phiên ảnh.')
    for path, digest in run['inputs_sha256'].items():
        if not Path(path).is_file() or hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError('Đầu vào geometry run đã thay đổi.')
    predictions = read_json(geometry_run/'predictions.json')
    records = read_json(source/'frames.json')
    selected = [r for r in records if r['stem'] in predictions]
    if not selected:
        raise ValueError('Không có frame để kiểm tra memory.')
    original_indices = {r['stem']: i for i, r in enumerate(records)}
    stride = run.get('configuration', config).get('reconstruction', {}).get('holdout_stride', 5)
    def is_holdout(record):
        locked = predictions[record['stem']].get('geometry_holdout')
        if locked is None:locked = record.get('geometry_holdout')
        if locked is not None:return bool(locked)
        return bool(stride and len(records) >= 10
            and record.get('sequence_index', original_indices[record['stem']])%stride == stride-1)
    # A holdout may be evaluated but must never seed or update the memory bank.
    seed_index = next((i for i, r in enumerate(selected) if not is_holdout(r)), None)
    if seed_index is None:
        raise ValueError('Không có training frame để seed memory.')
    before_seed = selected[:seed_index]
    selected = selected[seed_index:]
    model, processor, manifest = load_local_video_model(config['segmentation'].get('foundation', {}), device)
    session = processor.init_video_session(inference_device=device, inference_state_device='cpu',
        processing_device='cpu', video_storage_device='cpu', dtype=torch.float32)
    out.mkdir(parents=True)
    rows, failed, reference = {}, {}, None
    identity = 'union_object_1_no_persistent_multi_instance_claim'
    # Preserve early holdouts as image-only fallbacks. They are never silently
    # dropped from evaluation or allowed to initialize the memory bank.
    for record in before_seed:
        name = record['stem']
        original = predictions[name]
        aux_path = geometry_run/original['auxiliary_path']
        if hashlib.sha256(aux_path.read_bytes()).hexdigest() != original['auxiliary_sha256']:
            raise ValueError('Auxiliary geometry đã thay đổi trước seed.')
        with np.load(aux_path, allow_pickle=False) as bundle:p = bundle['initial_probability'].copy()
        mask = np.uint8(p > .5)*255
        write_image(out/'masks'/(name+'.png'),mask)
        write_image(out/'baseline_masks'/(name+'.png'),mask)
        np.savez_compressed(out/(name+'_auxiliary.npz'), probability=p,initial_probability=p)
        rows[name] = {'method':'geotrans_sam2_video_memory_gate','human_reviewed':False,
            'mask_sha256':hashlib.sha256(mask.tobytes()).hexdigest(),
            'memory_gate':{'accepted':False,'forced_reject_heldout':True,'reason':'heldout_before_memory_seed'},
            'output_source':'independent_image_fallback','committed_memory_frames':[],
            'auxiliary_path':name+'_auxiliary.npz',
            'auxiliary_sha256':hashlib.sha256((out/(name+'_auxiliary.npz')).read_bytes()).hexdigest()}
    completed = False
    try:
        for index, record in enumerate(selected):
            if cancelled and cancelled():raise InterruptedError('Đã dừng SAM2 video.')
            name = record['stem']
            image = cv2.imread(str(source/'color'/(name+'.png')))
            if image is None:raise ValueError('Thiếu RGB '+name)
            original = predictions[name]
            aux_path = geometry_run/original['auxiliary_path']
            if hashlib.sha256(aux_path.read_bytes()).hexdigest() != original['auxiliary_sha256']:
                raise ValueError('Auxiliary geometry đã thay đổi.')
            with np.load(aux_path, allow_pickle=False) as aux:
                initial = aux['initial_probability'].copy()
                geometry = aux['geometry'].copy()
                confidence = aux['geometry_confidence'].copy()
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            values = processor.video_processor(videos=[rgb], return_tensors='pt', device='cpu')
            frame = values['pixel_values_videos'][0][0]
            session.video_height, session.video_width = image.shape[:2]
            session.add_new_frame(frame, frame_idx=index)
            if index == 0:
                processor.add_inputs_to_inference_session(session, frame_idx=0, obj_ids=1,
                    input_masks=np.uint8(initial > .5))
            snapshot = snapshot_state(session)
            with torch.inference_mode():
                output = model(inference_session=session, frame_idx=index)
                z = processor.post_process_masks([output.pred_masks], original_sizes=[image.shape[:2]], binarize=False)[0]
                p = z.sigmoid()[0, 0].float().cpu().numpy()
            store = session.output_dict_per_obj[0]
            current = store['cond_frame_outputs'].get(index, store['non_cond_frame_outputs'].get(index))
            pointer = current['object_pointer'].detach().float().cpu().numpy().ravel()
            object_score = float(current['object_score_logits'].detach().float().cpu().ravel()[0])
            gate = memory_gate(p, geometry, confidence, pointer, reference,
                threshold=gate_threshold, object_score=object_score, forced_reject=is_holdout(record))
            if index == 0:
                # Seed is declared image prediction, never a GT mask. Without it
                # no video state exists. No shape claim follows from this bootstrap.
                gate.update(accepted=True, bootstrap_from_image_prediction=True)
            if gate['accepted']:
                reference = pointer if reference is None else .9*reference+.1*pointer
            else:
                restore_state(session, snapshot)
                # Prompt state on a rejected tracked frame must not be reused.
                for obj in session.mask_inputs_per_obj:
                    session.mask_inputs_per_obj[obj].pop(index, None)
                    session.point_inputs_per_obj[obj].pop(index, None)
            raw_probability = p.copy()
            if not gate['accepted']:
                p = initial.copy()
            mask = np.uint8(p > .5)*255
            write_image(out/'masks'/(name+'.png'), mask)
            write_image(out/'baseline_masks'/(name+'.png'), np.uint8(initial > .5)*255)
            write_image(out/'video_proposal_masks'/(name+'.png'), np.uint8(raw_probability > .5)*255)
            write_image(out/'overlays'/(name+'.jpg'), mask_overlay(image, mask))
            np.savez_compressed(out/(name+'_auxiliary.npz'), probability=p, video_probability=raw_probability, initial_probability=initial)
            rows[name] = {'method': 'geotrans_sam2_video_memory_gate', 'human_reviewed': False,
                'mask_sha256': hashlib.sha256(mask.tobytes()).hexdigest(), 'memory_gate': gate,
                'committed_memory_frames': sorted(set(store['cond_frame_outputs']) | set(store['non_cond_frame_outputs'])) if gate['accepted']
                    else sorted(set(session.output_dict_per_obj[0]['cond_frame_outputs']) | set(session.output_dict_per_obj[0]['non_cond_frame_outputs'])),
                'instance_identity': identity, 'initial_prompt_source': 'image_sam2_prediction',
                'output_source': 'gated_video' if gate['accepted'] else 'independent_image_fallback',
                'auxiliary_path': name+'_auxiliary.npz',
                'auxiliary_sha256': hashlib.sha256((out/(name+'_auxiliary.npz')).read_bytes()).hexdigest()}
            write_json(out/'predictions.json', rows)
            # Keep raw processed frames bounded; output memories live separately.
            for old in list(session.processed_frames):
                if old < index:session.processed_frames[old] = None
            if progress:progress(index+1, len(selected), name)
        completed = True
    except (ValueError, RuntimeError, OSError, cv2.error) as exc:
        failed[name if 'name' in locals() else 'initialization'] = str(exc)
        raise
    finally:
        report = {'source': str(source.resolve()), 'geometry_run': str(geometry_run.resolve()),
            'inputs_sha256': run['inputs_sha256'], 'model_signature': 'sam2-video:'+manifest['models']['segmenter']['revision'],
            'status': 'inference_complete_unvalidated' if completed else 'incomplete',
            'predicted': len(rows), 'failed': failed, 'image_fallback_before_seed': [r['stem'] for r in before_seed],
            'memory_rejected': [name for name, row in rows.items() if not row['memory_gate']['accepted']],
            'memory_accepted': [name for name, row in rows.items() if row['memory_gate']['accepted']],
            'geometry_source': 'immutable_image_predictions_only', 'heldout_frames_write_memory': False,
            'sam2_memory_actually_gated': True, 'object_identity_scope': identity,
            'metric_accuracy_verified': False, 'device': device,
            'cuda_peak_allocated_mb': torch.cuda.max_memory_allocated()/1024**2 if device == 'cuda' else None}
        write_json(out/'run.json', report)
    return report
