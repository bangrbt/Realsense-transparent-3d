"""Conservative GeoTrans-SAM2 research branch, separate from MaskNet.

Default: frozen image SAM2 + optical cues + independent soft geometry feedback.
An explicit learned BR-TEM/ABR checkpoint may run on the full raster or native
object crops; scene-specific artifacts require matching RGB or transfer opt-in.
Studio's gate controls external proposals, not the separate SAM2 video memory CLI.
"""
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

from transparent3d.config import ROOT
from transparent3d.foundation_segmentation import FoundationSegmenter
from transparent3d.geotrans_calibration import probability, load_temperature
from transparent3d.geotrans_geometry import validated_observation, lovo_feedback
from transparent3d.scene import read_json, write_json

VERSION = 'geotrans-sam2-lovo-v4-sdk'


@dataclass
class GeoTransOptions:
    apply_geometry_updates: bool = False
    max_rounds: int = 3
    min_donors: int = 3
    max_donors: int = 8
    min_angle_deg: float = 8.
    feedback_size: int = 160
    ray_samples: int = 64
    occupancy_threshold: float = .85
    occupancy_softness: float = .04
    boundary_radius: int = 5
    update_strength: float = .35
    min_geometry_confidence: float = .75
    min_gate_score: float = .50
    max_changed_fraction: float = .10
    min_edge_ratio: float = .80
    stop_fraction: float = .001
    min_feedback_iou: float = .80
    calibration: str | None = None
    adapter_checkpoint: str | None = None
    allow_unvalidated_adapter: bool = False
    allow_cross_scene_adapter: bool = False

    @classmethod
    def from_dict(cls, values):
        obj = cls(**values)
        if any(type(getattr(obj,n)) is not bool for n in ('apply_geometry_updates','allow_unvalidated_adapter','allow_cross_scene_adapter')):
            raise ValueError('apply_geometry_updates phải là true hoặc false.')
        for name, low, high in (('max_rounds', 1, 3), ('min_donors', 3, 32), ('max_donors', 3, 32),
                ('feedback_size', 32, 512), ('ray_samples', 16, 256), ('boundary_radius', 1, 32)):
            value = getattr(obj, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'{name} phải là số nguyên từ {low} đến {high}.')
        for name in ('occupancy_threshold', 'occupancy_softness', 'update_strength',
                     'min_geometry_confidence', 'min_gate_score', 'max_changed_fraction',
                     'min_edge_ratio', 'stop_fraction', 'min_feedback_iou'):
            value = getattr(obj, name)
            if not np.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f'{name} phải thuộc (0,1].')
        if not np.isfinite(obj.min_angle_deg) or not 1 <= obj.min_angle_deg <= 90 or obj.max_donors < obj.min_donors:
            raise ValueError('Số donor hoặc góc tách camera không hợp lệ.')
        return obj


def optical_cues(image):
    """Explainable priors only; the reflection map is NOT reflection ground truth."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    edge = np.zeros_like(gray)
    for sigma in (0., 1., 2.):
        level = cv2.GaussianBlur(gray, (0, 0), sigma) if sigma else gray
        gradient = cv2.magnitude(cv2.Sobel(level, cv2.CV_32F, 1, 0), cv2.Sobel(level, cv2.CV_32F, 0, 1))
        edge = np.maximum(edge, gradient)
    edge /= max(float(np.percentile(edge, 99)), 1e-6)
    contrast = np.maximum(gray-cv2.GaussianBlur(gray, (0, 0), 5), 0)
    reflection = np.clip(4*contrast, 0, 1)*(1-hsv[:, :, 1]/255)*gray
    return np.clip(edge, 0, 1), reflection


def logit(p):
    p = np.clip(p, 1e-6, 1-1e-6)
    return np.log(p)-np.log1p(-p)


def boundary_band(mask, radius):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    m = np.uint8(mask)
    return cv2.dilate(m, kernel) != cv2.erode(m, kernel)


def boundary_score(mask, edge):
    contour = (mask > 0) & (cv2.erode(np.uint8(mask), np.ones((3, 3), np.uint8)) == 0)
    return float(edge[contour].mean()) if contour.any() else 0.


def refine_probability(initial, image, observed, geometry, confidence, options, quality=1.):
    """Bounded logit residual, edge guard and rollback; no learned ABR claim."""
    p = initial.copy()
    edges, reflection = optical_cues(image)
    silhouette = probability((geometry-options.occupancy_threshold)/options.occupancy_softness)
    known = (confidence >= options.min_geometry_confidence) & observed
    region = (initial > .1) | (known & (silhouette > .1))
    disagreement = np.abs(silhouette-p)
    uncertainty = np.clip(.4*(1-np.abs(2*p-1))+.4*confidence*disagreement
                          +.2*boundary_band(p > .5, options.boundary_radius), 0, 1)
    binary_agreement = 1-float(disagreement[known & region].mean()) if (known & region).any() else 0.
    gate = float(np.clip(.5*quality+.5*binary_agreement, 0, 1))
    rounds = []
    initial_mask = initial > .5
    union = (initial_mask | (silhouette > .5)) & observed
    feedback_iou = float(np.count_nonzero(initial_mask & (silhouette > .5) & observed)/max(1, np.count_nonzero(union)))
    active = known & boundary_band(initial_mask, options.boundary_radius)
    if gate >= options.min_gate_score and feedback_iou >= options.min_feedback_iou and active.any():
        for iteration in range(options.max_rounds):
            # Anchor each residual to the initial output; total drift is bounded.
            strength = options.update_strength*(iteration+1)/options.max_rounds
            candidate = p.copy()
            candidate[active] = probability((1-strength)*logit(initial[active]) + strength*logit(silhouette[active]))
            old, new = p > .5, candidate > .5
            change = np.count_nonzero(new != initial_mask)/max(1, np.count_nonzero(initial_mask))
            before = float(np.abs(p[active]-silhouette[active]).mean())
            after = float(np.abs(candidate[active]-silhouette[active]).mean())
            old_edge, new_edge = boundary_score(old, edges), boundary_score(new, edges)
            accepted = bool(new.any() and change <= options.max_changed_fraction and after < before
                            and new_edge+1e-6 >= options.min_edge_ratio*old_edge)
            changed = float(np.count_nonzero(new != old)/max(1, np.count_nonzero(old)))
            rounds.append({'round': iteration+1, 'accepted': accepted, 'changed_fraction': changed,
                'total_changed_fraction': float(change), 'geometry_residual_before': before,
                'geometry_residual_after': after, 'rgb_boundary_before': old_edge, 'rgb_boundary_after': new_edge})
            if not accepted:
                break
            p = candidate
            # Small probability updates may still cross .5 at a later round.
            if changed < options.stop_fraction and np.max(np.abs(p-initial)) < .001:
                break
    p[~observed] = 0
    aux = {'probability': p, 'initial_probability': initial, 'geometry': silhouette,
           'geometry_confidence': confidence, 'uncertainty': uncertainty,
           'optical_edge': edges, 'reflection_prior': reflection,
           'confidence': np.abs(2*p-1).astype(np.float32)}
    return p, aux, {'gate_score': gate, 'feedback_iou': feedback_iou,
                    'gate_role': 'external_geometry_proposal_only',
                    'sam2_memory_modified': False, 'rounds': rounds,
                    'changed_pixels': int(np.count_nonzero((p > .5) != initial_mask))}


class GeoTransSession:
    """Lazy session predictor. Cache key includes every donor RGB/ROI/pose."""
    multiview = True
    tta_mode = 'independent_lovo'

    def __init__(self, directory, records, intrinsics, volume, config, device='cpu', cancelled=None, progress=None):
        self.directory = Path(directory)
        self.records, self.intrinsics, self.volume = records, intrinsics, volume
        stride = config.get('reconstruction', {}).get('holdout_stride', 5)
        self.holdouts = {r['stem']: bool(r['geometry_holdout']) if r.get('geometry_holdout') is not None
            else bool(stride and len(records) >= 10 and r.get('sequence_index', i)%stride == stride-1)
            for i, r in enumerate(records)}
        if any(not np.isfinite(float(volume[key])) or float(volume[key]) <= 0 for key in ('radius_m', 'height_m')):
            raise ValueError('GeoTrans cần kích thước workspace dương và hữu hạn, đơn vị mét.')
        self.config, self.cancelled, self.progress = config, cancelled, progress
        self.options = GeoTransOptions.from_dict(config['segmentation'].get('geotrans', {}))
        self.base = FoundationSegmenter(config['segmentation'].get('foundation', {}), device, cancelled)
        self.adapter, self.adapter_info = None, None
        self.initial_signature = self.base.key
        if self.options.adapter_checkpoint:
            from transparent3d.geotrans_adapter import load_adapter
            path = Path(self.options.adapter_checkpoint)
            if not path.is_absolute():path = ROOT/path
            self.adapter, self.adapter_info = load_adapter(path, self.base.key, device,
                allow_unvalidated=self.options.allow_unvalidated_adapter)
            protocol=self.adapter_info.get('protocol',{})
            self.adapter_same_scene=False
            if protocol.get('input_mode')=='native_object_crop':
                expected=set(protocol.get('source_rgb_signatures',[]))
                actual=[hashlib.sha256((self.directory/'color'/(r['stem']+'.png')).read_bytes()).hexdigest() for r in records]
                self.adapter_same_scene=bool(expected and actual and all(s in expected for s in actual))
                if not self.adapter_same_scene and not self.options.allow_cross_scene_adapter:
                    raise ValueError('Adapter học riêng cảnh D455; cần allow_cross_scene_adapter tường minh để thử chuyển cảnh chưa kiểm chứng.')
            self.initial_signature = hashlib.sha256((self.base.key+self.adapter_info['sha256']).encode()).hexdigest()
        path = self.options.calibration
        if path and not Path(path).is_absolute():
            path = ROOT/path
        self.temperature, self.calibration = load_temperature(path, self.initial_signature)
        from transparent3d.scene import intrinsics_matrix
        self.K = intrinsics_matrix(intrinsics)
        self.distortion = np.asarray(intrinsics.get('coeffs', [0.]*5), np.float64)
        h = hashlib.sha256(VERSION.encode())
        h.update(json.dumps({'records': records, 'intrinsics': intrinsics, 'volume': volume,
             'options': asdict(self.options), 'calibration': self.calibration, 'base': self.base.key,
             'adapter': self.adapter_info,
             'holdout_stride': config.get('reconstruction', {}).get('holdout_stride', 5),
             'allow_estimated_poses': config.get('allow_estimated_poses', False)}, sort_keys=True).encode())
        # No labels, depth or previous mesh enters inference or its signature.
        for record in records:
            for folder in ('color', 'roi'):
                target = self.directory/folder/(record['stem']+'.png')
                h.update(folder.encode())
                h.update(hashlib.sha256(target.read_bytes()).digest() if target.is_file() else b'missing')
        self.key = h.hexdigest()
        self.data = None
        self.errors = {}
        self.auxiliary = {}
        self.input_loader = None  # Bound to AnnotationSession.inputs, retains current ROI rules.
        self.cache = ROOT/'outputs/.cache/geotrans'/self.key

    def check_cancelled(self):
        if self.cancelled and self.cancelled():
            raise InterruptedError('Đã dừng GeoTrans-SAM2.')

    def prepare(self):
        if self.data is not None:
            return
        data, observations = {}, []
        for index, record in enumerate(self.records):
            self.check_cancelled()
            name = record['stem']
            if self.progress:
                self.progress(index, len(self.records), 'SAM2 ban đầu '+name)
            try:
                image, roi, _ = self.input_loader(record)
                observed = roi > 0
                # Reuse base logits independently of changes in other views/poses.
                signature = hashlib.sha256(self.initial_signature.encode()+str(image.shape).encode()+image.tobytes()+roi.tobytes()).hexdigest()
                cache = ROOT/'outputs/.cache/geotrans_base'/signature
                if (cache/'metadata.json').is_file() and (cache/'probability.npz').is_file():
                    metadata = read_json(cache/'metadata.json')
                    raw = (cache/'probability.npz').read_bytes()
                    if hashlib.sha256(raw).hexdigest() != metadata.get('array_sha256'):
                        raise ValueError('Cache logits SAM2 đã thay đổi.')
                    with np.load(cache/'probability.npz', allow_pickle=False) as bundle:
                        p = bundle['probability'].copy()
                else:
                    _, metadata = self.base.segment(image, roi)
                    p = self.base.auxiliary['probability'].copy()
                    if self.adapter is not None:
                        if self.adapter_info.get('protocol',{}).get('input_mode')=='native_object_crop':
                            from transparent3d.geotrans_crop import infer_native_crop_adapter
                            p,_,abr=infer_native_crop_adapter(self.base,self.adapter,image,roi,metadata.get('instances',[]),
                                single_object=self.adapter_same_scene and self.adapter_info['protocol'].get('single_object_task',False))
                        else:
                            from transparent3d.geotrans_adapter import infer_adapter
                            boxes = [instance['box_xyxy'] for instance in metadata.get('instances', [])]
                            p, _, abr = infer_adapter(self.base, self.adapter, image, roi, boxes)
                        metadata = dict(metadata, adapter=self.adapter_info, abr=abr)
                    cache.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(cache/'probability.npz', probability=p)
                    metadata = dict(metadata, array_sha256=hashlib.sha256((cache/'probability.npz').read_bytes()).hexdigest())
                    write_json(cache/'metadata.json', metadata)
                if p.shape != roi.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
                    raise ValueError('Cache xác suất SAM2 không hợp lệ.')
                p = probability(logit(p), self.temperature)
                p[~observed] = 0
                quality = float(np.mean([.5*i['predicted_iou']+.5*i['stability'] for i in metadata.get('instances', [])])) if metadata.get('instances') else .5
                holdout = self.holdouts[name]
                pose_ok = (record.get('pose_valid') and record.get('pose_quality', {}).get('loop_consistency_ok') is not False
                           and (record.get('pose_source') in ('calibrated', 'robot_hand_eye', 'synthetic_ground_truth')
                                or self.config.get('allow_estimated_poses', False)))
                observation = None
                if pose_ok:
                    try:
                        observation = validated_observation(name, p, observed, record['T_cam_from_world'], quality, holdout)
                    except ValueError:
                        pose_ok = False
                if observation is not None:
                    observations.append(observation)
                data[name] = (p, image, observed, metadata, observation, quality)
            except (ValueError, OSError, RuntimeError, cv2.error) as exc:
                self.errors[name] = str(exc)
        frames = {r.get('pose_frame_id') for r in self.records if r.get('pose_valid') and r.get('pose_frame_id')}
        if len(frames) > 1:
            observations = []  # Never fuse different world frames.
        self.data, self.observations = data, observations

    def segment_record(self, record):
        self.check_cancelled()
        self.prepare()
        name = record['stem']
        if name in self.errors:
            raise ValueError(self.errors[name])
        p, image, observed, base_metadata, observation, quality = self.data[name]
        radius, height = float(self.volume['radius_m']), float(self.volume['height_m'])
        if observation is None or not self.observations:
            geometry, confidence = np.zeros_like(p), np.zeros_like(p)
            info = {'status': 'invalid_or_untrusted_pose', 'donors': []}
        else:
            geometry, confidence, info = lovo_feedback(observation, self.observations, self.K,
                [[-radius, -radius, 0.], [radius, radius, height]], self.options, self.distortion, self.cancelled,
                self.intrinsics.get('distortion_model', 'brown_conrady'))
        refined, aux, report = refine_probability(p, image, observed, geometry, confidence, self.options, quality)
        adapter_report = None
        if self.adapter is not None and self.adapter_info.get('protocol', {}).get('supports_geometry_feedback', False):
            from transparent3d.geotrans_adapter import infer_adapter
            boxes = [instance['box_xyxy'] for instance in base_metadata.get('instances', [])]
            proposed, adapter_aux, adapter_report = infer_adapter(self.base, self.adapter, image,
                np.uint8(observed)*255, boxes, aux['geometry'], confidence)
            # Learned residual remains bounded by the same image/geometry safety
            # checks as the analytic proposal. No implicit model activation.
            known = (confidence >= self.options.min_geometry_confidence) & observed
            change = np.count_nonzero((proposed > .5) != (p > .5))/max(1, np.count_nonzero(p > .5))
            before = float(np.abs(p[known]-aux['geometry'][known]).mean()) if known.any() else 0.
            after = float(np.abs(proposed[known]-aux['geometry'][known]).mean()) if known.any() else 1.
            accepted = bool(known.any() and after < before and change <= self.options.max_changed_fraction
                and boundary_score(proposed > .5, aux['optical_edge'])+1e-6
                    >= self.options.min_edge_ratio*boundary_score(p > .5, aux['optical_edge']))
            adapter_report = dict(adapter_report, geometry_refinement_accepted=accepted)
            aux.update(adapter_aux)
            if accepted:
                refined = proposed
                aux['probability'] = proposed
                aux['confidence'] = np.abs(2*proposed-1).astype(np.float32)
        report['changed_pixels'] = int(np.count_nonzero((refined > .5) != (p > .5)))
        proposed_changed = report['changed_pixels']
        aux['proposal_probability'] = refined.copy()
        if not self.options.apply_geometry_updates:
            refined = p.copy()
            aux['probability'] = refined
            aux['confidence'] = np.abs(2*refined-1).astype(np.float32)
        report.update(proposed_changed_pixels=proposed_changed,
                      changed_pixels=int(np.count_nonzero((refined > .5) != (p > .5))),
                      geometry_updates_applied=self.options.apply_geometry_updates,
                      proposal_requires_review=not self.options.apply_geometry_updates and proposed_changed > 0)
        mask = np.uint8(refined > .5)*255
        aux['boundary'] = ((mask > 0) & (cv2.erode(mask, np.ones((3, 3), np.uint8)) == 0)).astype(np.float32)
        # This raster labels connected components, NOT persistent multi-view IDs.
        aux['instances'] = cv2.connectedComponents(np.uint8(mask > 0), connectivity=8)[1].astype(np.uint16)
        self.auxiliary = aux
        issues = list(base_metadata.get('rgbd_selection_issues', []))
        if info['status'] != 'available':
            issues.append('GeoTrans giữ SAM2 ảnh: thiếu pose hoặc góc độc lập cho phản hồi 3D.')
        if report['proposal_requires_review']:
            issues.append('Đề xuất sửa mask theo hình học cần kiểm tra; đang giữ mask SAM2 ban đầu.')
        metadata = dict(base_metadata, method='geotrans_sam2', version=VERSION, model_signature=self.key,
            base_model_signature=self.base.key, confidence_calibrated=False,
            initial_probability_calibration=self.calibration, refined_probability_calibrated=False,
            adapter=self.adapter_info, learned_abr=adapter_report,
            camera_used_for_segmentation=info['status'] == 'available',
            human_reviewed=False, rgbd_selection_issues=issues,
            geometry_holdout=self.holdouts[name],
            base_instances=base_metadata.get('instances', []),
            instances=[{'instance_id': int(index), 'source': 'connected_component_of_union_mask'}
                       for index in np.unique(aux['instances']) if index],
            instance_count=int(aux['instances'].max()),
            instance_identity='per_image_connected_components_only',
            geotrans=dict(report, geometry=info, source_errors=self.errors,
                components={'frozen_image_sam2': 'active', 'BR_TEM': 'trained_adapter' if self.adapter is not None else 'not_trained_not_active',
                            'ABR': 'trained_adapter' if self.adapter is not None else 'analytic_residual_baseline', 'Cal_UA': 'active_uncertainty',
                            'Geo_MemGate': 'external_proposal_gate_not_video_memory',
                            'LOVO': 'immutable_initial_donors', 'D_MVC': 'existing_Transparent3DSDF_downstream'}))
        self.cache.mkdir(parents=True, exist_ok=True)
        write_json(self.cache/(name+'.json'), metadata)
        return mask, metadata
