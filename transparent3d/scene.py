"""Calibrated scene loading and provenance, without implicit mask/model reuse."""
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json
import tempfile
import cv2
import numpy as np

from transparent3d.geometry import validate_pose, workspace_roi
from transparent3d.segmentation import classical_segment, LearnedSegmenter, resolve_mask_checkpoint


@dataclass
class View:
    name: str
    image: np.ndarray
    mask: np.ndarray
    pose: np.ndarray
    provenance: dict
    pose_source: str = 'calibrated'
    pose_quality: dict = field(default_factory=dict)
    sequence_index: int | None = None
    depth_m: np.ndarray | None = None
    valid_mask: np.ndarray | None = None  # Observed pixels; occluded regions can be unknown.
    normal: np.ndarray | None = None
    boundary: np.ndarray | None = None
    feature_confidence: np.ndarray | None = None
    geometry_holdout: bool | None = None  # Immutable split carried through QC/rejections.
    segmentation_probability: np.ndarray | None = None
    probability_valid_mask: np.ndarray | None = None


@dataclass
class Scene:
    K: np.ndarray
    views: list
    radius: float
    height: float
    pose_refinement: dict = field(default_factory=dict)
    geometry_bounds: tuple | None = None  # Training-derived local center/half-extent, never CAD.
    auto_qc: dict = field(default_factory=dict)


def intrinsics_matrix(data):
    K = np.array([[data['fx'], 0., data['cx']], [0., data['fy'], data['cy']], [0., 0., 1.]], np.float64)
    if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError('Nội tại camera không hợp lệ.')
    return K


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,prefix='.'+path.name,suffix='.tmp',delete=False) as stream:
            temporary = Path(stream.name); stream.write(payload)
        temporary.replace(path)
    finally:
        if temporary is not None: temporary.unlink(missing_ok=True)


def write_image(path, image):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(path),image): raise OSError(f"Không lưu được ảnh: {path}")


def load_scene(directory, config, masks_dir=None, checkpoint=None, device='cpu', artifacts=None, pose_file=None,qc_report_only=False,mask_metadata=None,excluded=None):
    from transparent3d.annotations import cached_prediction, mask_context
    directory = Path(directory)
    if mask_metadata is not None and masks_dir is None:raise ValueError('Metadata mask cần thư mục mask cung cấp tường minh.')
    if masks_dir is None:checkpoint=resolve_mask_checkpoint(directory,checkpoint,config['segmentation'])
    intrinsics = read_json(directory/'intrinsics.json')
    if intrinsics.get('rgb_available') is False and masks_dir is None:
        raise ValueError('Dữ liệu chỉ có mask chuẩn, không có RGB; không dùng làm đầu vào phân đoạn tự động.')
    K = intrinsics_matrix(intrinsics)
    records = read_json(pose_file or directory/'frames.json')
    if not isinstance(records, list):
        raise ValueError('frames.json phải là danh sách các view đã ghi.')
    names = [r['stem'] for r in records]
    if len(set(names)) != len(names) or any(Path(n).name != n or n in ('.', '..') for n in names):
        raise ValueError('Tên view phải duy nhất và không chứa đường dẫn.')
    frame_ids = {r.get('pose_frame_id') for r in records if r.get('pose_valid') and r.get('pose_frame_id')}
    if len(frame_ids) > 1:
        raise ValueError('Các view thuộc nhiều hệ tọa độ. Đổi pose về một world frame trước khi ghép.')
    labels = (read_json(directory/'labels.json') if (directory/'labels.json').is_file() else {}) if not config.get('ignore_manual_labels',False) else {}
    radius = float(config['workspace']['radius_m']); height = float(config['workspace']['height_m'])
    # New captures can record tighter calibrated workspace dimensions explicitly.
    if (directory/'workspace.json').is_file():
        volume = read_json(directory/'workspace.json'); radius = float(volume['radius_m']); height = float(volume['height_m'])
    if min(radius, height) <= 0:
        raise ValueError('Kích thước vùng quét phải dương.')
    predictor = LearnedSegmenter(checkpoint, device,tta_mode=config["segmentation"].get("tta_mode","hflip")) if checkpoint else None
    from transparent3d.contour_support import ContourSupport
    support=ContourSupport(directory,checkpoint,records,config.get('reconstruction',{}).get('holdout_stride',5))
    model_digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() if checkpoint else None
    external_session = None
    from transparent3d.foundation_segmentation import enabled
    if masks_dir is None and enabled(config['segmentation'], checkpoint) and any(
            labels.get(r['stem'], {}).get('source') != 'manual' for r in records):
        from transparent3d.annotations import AnnotationSession
        external_session = AnnotationSession(directory, config, checkpoint, device, pose_file)
        model_digest = external_session.model_digest
    voter = None
    if masks_dir is None and predictor is not None and getattr(predictor,"multiview",False):
        from transparent3d.edge_consensus import SessionHull
        voter = SessionHull(directory,records,K,intrinsics,dict(radius_m=radius,height_m=height),
                            config.get('reconstruction',{}).get('holdout_stride',5),model_digest+'-'+predictor.tta_mode)
    views = []; rejected = {}
    plane_reference=None;reference_checked=False
    selector=None
    if masks_dir is None and checkpoint is None and external_session is None and any(
            r.get('pose_valid') and labels.get(r['stem'],{}).get('source')!='manual' for r in records):
        from transparent3d.automatic_rgbd import build_selector
        selector=build_selector(directory,records,K,intrinsics,{'radius_m':radius,'height_m':height},config,device)
        if selector is not None and artifacts:write_json(Path(artifacts)/'automatic_selection/report.json',selector.report)
    for sequence_index,record in enumerate(records):
        name = record['stem']
        if not record.get('pose_valid', False):
            rejected[name] = record.get('pose_quality',{}).get('reason','Thiếu pose hợp lệ'); continue
        pose_source = record.get('pose_source', 'unknown')
        if (pose_source not in ('calibrated', 'robot_hand_eye', 'synthetic_ground_truth')
                and not config.get('allow_estimated_poses', False)):
            rejected[name] = 'Pose chỉ là ước lượng/chưa rõ nguồn; cần hiệu chuẩn hoặc chọn allow-estimated-poses tường minh'; continue
        if record.get('pose_quality',{}).get('loop_consistency_ok') is False:
            rejected[name] = 'Tracking nền không nhất quán khi khép vòng; cần quét lại hoặc hiệu chuẩn robot'; continue
        if excluded and name in excluded: rejected[name] = excluded[name]; continue
        pose = validate_pose(record['T_cam_from_world'])
        image = cv2.imread(str(directory/'color'/f'{name}.png'))
        if image is None:
            raise ValueError(f'Thiếu ảnh RGB {name}')
        roi_path = directory/'roi'/f'{name}.png'
        roi = cv2.imread(str(roi_path), 0) if roi_path.is_file() else workspace_roi(image.shape[:2], pose, K, radius, height)
        if pose_file is not None:
            from transparent3d.mask_regions import corrected_search_roi
            roi=corrected_search_roi(image.shape[:2],pose,K,radius,height,roi)
        if record.get('user_box_xywh'):
            x, y, w, h = map(int, record['user_box_xywh'])
            selected = np.zeros(image.shape[:2], np.uint8)
            selected[max(0, y):min(image.shape[0], y+h), max(0, x):min(image.shape[1], x+w)] = 255
            roi = cv2.bitwise_and(roi, selected)
        background_path = directory/'background'/f'{name}.png'
        if not background_path.is_file() and pose_source == 'synthetic_ground_truth': background_path = directory/'background.png'
        background = cv2.imread(str(background_path)) if background_path.is_file() else None
        background_valid=None
        if (selector is None and external_session is None and background is None and checkpoint is None and masks_dir is None and not (name in labels and labels[name].get('source')=='manual')
                and config['segmentation'].get('projected_background',False)):
            from transparent3d.background import build_background
            if not reference_checked:
                plane_reference=build_background(directory,K,intrinsics,records,config['segmentation']);reference_checked=True
            if plane_reference is not None:background,background_valid=plane_reference.project(image,pose,roi)
        cached = None;geometric=None
        if predictor is not None and predictor.model.input_channels==7:
            from transparent3d.zero_label import session_features
            geometric,_=session_features(directory,record,records,holdout_stride=config.get('reconstruction',{}).get('holdout_stride',5),geometric_schema=predictor.geometric_schema)
        if masks_dir is None and not (name in labels and labels[name].get('source')=='manual'):
            cached = cached_prediction(directory,name,mask_context(image,roi,background,config['segmentation'],model_digest,background_valid,
                voter.key if voter else selector.key if selector is not None else support.key,geometric))
        if masks_dir is not None:
            path = Path(masks_dir)/f'{name}.png'
            if not path.is_file():
                raise ValueError(f'Thiếu mask cung cấp tường minh: {path}')
            mask = cv2.imread(str(path), 0)
            provenance = {'method': 'explicit_user_mask', 'path': str(path)}
            if mask_metadata is not None:
                provenance=dict(mask_metadata[name])
                if mask is None or hashlib.sha256(mask.tobytes()).hexdigest()!=provenance.get('mask_sha256'):
                    raise ValueError(f'Mask đã lưu không khớp metadata: {name}')
        elif name in labels and labels[name].get('source') == 'manual':
            mask = cv2.imread(str(directory/labels[name]['path']), 0)
            provenance = dict(labels[name], method='user_reviewed_manual_label')
        elif cached is not None:
            mask,provenance = cached
        elif external_session is not None:
            mask,provenance = external_session.predict(record)
        elif selector is not None:
            mask=selector.masks[name].copy();mask[roi==0]=0
            provenance=dict(selector.metadata[name],source='automatic_prediction',human_reviewed=False)
        elif predictor is not None:
            voting = voter.query(predictor,record,roi) if voter else None
            mask, provenance = predictor.segment(image, roi, background,geometric,**({"voting":voting} if voting else {}))
            mask, provenance = support.apply(name,mask,roi,provenance)
        elif background_valid is not None:
            from transparent3d.background import segment_reference
            mask,provenance=segment_reference(image,background,background_valid,roi,config['segmentation'])
        else:
            result = classical_segment(image, roi, config['segmentation'], background)
            mask, provenance = result.mask, result.provenance
            if artifacts:
                target = Path(artifacts)/'features'/name; target.mkdir(parents=True, exist_ok=True)
                for label, array in [('canny', result.edges), ('sobel', result.gradient),
                                     ('background_difference', result.difference), ('threshold', result.threshold),
                                     ('mask', mask), ('overlay', result.overlay)]:
                    cv2.imwrite(str(target/f'{label}.png'), array)
        if mask is None or mask.shape != image.shape[:2]:
            raise ValueError(f'Mask {name} không khớp ảnh RGB.')
        mask = np.uint8(mask > 0)
        auxiliary={}
        aux_path=provenance.get('auxiliary_path')
        if aux_path:
            path=directory/aux_path
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=provenance.get('auxiliary_sha256'):
                raise ValueError(f'Bản đồ normal/boundary bị thiếu hoặc thay đổi: {name}')
            with np.load(path,allow_pickle=False) as data:auxiliary={key:data[key].copy() for key in data.files}
        elif predictor is not None and geometric is not None:auxiliary=dict(predictor.auxiliary)
        depth=None
        if config.get('reconstruction',{}).get('depth_weight',0)>0 and (directory/'depth_raw'/f'{name}.png').is_file():
            depth=cv2.imread(str(directory/'depth_raw'/f'{name}.png'),-1)
            if depth is None or depth.shape!=mask.shape:raise ValueError(f'Depth {name} không khớp RGB.')
            scale=intrinsics.get('depth_scale')
            if scale is None or not np.isfinite(scale) or scale<=0:raise ValueError('Depth scale missing/invalid; cannot use depth constraints.')
            depth=depth.astype(np.float32)*float(scale)
        distortion = np.asarray(intrinsics.get('coeffs', [0.]*5), np.float64)
        if np.any(distortion):
            h, w = mask.shape
            if config['segmentation'].get('backend') == 'geotrans_sam2':
                from transparent3d.geotrans_geometry import camera_pixels
                yy, xx = np.mgrid[:h, :w]
                rays = np.stack(((xx-K[0, 2])/K[0, 0], (yy-K[1, 2])/K[1, 1], np.ones((h, w))), -1)
                pixels = camera_pixels(rays.reshape(-1, 3), K, distortion,
                                       intrinsics.get('distortion_model', 'brown_conrady')).reshape(h, w, 2)
                mx, my = pixels[:, :, 0].astype(np.float32), pixels[:, :, 1].astype(np.float32)
            else:
                mx, my = cv2.initUndistortRectifyMap(K, distortion, None, K, (w, h), cv2.CV_32FC1)
            mask = cv2.remap(mask, mx, my, cv2.INTER_NEAREST)
            image = cv2.remap(image, mx, my, cv2.INTER_LINEAR)
            if depth is not None:depth=cv2.remap(depth,mx,my,cv2.INTER_NEAREST)
            for key,array in auxiliary.items():
                auxiliary[key]=(np.stack([cv2.remap(c,mx,my,cv2.INTER_LINEAR) for c in array]) if array.ndim==3 else cv2.remap(array,mx,my,cv2.INTER_LINEAR))
            roi = cv2.remap(roi, mx, my, cv2.INTER_NEAREST)
        if mask.sum() < config['segmentation'].get('min_area', 100):
            rejected[name] = 'Mask quá nhỏ; kiểm tra ảnh đặc trưng hoặc gán nhãn thủ công'; continue
        partial=any(np.any(edge) for edge in (mask[0], mask[-1], mask[:, 0], mask[:, -1]))
        if partial:
            if record.get('allow_partial_silhouette') is True and pose_source=='calibrated':
                provenance['partial_image_silhouette']=True
            else:rejected[name] = 'Vật chạm mép ảnh'; continue
        provenance['mask_sha256'] = hashlib.sha256(mask.tobytes()).hexdigest()
        stride=int(config.get('reconstruction',{}).get('holdout_stride',5))
        locked_split=record.get('geometry_holdout')
        if locked_split is None and stride and len(records)>=10:
            locked_split=record.get('sequence_index',sequence_index)%stride==stride-1
        views.append(View(name, image, mask, pose, provenance, pose_source, record.get('pose_quality',{}),record.get('sequence_index',sequence_index),depth,
                          normal=auxiliary.get('normal'),boundary=auxiliary.get('boundary'),feature_confidence=auxiliary.get('confidence'),
                          geometry_holdout=locked_split,
                          segmentation_probability=auxiliary.get('probability'),
                          probability_valid_mask=np.uint8(roi > 0) if 'probability' in auxiliary else None))
    if artifacts:
        write_json(Path(artifacts)/'input_rejections.json', rejected)
    if len(views) < 3:
        reasons = '; '.join(sorted(set(rejected.values())))
        raise ValueError(f'Chỉ có {len(views)} view hợp lệ, cần ≥3 góc. {reasons}')
    refinement_path=Path(pose_file) if pose_file else None
    saved_refinement=directory/'processing/pose_refinement/refined_frames.json'
    if refinement_path is None and saved_refinement.is_file() and saved_refinement.read_bytes()==(directory/'frames.json').read_bytes():
        refinement_path=saved_refinement
    refinement=read_json(refinement_path.parent/'report.json') if refinement_path and (refinement_path.parent/'report.json').is_file() else {}
    scene=Scene(K, views, radius, height,refinement)
    qc=config.get('auto_qc',{})
    coarse=Path(qc['mesh']) if qc.get('mesh') else directory/'reconstruction/mesh.ply'
    if qc.get('enabled',False) and coarse.is_file():
        import open3d as o3d
        from transparent3d.auto_qc import check_scene
        qc=dict(qc,holdout_stride=config.get('reconstruction',{}).get('holdout_stride',5))
        scene,report=check_scene(scene,o3d.io.read_triangle_mesh(str(coarse)),qc,
            directory/'processing/auto_qc.json',mesh_path=coarse)
        scene.auto_qc=report
        if artifacts:write_json(Path(artifacts)/'auto_qc.json',report)
        if not report['safe_to_optimize'] and not qc_report_only:
            raise ValueError('Auto-QC đã loại góc kém nhưng độ phủ còn lại không an toàn. '+ ' '.join(report['warnings']))
    return scene
