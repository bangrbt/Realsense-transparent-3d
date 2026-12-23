"""Automatic per-view masks, kept separate from human-reviewed training labels."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

from transparent3d.geometry import workspace_roi
from transparent3d.scene import read_json, write_json, write_image, intrinsics_matrix
from transparent3d.segmentation import classical_segment, LearnedSegmenter, resolve_mask_checkpoint


def mask_context(image, roi, background, options, model_digest=None,background_valid=None,selection_digest=None,geometric=None):
    digest = hashlib.sha256(b'transparent3d-prediction-v6-hflip')
    for array in (image, roi, background,background_valid,geometric):
        if array is None: digest.update(b'none'); continue
        digest.update(str((array.shape,str(array.dtype))).encode()); digest.update(array.tobytes())
    digest.update(json.dumps({'options':options if model_digest is None else {'tta_mode':options.get('tta_mode','hflip')},'model':model_digest},sort_keys=True).encode())
    if selection_digest:digest.update(selection_digest.encode())
    return digest.hexdigest()


def prediction_index(directory):
    index = Path(directory)/'predictions.json'
    try:
        data = read_json(index) if index.is_file() else {}
        return data if isinstance(data,dict) else {}
    except (OSError,ValueError): return {}


def prediction_bundle_files(directory):
    """Fingerprint prepared inference inputs and mask/aux files for a later fit."""
    directory=Path(directory)
    files=[directory/n for n in ('frames.json','intrinsics.json','workspace.json','predictions.json')]
    for name in ('color','depth_raw','roi','predictions','contour_support'):
        files.extend(p for p in (directory/name).rglob('*') if p.is_file())
    return {str(path.relative_to(directory)):hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(files)}


def cached_prediction(directory, name, context):
    directory = Path(directory)
    entry = prediction_index(directory).get(name)
    if not isinstance(entry,dict) or entry.get('context_sha256') != context or not isinstance(entry.get('path'),str): return None
    path = directory/entry['path']
    mask = cv2.imread(str(path),0) if path.is_file() else None
    if mask is None or hashlib.sha256(mask.tobytes()).hexdigest()!=entry.get('mask_sha256'): return None
    return mask,dict(entry)


def display_prediction(directory,name,image):
    """Read the last saved overlay without fitting a model in the GUI thread.

    Display only. Reconstruction still validates the complete current context,
    including every RGB-D view and corrected pose, through cached_prediction.
    """
    entry=prediction_index(directory).get(name,{})
    if entry.get('image_sha256') and entry['image_sha256']!=hashlib.sha256(image.tobytes()).hexdigest():return None
    if not entry.get('context_sha256'):return None
    cached=cached_prediction(directory,name,entry['context_sha256'])
    return cached if cached is not None and cached[0].shape==image.shape[:2] else None


class AnnotationSession:
    def __init__(self,directory,config,checkpoint=None,device='cpu',pose_file=None,progress=None,cancelled=None):
        self.directory = Path(directory); self.config = config; self.device = device
        self.refined_poses=pose_file is not None
        checkpoint=resolve_mask_checkpoint(directory,checkpoint,config['segmentation'])
        self.records = read_json(pose_file or self.directory/'frames.json')
        self.intrinsics = read_json(self.directory/'intrinsics.json'); self.K = intrinsics_matrix(self.intrinsics)
        if self.intrinsics.get('rgb_available') is False:
            raise ValueError('Phiên chỉ có mask chuẩn, không có RGB thật. Chỉ dùng kiểm tra hình học với masks-dir tường minh, không chấm phân đoạn tự động.')
        self.volume = read_json(self.directory/'workspace.json') if (self.directory/'workspace.json').is_file() else config['workspace']
        self.checkpoint = str(checkpoint) if checkpoint else None
        self.model_digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() if checkpoint else None
        self.predictor = None
        from transparent3d.foundation_segmentation import enabled, FoundationSegmenter
        self.foundation_backend = enabled(config['segmentation'], checkpoint)
        if self.foundation_backend:
            if config['segmentation'].get('backend') == 'geotrans_sam2':
                from transparent3d.geotrans import GeoTransSession
                self.predictor = GeoTransSession(self.directory,self.records,self.intrinsics,self.volume,
                                                config,device,cancelled,progress)
                self.predictor.input_loader = self.inputs
            else:
                self.predictor = FoundationSegmenter(config['segmentation'].get('foundation', {}), device, cancelled)
            self.model_digest = self.predictor.key
        self.voter = None
        self.plane_reference=None;self.reference_checked=False;self.background_valid=None
        self.selector=None;self.selector_checked=False;self.selector_error=None
        self.selection_progress=progress;self.cancelled=cancelled
        names = [r['stem'] for r in self.records]
        if len(names)!=len(set(names)) or any(Path(n).name!=n or n in ('.','..') for n in names):
            raise ValueError('Tên view không hợp lệ hoặc bị trùng.')
        from transparent3d.contour_support import ContourSupport
        self.support=ContourSupport(self.directory,self.checkpoint,self.records,
                                    config.get('reconstruction',{}).get('holdout_stride',5))

    def automatic_selection(self):
        if self.checkpoint or self.foundation_backend:return None
        if self.selector_error:raise ValueError(self.selector_error)
        if not self.selector_checked:
            from transparent3d.automatic_rgbd import build_selector
            try:self.selector=build_selector(self.directory,self.records,self.K,self.intrinsics,self.volume,
                                            self.config,self.device,self.selection_progress,self.cancelled)
            except (ValueError,RuntimeError) as exc:
                self.selector_error=str(exc);raise
            self.selector_checked=True
            if self.selector is not None:
                write_json(self.directory/'automatic_selection/report.json',self.selector.report)
        return self.selector

    def inputs(self,record):
        name = record['stem']; image = cv2.imread(str(self.directory/'color'/f'{name}.png'))
        if image is None: raise ValueError(f'Không đọc được RGB {name}.')
        path = self.directory/'roi'/f'{name}.png'
        roi = cv2.imread(str(path),0) if path.is_file() else workspace_roi(image.shape[:2],np.asarray(record['T_cam_from_world']),
                self.K,float(self.volume['radius_m']),float(self.volume['height_m']))
        if self.refined_poses:
            from transparent3d.mask_regions import corrected_search_roi
            roi=corrected_search_roi(image.shape[:2],np.asarray(record['T_cam_from_world']),self.K,
                float(self.volume['radius_m']),float(self.volume['height_m']),roi)
        if roi is None or roi.shape!=image.shape[:2]: raise ValueError(f'ROI không khớp RGB {name}.')
        if record.get('user_box_xywh'):
            x,y,w,h = map(int,record['user_box_xywh']); selected = np.zeros_like(roi)
            selected[max(0,y):min(roi.shape[0],y+h),max(0,x):min(roi.shape[1],x+w)] = 255
            roi &= selected
        bg_path = self.directory/'background'/f'{name}.png'
        if not bg_path.is_file() and record.get('pose_source')=='synthetic_ground_truth': bg_path = self.directory/'background.png'
        background = cv2.imread(str(bg_path)) if bg_path.is_file() else None
        if background is not None and background.shape!=image.shape: raise ValueError(f'Nền không khớp RGB {name}.')
        self.background_valid=None
        selector=self.automatic_selection()
        if selector is None and background is None and self.checkpoint is None and not self.foundation_backend and self.config['segmentation'].get('projected_background',False):
            from transparent3d.background import build_background
            if not self.reference_checked:
                self.plane_reference=build_background(self.directory,self.K,self.intrinsics,self.records,self.config['segmentation']);self.reference_checked=True
            if self.plane_reference is not None:
                background,self.background_valid=self.plane_reference.project(image,record['T_cam_from_world'],roi)
        return image,roi,background

    def context(self,image,roi,background):
        return mask_context(image,roi,background,self.config['segmentation'],self.model_digest,self.background_valid,
                            self.voter.key if self.voter else self.selector.key if self.selector is not None else self.support.key)

    def predict(self,record,force=False):
        name = record['stem']; image,roi,background = self.inputs(record)
        geometric=None;maps={}
        if self.checkpoint:
            if self.predictor is None:self.predictor=LearnedSegmenter(self.checkpoint,self.device,tta_mode=self.config["segmentation"].get("tta_mode","hflip"))
            if getattr(self.predictor,"multiview",False) and self.voter is None:
                from transparent3d.edge_consensus import SessionHull
                self.voter = SessionHull(self.directory,self.records,self.K,self.intrinsics,self.volume,
                    self.config.get('reconstruction',{}).get('holdout_stride',5),self.model_digest+'-'+self.predictor.tta_mode)
            if self.predictor.model.input_channels==7:
                from transparent3d.zero_label import session_features
                geometric,maps=session_features(self.directory,record,self.records,
                    holdout_stride=self.config.get('reconstruction',{}).get('holdout_stride',5),geometric_schema=self.predictor.geometric_schema)
        context = mask_context(image,roi,background,self.config['segmentation'],self.model_digest,
            self.background_valid,self.voter.key if self.voter else self.selector.key if self.selector is not None else self.support.key,geometric)
        cached = None if force else cached_prediction(self.directory,name,context)
        if cached is not None: return cached
        if self.foundation_backend:
            if self.config['segmentation'].get('backend') == 'geotrans_sam2':
                mask,provenance = self.predictor.segment_record(record)
            else:
                mask,provenance = self.predictor.segment(image, roi)
        elif self.checkpoint:
            if self.predictor is None: self.predictor = LearnedSegmenter(self.checkpoint,self.device,tta_mode=self.config["segmentation"].get("tta_mode","hflip"))
            voting = self.voter.query(self.predictor,record,roi,self.cancelled) if self.voter else None
            mask,provenance = self.predictor.segment(image,roi,background,geometric,**({"voting":voting} if voting else {}))
            mask,provenance = self.support.apply(name,mask,roi,provenance)
        elif self.selector is not None:
            if name not in self.selector.masks:raise ValueError('Không dùng pose bị loại để phân đoạn đa góc.')
            mask=self.selector.masks[name].copy();mask[roi==0]=0
            provenance=dict(self.selector.metadata[name])
        elif self.background_valid is not None:
            from transparent3d.background import segment_reference
            mask,provenance=segment_reference(image,background,self.background_valid,roi,self.config['segmentation'])
        else:
            result = classical_segment(image,roi,self.config['segmentation'],background)
            mask,provenance = result.mask,result.provenance
        mask = np.uint8(mask>0)*255
        issues = []
        issues.extend(provenance.get('rgbd_selection_issues',[]))
        area = int(np.count_nonzero(mask))
        if area<self.config['segmentation'].get('min_area',100): issues.append('Mask quá nhỏ hoặc trống')
        if any(np.any(edge) for edge in (mask[0],mask[-1],mask[:,0],mask[:,-1])): issues.append('Mask chạm mép ảnh')
        if area>.95*max(1,np.count_nonzero(roi)): issues.append('Mask phủ gần hết ROI')
        if provenance.get('reference_valid_fraction_in_roi',1.)<.6:issues.append('Nền tham chiếu chưa phủ đủ vật ở góc này')
        if provenance.get('ambiguous_interiors'):issues.append('Cần phân biệt vùng kính trong với lỗ xuyên; kiểm tra topology')
        edge=(mask>0)&(cv2.erode(mask,np.ones((3,3),np.uint8))==0)
        boundary_contact=float(np.count_nonzero(edge&(cv2.distanceTransform(roi,cv2.DIST_L2,5)<=2))/max(1,np.count_nonzero(edge)))
        if boundary_contact>.15: issues.append('Mask bám mép ROI; kiểm tra nền và vị trí vật')
        from transparent3d.foundation_segmentation import mask_overlay
        overlay = mask_overlay(image, mask)
        metadata = dict(provenance,source='automatic_prediction',human_reviewed=False,
                        path=f'predictions/{name}.png',overlay_path=f'predictions/overlays/{name}.png',
                        context_sha256=context,mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                        image_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                        foreground_pixels=area,roi_boundary_contact=boundary_contact,needs_review_reasons=issues)
        if self.predictor is not None and self.predictor.auxiliary:
            folder=self.directory/'predictions/auxiliary';folder.mkdir(parents=True,exist_ok=True)
            path=folder/f'{name}.npz'
            auxiliary=dict(self.predictor.auxiliary)
            auxiliary.setdefault('confidence',maps.get('confidence',np.zeros(mask.shape,np.float32)))
            np.savez_compressed(path,**auxiliary)
            metadata['auxiliary_path']=str(path.relative_to(self.directory))
            metadata['auxiliary_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        for path,array in ((self.directory/metadata['path'],mask),(self.directory/metadata['overlay_path'],overlay)):
            pending = path.with_name(path.stem+'.pending.png'); write_image(pending,array); pending.replace(path)
        predictions = prediction_index(self.directory)
        predictions[name] = metadata; write_json(self.directory/'predictions.json',predictions)
        return mask,metadata


def predict_session(directory,config,checkpoint=None,device='cpu',progress=None,cancelled=None,pose_file=None):
    session = AnnotationSession(directory,config,checkpoint,device,pose_file,
        progress=(lambda i,n,phase:progress(i,n,'RGB-D '+phase)) if progress else None,cancelled=cancelled)
    report = {'predicted':0,'reviewed_preserved':0,'needs_review':0,'failed':{},'cancelled':False}
    total = len(session.records)
    for index,record in enumerate(session.records,1):
        if cancelled and cancelled(): report['cancelled']=True; break
        name = record['stem']
        labels = (read_json(session.directory/'labels.json') if (session.directory/'labels.json').exists() else {}) if not config.get('ignore_manual_labels',False) else {}
        label = labels.get(name,{})
        if label.get('source')=='manual' and label.get('human_reviewed'):
            path = session.directory/label['path']; saved = cv2.imread(str(path),0) if path.is_file() else None
            image = cv2.imread(str(session.directory/'color'/f'{name}.png'))
            if saved is None or image is None or saved.shape != image.shape[:2]:
                report['failed'][name] = 'Nhãn đã kiểm tra bị thiếu hoặc hỏng; không ghi đè bằng dự đoán.'
            else: report['reviewed_preserved']+=1
        else:
            try:
                _,metadata = session.predict(record)
                report['predicted']+=1
                if metadata['needs_review_reasons']: report['needs_review']+=1
            except InterruptedError:
                report["cancelled"] = True
                break
            except (OSError,ValueError,RuntimeError,cv2.error) as exc: report['failed'][name]=str(exc)
        if progress: progress(index,total,name)
    write_json(session.directory/'prediction_report.json',report)
    return report
