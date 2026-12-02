"""Automatic per-view masks, kept separate from human-reviewed training labels."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

from transparent3d.geometry import workspace_roi
from transparent3d.scene import read_json, write_json, write_image, intrinsics_matrix
from transparent3d.segmentation import classical_segment, LearnedSegmenter, resolve_mask_checkpoint


def mask_context(image, roi, background, options, model_digest=None,background_valid=None):
    digest = hashlib.sha256(b'transparent3d-prediction-v3')
    for array in (image, roi, background,background_valid):
        if array is None: digest.update(b'none'); continue
        digest.update(str((array.shape,str(array.dtype))).encode()); digest.update(array.tobytes())
    digest.update(json.dumps({'options':options if model_digest is None else {},'model':model_digest},sort_keys=True).encode())
    return digest.hexdigest()


def prediction_index(directory):
    index = Path(directory)/'predictions.json'
    try:
        data = read_json(index) if index.is_file() else {}
        return data if isinstance(data,dict) else {}
    except (OSError,ValueError): return {}


def cached_prediction(directory, name, context):
    directory = Path(directory)
    entry = prediction_index(directory).get(name)
    if not isinstance(entry,dict) or entry.get('context_sha256') != context or not isinstance(entry.get('path'),str): return None
    path = directory/entry['path']
    mask = cv2.imread(str(path),0) if path.is_file() else None
    if mask is None or hashlib.sha256(mask.tobytes()).hexdigest()!=entry.get('mask_sha256'): return None
    return mask,dict(entry)


class AnnotationSession:
    def __init__(self,directory,config,checkpoint=None,device='cpu',pose_file=None):
        self.directory = Path(directory); self.config = config; self.device = device
        self.refined_poses=pose_file is not None
        checkpoint=resolve_mask_checkpoint(directory,checkpoint,config['segmentation'])
        self.records = read_json(pose_file or self.directory/'frames.json')
        self.intrinsics = read_json(self.directory/'intrinsics.json'); self.K = intrinsics_matrix(self.intrinsics)
        self.volume = read_json(self.directory/'workspace.json') if (self.directory/'workspace.json').is_file() else config['workspace']
        self.checkpoint = str(checkpoint) if checkpoint else None
        self.model_digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() if checkpoint else None
        self.predictor = None
        self.plane_reference=None;self.reference_checked=False;self.background_valid=None
        names = [r['stem'] for r in self.records]
        if len(names)!=len(set(names)) or any(Path(n).name!=n or n in ('.','..') for n in names):
            raise ValueError('Tên view không hợp lệ hoặc bị trùng.')

    def inputs(self,record):
        name = record['stem']; image = cv2.imread(str(self.directory/'color'/f'{name}.png'))
        if image is None: raise ValueError(f'Không đọc được RGB {name}.')
        path = self.directory/'roi'/f'{name}.png'
        roi = cv2.imread(str(path),0) if path.is_file() else workspace_roi(image.shape[:2],np.asarray(record['T_cam_from_world']),
                self.K,float(self.volume['radius_m']),float(self.volume['height_m']))
        if self.refined_poses:
            roi=workspace_roi(image.shape[:2],np.asarray(record['T_cam_from_world']),self.K,float(self.volume['radius_m']),float(self.volume['height_m']))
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
        if background is None and self.checkpoint is None and self.config['segmentation'].get('projected_background',False):
            from transparent3d.background import build_background
            if not self.reference_checked:
                self.plane_reference=build_background(self.directory,self.K,self.intrinsics,self.records,self.config['segmentation']);self.reference_checked=True
            if self.plane_reference is not None:
                background,self.background_valid=self.plane_reference.project(image,record['T_cam_from_world'],roi)
        return image,roi,background

    def context(self,image,roi,background):
        return mask_context(image,roi,background,self.config['segmentation'],self.model_digest,self.background_valid)

    def predict(self,record,force=False):
        name = record['stem']; image,roi,background = self.inputs(record)
        context = self.context(image,roi,background)
        cached = None if force else cached_prediction(self.directory,name,context)
        if cached is not None: return cached
        if self.checkpoint:
            if self.predictor is None: self.predictor = LearnedSegmenter(self.checkpoint,self.device)
            mask,provenance = self.predictor.segment(image,roi,background)
        elif self.background_valid is not None:
            from transparent3d.background import segment_reference
            mask,provenance=segment_reference(image,background,self.background_valid,roi,self.config['segmentation'])
        else:
            result = classical_segment(image,roi,self.config['segmentation'],background)
            mask,provenance = result.mask,result.provenance
        mask = np.uint8(mask>0)*255
        issues = []
        area = int(np.count_nonzero(mask))
        if area<self.config['segmentation'].get('min_area',100): issues.append('Mask quá nhỏ hoặc trống')
        if any(np.any(edge) for edge in (mask[0],mask[-1],mask[:,0],mask[:,-1])): issues.append('Mask chạm mép ảnh')
        if area>.95*max(1,np.count_nonzero(roi)): issues.append('Mask phủ gần hết ROI')
        if provenance.get('reference_valid_fraction_in_roi',1.)<.6:issues.append('Nền tham chiếu chưa phủ đủ vật ở góc này')
        if provenance.get('ambiguous_interiors'):issues.append('Cần phân biệt vùng kính trong với lỗ xuyên; kiểm tra topology')
        edge=(mask>0)&(cv2.erode(mask,np.ones((3,3),np.uint8))==0)
        boundary_contact=float(np.count_nonzero(edge&(cv2.distanceTransform(roi,cv2.DIST_L2,5)<=2))/max(1,np.count_nonzero(edge)))
        if boundary_contact>.15: issues.append('Mask bám mép ROI; kiểm tra nền và vị trí vật')
        overlay = image.copy(); inside = mask>0
        overlay[inside] = (.55*overlay[inside]+.45*np.array([20,220,250])).astype(np.uint8)
        metadata = dict(provenance,source='automatic_prediction',human_reviewed=False,
                        path=f'predictions/{name}.png',overlay_path=f'predictions/overlays/{name}.png',
                        context_sha256=context,mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                        foreground_pixels=area,roi_boundary_contact=boundary_contact,needs_review_reasons=issues)
        for path,array in ((self.directory/metadata['path'],mask),(self.directory/metadata['overlay_path'],overlay)):
            pending = path.with_name(path.stem+'.pending.png'); write_image(pending,array); pending.replace(path)
        predictions = prediction_index(self.directory)
        predictions[name] = metadata; write_json(self.directory/'predictions.json',predictions)
        return mask,metadata


def predict_session(directory,config,checkpoint=None,device='cpu',progress=None,cancelled=None,pose_file=None):
    session = AnnotationSession(directory,config,checkpoint,device,pose_file)
    report = {'predicted':0,'reviewed_preserved':0,'needs_review':0,'failed':{},'cancelled':False}
    total = len(session.records)
    for index,record in enumerate(session.records,1):
        if cancelled and cancelled(): report['cancelled']=True; break
        name = record['stem']
        labels = read_json(session.directory/'labels.json') if (session.directory/'labels.json').exists() else {}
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
            except (OSError,ValueError,RuntimeError,cv2.error) as exc: report['failed'][name]=str(exc)
        if progress: progress(index,total,name)
    write_json(session.directory/'prediction_report.json',report)
    return report
