"""Inspectible image processing and optional use of our own trained image model."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np


def resolve_mask_checkpoint(directory,checkpoint,options):
    from transparent3d.model_review import reject_revoked_checkpoint
    if checkpoint:
        reject_revoked_checkpoint(checkpoint)
        return str(checkpoint)
    directory=Path(directory);manifest=directory/'segmentation_model.json'
    if options.get('use_scene_model',True) and manifest.is_file():
        data=json.loads(manifest.read_text(encoding='utf-8'))
        if data.get('format')!='transparent3d-scene-mask-v1': raise ValueError('Sai định dạng model phân đoạn của phiên.')
        path=directory/data['checkpoint']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=data.get('sha256'):
            raise ValueError('Model của phiên bị thiếu hoặc đã đổi. Huấn luyện lại hoặc bỏ chọn dùng mạng của phiên.')
        reject_revoked_checkpoint(path)
        return str(path)
    # Explicit project checkpoints and opted-in scene models retain priority.
    # The external branch must not accidentally resolve to the own default file.
    if options.get('backend') in ('grounded_sam2', 'geotrans_sam2'):
        return None
    automatic=options.get('automatic_checkpoint')
    if automatic:
        from transparent3d.config import ROOT
        candidate=Path(automatic)
        if not candidate.is_absolute():candidate=ROOT/candidate
        report=candidate.with_suffix('.json')
        if candidate.is_file() and report.is_file():
            metadata=json.loads(report.read_text())
            groups=metadata.get('protocol',{}).get('object_ids',{})
            train=set(groups.get('train',[]));validation=set(groups.get('validation',[]));test=set(groups.get('test',[]))
            independent=bool(train and validation and test and not(train&validation or train&test or validation&test))
            if (independent and metadata.get('test_used_for_model_selection') is False
                and metadata.get('public_validation_iou',0)>=options.get('automatic_model_min_iou',.8)
                and metadata.get('checkpoint_sha256')==hashlib.sha256(candidate.read_bytes()).hexdigest()):
                reject_revoked_checkpoint(candidate)
                return str(candidate)
    return None


def clean_scene_mask(mask,topology_prior='preserve_all'):
    """Only a scene taught with single, hole-free masks gets this cleanup."""
    mask=np.uint8(mask>0)*255
    if topology_prior!='single_solid' or not mask.any(): return mask
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    largest=int(stats[1:,cv2.CC_STAT_AREA].max())
    retained=np.zeros_like(mask)
    for index in range(1,count):
        if stats[index,cv2.CC_STAT_AREA]>=max(6,.005*largest): retained[labels==index]=255
    padded=cv2.copyMakeBorder(retained,1,1,1,1,cv2.BORDER_CONSTANT,value=0)
    flood=padded.copy();cv2.floodFill(flood,None,(0,0),255)
    return retained|cv2.bitwise_not(flood)[1:-1,1:-1]


@dataclass
class Segmentation:
    mask: np.ndarray
    edges: np.ndarray
    gradient: np.ndarray
    difference: np.ndarray
    threshold: np.ndarray
    overlay: np.ndarray
    provenance: dict


def roi_bounds(roi, margin_fraction=.08):
    if roi is None or roi.ndim != 2 or np.count_nonzero(roi)<20:
        raise ValueError('Cần ROI chứa vật để giữ độ phân giải phân đoạn.')
    yy,xx = np.nonzero(roi); h,w = roi.shape
    margin = max(3,int(np.ceil(max(np.ptp(xx)+1,np.ptp(yy)+1)*margin_fraction)))
    return max(0,int(xx.min())-margin),max(0,int(yy.min())-margin),min(w,int(xx.max())+1+margin),min(h,int(yy.max())+1+margin)


def feature_tensor(bgr, size, background=None):
    image = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)/255.
    edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 35, 110).astype(np.float32)/255.
    difference = np.zeros((size, size), np.float32)
    if background is not None:
        if background.shape != bgr.shape: raise ValueError('Nền trống không khớp RGB.')
        reference = cv2.resize(background, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)/255.
        delta = image.astype(np.float32)/255.-reference
        delta -= np.median(delta.reshape(-1, 3), axis=0)
        difference = np.linalg.norm(delta, axis=-1)/np.sqrt(3.)
    return np.concatenate((rgb, edges[..., None], difference[..., None]), -1).transpose(2, 0, 1)


def classical_segment(bgr, roi, options, background=None, foreground=None, negative=None):
    """Background difference + local contrast + edges + seeded GrabCut.

    GrabCut estimates a new color mixture from THIS image. It is a classical
    graph-cut algorithm, not a downloaded or pretrained segmentation network.
    Preserve separated objects; fill only small holes, retaining handle holes.
    """
    if roi is None or roi.shape != bgr.shape[:2] or np.count_nonzero(roi) < 20:
        raise ValueError('Cần ROI hợp lệ giới hạn vùng vật, không phải toàn bộ phòng.')
    roi = np.uint8(roi > 0)*255
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, options.get('canny_low', 35), options.get('canny_high', 110))
    dx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0); dy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1)
    magnitude = cv2.normalize(cv2.magnitude(dx, dy), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if background is not None:
        if background.shape != bgr.shape:
            raise ValueError('Ảnh nền trống phải cùng kích thước và camera cố định.')
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        reference = cv2.cvtColor(background, cv2.COLOR_BGR2LAB).astype(np.float32)
        # Estimate exposure shift using pixels outside the user workspace.
        outside = roi == 0
        if outside.any():
            lab -= np.median((lab-reference)[outside], axis=0)
        difference = np.linalg.norm(lab-reference, axis=-1)
    else:
        difference = np.abs(gray.astype(np.float32)-cv2.GaussianBlur(gray, (0, 0), 9).astype(np.float32))*2
    difference = np.clip(difference, 0, 255).astype(np.uint8)
    threshold = np.uint8((difference >= options.get('difference_threshold', 18)) & (roi > 0))*255
    evidence = cv2.bitwise_or(threshold, cv2.bitwise_and(edges, roi))
    k = int(options.get('closing_size', 5)) | 1
    closed = cv2.morphologyEx(evidence, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    # Flood-fill only enclosed edge regions; the workspace border is not an object edge.
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(gray)
    if hierarchy is not None:
        for i, contour in enumerate(contours):
            if hierarchy[0, i, 3] == -1 and cv2.contourArea(contour) >= options.get('min_area', 100):
                cv2.drawContours(mask, [contour], -1, 255, -1)
        for i, contour in enumerate(contours):
            if hierarchy[0, i, 3] >= 0 and cv2.contourArea(contour) > max(40, .08*np.count_nonzero(mask)):
                cv2.drawContours(mask, [contour], -1, 0, -1)
    mask[roi == 0] = 0
    # Require seeds; do not manufacture a full foreground silhouette from a blank ROI.
    if np.count_nonzero(mask) > 30 and options.get('rgb_refinement','geometric')=='grabcut':
        labels = np.full(gray.shape, cv2.GC_BGD, np.uint8)
        labels[roi > 0] = cv2.GC_PR_BGD
        labels[mask > 0] = cv2.GC_PR_FGD
        sure = cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0
        labels[sure] = cv2.GC_FGD
        if foreground is not None:
            labels[foreground > 0] = cv2.GC_FGD
        if negative is not None:
            labels[negative > 0] = cv2.GC_BGD
        if (labels == cv2.GC_FGD).any() and (labels == cv2.GC_BGD).any():
            cv2.setRNGSeed(17)
            cv2.grabCut(bgr, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_MASK)
            mask = np.uint8((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD))*255
    if foreground is not None:
        mask[foreground > 0] = 255
    if negative is not None:
        mask[negative > 0] = 0
    mask[roi == 0] = 0
    overlay = bgr.copy()
    overlay[mask > 0] = (.6*overlay[mask > 0]+.4*np.array([0, 200, 255])).astype(np.uint8)
    cv2.drawContours(overlay, cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 255, 255), 1)
    return Segmentation(mask, edges, magnitude, difference, threshold, overlay,
                        {'method': 'local_classical_image_processing', 'pretrained_weights_used': False,
                         'background_supplied': background is not None,
                         'manual_strokes': foreground is not None or negative is not None})


class LearnedSegmenter:
    def __init__(self, checkpoint, device, tta_mode=None):
        import torch
        from transparent3d.networks import mask_model_from_state
        self.device = device
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.model = mask_model_from_state(state).to(device)
        self.model.eval()
        self.size = state['image_size']
        self.checkpoint = str(checkpoint)
        self.data_origin = state.get('data_origin','unknown')
        self.real_glass_generalization_verified=bool(state.get('real_glass_generalization_verified',False))
        self.preprocessing=state.get('preprocessing','native_features_v1')
        self.geometric_schema=state.get('geometric_schema','table_homography_v1')
        self.normal_supervision_available=state.get('normal_supervision_available',True)
        self.inference_fusion=state.get('inference_fusion','single')
        self.topology_prior=state.get('topology_prior','preserve_all')
        self.probability_threshold=float(state.get('probability_threshold',.5))
        self.native = None
        self.native_policy = state.get('native_policy')
        if self.native_policy is not None:
            from transparent3d.real_masks import SCHEMA
            if (self.native_policy not in (SCHEMA,'rgb_gradient_global_context_v2') or self.geometric_schema!='rgb_only_v1'
                    or 'native_stage' not in state or self.normal_supervision_available):
                raise ValueError('Invalid native RGB checkpoint schema')
        self.frozen_weight = state.get('frozen_tta_weight')
        if self.frozen_weight is not None and (
                self.geometric_schema != 'rgbd_reprojection_v1' or not 0<=self.frozen_weight<=1
                or not self.model.multitask or 'native_stage' in state):
            raise ValueError('Invalid frozen ensemble')
        self.split_sha256 = state.get('split_sha256')
        if 'native_stage' in state:
            self.native = mask_model_from_state(state['native_stage']).to(device).eval()
            if self.native.input_channels != 7 or not self.native.multitask or not self.model.multitask:
                raise ValueError('Invalid two-stage network')
        if self.native_policy=='rgb_gradient_global_context_v2':
            self.native.global_context=True
            self.native.residual_bound=float(state.get('residual_bound',4.))
            if not 0<self.native.residual_bound<=8:
                raise ValueError('Invalid residual limit')
        if self.native is not None and state.get("ablation")=="disable_native_residual":
            self.native.residual_bound=0.
        self.tta_mode=tta_mode or state.get('tta_mode','hflip')
        if self.tta_mode not in ('none','hflip','legacy_multiscale'):
            raise ValueError('Invalid TTA mode')
        self.model.tta_mode=self.tta_mode
        if self.native is not None:self.native.tta_mode=self.tta_mode
        self.model.coarse_window=int(state.get('coarse_window',0))
        if self.model.coarse_window and self.model.coarse_window<32:
            raise ValueError('Invalid coarse window')
        self.coarse=None
        if 'coarse_rgb_checkpoint' in state:
            coarse=state['coarse_rgb_checkpoint']
            if any(c.get('geometric_schema')!='rgb_only_v1' or c.get('normal_supervision_available',True)
                   or c.get('preprocessing')!='canonical_model_pixels_v2' or c.get('inference_fusion')!='single'
                   for c in (state,coarse)):
                raise ValueError('Chỉ kết hợp hai MaskNet RGB cùng chuẩn, không dùng normal.')
            self.coarse=mask_model_from_state(coarse).to(device).eval()
            self.coarse_size=coarse['image_size']
        self.multiview = self.native is not None or self.frozen_weight is not None
        self.auxiliary={}
        if not 0<self.probability_threshold<1: raise ValueError('Ngưỡng model không hợp lệ.')

    def segment(self, bgr, roi, background=None, geometric=None, *, voting=None):

        import torch
        if roi is None or roi.shape != bgr.shape[:2]: raise ValueError('ROI không khớp RGB.')
        if background is not None and background.shape != bgr.shape: raise ValueError('Nền không khớp RGB.')
        x0,y0,x1,y1 = roi_bounds(roi)
        if self.multiview:
            from transparent3d.edge_model import coarse, refine
            from transparent3d.edge_consensus import snap, combine, instances
            if geometric is None:
                geometric = np.zeros((7,*roi.shape),np.float32)
            centers, support = voting if voting is not None else ((),None)
            if self.native_policy is not None:
                from transparent3d.real_masks import proposal, native
                proposals = proposal(self.model,bgr,roi,self.size)
                out, crops = native(self.native,bgr,roi,proposals,centers)
                fusion = self.native_policy
            elif self.native is not None:
                proposals = coarse(self.model,bgr,geometric,roi,self.size)
                out, crops = refine(self.native,bgr,geometric,roi,proposals,centers)
                fusion = 'native_two_stage_flip'
            else:
                from transparent3d.frozen_edges import ensemble
                out = ensemble(self,bgr,geometric,roi,self.frozen_weight)
                crops, fusion = [], 'frozen_multiscale_flip'
            self.auxiliary = dict(boundary=out[1:2])
            if self.normal_supervision_available:
                self.auxiliary['normal'] = out[2:]
            raw = out[0]>=self.probability_threshold
            if self.native_policy is not None or self.frozen_weight is not None:
                from transparent3d.real_masks import safe_vote
                mask = safe_vote(raw,out[0],out[1],support) & (roi>0)
            else:
                snapped = snap(bgr,out[0],out[1])
                mask = combine(snapped,support,out[0],out[1]) & (roi>0)
            self.auxiliary['instances'] = instances(mask,centers)
            return np.uint8(mask)*255, dict(method='own_Transparent3DMaskNet',checkpoint=self.checkpoint,
                data_origin=self.data_origin,pretrained_weights_used=False,normal_predictions_exported=self.normal_supervision_available,
                real_glass_generalization_verified=self.real_glass_generalization_verified,
                preprocessing=self.preprocessing,geometric_schema=self.geometric_schema,
                probability_threshold=self.probability_threshold,inference_fusion=fusion,
                crops=crops,centers=len(centers),consensus=support is not None,changed_pixels=int((mask!=raw).sum()))
        if self.model.input_channels==7 and self.model.multitask and self.coarse is None and self.tta_mode!='none':
            from transparent3d.frozen_edges import ensemble
            if geometric is None:
                if self.geometric_schema!='rgb_only_v1':
                    raise ValueError('Multichannel MaskNet requires aligned sensor maps')
                geometric=np.zeros((7,*roi.shape),np.float32)
            if self.geometric_schema=='rgb_only_v1':
                geometric=geometric.copy();geometric[4:]=0
            values=ensemble(self,bgr,geometric,roi,.5 if self.inference_fusion=='mean_rgb_rgbd' else 1.)
            self.auxiliary=dict(boundary=values[1:2])
            if self.normal_supervision_available:self.auxiliary['normal']=values[2:]
            mask=np.uint8((values[0]>=self.probability_threshold)&(roi>0))*255
            return clean_scene_mask(mask,self.topology_prior),dict(method='own_Transparent3DMaskNet',
                checkpoint=self.checkpoint,data_origin=self.data_origin,
                real_glass_generalization_verified=self.real_glass_generalization_verified,
                preprocessing=self.preprocessing,geometric_schema=self.geometric_schema,
                normal_predictions_exported=self.normal_supervision_available,
                inference_fusion=self.inference_fusion,tta_mode=self.tta_mode,
                probability_threshold=self.probability_threshold,topology_prior=self.topology_prior,
                pretrained_weights_used=False,background_supplied=background is not None,
                input_crop_xywh=[x0,y0,x1-x0,y1-y0])
        cropped = bgr[y0:y1,x0:x1]
        reference = background[y0:y1,x0:x1] if background is not None else None
        if self.model.input_channels==7:
            if geometric is None and self.geometric_schema=='rgb_only_v1':geometric=np.zeros((7,*bgr.shape[:2]),np.float32)
            if geometric is None or geometric.shape!=(7,*bgr.shape[:2]):
                raise ValueError('MaskNet đa kênh cần RGB-D/homography theo cùng tọa độ ảnh.')
            from transparent3d.mask_features import prepare_mask_features
            values=prepare_mask_features(bgr,geometric,self.size,(x0,y0,x1,y1),self.preprocessing)
            if self.geometric_schema=='rgb_only_v1':values[4:]=0
        else:values=feature_tensor(cropped,self.size,reference)
        with torch.inference_mode():
            from transparent3d.mask_inference import run_mask_model
            if self.coarse is not None:
                def mirrored(model,features):
                    inputs=torch.tensor(features[None],device=self.device)
                    out=model(torch.cat([inputs,inputs.flip(-1)]))
                    return {k:(out[k][:1].sigmoid()+out[k][1:].flip(-1).sigmoid())*.5
                            for k in ('mask','boundary')}
                low=prepare_mask_features(bgr,geometric,self.coarse_size,(x0,y0,x1,y1),self.preprocessing)
                low[4:]=0
                first=mirrored(self.coarse,low)
                second=mirrored(self.model,values)
                def combine(key):
                    maps=[cv2.resize(v[key][0,0].cpu().numpy(),(x1-x0,y1-y0)) for v in (first,second)]
                    return (maps[0]+maps[1])*.5
                prediction=combine('mask')
                boundary=np.zeros((1,*bgr.shape[:2]),np.float32)
                boundary[0,y0:y1,x0:x1]=combine('boundary')
                self.auxiliary={'boundary':boundary}
                output=None
            else:
                probability,output=run_mask_model(self.model,torch.tensor(values[None],device=self.device),self.inference_fusion)
                prediction = probability[0,0].cpu().numpy()
                self.auxiliary={}
            if isinstance(output,dict):
                for name in ('boundary','normal'):
                    if name=='normal' and not self.normal_supervision_available:continue
                    small=(output[name].sigmoid() if name=='boundary' else output[name])[0].cpu().numpy()
                    full=np.zeros((small.shape[0],*bgr.shape[:2]),np.float32)
                    for c in range(len(small)):full[c,y0:y1,x0:x1]=cv2.resize(small[c],(x1-x0,y1-y0))
                    if name=='normal':full/=np.maximum(np.linalg.norm(full,axis=0,keepdims=True),1e-8)
                    self.auxiliary[name]=full
        probability = np.zeros(bgr.shape[:2],np.float32)
        probability[y0:y1,x0:x1] = cv2.resize(prediction,(x1-x0,y1-y0))
        mask = np.uint8((probability>=self.probability_threshold)&(roi>0))*255
        mask=clean_scene_mask(mask,self.topology_prior)
        return mask, {'method':'own_Transparent3DMaskNet','checkpoint':self.checkpoint,
                      'data_origin':self.data_origin,
                      'real_glass_generalization_verified':self.real_glass_generalization_verified,
                      'preprocessing':self.preprocessing,
                      'geometric_schema':self.geometric_schema,
                      'normal_predictions_exported':bool('normal' in self.auxiliary),
                      'tta_mode':self.tta_mode,
                      'inference_fusion':'mean_two_scale_flip_rgb' if self.coarse is not None else self.inference_fusion,
                      'probability_threshold':self.probability_threshold,
                      'topology_prior':self.topology_prior,
                      'pretrained_weights_used':False,'background_supplied':background is not None,
                      'input_crop_xywh':[x0,y0,x1-x0,y1-y0]}
