"""Inspectible image processing and optional use of our own trained image model."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np


def resolve_mask_checkpoint(directory,checkpoint,options):
    if checkpoint: return str(checkpoint)
    if not options.get('use_scene_model',True): return None
    directory=Path(directory);manifest=directory/'segmentation_model.json'
    if not manifest.is_file(): return None
    data=json.loads(manifest.read_text(encoding='utf-8'))
    if data.get('format')!='transparent3d-scene-mask-v1': raise ValueError('Sai định dạng model phân đoạn của phiên.')
    path=directory/data['checkpoint']
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=data.get('sha256'):
        raise ValueError('Model của phiên bị thiếu hoặc đã đổi. Huấn luyện lại hoặc bỏ chọn dùng mạng của phiên.')
    return str(path)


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
    if np.count_nonzero(mask) > 30:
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
    def __init__(self, checkpoint, device):
        import torch
        from transparent3d.networks import Transparent3DMaskNet
        self.device = device
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state.get('format') != Transparent3DMaskNet.format_name or state.get('pretrained_weights_used') is not False:
            raise ValueError('Chỉ nhận checkpoint Transparent3DMaskNet được huấn luyện bởi dự án này.')
        self.model = Transparent3DMaskNet().to(device)
        self.model.load_state_dict(state['state_dict'], strict=True)
        self.model.eval()
        self.size = state['image_size']
        self.checkpoint = str(checkpoint)
        self.data_origin = state.get('data_origin','unknown')
        self.topology_prior=state.get('topology_prior','preserve_all')
        self.probability_threshold=float(state.get('probability_threshold',.5))
        if not 0<self.probability_threshold<1: raise ValueError('Ngưỡng model không hợp lệ.')

    def segment(self, bgr, roi, background=None):
        import torch
        if roi is None or roi.shape != bgr.shape[:2]: raise ValueError('ROI không khớp RGB.')
        if background is not None and background.shape != bgr.shape: raise ValueError('Nền không khớp RGB.')
        x0,y0,x1,y1 = roi_bounds(roi)
        cropped = bgr[y0:y1,x0:x1]
        reference = background[y0:y1,x0:x1] if background is not None else None
        with torch.inference_mode():
            values = torch.tensor(feature_tensor(cropped,self.size,reference)[None],device=self.device)
            prediction = self.model(values).sigmoid()[0,0].cpu().numpy()
        probability = np.zeros(bgr.shape[:2],np.float32)
        probability[y0:y1,x0:x1] = cv2.resize(prediction,(x1-x0,y1-y0))
        mask = np.uint8((probability>=self.probability_threshold)&(roi>0))*255
        mask=clean_scene_mask(mask,self.topology_prior)
        return mask, {'method':'own_Transparent3DMaskNet','checkpoint':self.checkpoint,
                      'data_origin':self.data_origin,
                      'probability_threshold':self.probability_threshold,
                      'topology_prior':self.topology_prior,
                      'pretrained_weights_used':False,'background_supplied':background is not None,
                      'input_crop_xywh':[x0,y0,x1-x0,y1-y0]}
