"""Versioned model-pixel preprocessing shared by training and inference.

Physical maps stay in source pixels/meters until resizing. RGB normalization
and Sobel must run AFTER the model crop is resized; otherwise an HD frame and
a 64-pixel training render describe different spatial frequency bands.
"""
import cv2
import numpy as np
from transparent3d.geometric_features import local_rgb_gradient

CANONICAL='canonical_model_pixels_v2'
LEGACY='native_features_v1'


def prepare_mask_features(image,geometric,size,bounds=None,version=CANONICAL):
    if geometric is None or geometric.shape!=(7,*image.shape[:2]):
        raise ValueError('MaskNet cần 7 kênh theo cùng tọa độ RGB.')
    if version not in (LEGACY,CANONICAL):raise ValueError('Không nhận dạng schema tiền xử lý MaskNet.')
    h,w=image.shape[:2];x0,y0,x1,y1=bounds or (0,0,w,h)
    if not (0<=x0<x1<=w and 0<=y0<y1<=h):raise ValueError('Crop đặc trưng nằm ngoài ảnh.')
    if version==LEGACY:
        return np.stack([cv2.resize(c[y0:y1,x0:x1],(size,size)) for c in geometric]).astype(np.float32)
    resized=cv2.resize(image[y0:y1,x0:x1],(size,size),interpolation=cv2.INTER_AREA)
    rgb,gradient=local_rgb_gradient(resized)
    auxiliary=[]
    for channel in (4,5,6):
        value=cv2.resize(geometric[channel,y0:y1,x0:x1],(size,size),interpolation=cv2.INTER_AREA)
        auxiliary.append(value)
    auxiliary[0]=np.clip(auxiliary[0],0,1)
    auxiliary[1]=np.clip(auxiliary[1],0,1) # area fraction of missing depth, not false measurements
    auxiliary[2]=np.clip(auxiliary[2]/.3,-1,1) # meters -> fixed dimensionless range
    result=np.concatenate((rgb,gradient[...,None],np.stack(auxiliary,-1)),-1).transpose(2,0,1).astype(np.float32)
    if not np.isfinite(result).all():raise ValueError('Đặc trưng MaskNet chứa NaN/Inf.')
    return result
