"""Image search regions remain conservative under corrected camera poses.

This is a 2D segmentation margin, never a change to metric workspace bounds.
Neither manual masks nor predicted masks are consulted.
"""
import cv2
import numpy as np
from transparent3d.geometry import workspace_roi


def corrected_search_roi(shape,pose,K,radius,height,capture_roi=None,padding_fraction=.04):
    projected=workspace_roi(shape,pose,K,radius,height)
    if capture_roi is not None:
        if capture_roi.shape!=tuple(shape):raise ValueError('ROI capture không khớp RGB.')
        projected|=np.uint8(capture_roi>0)*255
    yy,xx=np.nonzero(projected)
    if not len(xx):raise ValueError('Vùng tìm vật nằm ngoài ảnh sau hiệu chỉnh pose.')
    pad=max(4,int(np.ceil(padding_fraction*max(np.ptp(xx)+1,np.ptp(yy)+1))))
    return cv2.dilate(projected,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*pad+1,2*pad+1)))
