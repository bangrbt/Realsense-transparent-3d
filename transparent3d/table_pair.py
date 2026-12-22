"""Zero-label image-pair CLI for an empty table and an occupied view."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from transparent3d.scene import write_image, write_json
from transparent3d.zero_label import reference_mask


def subtract(image, reference, out, box=None, handheld=False, strict_qc=False, table_box=None):
    current = cv2.imread(str(image))
    empty = cv2.imread(str(reference))
    if current is None or empty is None or current.shape!=empty.shape:
        raise ValueError('Use two readable, equal-size BGR images')
    h,w = current.shape[:2]
    if handheld and box is None:
        raise ValueError('Specify a workspace box to exclude the object from ORB')
    x,y,bw,bh = box or (0,0,w,h)
    if min(x,y)<0 or min(bw,bh)<1 or x+bw>w or y+bh>h:
        raise ValueError('Workspace outside image')
    roi = np.zeros((h,w),np.uint8)
    roi[y:y+bh,x:x+bw] = 255
    if strict_qc:
        from transparent3d.table_dataset import evidence,box_mask
        mask,confidence,info=evidence(current,empty,roi,box_mask(roi.shape,table_box),handheld)
        info['assumed_input_raster']='already rectified pinhole images'
    else:
        mask,confidence,info = reference_mask(current,empty,roi,handheld)
        info['qc_status']='legacy_unverified'
    out.mkdir(parents=True,exist_ok=False)
    write_image(out/'mask.png',mask)
    write_image(out/'confidence.png',np.uint8(np.round(confidence*255)))
    overlay=cv2.addWeighted(current,.6,cv2.applyColorMap(np.uint8(np.clip(confidence,0,1)*255),cv2.COLORMAP_VIRIDIS),.4,0)
    cv2.drawContours(overlay,cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(0,0,255),1)
    write_image(out/'overlay.jpg',overlay)
    write_json(out/'pair.json',dict(info,image=str(image),reference=str(reference),workspace=box))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('image','reference','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--handheld',action='store_true')
    parser.add_argument('--strict-qc',action='store_true')
    parser.add_argument('--table-box',nargs=4,type=int)
    parser.add_argument('--box',nargs=4,type=int,metavar=('X','Y','W','H'))
    subtract(**vars(parser.parse_args()))
