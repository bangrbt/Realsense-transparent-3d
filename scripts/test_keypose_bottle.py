#!/usr/bin/env python3
"""Evaluate our fixed MaskNet on official single-bottle KeyPose samples.

Downloads DATA only when --download is explicit. No KeyPose code or trained
weights are downloaded. The public GitHub sample has no depth, so geometry
channels are explicitly dropped, not synthesized from masks or opaque GT.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import cv2
import numpy as np
from transparent3d.geometric_features import local_rgb_gradient
from transparent3d.segmentation import LearnedSegmenter
from transparent3d.scene import read_json,write_json,write_image
from transparent3d.config import select_device

REVISION='e4457e70f7cfca98524233b4d703f180ed130afb'
FOLDER='keypose/data/bottle_0/texture_5_pose_0'
STEMS=('000001','000002','000003')
SOURCE='https://sites.google.com/view/keypose/home'


def download_samples(output):
    output=Path(output);files=[]
    names=[stem+suffix for stem in STEMS for suffix in ('_L.png','_L.pbtxt','_mask.png','_border.png')]+['data_params.pbtxt']
    def fetch(name):
        relative=f'{FOLDER}/{name}'
        url=f'https://raw.githubusercontent.com/google-research/google-research/{REVISION}/{relative}'
        request=urllib.request.Request(url,headers={'User-Agent':'Transparent3D-single-object-evaluation/1.0'})
        with urllib.request.urlopen(request,timeout=45) as response:data=response.read(8*1024**2+1)
        if len(data)>8*1024**2:raise ValueError('Data member exceeds 8 MiB; abort.')
        target=output/relative;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.read_bytes()!=data:raise ValueError('Existing source differs; refusing overwrite.')
        if not target.exists():target.write_bytes(data)
        return dict(path=relative,url=url,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    with ThreadPoolExecutor(max_workers=4) as pool:files=list(pool.map(fetch,names))
    manifest=dict(dataset='KeyPose Transparent Object Dataset official repository samples',object_id='bottle_0',
        sequence='texture_5_pose_0',source_url=SOURCE,revision=REVISION,files=files,
        downloaded_bytes=sum(row['bytes'] for row in files),sample_count=3,
        role='evaluation_only_no_training',publisher_mask_ground_truth=True,raw_depth_available=False,
        license='CC-BY-4.0',license_url='https://creativecommons.org/licenses/by/4.0/',
        attribution='Xingyu Liu, Rico Jonschkowski, Anelia Angelova, Kurt Konolige; KeyPose, CVPR 2020.',
        pretrained_weights_downloaded=False,
        object_material='transparent bottle; glass composition not independently certified')
    write_json(output/'provenance.json',manifest)
    return manifest


def metadata_roi(text,shape):
    # kp_target precedes the auxiliary projected targets. Use only its supplied
    # 2D keypoints; never inspect the segmentation mask to locate/crop the object.
    main=text.split('proj_targets',1)[0]
    pairs=re.findall(r'keypoints\s*\{\s*u:\s*([-+0-9.eE]+)\s*v:\s*([-+0-9.eE]+)',main)
    if len(pairs)<2:raise ValueError('KeyPose sample lacks its two target keypoints.')
    xy=np.asarray(pairs,float)
    if not np.isfinite(xy).all():raise ValueError('Nonfinite target keypoints.')
    extent=max(float(np.ptp(xy,axis=0).max()),24.)
    lower=np.floor(xy.min(0)-extent*1.5).astype(int)
    upper=np.ceil(xy.max(0)+extent*1.5).astype(int)
    h,w=shape;x0,y0=np.maximum(lower,[0,0]);x1,y1=np.minimum(upper,[w,h])
    if x1<=x0 or y1<=y0:raise ValueError('Metadata ROI lies outside the image.')
    return int(x0),int(y0),int(x1),int(y1)


def rgb_only_features(image):
    rgb,gradient=local_rgb_gradient(image)
    # This is the same missing-channel mode trained with channel dropout. Zero
    # does not mean measured, hole-free depth: availability is recorded below.
    empty=np.zeros((*image.shape[:2],3),np.float32)
    return np.concatenate((rgb,gradient[...,None],empty),-1).transpose(2,0,1)


def scores(prediction,truth):
    pred=prediction>0;target=truth>0
    if pred.shape!=target.shape or not target.any():raise ValueError('Scoring requires a nonempty same-size publisher mask.')
    tp=int((pred&target).sum());fp=int((pred&~target).sum());fn=int((~pred&target).sum())
    return dict(iou=tp/max(1,tp+fp+fn),dice=2*tp/max(1,2*tp+fp+fn),
                precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                true_positive_pixels=tp,false_positive_pixels=fp,false_negative_pixels=fn,
                predicted_pixels=int(pred.sum()),ground_truth_pixels=int(target.sum()))


def evaluate(data,checkpoint,output,device='cpu'):
    data=Path(data);output=Path(output);checkpoint=Path(checkpoint)
    if output.resolve()==data.resolve() or data.resolve() in output.resolve().parents:
        raise ValueError('Keep predictions outside downloaded raw data.')
    manifest=read_json(data/'provenance.json')
    for row in manifest['files']:
        path=data/row['path']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError(f'Source bytes changed: {path}')
    checkpoint_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    predictor=LearnedSegmenter(checkpoint,select_device(device))
    if predictor.model.input_channels!=7:raise ValueError('This diagnostic expects the current 7-channel MaskNet.')
    protocols={name:{} for name in ('full_frame','metadata_loose_roi')};panels={name:[] for name in protocols}
    for stem in STEMS:
        folder=data/FOLDER;image=cv2.imread(str(folder/f'{stem}_L.png'))
        if image is None:raise ValueError('Missing RGB sample.')
        features=rgb_only_features(image)
        box=metadata_roi((folder/f'{stem}_L.pbtxt').read_text(),image.shape[:2])
        roi=np.zeros(image.shape[:2],np.uint8);x0,y0,x1,y1=box;roi[y0:y1,x0:x1]=255
        for protocol,selected in (('full_frame',np.full_like(roi,255)),('metadata_loose_roi',roi)):
            started=time.perf_counter();mask,origin=predictor.segment(image,selected,geometric=features)
            duration=time.perf_counter()-started
            # Only now read the GT mask for scoring/visualization.
            truth=cv2.imread(str(folder/f'{stem}_mask.png'),0)
            if truth is None:raise ValueError('Missing publisher mask.')
            row=scores(mask,truth);row.update(seconds=duration,provenance=origin,
                roi_from_ground_truth_keypoints=protocol=='metadata_loose_roi',
                segmentation_gt_used_for_inference=False,
                metadata_roi_contains_all_gt=not bool(truth[roi==0].any()) if protocol=='metadata_loose_roi' else None)
            protocols[protocol][stem]=row
            write_image(output/protocol/'masks'/f'{stem}.png',mask)
            overlay=image.copy();color=np.zeros_like(image)
            color[(mask>0)&(truth>0)]=[0,210,0]  # TP green
            color[(mask>0)&(truth==0)]=[0,0,255] # FP red
            color[(mask==0)&(truth>0)]=[255,210,0] # FN cyan
            error=(mask>0)|(truth>0);overlay[error]=np.uint8(.45*image[error]+.55*color[error])
            write_image(output/protocol/'overlays'/f'{stem}.png',overlay)
            # Zoom box is visualization/metadata only, shared across protocols.
            crops=[image[y0:y1,x0:x1],cv2.cvtColor(truth[y0:y1,x0:x1],cv2.COLOR_GRAY2BGR),overlay[y0:y1,x0:x1]]
            tiles=[cv2.resize(crop,(320,320),interpolation=cv2.INTER_NEAREST if i==1 else cv2.INTER_LINEAR) for i,crop in enumerate(crops)]
            panel=np.concatenate(tiles,axis=1);header=np.full((44,960,3),245,np.uint8)
            cv2.putText(header,f'{stem} | {protocol} | IoU {row["iou"]:.3f} | RGB / publisher GT / prediction errors',
                (8,28),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,20,20),1,cv2.LINE_AA)
            panels[protocol].append(np.concatenate((header,panel),axis=0))
    for protocol,rows in protocols.items():
        write_image(output/f'{protocol}_comparison.jpg',np.concatenate(panels[protocol],axis=0))
    summary={name:{key:float(np.mean([r[key] for r in rows.values()])) for key in ('iou','dice','precision','recall')}
             for name,rows in protocols.items()}
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==checkpoint_hash
    report=dict(dataset=manifest,checkpoint=str(checkpoint),checkpoint_sha256=checkpoint_hash,
        checkpoint_image_size=predictor.size,threshold=predictor.probability_threshold,
        protocols=protocols,summary=summary,device=device,
        training_or_threshold_updates=False,external_pretrained_weights_used=False,
        available_input_channels=['locally_normalized_RGB','Sobel_gradient'],
        dropped_input_channels=['homography_residual','depth_hole','signed_plane_difference'],
        missing_depth_encoded_as_channel_dropout=True,
        table_plane_estimated=False,poses_invented=False,marker_detection_used=False,
        marker_note='Publisher photographs contain fiducials; our evaluation does not detect them or use their poses.',
        scope='Three closely spaced views of one object; RGB-only missing-channel diagnostic, not full RGB-D or 3D evaluation.',
        limitations=['No raw depth in official GitHub sample. Full dataset download returned HTTP 403.',
                     'Metadata ROI uses publisher target keypoints: conditional/oracle localization, not fully automatic detection.',
                     'Object is transparent; its glass composition is not independently certified.'])
    write_json(output/'report.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data/public/keypose_bottle0_sample_20261219')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'models/transparent3d_mask_multitask.pt')
    parser.add_argument('--out',type=Path,default=ROOT/'outputs/experiments/keypose_bottle0_20261219')
    parser.add_argument('--download',action='store_true');parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=parser.parse_args()
    if args.download:download_samples(args.data)
    report=evaluate(args.data,args.checkpoint,args.out,args.device)
    print(json.dumps(dict(summary=report['summary'],report=str(args.out/'report.json')),indent=2))


if __name__=='__main__':main()
