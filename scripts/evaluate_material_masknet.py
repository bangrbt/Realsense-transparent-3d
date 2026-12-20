#!/usr/bin/env python3
"""Score a fixed own-trained MaskNet on a declared, object-disjoint source.

No fitting, threshold search, GT-derived ROI or connected-component selection.
RGB-only baseline is scored separately because its geometry schema differs.
"""
import argparse
import hashlib
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS','4')
import cv2
import numpy as np
import torch
from transparent3d.material_training import public_rows,evaluate,source_metadata
from transparent3d.networks import mask_model_from_state
from transparent3d.mask_features import prepare_mask_features
from transparent3d.mask_inference import run_mask_model
from transparent3d.scene import read_json,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--role',choices=['validation','test'],required=True);parser.add_argument('--baseline',type=Path)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    digest=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest();report=read_json(args.checkpoint.with_suffix('.json'))
    if digest!=report['checkpoint_sha256']:raise ValueError('Checkpoint khác bản đã chọn bằng validation.')
    source,metadata=source_metadata(args.source);protocol=report['protocol']
    if set(metadata['model_list'])!=set(protocol['object_ids'][args.role]):raise ValueError('Nguồn không khớp split đã khóa.')
    if set(metadata['model_list'])&set(protocol['object_ids']['train']):raise ValueError('Trùng vật train.')
    rows=public_rows(args.source,args.role,Path('outputs/.cache/material_features_v1'))
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=True);model=mask_model_from_state(state).to(args.device).eval()
    result=dict(checkpoint=str(args.checkpoint),checkpoint_sha256=digest,role=args.role,source=str(args.source),
        protocol=protocol,all_source_views_included=True,evaluation_max_edge_pixels=640,
        threshold=.5,GT_used_for_ROI_or_prediction=False,pretrained_weights_used=False,
        rgbd=evaluate(model,rows,state['image_size'],args.device))
    rgb_rows=[dict(row,geometric=row['geometric'].copy()) for row in rows]
    for row in rgb_rows:row['geometric'][4:]=0
    result['rgb_only']=evaluate(model,rgb_rows,state['image_size'],args.device)
    if args.baseline:
        old=torch.load(args.baseline,map_location='cpu',weights_only=True);base=mask_model_from_state(old).to(args.device).eval()
        result['baseline_rgb_only']=evaluate(base,rgb_rows,old['image_size'],args.device)
        result['baseline_checkpoint_sha256']=hashlib.sha256(args.baseline.read_bytes()).hexdigest()
    panels=[]
    with torch.inference_mode():
        for row,score in zip(rows,result['rgbd']['per_view']):
            values=prepare_mask_features(row['image'],row['geometric'],state['image_size'])
            p=run_mask_model(model,torch.tensor(values[None],device=args.device),'mean_rgb_rgbd')[0][0,0].cpu().numpy()
            mask=np.uint8(cv2.resize(p,(row['mask'].shape[1],row['mask'].shape[0]))>=.5)*255
            folder=args.out/'masks';folder.mkdir(exist_ok=True);cv2.imwrite(str(folder/f'{row["name"]}.png'),mask)
            image=row['image'].copy()
            for binary,color in [(row['mask'],(0,220,0)),(mask,(220,0,220))]:
                cv2.drawContours(image,cv2.findContours(binary,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0],-1,color,1)
            cv2.putText(image,f'{row["name"]} IoU {score["iou"]:.3f}',(8,22),0,.55,(0,0,0),2)
            panels.append(cv2.resize(image,(480,270)))
    for start in range(0,len(panels),8):
        group=panels[start:start+8]
        if len(group)%2:group.append(np.zeros_like(group[0]))
        cv2.imwrite(str(args.out/f'overlays_{start:03d}.jpg'),np.vstack([np.hstack(group[i:i+2]) for i in range(0,len(group),2)]))
    if digest!=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest():raise ValueError('Trọng số đã thay đổi khi chấm.')
    write_json(args.out/'evaluation.json',result)
    print({key:value['mean_iou'] for key,value in result.items() if isinstance(value,dict) and 'mean_iou' in value},flush=True)


if __name__=='__main__':main()
