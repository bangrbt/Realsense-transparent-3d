#!/usr/bin/env python3
"""Compare own checkpoints through Studio's native-resolution inference path.

Read-only source scene. Test identities come from the frozen training manifest;
labels are used only for scoring, never for features, ROI or predictions.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import cv2
import numpy as np
from transparent3d.annotations import AnnotationSession
from transparent3d.config import load_config
from transparent3d.scene import read_json,write_json,write_image
from transparent3d.segmentation import LearnedSegmenter,roi_bounds
from transparent3d.zero_label import session_features


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate(scene,manifest,baseline,candidate,output,device='cpu'):
    scene=Path(scene);output=Path(output);data=read_json(manifest)
    # Verify the original RGB/confirmed labels still match the pre-training snapshot.
    for row in data['source_hashes']:
        for path,key in zip(row['source_paths'],('image_sha256','mask_sha256')):
            if digest(path)!=row[key]:raise ValueError(f'Source changed: {path}')
    names=set(data['split']['test']);labels=read_json(scene/'labels.json')
    predictors={name:LearnedSegmenter(path,device) for name,path in (('baseline',baseline),('candidate',candidate))}
    session=AnnotationSession(scene,load_config(),str(candidate),device)
    rows=[];panels=[]
    for record in session.records:
        name=record['stem']
        if name not in names:continue
        image,roi,background=session.inputs(record)
        features,_=session_features(scene,record,session.records)
        guesses={};scores={}
        for version,predictor in predictors.items():
            scores[version]={}
            for protocol in ('rgbd','rgb_only'):
                values=features.copy()
                if protocol=='rgb_only':values[4:]=0
                mask,origin=predictor.segment(image,roi,background,values)
                guesses[(version,protocol)]=mask
                # Prediction is already complete before reading the scoring label.
                truth=cv2.imread(str(scene/labels[name]['path']),0)>0;prediction=mask>0
                overlap=int((truth&prediction).sum());union=int((truth|prediction).sum())
                scores[version][protocol]=dict(iou=overlap/max(1,union),
                    recall=overlap/max(1,int(truth.sum())),precision=overlap/max(1,int(prediction.sum())),provenance=origin)
                write_image(output/version/protocol/f'{name}.png',mask)
        x0,y0,x1,y1=roi_bounds(roi);tiles=[image,cv2.cvtColor(np.uint8(truth)*255,cv2.COLOR_GRAY2BGR)]
        for version in ('baseline','candidate'):
            prediction=guesses[(version,'rgbd')]>0;overlay=image.copy();color=np.zeros_like(image)
            color[truth&prediction]=[0,210,0];color[~truth&prediction]=[0,0,255];color[truth&~prediction]=[255,210,0]
            active=truth|prediction;overlay[active]=np.uint8(.45*image[active]+.55*color[active]);tiles.append(overlay)
        panel=np.concatenate([cv2.resize(tile[y0:y1,x0:x1],(240,260)) for tile in tiles],axis=1)
        header=np.full((32,panel.shape[1],3),245,np.uint8)
        cv2.putText(header,f'{name} | RGB / confirmed GT / before / after | IoU {scores["baseline"]["rgbd"]["iou"]:.3f} -> {scores["candidate"]["rgbd"]["iou"]:.3f}',
                    (8,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,20,20),1,cv2.LINE_AA)
        panels.append(np.concatenate((header,panel),axis=0));rows.append(dict(name=name,scores=scores))
        print(name,{k:{p:round(v['iou'],4) for p,v in val.items()} for k,val in scores.items()},flush=True)
    if {r['name'] for r in rows}!=names:raise ValueError('Missing frozen held-out test identities.')
    for row in data['source_hashes']:
        for path,key in zip(row['source_paths'],('image_sha256','mask_sha256')):
            if digest(path)!=row[key]:raise ValueError(f'Source changed: {path}')
    summary={version:{protocol:float(np.mean([r['scores'][version][protocol]['iou'] for r in rows]))
                      for protocol in ('rgbd','rgb_only')} for version in predictors}
    report=dict(summary=summary,per_view=rows,scene=str(scene),split_manifest=str(manifest),
        checkpoints={k:dict(path=str(p),sha256=digest(p)) for k,p in (('baseline',baseline),('candidate',candidate))},
        input='native RGB/depth, original camera poses, multi-view homography cues; saved capture ROI',
        scope='held-out capture block of same physical D455 bottle and room; not independent-object generalization',
        original_rgb_and_confirmed_label_hashes_match_training_snapshot=True,
        threshold_or_checkpoint_selected_on_test=False,segmentation_labels_used_for_inference=False)
    write_json(output/'report.json',report);write_image(output/'comparison.jpg',np.concatenate(panels,axis=0))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('scene','manifest','baseline','candidate','out'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu');args=parser.parse_args()
    report=evaluate(args.scene,args.manifest,args.baseline,args.candidate,args.out,args.device)
    print(json.dumps(report['summary'],indent=2))


if __name__=='__main__':main()
