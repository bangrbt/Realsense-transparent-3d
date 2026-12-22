"""Frozen project MaskNet diagnostic. No parameter updates or new initialization from it."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from transparent3d.edge_model import tta
from transparent3d.mask_benchmark import public_views, metrics, summarize
from transparent3d.mask_features import prepare_mask_features, CANONICAL
from transparent3d.segmentation import LearnedSegmenter, roi_bounds


def ensemble(net,image,maps,roi,mixed_weight):
    # The legacy RGB branch includes Sobel. Preserve its input distribution.
    bounds = roi_bounds(roi)
    x,y,u,v = bounds
    values = prepare_mask_features(image,maps,net.size,bounds,net.preprocessing)
    mixed = tta(net.model,values,1.25)
    values[4:] = 0
    rgb = tta(net.model,values,1.25)
    pred = mixed_weight*mixed+(1-mixed_weight)*rgb
    output = np.zeros((5,*roi.shape),'f')
    output[:,y:v,x:u] = np.stack([cv2.resize(c,(u-x,v-y)) for c in pred])
    output[:,roi==0] = 0
    output[2:] /= np.maximum(np.linalg.norm(output[2:],axis=0),1e-8)
    return output


def select(root,checkpoint,out):
    origin = json.loads(checkpoint.with_suffix('.json').read_text())
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if origin['checkpoint_sha256']!=sha:
        raise ValueError('Unexpected weights')
    from transparent3d.material_training import source_metadata
    scene,meta = source_metadata(root)
    ids = set(origin['protocol']['object_ids']['validation'])
    if scene.name!='scene2' or set(meta['model_list'])!=ids:
        raise ValueError('Only the declared scene2 validation partition is eligible')
    net = LearnedSegmenter(checkpoint,'cpu')
    if net.preprocessing!=CANONICAL or net.geometric_schema!='rgbd_reprojection_v1':
        raise ValueError('This diagnostic requires the original material checkpoint')
    records = {k:[] for k in ('original','0','0.25','0.5')}
    for row in public_views(root):
        image,maps = row['image'],row['mixed']
        roi = np.full(image.shape[:2],255,np.uint8)
        before,_ = net.segment(image,roi,geometric=maps)
        vals = prepare_mask_features(image,maps,net.size)
        mixed = tta(net.model,vals,1.25)[0]
        vals[4:] = 0
        rgb = tta(net.model,vals,1.25)[0]
        predictions = dict(original=before)
        for key in ('0','0.25','0.5'):
            p = float(key)*mixed+(1-float(key))*rgb
            predictions[key] = cv2.resize(p,image.shape[1::-1])>=net.probability_threshold
        truth = cv2.imread(str(row['truth_path']),0)
        for key,p in predictions.items():
            records[key].append(metrics(p,truth))
    summary = {}
    for key,rows in records.items():
        avg = summarize(rows)
        score = .25*(avg['bf2']+avg['bf4'])+.5*min(r['iou'] for r in rows)
        summary[key] = dict(avg,score=score)
    best = max(summary,key=lambda k:summary[k]['score'])
    out.mkdir(parents=True,exist_ok=False)
    (out/'selection.json').write_text(json.dumps(dict(origin=sha,validation=scene.name,results=summary,
                                                        selected=best),indent=2))
    print(best)
    if best!='original':
        state = torch.load(checkpoint,map_location='cpu',weights_only=True)
        state.update(frozen_tta_weight=float(best),frozen_origin_sha256=sha)
        torch.save(state,out/'transparent3d_frozen_tta.pt')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ('root','checkpoint','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    cv2.setNumThreads(1)
    select(**vars(parser.parse_args()))
