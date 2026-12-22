"""Full frozen regression for the default and historical TTA modes."""
import argparse
from pathlib import Path
import cv2
import torch
from transparent3d.eval_real_edges import stream
from transparent3d.real_protocol import ORIGINAL,files,opaque
from transparent3d.frozen_edges import ensemble
from transparent3d.mask_benchmark import metrics,summarize
from transparent3d.scene import write_json,read_json
from transparent3d.segmentation import LearnedSegmenter
import numpy as np


@torch.inference_mode()
def run(out):
    net=LearnedSegmenter(ORIGINAL,'cuda')
    report={}
    for scene in ('scene4','scene5','canister'):
        rows={k:[] for k in ('hflip','legacy_multiscale')}
        truth={k:t for k,_,t in files(scene)}
        for r in stream(scene):
            image=r['image'];roi=r.get('roi',np.full(image.shape[:2],255,np.uint8))
            pred={}
            for mode in rows:
                net.tta_mode=mode;net.model.tta_mode=mode
                mask,_=net.segment(image,roi,geometric=r['mixed'])
                pred[mode]=mask>0
            target=cv2.imread(str(truth[r['name']]),0)
            for mode,m in pred.items():rows[mode].append(metrics(m,target,opaque(r['name'],target.shape)))
            print(scene,r['name'],flush=True)
        report[scene]={k:summarize(v) for k,v in rows.items()}
        expected=read_json(Path('outputs/experiments/step2_edges/diagnostics')/(scene+'.json'))
        for mode,old in [('hflip','hflip'),('legacy_multiscale','both')]:
            if abs(report[scene][mode]['iou']-expected[old]['iou'])>1e-4:
                raise ValueError('TTA replay differs from archived transform isolation')
        write_json(out,report)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    cv2.setNumThreads(1);run(parser.parse_args().out)
