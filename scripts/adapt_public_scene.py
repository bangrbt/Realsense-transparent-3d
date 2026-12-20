#!/usr/bin/env python3
"""Supervised adaptation to a declared public scene, never a blind benchmark."""
import argparse
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from transparent3d.public_scene_adaptation import adapt

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--initial',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=500)
    p.add_argument('--size',type=int,default=128);p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--detail',action='store_true',help='Fine-tune contours using area coverage and symmetric edge weights')
    a=p.parse_args();r=adapt(a.source,a.initial,a.out,a.steps,a.size,device=a.device,detail=a.detail)
    print(dict(validation=r['validation']['mean_iou'],test=r['test']['mean_iou'],scope=r['protocol']['scope']),flush=True)
