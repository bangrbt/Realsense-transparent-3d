#!/usr/bin/env python3
"""Refine only the project's own MaskNet with scene/object-disjoint supervision."""
import argparse
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from transparent3d.material_training import train_material

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('train','validation','test'):p.add_argument('--'+name,type=Path,nargs='+',required=True)
    for name in ('d455','initial','geometry','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--pose-file',type=Path);p.add_argument('--steps',type=int,default=2600);p.add_argument('--size',type=int,default=192)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--seed',type=int,default=149)
    p.add_argument('--public-per-batch',type=int,default=4);p.add_argument('--learning-rate',type=float,default=.00035)
    p.add_argument('--full-scene-probability',type=float,default=0.)
    a=p.parse_args();train_material(a.train,a.validation,a.test,a.d455,a.initial,a.geometry,a.out,a.steps,a.size,a.device,a.seed,a.pose_file,a.public_per_batch,a.learning_rate,a.full_scene_probability)
