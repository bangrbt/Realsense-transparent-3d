#!/usr/bin/env python3
"""Train our MaskNet v2 from existing local labels/procedural data only."""
import argparse
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from transparent3d.mask_refinement import train_refined


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=1200);parser.add_argument('--size',type=int,default=128)
    parser.add_argument('--batch-size',type=int,default=8);parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--seed',type=int,default=73);parser.add_argument('--init-checkpoint',type=Path)
    parser.add_argument('--geometry-dataset',type=Path)
    parser.add_argument('--pose-file',type=Path);parser.add_argument('--native-features',action='store_true')
    parser.add_argument('--real-per-batch',type=int)
    parser.add_argument('--fusion',choices=['single','mean_rgb_rgbd'],default='single')
    args=parser.parse_args()
    report=train_refined(args.scene,args.out,args.steps,args.size,args.batch_size,args.device,args.seed,args.init_checkpoint,args.geometry_dataset,
        pose_file=args.pose_file,native_features=args.native_features,real_per_batch=args.real_per_batch,fusion=args.fusion)
    print(json.dumps({k:report[k] for k in ('best_validation_iou','selected_step','real_test','real_test_rgb_only','elapsed_seconds')},indent=2))


if __name__=='__main__':main()
