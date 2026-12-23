#!/usr/bin/env python3
"""Staged, auditable real-data GeoTrans improvements; keeps every baseline."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    import cv2,torch
    from transparent3d.config import load_config,select_device
    from transparent3d.scene import write_json,read_json
    from transparent3d.geotrans_crop import prepare_protocol,prepare_features,train_crops
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','features','train','infer-d455','infer-torm','geometry','polish','retessellate','report'])
    p.add_argument('--out',type=Path,default=ROOT/'outputs/experiments/geotrans_real_upgrade_20261223')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int)
    p.add_argument('--steps',type=int,default=400);p.add_argument('--chunk',type=int,default=100)
    p.add_argument('--scene',choices=['d455','torm'],default='d455')
    p.add_argument('--variant',choices=['baseline','improved','joint'],default='improved')
    args=p.parse_args();cv2.setNumThreads(2);torch.set_num_threads(2)
    cfg=load_config(ROOT/'configs/geotrans.yaml')
    if args.stage=='prepare':
        args.out.mkdir(parents=True,exist_ok=True)
        report=prepare_protocol(ROOT/'data/scans/scene_20261202_165314_333018',
            ROOT/'outputs/experiments/geotrans_d455_50view_demo_20261223',args.out/'adaptation',384)
        print({split:sum(r['split']==split for r in report['rows']) for split in ('train','validation','test')})
        return
    select_device(args.device)
    if args.stage=='features':prepare_features(args.out/'adaptation',cfg,args.device,args.start,args.stop)
    elif args.stage=='train':print(train_crops(args.out/'adaptation',cfg,args.device,args.steps,args.chunk))
    elif args.stage in ('infer-d455','infer-torm'):
        from transparent3d.geotrans_comparison import infer_d455,infer_torm
        if args.stage=='infer-d455':infer_d455(args.out,cfg,args.device,args.start,args.stop)
        else:infer_torm(args.out,cfg,args.device,args.start,args.stop)
    elif args.stage=='geometry':
        from transparent3d.geotrans_surface import run_geometry_comparison
        run_geometry_comparison(args.out,args.scene,args.device,args.variant)
    elif args.stage=='polish':
        from transparent3d.geotrans_surface import polish_geometry
        polish_geometry(args.out,args.scene,args.variant)
    elif args.stage=='retessellate':
        from transparent3d.geotrans_surface import retessellate_geometry
        retessellate_geometry(args.out,args.scene,args.variant)
    else:
        from transparent3d.geotrans_upgrade_report import build_upgrade_report
        build_upgrade_report(args.out)


if __name__=='__main__':main()
