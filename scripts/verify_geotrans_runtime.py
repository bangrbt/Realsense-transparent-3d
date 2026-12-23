#!/usr/bin/env python3
"""Offline runtime verification on explicit local inputs and a CUDA device.

Does not download assets, update raw scans, train or register a model. Optional
reviewed-label evaluation runs only after every inference output has been saved.
"""
import argparse
import gc
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    import cv2
    import torch
    from transparent3d.config import load_config
    from transparent3d.scene import write_json, read_json
    from transparent3d.cuda_diagnostics import diagnose_cuda
    from transparent3d.geotrans_cli import export_session, evaluate_run
    from transparent3d.geotrans_memory import export_gated_video
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('--pose-file', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('configs/geotrans.yaml'))
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    parser.add_argument('--reviewed-evaluation', action='store_true')
    parser.add_argument('--adapter-smoke-manifest', type=Path)
    parser.add_argument('--adapter-checkpoint', type=Path)
    args=parser.parse_args()
    if args.out.resolve()==args.scene.resolve() or args.scene.resolve() in args.out.resolve().parents:
        raise ValueError('Verification output must be outside the raw scan.')
    if bool(args.adapter_checkpoint)!=bool(args.adapter_smoke_manifest):
        raise ValueError('Provide both adapter checkpoint and smoke manifest, or neither.')
    if args.out.exists():raise ValueError('Use a fresh verification output.')
    args.out.mkdir(parents=True)
    diagnostics=diagnose_cuda()
    write_json(args.out/'cuda.json',diagnostics)
    cfg=load_config(args.config)
    cfg['allow_estimated_poses']=True
    cfg['segmentation']['geotrans']['apply_geometry_updates']=True
    write_json(args.out/'resolved_config.json',cfg)
    report={'cuda':diagnostics}
    report['geometry']=export_session(args.scene,args.out/'geometry',cfg,args.device,args.pose_file,
                                      progress=lambda i,n,name:print(f'geometry {i}/{n} {name}',flush=True))
    gc.collect()
    if args.device=='cuda':torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    report['memory']=export_gated_video(args.scene,args.out/'geometry',args.out/'memory',cfg,args.device,
                                       progress=lambda i,n,name:print(f'memory {i}/{n} {name}',flush=True))
    gc.collect()
    if args.device=='cuda':torch.cuda.empty_cache()
    if args.adapter_checkpoint:
        if not args.adapter_smoke_manifest:raise ValueError('Adapter check needs an explicit smoke manifest.')
        from transparent3d.foundation_segmentation import FoundationSegmenter
        from transparent3d.geotrans_adapter import load_adapter,infer_adapter
        import numpy as np
        base=FoundationSegmenter(cfg['segmentation']['foundation'],args.device)
        adapter,info=load_adapter(args.adapter_checkpoint,base.key,args.device,allow_unvalidated=True)
        item=read_json(args.adapter_smoke_manifest)['items'][0]
        image=cv2.imread(str(args.adapter_smoke_manifest.parent/item['image']))
        p,aux,abr=infer_adapter(base,adapter,image,np.full(image.shape[:2],255,np.uint8),item['boxes'])
        if not np.isfinite(p).all() or p.shape!=image.shape[:2]:raise ValueError('Adapter output failed.')
        report['adapter']={'checkpoint':info,'output_shape':list(p.shape),'finite':True,'abr':abr,
                           'scope':'synthetic_prompt_functional_smoke_only'}
        np.savez_compressed(args.out/'adapter_inference.npz',probability=p,**aux)
    if args.reviewed_evaluation:
        report['geometry_evaluation']=evaluate_run(args.scene,args.out/'geometry',args.out/'geometry/evaluation.json')
        report['memory_evaluation']=evaluate_run(args.scene,args.out/'memory',args.out/'memory/evaluation.json')
    write_json(args.out/'verification.json',report)
    print(args.out/'verification.json',flush=True)


if __name__=='__main__':main()
