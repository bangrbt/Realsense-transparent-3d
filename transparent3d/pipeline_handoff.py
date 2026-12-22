"""No-download handoff. Read-only readiness/disk checks precede every mutation."""
import argparse
import os
from pathlib import Path
import sys
from transparent3d.scene import read_json,write_json
from transparent3d.multi_id_data import IDS,EXPECTED,prepare,validate,sha


def available(path):
    p=Path(path).resolve()
    while not p.exists():p=p.parent
    s=os.statvfs(p)
    return int(s.f_bavail*s.f_frsize)


def storage_device(path):
    p=Path(path).resolve()
    while not p.exists():p=p.parent
    return p.stat().st_dev


def disk_guard(data_root,out_root,min_data_gib=8.,min_out_gib=8.):
    if min(min_data_gib,min_out_gib)<0:raise ValueError('Disk reserves cannot be negative')
    checks={}
    for name,path,required in [('data',data_root,min_data_gib),('output',out_root,min_out_gib)]:
        free=available(path);need=int(required*2**30);checks[name]=dict(path=str(path),available_bytes=free,required_bytes=need)
        if free<need:
            raise ValueError(f'SPACE BLOCKED: {name}={Path(path).resolve()}; available={free} bytes ({free/2**30:.2f} GiB); required={need} bytes ({required:.2f} GiB). No download/extraction/training started. Choose a spacious data/output volume; no files were deleted.')
    if storage_device(data_root)==storage_device(out_root):
        need=int((min_data_gib+min_out_gib)*2**30);free=min(v['available_bytes'] for v in checks.values())
        if free<need:
            raise ValueError(f'SPACE BLOCKED: data/output share a filesystem; available={free} bytes ({free/2**30:.2f} GiB); combined reserve={need} bytes ({need/2**30:.2f} GiB). No extraction/training started.')
    return checks


def preflight(data_root,out_root,dataset=None,execute=False,device='cuda',steps=1200,min_data_gib=8.,min_out_gib=8.):
    checks=disk_guard(data_root,out_root,min_data_gib,min_out_gib)
    data_root,out_root=Path(data_root),Path(out_root)
    if out_root.exists():raise ValueError('Output root already exists; use a fresh path')
    if dataset:
        from transparent3d.table_dataset import validate_capture
        manifest=Path(dataset);spec=read_json(manifest);validate_capture(spec,verify_files=True)
    else:
        missing=[]
        for oid in [i for ids in IDS.values() for i in ids]:
            for seq in sorted(EXPECTED):
                folder=data_root/oid/seq;rgbs=list(folder.glob('*_L.png'))
                if not rgbs or any(not p.with_name(p.name[:-6]+suffix).is_file() for p in rgbs for suffix in ('_Dt.exr','_mask.png')):
                    missing.append(oid);break
        if missing:raise ValueError('DATA BLOCKED: missing/incomplete KeyPose IDs: '+', '.join(missing)+'. Place the official RGB L + Dt + mask sequences under --data-root, or supply --dataset PATH/dataset.json for disjoint D455 captures. No download or three-scene fallback started.')
        manifest=out_root/'manifest.json'
        # Prepare performs full raster, duplicate, physical-ID and provenance validation.
        # Readiness-only invocation also verifies the complete manifest in memory.
        spec=None
    keypose=spec is None
    if keypose:
        spec=prepare(data_root,manifest,persist=False);validate(spec)
        for row in spec['samples'].values():
            for key,path in row['paths'].items():
                if sha(path)!=row['hashes'][key]:raise ValueError('Cohort hash mismatch')
    # Missing local regression/synthetic sources must be caught before training.
    from transparent3d.real_protocol import BASE,ORIGINAL,files,CAN
    required=[ORIGINAL,BASE/'data/split.json',CAN/'frames.json',CAN/'intrinsics.json',CAN/'workspace.json',CAN/'reference.ply']
    for group in ('scene5','canister','bottle','cup'):
        inputs=files(group)
        if not inputs:raise ValueError('Missing local regression inputs: '+group)
        required.extend(path for _,rgb,target in inputs for path in (rgb,target))
    absent=[str(path) for path in required if not Path(path).is_file()]
    if absent:raise ValueError('Missing existing local pipeline dependencies: '+', '.join(absent)+'. No download or training started.')
    if not execute:
        print('READY: complete disjoint data and disk checks passed. Re-run with --execute to prepare/train/infer/3D-fit/score. No data or outputs changed.')
        return dict(ready=True,disk=checks)
    out_root.mkdir(parents=True,exist_ok=False)
    if keypose:write_json(manifest,spec)
    write_json(out_root/'preflight.json',dict(ready=True,disk=checks,source_manifest=str(manifest),no_downloads=True))
    from transparent3d.train_multi_id import train
    from transparent3d.eval_multi_id import infer,score
    from transparent3d.downstream_multi_id import fit as fit_3d,score as score_3d
    train(manifest,out_root/'training',steps,device,background_bars=True,base_mat_clutter=True)
    infer(manifest,out_root/'training/transparent3d_multi_id.pt',out_root/'evaluation',device)
    fit_3d(out_root/'evaluation',out_root/'downstream',device)
    # Reference/target access is confined to explicit score functions, after fitting.
    score(manifest,out_root/'evaluation');score_3d(out_root/'downstream')
    return dict(ready=True,completed=True,output=str(out_root))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--out-root',type=Path,required=True)
    p.add_argument('--dataset',type=Path);p.add_argument('--execute',action='store_true');p.add_argument('--device',default='cuda')
    p.add_argument('--steps',type=int,default=1200);p.add_argument('--min-data-gib',type=float,default=8.)
    p.add_argument('--min-out-gib',type=float,default=8.)
    a=vars(p.parse_args())
    try:preflight(**a)
    except (ValueError,OSError) as exc:print(str(exc),file=sys.stderr);sys.exit(2)
