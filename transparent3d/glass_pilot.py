"""Locked glass01 comparisons. Prepare never fits; references enter score only."""
import argparse
import copy
import hashlib
from pathlib import Path
import cv2
import numpy as np
from transparent3d.config import ROOT,load_config,FitConfig
from transparent3d.scene import read_json,write_json
from transparent3d.reconstruction_service import input_digest,run_reconstruction
from transparent3d.mesh_check import is_watertight

ORIGINAL_SHA256='697316946b45f40a41f32b2eecd800b8621189e2c29acde488c6c6dd7e92a19c'
RUNS=('R0','R1','R2','R3')


def validate_split(plan):
    groups=plan['splits']
    if set(groups)!=set(('train','val','blind')):raise ValueError('Need train/val/blind object splits')
    ids=[x for group in groups.values() for x in group]
    if len(ids)!=len(set(ids)) or any(not group for group in groups.values()):raise ValueError('Object-ID split leakage/duplicates')
    seen=set();frame_hashes={}
    for row in plan.get('sessions',[]):
        if row['object_id'] not in groups[row['split']]:raise ValueError('Session object-ID leakage')
        path=Path(row['path']).resolve()
        if path in seen:raise ValueError('Session duplicated across splits')
        seen.add(path)
        if not path.is_dir():raise ValueError(f'Missing declared session: {path}')
        metadata=read_json(path/'capture_manifest.json')
        if metadata.get('object_id')!=row['object_id']:raise ValueError('Physical object ID differs from manifest')
        records=read_json(path/'frames.json');names=[r['stem'] for r in records]
        if len(names)!=len(set(names)) or any(Path(n).name!=n or n in ('.','..') for n in names):raise ValueError('Duplicate/unsafe captured frames')
        for record in records:
            if record.get('object_id',row['object_id'])!=row['object_id']:raise ValueError('Frame object ID differs from manifest')
            image=path/'color'/(record['stem']+'.png')
            if not image.is_file():raise ValueError('Missing RGB in declared split')
            signature=hashlib.sha256(image.read_bytes()).hexdigest()
            previous=frame_hashes.get(signature)
            if previous is not None and previous!=row['split']:raise ValueError('Duplicate RGB frame across dataset splits')
            frame_hashes[signature]=row['split']
    if plan.get('pseudo_labels_are_ground_truth') or plan.get('blind_used_for_selection'):raise ValueError('Blind/pseudo-label role violation')
    return True


def prepare(scene,out,config,reviewed_masks=None,run_b=None):
    scene,out=Path(scene),Path(out)
    if out.exists():raise ValueError('Use a fresh pilot output')
    if scene.resolve()==out.resolve() or scene.resolve() in out.resolve().parents:raise ValueError('Keep pilot outputs outside raw scan')
    validate_split(read_json(ROOT/'configs/glass_pilot_split.json'))
    cfg=copy.deepcopy(config)
    cfg.setdefault('pose_refinement',{})['enabled']=False  # Freeze input poses identically in all four runs.
    cfg['reconstruction'].update(optimise_estimated_poses=False,allow_interior_depth=False,depth_weight=0.,auto_bounds=False,workspace_bounds=True)
    FitConfig.from_dict(cfg['reconstruction'])
    original=ROOT/'models/transparent3d_mask_multitask.pt';missing=[]
    if not original.is_file():missing.append(str(original))
    elif hashlib.sha256(original.read_bytes()).hexdigest()!=ORIGINAL_SHA256:raise ValueError('Original checkpoint SHA-256 mismatch')
    for name in ('frames.json','intrinsics.json','workspace.json','capture_manifest.json'):
        if not (scene/name).is_file():missing.append(str(scene/name))
    rows=read_json(scene/'frames.json') if (scene/'frames.json').is_file() else []
    if (scene/'capture_manifest.json').is_file() and read_json(scene/'capture_manifest.json').get('object_id')!='glass01':
        raise ValueError('This pilot plan is for physical ID glass01')
    cfg['locked_geometry_frames']=[r['stem'] for r in rows]
    if not rows:missing.append('nonempty real glass01 frame list')
    if reviewed_masks is None or not Path(reviewed_masks).is_dir() or not (Path(reviewed_masks)/'review.json').is_file():missing.append('R0 reviewed mask directory + review.json')
    if run_b is None or not Path(run_b).is_file():missing.append('R2/R3 project-trained Run B checkpoint')
    protocol=dict(format='transparent3d-glass01-protocol-v1',status='insufficient_data' if missing else 'prepared_needs_QC',
        scene=str(scene.resolve()),config=cfg,original=str(original),original_sha256=ORIGINAL_SHA256,
        run_b=str(Path(run_b).resolve()) if run_b else None,
        run_b_sha256=hashlib.sha256(Path(run_b).read_bytes()).hexdigest() if run_b and Path(run_b).is_file() else None,
        reviewed_masks=str(Path(reviewed_masks).resolve()) if reviewed_masks else None,
        source_sha256=input_digest(scene,cfg),reviewed_sha256=input_digest(scene,{},masks_dir=reviewed_masks) if reviewed_masks else None,
        frames=[r['stem'] for r in rows],missing=missing,
        runs={r:dict(mask='reviewed' if r=='R0' else 'original' if r=='R1' else 'Run B',validated_depth=r=='R3') for r in RUNS},
        references_used_for_fitting=False,training_launched=False)
    out.mkdir(parents=True);write_json(out/'protocol.json',protocol)
    return protocol


def execute(protocol_path,run,device='cpu'):
    protocol_path=Path(protocol_path);p=read_json(protocol_path)
    if run not in RUNS:raise ValueError('Unknown pilot run')
    scene=Path(p['scene']);cfg=p['config']
    if p['missing']:raise ValueError('insufficient_data: '+', '.join(p['missing']))
    if input_digest(scene,cfg)!=p['source_sha256']:raise ValueError('Sensor data/config changed; prepare a new protocol')
    for key,expected in (('original',p['original_sha256']),('run_b',p['run_b_sha256'])):
        path=Path(p[key])
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('Checkpoint changed: '+key)
    from transparent3d.capture_report import audit_capture
    qc=audit_capture(scene,protocol_path.parent/(run+'_capture_qc'),cfg)
    if qc['status']=='recapture_required':raise ValueError('recapture_required: see capture_report.json')
    reviewed=None
    if run=='R0':
        reviewed=Path(p['reviewed_masks']);review_path=reviewed/'review.json'
        if input_digest(scene,{},masks_dir=reviewed)!=p['reviewed_sha256']:raise ValueError('Reviewed masks changed')
        review=read_json(review_path)
        if review.get('object_id')!='glass01' or review.get('human_reviewed') is not True:raise ValueError('R0 requires explicit human review provenance')
        for name in p['frames']:
            path=reviewed/(name+'.png');row=review.get('frames',{}).get(name,{})
            if row.get('human_reviewed') is not True or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=row.get('sha256'):
                raise ValueError('Unreviewed/changed R0 frame: '+name)
    cfg=copy.deepcopy(cfg)
    if run=='R3':cfg['reconstruction'].update(allow_interior_depth=True,depth_weight=.05)
    return run_reconstruction(scene,cfg,device,protocol_path.parent/run,
        p['original'] if run=='R1' else p['run_b'],masks_dir=reviewed,reviewed=run=='R0',mode='learned_sdf')


def score(mesh_path,reference=None,measurements=None,regions=None):
    """Independent GT/calipers are read only here, never by prepare/execute."""
    import open3d as o3d
    from transparent3d.evaluation import evaluate_geometry,height_metrics
    mesh=o3d.io.read_triangle_mesh(str(mesh_path))
    if not mesh.has_triangles():raise ValueError('Missing/empty predicted mesh')
    verts=np.asarray(mesh.vertices);result=dict(scale_alignment=False,registration='none',
        components=len(mesh.cluster_connected_triangles()[1]),watertight=is_watertight(mesh),
        self_intersections=len(mesh.get_self_intersecting_triangles()),
        surface=None,dimensions=None,regions=None)
    if reference:
        ref=o3d.io.read_triangle_mesh(str(reference))
        result['surface']=evaluate_geometry(mesh,ref,align=False,samples=60000,
            regions=read_json(regions) if regions else None)
    if measurements:
        measured=read_json(measurements);result['dimensions']=height_metrics(mesh,measured['height_mm'])
        diameter=float(measured['diameter_mm'])
        if not np.isfinite(diameter) or diameter<=0:raise ValueError('Invalid measured diameter')
        xy=verts[:,:2];from scipy.spatial import ConvexHull,distance
        hull=xy[ConvexHull(xy).vertices];pred=float(distance.pdist(hull).max()*1000)
        result['dimensions'].update(max_horizontal_diameter_mm=pred,measured_max_diameter_mm=diameter,
            absolute_diameter_error_mm=abs(pred-diameter),diameter_definition='max horizontal caliper span; not assumed circular')
    return result


def score_masks(predicted,reviewed):
    from transparent3d.mask_benchmark import metrics,summarize
    rows=[]
    for path in sorted(Path(reviewed).glob('*.png')):
        target=cv2.imread(str(path),0);pred=cv2.imread(str(Path(predicted)/path.name),0)
        valid_path=Path(reviewed)/(path.stem+'_valid.npy')
        valid=np.load(valid_path,allow_pickle=False) if valid_path.is_file() else None
        rows.append(metrics(pred,target,valid=valid))
    if not rows:raise ValueError('No independent reviewed scoring masks')
    summary=summarize(rows);summary['worst_view_iou']=min(row['iou'] for row in rows)
    return dict(per_view=rows,summary=summary,evaluation_only=True)


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('prepare');a.add_argument('--scene',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    a.add_argument('--config',type=Path,default=ROOT/'configs/glass01_pilot.yaml');a.add_argument('--reviewed-masks',type=Path);a.add_argument('--run-b',type=Path)
    a=sub.add_parser('run');a.add_argument('--protocol',type=Path,required=True);a.add_argument('--run',choices=RUNS,required=True);a.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a=sub.add_parser('score');a.add_argument('--mesh',type=Path,required=True);a.add_argument('--reference',type=Path);a.add_argument('--measurements',type=Path);a.add_argument('--regions',type=Path);a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('mask-score');a.add_argument('--predicted',type=Path,required=True);a.add_argument('--reviewed',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('validate-split');a.add_argument('--manifest',type=Path,default=ROOT/'configs/glass_pilot_split.json')
    args=p.parse_args()
    if args.action=='prepare':result=prepare(args.scene,args.out,load_config(args.config),args.reviewed_masks,args.run_b)
    elif args.action=='run':result=execute(args.protocol,args.run,args.device)[1]
    elif args.action=='validate-split':result=dict(valid=validate_split(read_json(args.manifest)))
    else:
        if args.out.exists():raise ValueError('Keep earlier scores; choose a fresh path')
        result=score(args.mesh,args.reference,args.measurements,args.regions) if args.action=='score' else score_masks(args.predicted,args.reviewed)
        write_json(args.out,result)
    import json
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
