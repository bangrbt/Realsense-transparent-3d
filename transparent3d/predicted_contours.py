"""Fine contour fields from frozen predictions only, with evaluation separated."""
import argparse
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
import open3d as o3d
import torch
from scipy.ndimage import gaussian_filter
from transparent3d.real_protocol import CAN,ORIGINAL,sha
from transparent3d.scene import View,Scene,read_json,write_json,intrinsics_matrix,write_image
from transparent3d.quality import geometry_view_split
from transparent3d.contour_field import consensus,stabilize_round_sections,extract_surface
from transparent3d.isolation_3d import distances,render
from transparent3d.mesh_check import is_watertight

SOURCE=Path('outputs/experiments/residual_isolation_20261221')
CHECKPOINTS=dict(original_hflip=ORIGINAL,run_B=Path('outputs/experiments/real_edges/B/transparent3d_real.pt'),
                 control=SOURCE/'control/B/transparent3d_real.pt',control_no_edit=SOURCE/'control/B/transparent3d_real.pt')


def sources():
    return dict(original_hflip=SOURCE/'geometry/original_hflip_masks',run_B=SOURCE/'geometry/run_B_masks',
        control=SOURCE/'evaluation/canister/control_raw',control_no_edit=SOURCE/'evaluation/canister/control_no_edit_raw')


def predicted_scene(branch):
    protocol=read_json(SOURCE/'geometry/protocol.json');index=read_json(SOURCE/'evaluation/canister/predictions.json')
    if sha(CAN/'frames.json')!=protocol['poses_sha256']:raise ValueError('Pose changed')
    if sha(CAN/'intrinsics.json')!=protocol['intrinsics_sha256']:raise ValueError('Intrinsics changed')
    if sha(CAN/'workspace.json')!=protocol['workspace_sha256']:raise ValueError('Workspace changed')
    expected=protocol['original_sha256'] if branch=='original_hflip' else protocol['B_sha256'] if branch=='run_B' else index['checkpoints'][branch]
    if sha(CHECKPOINTS[branch])!=expected:raise ValueError('Checkpoint changed')
    if branch.startswith('control'):
        state=torch.load(CHECKPOINTS[branch],map_location='cpu',weights_only=True)
        if state['selected_step']!=400:raise ValueError('Expected locked step-400 control')
    masks={}
    for row in read_json(CAN/'frames.json'):
        path=sources()[branch]/(row['stem']+'.png')
        masks[row['stem']]=sha(path)
        if branch in ('original_hflip','run_B') and masks[row['stem']]!=protocol['learned_masks'][row['stem']][branch]:
            raise ValueError('Frozen mask changed')
    # Control rasters are fingerprinted independently of their GT-scoring logs.
    views=[]
    for i,row in enumerate(read_json(CAN/'frames.json')):
        name=row['stem'];mask=cv2.imread(str(sources()[branch]/(name+'.png')),0)
        if mask is None:raise ValueError('Missing prediction')
        views.append(View(name,None,mask,np.asarray(row['T_cam_from_world']),{},pose_source='calibrated',
                          sequence_index=i,geometry_holdout=i%5==4))
    w=read_json(CAN/'workspace.json')
    return Scene(intrinsics_matrix(read_json(CAN/'intrinsics.json')),views,w['radius_m'],w['height_m']),masks


def contour_pair(data):
    training,held=geometry_view_split(data.views,5);donors=[data.views[i] for i in training]
    r=data.radius*1.4;h=data.height
    coarse_axes=[np.arange(-r,r,.003,dtype='f'),np.arange(-r,r,.003,dtype='f'),np.arange(-.03,h*1.2,.003,dtype='f')]
    coarse=consensus(coarse_axes,donors,data.K);coarse=np.maximum(coarse,-coarse_axes[2]-.001)
    inside=np.argwhere(np.isfinite(coarse)&(coarse<0))
    if not len(inside):raise ValueError('No mask-supported coarse hull')
    xyz=np.column_stack([a[inside[:,i]] for i,a in enumerate(coarse_axes)])
    lo,hi=xyz.min(0)-.012,xyz.max(0)+.012
    step=.0008;axes=[np.arange(a,b,step,dtype='f') for a,b in zip(lo,hi)]
    field=consensus(axes,donors,data.K)
    if not np.isfinite(field).all():raise ValueError('Fine field has unobserved nodes')
    field=gaussian_filter(field,1.)
    smooth,count=stabilize_round_sections(field,axes)
    info=dict(poses=[v.name for v in data.views],training=[data.views[i].name for i in training],
        heldout=[data.views[i].name for i in held],step_mm=.8,bounds_m=[lo.tolist(),hi.tolist()],
        nodes=list(map(len,axes)),eligible_slices=count,no_reference_or_GT_used=True,
        workspace_bounds_source='own predicted-mask coarse hull + 12 mm padding within same initial workspace procedure')
    results={}
    for mode,a in [('off',field),('on',smooth)]:
        a=np.maximum(a,-axes[2]-.001)
        if any(np.take(a,[0,-1],axis=i).min()<=0 for i in range(3)):
            results[mode]=dict(error='Field crosses search boundary; no clipping to GT or forced repair')
            continue
        mesh,cleanup=extract_surface(a,axes)
        results[mode]=(mesh,cleanup)
    return results,info


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    write_json(root/'checkpoint_hashes.json',{k:sha(p) for k,p in CHECKPOINTS.items()})
    for branch in sources():
        data,masks=predicted_scene(branch)
        out=root/branch;out.mkdir()
        try:
            with patch('open3d.io.read_triangle_mesh',side_effect=AssertionError('Surface in fitting')):
                result,info=contour_pair(data)
        except ValueError as exc:
            write_json(out/'field.json',dict(error=str(exc),masks_sha256=masks,no_reference_or_GT_used=True))
            print(branch,'FAILED',str(exc),flush=True)
            continue
        info['masks_sha256']=masks
        for mode,value in result.items():
            if isinstance(value,dict):
                info[mode]=value;continue
            mesh,cleanup=value
            o3d.io.write_triangle_mesh(str(out/('contour_'+mode+'.ply')),mesh)
            info[mode]=dict(cleanup=cleanup,watertight=is_watertight(mesh),
                           self_intersection_pairs=len(mesh.get_self_intersecting_triangles()))
        write_json(out/'field.json',info)
        print(branch,info['nodes'],info['eligible_slices'],flush=True)


def score(root):
    reference=o3d.io.read_triangle_mesh(str(CAN/'reference.ply'))
    scores={}
    for branch in sources():
        panels={False:[render(reference,False,'Publisher reference')],True:[render(reference,True,'Publisher reference')]}
        for mode in ['off','on']:
            path=root/branch/('contour_'+mode+'.ply')
            if not path.exists():
                scores[branch+'_'+mode]=dict(failed=True,reason=read_json(root/branch/'field.json').get(mode,read_json(root/branch/'field.json').get('error')))
                for side in panels:
                    failed=np.full((545,300,3),245,np.uint8)
                    cv2.putText(failed,branch+' '+mode,(8,25),0,.45,(0,0,0),1)
                    cv2.putText(failed,'NO VALID CONTOUR FIELD',(8,75),0,.5,(0,0,180),1)
                    panels[side].append(failed)
                continue
            mesh=o3d.io.read_triangle_mesh(str(path));scores[branch+'_'+mode]=distances(mesh,reference)
            for side in panels:panels[side].append(render(mesh,side,branch+' contour_'+mode))
        for side,p in panels.items():write_image(root/branch/('side.png' if side else 'front.png'),np.hstack(p))
    ceiling=SOURCE/'geometry/GT_contour_off/mesh.ply'
    scores['GT_contour_off_DIAGNOSTIC']=distances(o3d.io.read_triangle_mesh(str(ceiling)),reference)
    write_json(root/'surface_scores.json',scores)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('action',choices=['run','score'])
    a=p.parse_args();cv2.setNumThreads(1)
    (run if a.action=='run' else score)(a.root)
