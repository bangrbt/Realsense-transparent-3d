"""Locked learned-SDF follow-up; prediction/fitting never reads references."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
import open3d as o3d
import torch
from transparent3d.predicted_contours import SOURCE,predicted_scene,CHECKPOINTS
from transparent3d.real_protocol import CAN,ORIGINAL,sha
from transparent3d.scene import Scene,View,read_json,write_json,write_image,intrinsics_matrix
from transparent3d.config import FitConfig
from transparent3d.reconstruction import reconstruct
from transparent3d.quality import geometry_view_split
from transparent3d.isolation_3d import distances,render

EXPECTED='697316946b45f40a41f32b2eecd800b8621189e2c29acde488c6c6dd7e92a19c'
PRIOR=Path('outputs/experiments/predicted_contours_20261221')


@contextmanager
def sensors_only():
    original=cv2.imread
    def read(path,*args,**kwargs):
        p=Path(path)
        if any('GT' in part or part in ('labels','objects') or part.startswith('reference') for part in p.parts):
            raise AssertionError('Reference/GT raster read outside score')
        return original(str(path),*args,**kwargs)
    with patch('cv2.imread',side_effect=read),patch('open3d.io.read_triangle_mesh',side_effect=AssertionError('Surface read outside score')):
        yield


def configuration():
    if sha(ORIGINAL)!=EXPECTED:raise ValueError('Default checkpoint changed')
    p=read_json(SOURCE/'geometry/protocol.json')
    cfg=FitConfig.from_dict(p['configuration'])
    old=read_json(SOURCE/'geometry/run_B/report.json')
    if cfg.to_dict()!=old['settings']:raise ValueError('Resolved original settings changed')
    if (cfg.seed,cfg.grid_resolution,cfg.fine_grid_resolution,cfg.iterations,cfg.hull_initialization_steps)!=(17,32,48,600,200):
        raise ValueError('Wrong experiment schedule')
    for file,key in [('frames','poses'),('intrinsics','intrinsics'),('workspace','workspace')]:
        if sha(CAN/(file+'.json'))!=p[key+'_sha256']:raise ValueError('Sensor input changed')
    return cfg


def prepare(root,device):
    from transparent3d.segmentation import LearnedSegmenter
    from transparent3d.eval_step2 import rgb_stream,workspace
    from transparent3d.edge_consensus import Hull,view_info
    from transparent3d.real_masks import proposal,native
    cfg=configuration();root.mkdir(parents=True,exist_ok=False)
    meta=dict(settings=cfg.to_dict(),source_protocol_sha256=sha(SOURCE/'geometry/protocol.json'),
        original_sha256=sha(ORIGINAL),control_sha256=sha(CHECKPOINTS['control']),branches={},no_reference_or_GT=True)
    with sensors_only():
        for branch in ('control','control_no_edit'):
            scene,hashes=predicted_scene(branch)
            if hashes!=read_json(PRIOR/branch/'field.json')['masks_sha256']:raise ValueError('Previously inspected masks changed')
            train,held=geometry_view_split(scene.views,cfg.holdout_stride)
            if (len(scene.views),len(train),len(held))!=(104,84,20):raise ValueError('View split changed')
            meta['branches'][branch]=dict(masks_sha256=hashes,tta='legacy_multiscale',residual_bound=0 if branch.endswith('no_edit') else 1.5,
                training=[scene.views[i].name for i in train],heldout=[scene.views[i].name for i in held])
        net=LearnedSegmenter(CHECKPOINTS['control'],device,tta_mode='hflip')
        if torch.load(CHECKPOINTS['control'],map_location='cpu',weights_only=True)['selected_step']!=400:raise ValueError('Wrong control step')
        views=[]
        with torch.inference_mode():
            for row in rgb_stream('canister'):
                p=proposal(net.model,row['image'],row['roi'],net.size)
                views.append(view_info(row['name'],row['image'],p,row['K'],row['pose'],row['qc'],row.get('D')))
            hull=Hull(views,workspace('canister',[]))
            changed=0;changed_pixels=0;hashes={};source=SOURCE/'evaluation/canister/control_raw'
            for view in views:
                name=view['name'];image=cv2.imread(str(CAN/'color'/(name+'.png')))
                roi=cv2.imread(str(CAN/'roi'/(name+'.png')),0)
                centers,_=hull.query(view)
                values,_=native(net.native,image,roi,view['p'],centers)
                mask=np.uint8((values[0]>=.5)&(roi>0))*255
                path=root/'masks/control_hflip'/(name+'.png');write_image(path,mask);hashes[name]=sha(path)
                n=int(np.count_nonzero(mask!=cv2.imread(str(source/(name+'.png')),0)))
                changed+=n>0;changed_pixels+=n
                print('hflip mask',name,n,flush=True)
        if set(hashes)!=set(meta['branches']['control']['masks_sha256']):raise ValueError('Incomplete hflip predictions')
        meta['branches']['control_hflip']=dict(masks_sha256=hashes,tta='hflip',residual_bound=1.5,
            hull_crop_donors=hull.donors,changed_views_vs_cached=changed,changed_pixels_vs_cached=changed_pixels,
            fit_required=bool(changed),training=meta['branches']['control']['training'],heldout=meta['branches']['control']['heldout'])
    write_json(root/'protocol.json',meta)


def scene(root,branch):
    meta=read_json(root/'protocol.json')
    if meta['control_sha256']!=sha(CHECKPOINTS['control']):raise ValueError('Control weights changed')
    if branch=='control_hflip':
        rows=read_json(CAN/'frames.json');w=read_json(CAN/'workspace.json')
        data=Scene(intrinsics_matrix(read_json(CAN/'intrinsics.json')),[],w['radius_m'],w['height_m'])
        for i,row in enumerate(rows):
            name=row['stem'];path=root/'masks/control_hflip'/(name+'.png')
            if sha(path)!=meta['branches'][branch]['masks_sha256'][name]:raise ValueError('Hflip mask changed')
            data.views.append(View(name,None,cv2.imread(str(path),0),np.asarray(row['T_cam_from_world']),{},
                                   pose_source='calibrated',sequence_index=i,geometry_holdout=i%5==4))
    else:
        data,hashes=predicted_scene(branch)
        if hashes!=meta['branches'][branch]['masks_sha256']:raise ValueError('Cached mask changed')
    for v in data.views:v.image=cv2.imread(str(CAN/'color'/(v.name+'.png')))
    return data


def fit(root,device,branches):
    cfg=configuration();meta=read_json(root/'protocol.json')
    if meta['source_protocol_sha256']!=sha(SOURCE/'geometry/protocol.json') or meta['settings']!=cfg.to_dict():raise ValueError('Protocol changed')
    for branch in branches:
        out=root/'geometry'/branch
        if out.exists():raise ValueError('Use a fresh branch destination')
        if branch=='control_hflip' and not meta['branches'][branch]['fit_required']:
            print('hflip identical; reuse control',flush=True);continue
        with sensors_only():
            data=scene(root,branch)
            train,held=geometry_view_split(data.views,cfg.holdout_stride)
            if [data.views[i].name for i in train]!=meta['branches'][branch]['training'] or [data.views[i].name for i in held]!=meta['branches'][branch]['heldout']:
                raise ValueError('Fit view split changed')
            reconstruct(data,cfg,device,out,progress=lambda i,n,p:print(branch,i,n,p,flush=True) if i%100==0 else None)


def score(root):
    configuration();reference=o3d.io.read_triangle_mesh(str(CAN/'reference.ply'))
    meshes={};scores={}
    for name in ('original_hflip','run_B','control','control_no_edit','control_hflip','GT_diagnostic'):
        path=(SOURCE if name in ('original_hflip','run_B','GT_diagnostic') else root)/'geometry'/name/'mesh.ply'
        if name=='control_hflip' and not path.exists() and not read_json(root/'protocol.json')['branches'][name]['fit_required']:
            path=root/'geometry/control/mesh.ply'
        mesh=o3d.io.read_triangle_mesh(str(path))
        if mesh.is_empty():raise ValueError('Missing fitted surface')
        scores[name]=dict(distances(mesh,reference),mesh_sha256=sha(path));meshes[name]=mesh
    write_json(root/'surface_scores.json',scores)
    for side in (False,True):
        for extra in (False,True):
            names=['run_B','control','control_no_edit']+(['control_hflip'] if extra else [])+['GT_diagnostic']
            panels=[render(reference,side,'Publisher reference')]+[render(meshes[n],side,n) for n in names]
            write_image(root/(('side' if side else 'front')+('_with_hflip' if extra else '')+'.png'),np.hstack(panels))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('action',choices=['prepare','fit','score'])
    p.add_argument('--device',default='cuda');p.add_argument('--branches',nargs='+',choices=['control','control_no_edit','control_hflip'],default=['control','control_no_edit','control_hflip'])
    a=p.parse_args();cv2.setNumThreads(1)
    if a.action=='prepare':prepare(a.root,a.device)
    elif a.action=='fit':fit(a.root,a.device,a.branches)
    else:score(a.root)
