"""Frozen engineering regression: prediction-only fits, explicit separate scoring."""
import argparse
from dataclasses import asdict
from pathlib import Path
import cv2
import numpy as np
from transparent3d.scene import write_json,read_json,write_image
from transparent3d.real_protocol import CAN,sha
from transparent3d.predicted_contours import predicted_scene,SOURCE
from transparent3d.control_sdf import configuration,sensors_only
from transparent3d.geometry_router import reconstruct_routed,contour_surface,RoutingPolicy
from transparent3d.quality import geometry_view_split


def freeze():
    return dict(policy=asdict(RoutingPolicy()),router_sha256=sha(Path('transparent3d/geometry_router.py')),
                consensus_sha256=sha(Path('transparent3d/contour_field.py')),selection='synthetic fixtures only; no Canister tuning')


def fit(root,device='cuda'):
    import open3d as o3d
    root.mkdir(parents=True,exist_ok=False);write_json(root/'frozen_policy.json',freeze())
    cfg=configuration();meta=dict(settings=cfg.to_dict(),source_protocol_sha256=sha(SOURCE/'geometry/protocol.json'),branches={})
    with sensors_only():
        for branch in ('original_hflip','run_B','control'):
            data,hashes=predicted_scene(branch)
            for v in data.views:v.image=cv2.imread(str(CAN/'color'/(v.name+'.png')))
            train,held=geometry_view_split(data.views,cfg.holdout_stride)
            assert (len(data.views),len(train),len(held))==(104,84,20)
            meta['branches'][branch]=dict(masks_sha256=hashes,training=[data.views[i].name for i in train],heldout=[data.views[i].name for i in held])
            reconstruct_routed(data,cfg,device,root/branch/'auto',
                progress=lambda i,n,q:print(branch,'auto',i,n,q,flush=True) if i%100==0 else None)
            out=root/branch/'sector_agreement';out.mkdir(parents=True)
            try:
                mesh,info=contour_surface(data,train,mode='sector_agreement')
                o3d.io.write_triangle_mesh(str(out/'mesh.ply'),mesh);write_json(out/'field.json',info)
            except ValueError as exc:write_json(out/'field.json',dict(failed=True,reason=str(exc)))
            print(branch,'completed',flush=True)
    write_json(root/'protocol.json',meta)


def score(root):
    import open3d as o3d
    from transparent3d.isolation_3d import distances,render
    if read_json(root/'frozen_policy.json')!=freeze():raise ValueError('Geometry policy changed after freezing; no retrospective tuning permitted')
    ref=o3d.io.read_triangle_mesh(str(CAN/'reference.ply'));results={}
    for branch in ('original_hflip','run_B','control'):
        panels={side:[render(ref,side,'Publisher reference')] for side in (False,True)}
        for variant in ('auto','sector_agreement'):
            path=root/branch/variant/'mesh.ply'
            if not path.exists():
                results[branch+'/'+variant]=read_json(path.parent/'field.json')
                for side in panels:
                    im=np.full((545,300,3),245,'uint8');cv2.putText(im,variant+' FAILED',(5,30),0,.5,(0,0,200),1);panels[side].append(im)
                continue
            mesh=o3d.io.read_triangle_mesh(str(path));results[branch+'/'+variant]=distances(mesh,ref)
            for side in panels:panels[side].append(render(mesh,side,branch+' '+variant))
        for side,items in panels.items():write_image(root/branch/('side.png' if side else 'front.png'),np.hstack(items))
        learned=(Path('outputs/experiments/control_sdf_20261221') if branch=='control' else SOURCE)/'geometry'/branch/'mesh.ply'
        results[branch+'/prior_learned_sdf']=distances(o3d.io.read_triangle_mesh(str(learned)),ref)
        previous=Path('outputs/experiments/predicted_contours_20261221')/branch/'contour_off.ply'
        results[branch+'/prior_contour']=distances(o3d.io.read_triangle_mesh(str(previous)),ref) if previous.exists() else dict(failed=True,reason='previous empty hull')
    for branch in ('GT_diagnostic','GT_contour_off'):
        results[branch+'/ceiling_only']=distances(o3d.io.read_triangle_mesh(str(SOURCE/'geometry'/branch/'mesh.ply')),ref)
    write_json(root/'scores.json',results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('action',choices=['fit','score']);p.add_argument('--device',default='cuda')
    a=p.parse_args();cv2.setNumThreads(1)
    (fit(a.root,a.device) if a.action=='fit' else score(a.root))
