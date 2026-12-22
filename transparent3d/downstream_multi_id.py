"""Regression-only 3D handoff; cached sensor poses, predictions, separate scoring."""
from pathlib import Path
import numpy as np
import cv2
from transparent3d.scene import Scene,View,read_json,write_json,intrinsics_matrix,write_image
from transparent3d.real_protocol import CAN
from transparent3d.geometry_router import reconstruct_routed
from transparent3d.control_sdf import configuration,sensors_only


def fit(evaluation,out,device='cuda'):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);evaluation=Path(evaluation)
    index=read_json(evaluation/'predictions.json');records=read_json(CAN/'frames.json')
    workspace=read_json(CAN/'workspace.json');K=intrinsics_matrix(read_json(CAN/'intrinsics.json'))
    with sensors_only():
        for branch in ('original','candidate'):
            views=[]
            for i,row in enumerate(records):
                name=row['stem'];key='canister__'+name
                if index['records'][key]['regression']!='canister':raise ValueError('Wrong regression source')
                mask=cv2.imread(str(evaluation/branch/(key+'.png')),0);image=cv2.imread(str(CAN/'color'/(name+'.png')))
                if mask is None:raise ValueError('Missing downstream prediction')
                views.append(View(name,image,mask,np.asarray(row['T_cam_from_world']),{},pose_source='calibrated',sequence_index=i,geometry_holdout=i%5==4))
            scene=Scene(K,views,workspace['radius_m'],workspace['height_m'])
            reconstruct_routed(scene,configuration(),device,out/branch)


def score(out):
    import open3d as o3d
    from transparent3d.isolation_3d import distances,render
    out=Path(out);reference=o3d.io.read_triangle_mesh(str(CAN/'reference.ply'));result={}
    meshes={branch:o3d.io.read_triangle_mesh(str(out/branch/'mesh.ply')) for branch in ('original','candidate')}
    for branch,mesh in meshes.items():result[branch]=distances(mesh,reference)
    write_json(out/'scores.json',dict(regression_only=True,checkpoint_selection=False,scores=result))
    for side in (False,True):write_image(out/('side.png' if side else 'front.png'),np.hstack(
        [render(reference,side,'Publisher reference')]+[render(mesh,side,name) for name,mesh in meshes.items()]))
