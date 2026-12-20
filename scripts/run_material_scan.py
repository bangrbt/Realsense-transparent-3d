#!/usr/bin/env python3
"""Run the same prediction/loading/reconstruction functions used by Studio.

Use a derived session without labels; reference masks are opened only after
predictions, to report 2D mask scores. There is no metric 3D claim without a scan.
"""
import argparse
import hashlib
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import torch
import cv2
import numpy as np
from transparent3d.annotations import predict_session,prediction_index,prediction_bundle_files
from transparent3d.config import load_config,FitConfig
from transparent3d.scene import load_scene,read_json,write_json
from transparent3d.reconstruction import reconstruct
from transparent3d.evaluation import raycast_silhouettes


def prepared_inputs(directory):
    return prediction_bundle_files(directory)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session',type=Path);parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--reference-labels',type=Path,required=True);parser.add_argument('--iterations',type=int,default=1200)
    parser.add_argument('--config',type=Path,help='Cấu hình tái tạo tường minh; giữ cùng file khi prepare/fit.')
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    phase=parser.add_mutually_exclusive_group()
    phase.add_argument('--prepare-only',action='store_true',help='Lưu mask, điểm 2D và fingerprint; chưa chạy SDF.')
    phase.add_argument('--fit-prepared',action='store_true',help='Xác minh fingerprint rồi tái dùng mask/aux tự động đã chuẩn bị.')
    args=parser.parse_args()
    directory=args.session;output=directory/'reconstruction'
    if (directory/'labels.json').exists():raise ValueError('Phiên tự động phải tách khỏi nhãn chuẩn.')
    if (output/'mesh.ply').exists():raise ValueError('Đã có mesh; dùng phiên mới để bảo toàn kết quả.')
    provenance=read_json(directory/'source_provenance.json');sources=provenance['original_source_files']
    model_hash=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    config=load_config(args.config);config['allow_estimated_poses']=True;config['reconstruction']['iterations']=args.iterations
    if args.fit_prepared:
        prepared=read_json(directory/'prepared_run.json')
        if prepared['checkpoint_sha256']!=model_hash or prepared['config']!=config or prepared['files']!=prepared_inputs(directory):
            raise ValueError('Đầu vào/model/config đã đổi; chuẩn bị lại mask ở phiên mới.')
        print('VERIFIED_PREPARED_MASKS',len(prepared['files']),flush=True)
    else:
        prediction=predict_session(directory,config,args.checkpoint,args.device,progress=lambda i,n,name:print('MASK',i,n,name,flush=True))
        if prediction['failed'] or prediction['cancelled']:raise ValueError(str(prediction))
    write_json(directory/'run_config.json',dict(config,checkpoint=str(args.checkpoint),checkpoint_sha256=model_hash))
    # Read independent annotations after inference, never pass them to load_scene.
    labels=read_json(args.reference_labels/'labels.json');index=prediction_index(directory);mask_rows={};panels=[]
    for number,(name,entry) in enumerate(index.items()):
        truth=cv2.imread(str(args.reference_labels/labels[name]['path']),0)>0
        predicted=cv2.imread(str(directory/entry['path']),0)>0
        mask_rows[name]=float((truth&predicted).sum()/max(1,(truth|predicted).sum()))
        if number%10==0:
            image=cv2.imread(str(directory/'color'/f'{name}.png'))
            for binary,color in [(truth,(0,220,0)),(predicted,(220,0,220))]:
                cv2.drawContours(image,cv2.findContours(np.uint8(binary),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0],-1,color,2)
            cv2.putText(image,f'{name} IoU {mask_rows[name]:.3f}',(10,30),0,.8,(0,0,0),2);panels.append(cv2.resize(image,(640,360)))
    if len(panels)%2:panels.append(np.zeros_like(panels[0]))
    cv2.imwrite(str(directory/'segmentation_comparison.jpg'),np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)]))
    write_json(directory/'segmentation_metrics.json',dict(mean_iou=float(np.mean(list(mask_rows.values()))),per_view=mask_rows,reference_masks_used_for_inference=False))
    if args.prepare_only:
        write_json(directory/'prepared_run.json',dict(checkpoint_sha256=model_hash,config=config,files=prepared_inputs(directory),
            masks_origin='predict_session own trained MaskNet; no GT masks',GT_used_for_inference=False))
        print('PREPARED',len(index),flush=True);return
    scene=load_scene(directory,config,masks_dir=directory/'predictions',mask_metadata=index,artifacts=output) if args.fit_prepared else load_scene(directory,config,checkpoint=args.checkpoint,device=args.device,artifacts=output)
    mesh,report=reconstruct(scene,FitConfig.from_dict(config['reconstruction']),args.device,output,
        progress=lambda i,n,s:print('FIT',i,n,s,flush=True) if i%100==0 else None)
    rows={};K=scene.K
    optimized=output/'optimized_frames.json'
    if optimized.is_file():
        evaluation_poses={row['stem']:np.array(row['T_cam_from_world']) for row in read_json(optimized)}
        for view in scene.views:view.pose=evaluation_poses[view.name]
    for view,rendered in zip(scene.views,raycast_silhouettes(mesh,[(v.mask.shape,v.pose) for v in scene.views],K)):
        truth=cv2.imread(str(args.reference_labels/labels[view.name]['path']),0)
        intr=read_json(directory/'intrinsics.json');D=np.array(intr['coeffs'])
        if np.any(D):
            h,w=truth.shape;mx,my=cv2.initUndistortRectifyMap(K,D,None,K,(w,h),cv2.CV_32FC1);truth=cv2.remap(truth,mx,my,cv2.INTER_NEAREST)
        truth=truth>0;rows[view.name]=float((truth&rendered).sum()/max(1,(truth|rendered).sum()))
    heldout=report['independent_test_views']
    unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest for p,digest in sources.items())
    if not unchanged or hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=model_hash:raise ValueError('Đầu vào đã thay đổi.')
    human_reference=all(entry.get('source')=='manual' and entry.get('human_reviewed') is True for entry in labels.values())
    full_score=float(np.mean(list(rows.values())));held_score=float(np.mean([rows[n] for n in heldout]))
    result=dict(checkpoint_sha256=model_hash,mask_iou=float(np.mean(list(mask_rows.values()))),
        mesh_silhouette_to_reference_labels_iou=full_score,
        mesh_silhouette_to_reference_labels_heldout_iou=held_score,
        reference_labels_human_reviewed=human_reference,
        reference_label_sources=sorted({entry.get('source','unknown') for entry in labels.values()}),per_view=rows,
        metric_3D_accuracy_verified=False,source_inputs_unchanged=unchanged,prepared_predictions_reused=args.fit_prepared,
        quality=report['quality'],views=len(scene.views),heldout_views=heldout,object_count=report['object_count'])
    if human_reference:
        result.update(mesh_silhouette_to_human_labels_iou=full_score,mesh_silhouette_to_human_labels_heldout_iou=held_score)
    write_json(directory/'evaluation.json',result)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig=Figure(figsize=(7,6),constrained_layout=True);FigureCanvasAgg(fig)
    ax=fig.add_subplot(111,projection='3d');mesh.compute_triangle_normals()
    vertices=np.asarray(mesh.vertices)*1000;faces=np.asarray(mesh.triangles)
    shade=.4+.6*np.maximum(0,np.asarray(mesh.triangle_normals)@np.array([-.4,-.5,.76]))
    ax.add_collection3d(Poly3DCollection(vertices[faces],facecolors=np.array([.2,.6,.8])[None]*shade[:,None],edgecolors='none',rasterized=True))
    low,high=vertices.min(0),vertices.max(0);pad=np.maximum((high-low)*.06,2.)
    ax.set(xlim=(low[0]-pad[0],high[0]+pad[0]),ylim=(low[1]-pad[1],high[1]+pad[1]),zlim=(low[2]-pad[2],high[2]+pad[2]),
        xlabel='X (mm)',ylabel='Y (mm)',zlabel='Z (mm)',title='Transparent3D | '+', '.join(report['pose_sources']))
    ax.set_box_aspect(high-low+2*pad);ax.view_init(25,-65)
    fig.savefig(directory/'mesh_preview.png',dpi=140)
    print(read_json(directory/'evaluation.json'),flush=True)


if __name__=='__main__':main()
