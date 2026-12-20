#!/usr/bin/env python3
"""Run the project's RGB-D pipeline on imported, calibrated public scenes.

Publisher masks/depth/CAD are read only for scoring. --gt-masks is a separate
geometry diagnostic, never a substitute for the automatic pipeline score.
"""
import argparse
import copy
import hashlib
import os
from pathlib import Path
import sys
import traceback
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('MPLCONFIGDIR','/tmp/transparent3d-public-mpl')
import cv2
import numpy as np
import open3d as o3d
import torch
from transparent3d.automatic_rgbd import build_selector,export_selection,VERSION
from transparent3d.config import load_config,FitConfig,select_device
from transparent3d.evaluation import surface_metrics,raycast_silhouettes
from transparent3d.reconstruction import reconstruct
from transparent3d.scene import read_json,write_json,load_scene,intrinsics_matrix


def audit_reference(scene,reference):
    rows={}
    for view,pred in zip(scene.views,raycast_silhouettes(reference,[(v.mask.shape,v.pose) for v in scene.views],scene.K)):
        truth=view.mask>0;rows[view.name]=float(np.count_nonzero(truth&pred)/max(1,np.count_nonzero(truth|pred)))
    return {'mean_iou':float(np.mean(list(rows.values()))),'per_view':rows,
            'scope':'Publisher CAD/pose/mask consistency only; not a reconstruction result.'}


def mask_scores(directory,masks,output):
    labels=read_json(directory/'labels.json');rows={};panels=[]
    chosen=set(np.linspace(0,len(masks)-1,min(4,len(masks))).astype(int))
    for index,(name,mask) in enumerate(masks.items()):
        truth=cv2.imread(str(directory/labels[name]['path']),0)>0;pred=mask>0
        tp=int(np.count_nonzero(truth&pred));union=int(np.count_nonzero(truth|pred))
        rows[name]={'iou':tp/max(1,union),'precision':tp/max(1,int(pred.sum())),
                    'recall':tp/max(1,int(truth.sum()))}
        if index in chosen:
            image=cv2.imread(str(directory/'color'/f'{name}.png'))
            for binary,color in [(truth,(0,220,0)),(pred,(220,0,220))]:
                cv2.drawContours(image,cv2.findContours(np.uint8(binary),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0],-1,color,2)
            cv2.putText(image,f'{name} IoU={rows[name]["iou"]:.3f} GT:green AUTO:magenta',(15,30),0,.8,(0,0,0),3)
            panels.append(cv2.resize(image,(640,360)))
    if len(panels)%2:panels.append(np.zeros_like(panels[-1]))
    cv2.imwrite(str(output/'segmentation_comparison.jpg'),np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)]))
    return {'per_view':rows,**{'mean_'+k:float(np.mean([v[k] for v in rows.values()])) for k in ['iou','precision','recall']},
            'manual_or_GT_masks_used_to_generate_predictions':False}


def compare_meshes(prediction,reference,path,prediction_title='Project reconstruction'):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig=Figure(figsize=(12,6),constrained_layout=True);FigureCanvasAgg(fig)
    allv=np.vstack([np.asarray(m.vertices) for m in [prediction,reference]])*1000
    low,high=allv.min(0),allv.max(0);extent=np.maximum(high-low,1.)
    for i,(mesh,title,color) in enumerate([(prediction,prediction_title,[.2,.6,.8]),(reference,'Publisher reference (evaluation only)',[.8,.6,.2])],1):
        ax=fig.add_subplot(1,2,i,projection='3d');mesh.compute_triangle_normals()
        v=np.asarray(mesh.vertices)*1000;f=np.asarray(mesh.triangles)
        shade=.4+.6*np.maximum(0,np.asarray(mesh.triangle_normals)@np.array([-.4,-.5,.76]))
        ax.add_collection3d(Poly3DCollection(v[f],facecolors=np.array(color)[None]*shade[:,None],edgecolors='none',rasterized=True))
        ax.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),zlim=(low[2],high[2]),xlabel='X (mm)',ylabel='Y (mm)',zlabel='Z (mm)',title=title)
        ax.set_box_aspect(extent);ax.view_init(30,-65)
    fig.suptitle('Same metric coordinates; no ICP, alignment or rescaling to ground truth')
    fig.savefig(path,dpi=130)


def selection_fingerprint(directory,config):
    import json
    files=[directory/n for n in ['frames.json','intrinsics.json','workspace.json']]
    files+=sorted((directory/'color').glob('*.png'))+sorted((directory/'depth_raw').glob('*.png'))
    signature={'version':VERSION,'files':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        'segmentation':config['segmentation'],'holdout_stride':config['reconstruction']['holdout_stride']}
    return hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()


def mask_input_config(config):
    """SDF compute settings may change without changing prepared MaskNet input.

    The geometry holdout controls donor eligibility and MUST still match.
    Preserve all segmentation, workspace, pose and QC settings for validation.
    """
    value=copy.deepcopy(config)
    value['reconstruction']={'holdout_stride':config.get('reconstruction',{}).get('holdout_stride',5)}
    value.pop('device',None)
    return value


def prepare_selection(directory,output,config,device):
    """Reuse only automatically generated masks with unchanged inputs/settings."""
    fingerprint=selection_fingerprint(directory,config);manifest=output/'prepared_selection.json'
    if manifest.exists():
        saved=read_json(manifest)
        if saved['input_fingerprint']!=fingerprint:raise ValueError('RGB-D/pose/cấu hình phân đoạn đã đổi; chọn output mới.')
        masks={name:cv2.imread(str(output/'segmentation/masks'/f'{name}.png'),0) for name in saved['masks']}
        for name,mask in masks.items():
            if mask is None or hashlib.sha256(mask.tobytes()).hexdigest()!=saved['masks'][name]:
                raise ValueError(f'Mask tự động đã lưu bị thiếu hoặc thay đổi: {name}')
        metadata=read_json(output/'segmentation/predictions.json')
        if set(metadata)!=set(masks) or any(m.get('manual_labels_used') is not False or
                m.get('pretrained_weights_used') is not False or m.get('source')!='automatic_prediction' for m in metadata.values()):
            raise ValueError('Cache phải là dự đoán tự động có nguồn gốc đầy đủ, không phải nhãn GT.')
        return masks,metadata,saved['device']
    intr=read_json(directory/'intrinsics.json')
    selector=build_selector(directory,read_json(directory/'frames.json'),intrinsics_matrix(intr),intr,
        read_json(directory/'workspace.json'),config,device,
        progress=lambda i,n,phase:print(directory.name,phase,i,n,flush=True) if i%10==0 or i==n else None)
    if selector is None:raise ValueError('Thiếu RGB-D đa góc để phân đoạn tự động.')
    export_selection(selector,output/'segmentation')
    write_json(manifest,{'input_fingerprint':fingerprint,'device':device,
        'masks':{n:hashlib.sha256(m.tobytes()).hexdigest() for n,m in selector.masks.items()}})
    return selector.masks,read_json(output/'segmentation/predictions.json'),device


def run(directory,output,config,device,gt_masks=False,prepare_only=False,mask_model=None,fit_prepared=False):
    if (output/'evaluation.json').exists():raise ValueError(f'Kết quả đã tồn tại, chọn thư mục --out mới: {output}')
    output.mkdir(parents=True,exist_ok=True)
    provenance=read_json(directory/'dataset_provenance.json')
    if provenance.get('dataset_id') not in ('transcg','btoge'):raise ValueError('Script này chỉ nhận TransCG/B-TOGE đã nhập và có pose.')
    inputs=[directory/p for p in ['frames.json','intrinsics.json','workspace.json','labels.json','reference.ply']]
    inputs+=sorted((directory/'color').glob('*.png'))+sorted((directory/'depth_raw').glob('*.png'))+sorted((directory/'labels').glob('*.png'))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    protocol={'mode':'GT_masks_geometry_diagnostic' if gt_masks else 'own_MaskNet_RGBD' if mask_model else 'automatic_RGBD',
        'renderer_code_sha256':hashlib.sha256((ROOT/'transparent3d/rendering.py').read_bytes()).hexdigest(),
        'publisher_calibrated_poses_and_workspace_used':True,
        'publisher_GT_masks_used_in_optimizer':bool(gt_masks),
        'GT_depth_or_reference_mesh_used_in_optimizer':False,
        'external_pretrained_weights_used':False,'GT_registration_or_scaling':False,
        'dataset_provenance':provenance,'settings':config['reconstruction']}
    # Coordinate/pose audit precedes fitting, and never adjusts the coordinate system.
    gt_scene=load_scene(directory,config,masks_dir=directory/'labels')
    reference=o3d.io.read_triangle_mesh(str(directory/'reference.ply'))
    alignment=audit_reference(gt_scene,reference);write_json(output/'reference_audit.json',alignment)
    if provenance.get('dataset_id')=='btoge':
        alignment.update(scope='Projection self-consistency only: reference masks were rendered from this same publisher mesh/poses. Not independent calibration validation.',
                         independent_manual_masks_available=False)
        write_json(output/'reference_audit.json',alignment)
    segmentation=None
    if gt_masks:scene=gt_scene
    elif mask_model:
        from transparent3d.annotations import predict_session,prediction_index,prediction_bundle_files
        model_hash=hashlib.sha256(Path(mask_model).read_bytes()).hexdigest()
        if fit_prepared:
            prepared=read_json(output/'prepared_masknet.json')
            if mask_input_config(prepared['config'])!=mask_input_config(config) or prepared['checkpoint_sha256']!=model_hash or prepared['files']!=prediction_bundle_files(directory):
                raise ValueError('Đầu vào/model/config khác lượt chuẩn bị; không tái dùng mask cũ.')
            protocol['prepared_reconstruction_settings']=prepared['config']['reconstruction']
            print(directory.name,'VERIFIED_PREPARED',len(prepared['files']),flush=True)
        else:
            batch=predict_session(directory,config,mask_model,device,
                progress=lambda i,n,name:print(directory.name,'MASKNET',i,n,name,flush=True))
            if batch['failed'] or batch['cancelled']:raise ValueError('MaskNet chưa hoàn thành: '+str(batch))
        index=prediction_index(directory)
        masks={name:cv2.imread(str(directory/entry['path']),0) for name,entry in index.items()}
        if any(mask is None for mask in masks.values()):raise ValueError('Thiếu prediction đã lưu.')
        for name,mask in masks.items():
            folder=output/'segmentation/masks';folder.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(folder/f'{name}.png'),mask)
        write_json(output/'segmentation/predictions.json',index)
        segmentation=mask_scores(directory,masks,output);write_json(output/'segmentation_metrics.json',segmentation)
        scene=(load_scene(directory,config,masks_dir=directory/'predictions',mask_metadata=index,artifacts=output)
            if fit_prepared else load_scene(directory,config,checkpoint=mask_model,device=device,artifacts=output))
        protocol.update(mask_checkpoint=str(mask_model),mask_checkpoint_sha256=model_hash)
        if hashlib.sha256(Path(mask_model).read_bytes()).hexdigest()!=model_hash:raise ValueError('Checkpoint đổi trong khi chấm điểm.')
        protocol['prepared_predictions_reused']=bool(fit_prepared)
        if prepare_only:
            write_json(output/'prepared_masknet.json',dict(config=config,checkpoint_sha256=model_hash,files=prediction_bundle_files(directory)))
            return {'status':'prepared','segmentation':segmentation,'protocol':protocol}
    else:
        masks,metadata,selection_device=prepare_selection(directory,output,config,device)
        protocol['selection_device']=selection_device
        segmentation=mask_scores(directory,masks,output);write_json(output/'segmentation_metrics.json',segmentation)
        scene=load_scene(directory,config,masks_dir=output/'segmentation/masks',artifacts=output)
        for view in scene.views:view.provenance.update(metadata[view.name])
        if prepare_only:return {'status':'prepared','segmentation':segmentation,'protocol':protocol}
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    mesh,report=reconstruct(scene,FitConfig.from_dict(config['reconstruction']),device,output/'reconstruction',
        progress=lambda i,n,s:print(directory.name,'FIT',i,n,s,'unix_s',round(time.time(),1),flush=True) if i%25==0 else None)
    if mask_model and hashlib.sha256(Path(mask_model).read_bytes()).hexdigest()!=protocol['mask_checkpoint_sha256']:
        raise ValueError('MaskNet đã đổi trọng số trong lượt benchmark.')
    metrics=surface_metrics(mesh,reference)
    plot_title='SDF from reference masks (GT diagnostic)' if gt_masks else 'Own MaskNet masks to SDF' if mask_model else 'Geometric RGB-D masks to SDF'
    compare_meshes(mesh,reference,output/'mesh_comparison.png',plot_title)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==hashes[str(p)] for p in inputs)
    caution=('Reference masks were projected from this same publisher mesh/poses; no independent manual-mask calibration audit. Surface distances depend on publisher registration.'
        if provenance.get('dataset_id')=='btoge' else None if alignment['mean_iou']>=.85 else 'Publisher pose/CAD/mask agreement is weak; interpret metric distances cautiously.')
    result={'protocol':protocol,'reference_audit':alignment,'segmentation':segmentation,
        'surface_metrics':metrics,'surface_metric_caution':caution,
        'heldout_iou_to_optimization_masks':report['heldout_mean_iou'],
        'mesh_components':report['object_count'],'quality':report['quality'],
        'source_inputs_unchanged':True,'source_files_hash_checked':len(inputs)}
    result['source_input_sha256']=hashes
    if device=='cuda':result['CUDA_memory_mib']={'peak_allocated':torch.cuda.max_memory_allocated()/1024**2,
        'peak_reserved':torch.cuda.max_memory_reserved()/1024**2}
    write_json(output/'evaluation.json',result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenes',type=Path,nargs='+');parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--iterations',type=int,default=1200);parser.add_argument('--gt-masks',action='store_true')
    parser.add_argument('--mask-model',type=Path,help='Checkpoint MaskNet của dự án; giữ cố định, không train trên dữ liệu test.')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/default.yaml')
    parser.add_argument('--prepare-only',action='store_true',help='Chỉ phân đoạn; có thể chuẩn bị trên CPU rồi chạy lại cùng output bằng CUDA.')
    parser.add_argument('--fit-prepared',action='store_true',help='Xác minh checksum, dùng nguyên mask/aux MaskNet đã chuẩn bị để tối ưu 3D.')
    parser.add_argument('--allow-incomplete-coverage',action='store_true',help='Chẩn đoán dữ liệu thiếu góc, report đánh dấu partial coverage.')
    args=parser.parse_args();select_device(args.device)
    if args.gt_masks and args.prepare_only:parser.error('--prepare-only không kết hợp --gt-masks')
    if args.gt_masks and args.mask_model:parser.error('--gt-masks và --mask-model là hai phép thử riêng.')
    if args.fit_prepared and (not args.mask_model or args.prepare_only):parser.error('--fit-prepared cần --mask-model và không đi với --prepare-only.')
    if any((args.out/d.name/'evaluation.json').exists() for d in args.scenes):
        parser.error('Output đã có kết quả 3D; chọn --out mới để giữ nguyên thí nghiệm đã hoàn tất.')
    cfg=copy.deepcopy(load_config(args.config));cfg['segmentation']['use_scene_model']=False
    cfg['reconstruction']['iterations']=args.iterations
    if args.allow_incomplete_coverage:cfg['reconstruction']['allow_incomplete_coverage']=True
    if args.gt_masks:cfg['reconstruction']['rgb_rim_constraints']=False
    results=read_json(args.out/'summary.json') if (args.out/'summary.json').exists() else {}
    args.out.mkdir(parents=True,exist_ok=True)
    for directory in args.scenes:
        try:results[directory.name]=run(directory,args.out/directory.name,cfg,args.device,args.gt_masks,args.prepare_only,args.mask_model,args.fit_prepared)
        except Exception as exc:
            traceback.print_exc();results[directory.name]={'status':'failed','error':str(exc)}
        finally:
            if torch.cuda.is_initialized():torch.cuda.empty_cache()
        write_json(args.out/'summary.json',results)
    def brief(result):
        if 'surface_metrics' in result:return {'mean_surface_mm':result['surface_metrics']['symmetric_mean_mm'],
            'mask_iou':result['segmentation']['mean_iou'] if result['segmentation'] else None}
        if result.get('status')=='prepared':return {'status':'prepared','mask_iou':result['segmentation']['mean_iou']}
        return result
    print({name:brief(result) for name,result in results.items()},flush=True)
    return int(any(r.get('status')=='failed' for r in results.values()))


if __name__=='__main__':raise SystemExit(main())
