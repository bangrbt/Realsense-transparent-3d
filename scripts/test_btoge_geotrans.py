#!/usr/bin/env python3
"""Staged B-TOGE regression: RGB inference and SDF first; publisher mesh score last.

Uses existing local data only. No D455 adapter or BTOGE-adapted checkpoint. This
scene was used in past development; this is a regression, not a blind-object test.
"""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,torch
from transparent3d.scene import read_json,write_json,write_image,load_scene
from transparent3d.config import load_config,FitConfig,select_device
from transparent3d.foundation_segmentation import FoundationSegmenter,file_digest,mask_overlay
SOURCE=ROOT/'outputs/experiments/btoge_single_canister_20261220/session'
DEFAULT=ROOT/'outputs/experiments/btoge_geotrans_20261223'


def protected():
    files=[SOURCE/x for x in ('frames.json','intrinsics.json','workspace.json','labels.json','reference.ply','dataset_provenance.json')]
    for folder in ('color','depth_raw','roi','labels'):files+=sorted((SOURCE/folder).glob('*.png'))
    raw=ROOT/'data/public/btoge_single_object_20261220'
    files+=sorted(p for p in raw.rglob('*') if p.is_file())
    return {str(p):file_digest(p) for p in files}


def prepare(out):
    if out.exists():raise ValueError('Keep earlier experiments; choose a new output.')
    out.mkdir(parents=True);session=out/'session';session.mkdir()
    import shutil
    for name in ('intrinsics.json','workspace.json'):shutil.copy2(SOURCE/name,session/name)
    rows=read_json(SOURCE/'frames.json')
    for i,row in enumerate(rows):row['geometry_holdout']=i%5==4
    if len(rows)!=104:raise ValueError('Expected all 104 Canister views.')
    write_json(session/'frames.json',rows)
    for folder in ('color','depth_raw','roi'):
        (session/folder).symlink_to(SOURCE/folder,target_is_directory=True)
    config=load_config(ROOT/'configs/geotrans_btoge.yaml')
    protocol=dict(source=str(SOURCE),dataset='B-TOGE',scene='j_002',object='Canister',views=104,
        data_downloaded=False,scope='previously_inspected_scene_regression_not_blind',
        camera='publisher_robot_handeye_inverted_in_measured_table_frame',
        workspace='fixed_preexisting_0.06m_radius_0.20m_height_not_reference_bounds',
        segmentation='frozen_Grounding_DINO_Tiny_and_SAM2.1_Large_native_crop_refinement',
        D455_adapter_used=False,reference_read_for_inference=False,reference_used_for_selection=False,
        projected_reference_masks_independent_of_reference_mesh=False,
        distortion='publisher_K_pinhole_no_coefficients_provided',
        geometry_holdout=[r['stem'] for r in rows if r['geometry_holdout']],
        segmentation_threshold=.5,surface_samples_per_direction=60000,seed=17,
        configuration=config,protected_before=protected())
    write_json(out/'protocol.json',protocol)
    print('PREPARED',len(rows),'views',flush=True)


def segment(out,device,start,stop):
    protocol=read_json(out/'protocol.json');config=protocol['configuration']
    predictor=FoundationSegmenter(config['segmentation']['foundation'],device);predictor.load()
    session=out/'session';rows=read_json(session/'frames.json');target=out/'segmentation'
    target.mkdir(exist_ok=True);index=read_json(target/'predictions.json') if (target/'predictions.json').exists() else {}
    for i,row in enumerate(rows):
        if i<start or (stop is not None and i>=stop):continue
        name=row['stem'];maskpath=target/'masks'/(name+'.png');source=session/'color'/(name+'.png')
        if name in index:
            item=index[name]
            if item['model_signature']!=predictor.key or item['mask_file_sha256']!=file_digest(maskpath) or item['input_file_sha256']!=file_digest(source):raise ValueError('Prediction inputs changed.')
            continue
        image=cv2.imread(str(source));roi=cv2.imread(str(session/'roi'/(name+'.png')),0)
        try:mask,meta=predictor.segment(image,roi)
        except (ValueError,RuntimeError) as exc:
            mask=np.zeros(roi.shape,np.uint8);meta=dict(error=str(exc),model_signature=predictor.key,instance_count=0)
            predictor.auxiliary={'probability':np.zeros(roi.shape,np.float32)}
        write_image(maskpath,mask);write_image(target/'overlays'/(name+'.jpg'),mask_overlay(image,mask))
        aux=target/'auxiliary'/(name+'.npz');aux.parent.mkdir(exist_ok=True)
        np.savez_compressed(aux,**predictor.auxiliary)
        meta.update(source='automatic_prediction',human_reviewed=False,mask_sha256=__import__('hashlib').sha256(mask.tobytes()).hexdigest(),
            mask_file_sha256=file_digest(maskpath),input_file_sha256=file_digest(source),
            auxiliary_path=str(aux.resolve()),auxiliary_sha256=file_digest(aux),reference_used=False,D455_adapter_used=False)
        index[name]=meta;write_json(target/'predictions.json',index)
        print('MASK',i+1,len(rows),name,'instances',meta.get('instance_count'),'error',meta.get('error'),flush=True)
    write_json(target/'status.json',dict(completed=len(index),expected=len(rows),failed={n:r['error'] for n,r in index.items() if r.get('error')}))


def scene_for(out):
    protocol=read_json(out/'protocol.json');index=read_json(out/'segmentation/predictions.json')
    if len(index)!=104:raise ValueError('Require predictions for all 104 views, including explicit failures.')
    records=read_json(out/'session/frames.json')
    if set(index)!={r['stem'] for r in records}:raise ValueError('Prediction/frame identity mismatch.')
    for name,meta in index.items():
        if (meta.get('source')!='automatic_prediction' or meta.get('human_reviewed') is not False or
                meta.get('reference_used') is not False or meta.get('D455_adapter_used') is not False):
            raise ValueError('Require unreviewed automatic RGB predictions without reference/D455 adapter.')
        if file_digest(out/'session/color'/(name+'.png'))!=meta['input_file_sha256']:
            raise ValueError('RGB changed after inference: '+name)
        if file_digest(out/'segmentation/masks'/(name+'.png'))!=meta['mask_file_sha256']:
            raise ValueError('Prediction changed after inference: '+name)
    return load_scene(out/'session',protocol['configuration'],masks_dir=out/'segmentation/masks',mask_metadata=index,artifacts=out/'input_audit')


def fit(out,device):
    from transparent3d.reconstruction import reconstruct
    target=out/'reconstruction'
    if (target/'mesh.ply').exists():raise ValueError('Preserve completed fit.')
    cfg=FitConfig.from_dict(read_json(out/'protocol.json')['configuration']['reconstruction'])
    scene=scene_for(out)
    from transparent3d.quality import geometry_view_split
    train,held=geometry_view_split(scene.views,cfg.holdout_stride)
    write_json(out/'fit_protocol.json',dict(settings=cfg.to_dict(),training=[scene.views[i].name for i in train],
        heldout=[scene.views[i].name for i in held],reference_read=False,reference_used_for_selection=False))
    reconstruct(scene,cfg,device,target,progress=lambda i,n,s:print('FIT',i,n,round(s,6),flush=True))


def postprocess(out,device):
    import open3d as o3d
    from transparent3d.geotrans_surface import refined_surface,regularized_surface,quadric_surface
    from transparent3d.contour_field import score
    from transparent3d.quality import geometry_view_split
    target=out/'surface_candidates';target.mkdir(exist_ok=True)
    if (target/'selection.json').exists():raise ValueError('Preserve final surface selection.')
    scene=scene_for(out);cfg=FitConfig.from_dict(read_json(out/'protocol.json')['configuration']['reconstruction'])
    report=read_json(out/'reconstruction/report.json')
    report.update(segmentation_pretrained_weights_used=True,D455_adapter_used=False,
        pretrained_weights_used_scope='Transparent3DSDF weights only; segmentation uses external frozen SAM2.1',
        geometry_guided_prompt_policy=read_json(out/'protocol.json').get('guided_prompt_policy'))
    report['differences_from_paper'][0]='Project uses frozen Grounding DINO Tiny and SAM2.1 Large, optionally followed by project-SDF-guided one-pass reprompting'
    write_json(out/'reconstruction/report.json',report)
    raw=o3d.io.read_triangle_mesh(str(out/'reconstruction/mesh.ply'));train,_=geometry_view_split(scene.views,cfg.holdout_stride)
    donors=[scene.views[i] for i in train];best=score(raw,donors,scene.K,None);selected=raw;selected_name='raw';trials=[]
    for mode in ('rank_trim','sector_agreement'):
        folder=target/mode;folder.mkdir(exist_ok=True)
        try:candidate,info=refined_surface(scene,raw,out/'reconstruction/transparent3d_scene_sdf.pt',cfg,folder,device,False,mode=mode)
        except ValueError as exc:info=dict(accepted=False,reason=str(exc),consensus_mode=mode,reference_used=False,heldout_masks_used=False)
        trials.append(info)
        if info['accepted'] and info['training_iou_after']>best:
            selected=candidate;best=info['training_iou_after'];selected_name=mode
        write_json(folder/'report.json',info)
        print('CONTOUR',mode,info.get('accepted'),info.get('training_iou_after'),info.get('reason'),flush=True)
    # Retessellate selected observed surface if its connectivity is already closed.
    candidate,info=quadric_surface(scene,selected,cfg,target/'quadric');trials.append(info)
    if info['accepted']:
        selected=candidate;selected_name+='_quadric';best=info['training_iou_after']
    selected.compute_vertex_normals();o3d.io.write_triangle_mesh(str(out/'mesh_final.ply'),selected)
    write_json(target/'selection.json',dict(selected=selected_name,training_iou=best,trials=trials,
        reference_read=False,reference_used_for_selection=False,heldout_used_for_selection=False))
    print('SURFACE_SELECTED',selected_name,best,flush=True)


def score_report(out):
    from transparent3d.btoge_report import build_btoge_report
    return build_btoge_report(out,SOURCE)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','segment','fit','postprocess','report'])
    p.add_argument('--out',type=Path,default=DEFAULT);p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int)
    p.add_argument('--detach',action='store_true',help='Run a long fit in a tracked worker independent of the terminal lifetime.')
    args=p.parse_args();args.out=args.out.resolve();cv2.setNumThreads(2);torch.set_num_threads(2)
    if args.stage=='prepare':prepare(args.out);return
    if args.detach:
        if args.stage!='fit':raise ValueError('--detach is only valid for the long SDF fit.')
        import subprocess,time,os
        jobfile=args.out/'fit_job.json'
        if jobfile.exists():
            old=read_json(jobfile)
            try:
                os.kill(old['pid'],0)
            except ProcessLookupError:pass
            else:raise ValueError('A tracked fit worker is still alive; do not start a duplicate GPU job.')
        logfile=ROOT/'outputs/diagnostics'/(args.out.name+'_fit_worker_'+str(int(time.time()))+'.log')
        command=[sys.executable,str(Path(__file__).resolve()),'fit','--out',str(args.out),'--device',args.device]
        with logfile.open('wb') as stream:
            process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                start_new_session=True,close_fds=True)
        write_json(jobfile,dict(pid=process.pid,command=command,log=str(logfile),started_unix=time.time(),
            scope='explicit_BTOGE_reconstruction_only',completed_artifact=str(args.out/'reconstruction/report.json')))
        print('Tracked fit worker',process.pid,'log',logfile,flush=True)
        return
    select_device(args.device)
    if args.stage=='segment':segment(args.out,args.device,args.start,args.stop)
    elif args.stage=='fit':fit(args.out,args.device)
    elif args.stage=='postprocess':postprocess(args.out,args.device)
    else:score_report(args.out)


if __name__=='__main__':main()
