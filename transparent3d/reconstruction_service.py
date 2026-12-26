"""One reconstruction entry point for CLI, Studio and reproducible pilot runs.

References and measurements are intentionally absent from this interface. Derived
segmentation caches retain the existing per-frame context validation; a complete
input digest additionally identifies each geometry run. Outputs are never reused.
"""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from transparent3d.config import FitConfig
from transparent3d.scene import read_json,write_json

SERVICE_VERSION = 1


def input_digest(source,config,checkpoint=None,masks_dir=None):
    """Content-based, includes raw sensor, masks/confidence, poses and config."""
    source=Path(source);h=hashlib.sha256()
    h.update(json.dumps(config,sort_keys=True,default=str).encode())
    h.update(f'service={SERVICE_VERSION}'.encode())
    paths=[source/p for p in ('intrinsics.json','workspace.json','frames.json','capture_manifest.json')]
    for folder in ('color','depth_raw','roi','background','initialization'):
        paths+=sorted((source/folder).rglob('*')) if (source/folder).is_dir() else []
    if checkpoint:paths.append(Path(checkpoint))
    if masks_dir:paths+=sorted(Path(masks_dir).rglob('*'))+sorted(Path(masks_dir).parent.glob('*_confidence.npz'))+[Path(masks_dir).parent/'session.json']
    for path in paths:
        if path.is_file():
            h.update(str(path.resolve()).encode());h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def run_reconstruction(source,config,device,out,checkpoint=None,*,masks_dir=None,reviewed=False,
                       mode=None,consensus_mode='rank_trim',contour_on=False,
                       progress=None,segmentation_progress=None,cancelled=None):
    from transparent3d.segmentation import resolve_mask_checkpoint
    from transparent3d.annotations import predict_session
    from transparent3d.scene import load_scene
    from transparent3d.pose_refinement import prepare_scene_poses
    from transparent3d.quality import geometry_view_split
    from transparent3d.geometry_router import reconstruct_routed
    source,out=Path(source),Path(out);cfg=copy.deepcopy(config)
    if out.resolve()==source.resolve() or any((source/p).resolve()==out.resolve() or (source/p).resolve() in out.resolve().parents for p in ('color','depth_raw','depth_native_raw','roi','labels')):
        raise ValueError('Reconstruction output must not overwrite sensor or label data')
    if out.exists() and any(out.iterdir()):raise ValueError('Use a fresh reconstruction output; previous artifacts are preserved')
    for p in ('frames.json','intrinsics.json'):
        if not (source/p).is_file():raise ValueError(f'insufficient_data: missing {source/p}')
    records=read_json(source/'frames.json')
    if not isinstance(records,list) or not records:raise ValueError('insufficient_data: empty frames')
    if reviewed and masks_dir is None:raise ValueError('R0 requires an explicit reviewed masks directory')
    if masks_dir and not reviewed and any('gt' in p.lower() or p.lower() in ('labels','ground_truth_masks') for p in Path(masks_dir).parts):
        raise ValueError('GT/reviewed masks require explicit reviewed mode (diagnostic R0 only)')
    cfg['ignore_manual_labels']=True
    # Disable reference-driven QC in every fitting route, including pose refinement.
    cfg['auto_qc']={'enabled':False}
    cfg.setdefault('pose_refinement',{}).update(exclude_workspace=True,masknet_exclusion=False)
    from transparent3d.capture_metadata import validate_record,validate_sensor_metadata
    sensor_check=validate_sensor_metadata(read_json(source/'intrinsics.json'))
    if sensor_check['errors']:raise ValueError('recapture_required: '+', '.join(sensor_check['errors']))
    for record in records:
        check=validate_record(record,cfg.get('capture',{}).get('max_sync_skew_ms',20.))
        if check['errors']:raise ValueError('recapture_required: '+str(record.get('stem'))+' '+', '.join(check['errors']))
    from transparent3d.pose_consistency import resolve_options
    consistency_options=resolve_options(cfg.get('pose_consistency'))
    from transparent3d.mask_reliability import resolve_options as resolve_reliability,triage_session,message as reliability_message
    reliability_options=resolve_reliability(cfg.get('mask_reliability'))
    fit=FitConfig.from_dict(cfg['reconstruction'])
    if fit.allow_interior_depth:
        intr=read_json(source/'intrinsics.json')
        if intr.get('depth_alignment')!='color':raise ValueError('needs_review: depth alignment must be recorded as color')
        if any(validate_record(r)['unknown'] for r in records):raise ValueError('needs_review: validated depth requires measured RGB-depth timestamps/tracking')
    if not fit.allow_interior_depth:fit.depth_weight=0.
    cfg['reconstruction']=fit.to_dict()
    checkpoint=resolve_mask_checkpoint(source,checkpoint,cfg['segmentation']) if masks_dir is None else None
    if checkpoint and not Path(checkpoint).is_file():raise ValueError(f'Missing checkpoint: {checkpoint}')
    selected_mode=mode or cfg.get('geometry',{}).get('mode','learned_sdf')
    cfg['geometry']=dict(mode=selected_mode,consensus_mode=consensus_mode,contour_on=contour_on)
    digest=input_digest(source,cfg,checkpoint,masks_dir)
    out.mkdir(parents=True,exist_ok=True)
    provenance=dict(version=SERVICE_VERSION,input_sha256=digest,configuration=cfg,source=str(source.resolve()),
        checkpoint=str(checkpoint) if checkpoint else None,
        checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() if checkpoint else None,
        mask_role='reviewed_diagnostic' if reviewed else 'predicted',reference_mesh_used=False,
        reviewed_masks_used_for_fitting=bool(reviewed),sensor_metadata_check=sensor_check,metadata_checks={r.get('stem',''):validate_record(r) for r in records},
        metric_accuracy_verified=False,status='needs_review')
    write_json(out/'service.json',provenance)
    try:
        if cancelled and cancelled():raise InterruptedError('Cancelled before fitting')
        reliability=triaged=None
        pose_file,_=prepare_scene_poses(source,out/'pose_refinement',cfg,checkpoint,cancelled=cancelled)
        if masks_dir is None:
            masks=predict_session(source,cfg,checkpoint,device,pose_file=pose_file,progress=segmentation_progress,cancelled=cancelled)
            if masks['cancelled']:raise InterruptedError('Segmentation cancelled')
            if reliability_options['enabled']:
                # Accept, repair or drop masks by cross-view evidence; no hand editing.
                triaged=triage_session(source,cfg,out/'mask_reliability',read_json(pose_file or source/'frames.json'),pose_file is not None,checkpoint,device,
                    masks.get('failed'),cancelled,(lambda i,n,name:segmentation_progress(i,n,name)) if segmentation_progress else None)
                reliability=triaged['report'];pose_file=triaged['pose_file'] or pose_file
                provenance['mask_reliability']={k:reliability.get(k) for k in ('version','status','reasons','applied','trusted_before_alignment','trusted_before','accepted','repaired','dropped','missing_heldout','disagreeing_heldout','alignment')}
            if masks.get('failed') and not (reliability and reliability['applied']):raise ValueError(f"needs_review: failed masks: {masks['failed']}"+(' · '+reliability_message(reliability) if reliability and reliability_message(reliability) else ''))
        if masks_dir:
            from transparent3d.geometry_router import load_sensor_scene
            scene=load_sensor_scene(source,out,checkpoint,cfg,device,masks_dir,cfg.get('allow_estimated_poses',False),pose_file=pose_file,reviewed=reviewed)
        else:
            used=triaged if triaged and triaged['masks_dir'] else dict(masks_dir=None,metadata=None,excluded=None)
            scene=load_scene(source,cfg,used['masks_dir'],None if used['masks_dir'] else checkpoint,device,out,pose_file=pose_file,mask_metadata=used['metadata'],excluded=used['excluded'])
        if masks_dir:
            from transparent3d.table_dataset import apply_pseudo_confidence
            apply_pseudo_confidence(scene,masks_dir,read_json(source/'intrinsics.json'))
        locked=cfg.get('locked_geometry_frames')
        if locked is not None and [v.name for v in scene.views]!=locked:raise ValueError('needs_review: rejected views would change the locked pilot comparison')
        if masks_dir is None:
            from transparent3d.annotations import cached_prediction,prediction_index
            from transparent3d.scene import write_image
            index=prediction_index(source)
            for view in scene.views:
                if triaged and triaged['masks_dir']:
                    import cv2
                    write_image(out/'predicted_masks'/(view.name+'.png'),cv2.imread(str(triaged['masks_dir']/(view.name+'.png')),0));continue
                entry=index.get(view.name,{})
                saved=cached_prediction(source,view.name,entry.get('context_sha256'))
                if saved is None:raise ValueError('Segmentation cache changed before export')
                write_image(out/'predicted_masks'/(view.name+'.png'),saved[0])
        if not scene.views:raise ValueError('insufficient_data: no valid silhouettes/poses')
        train,held=geometry_view_split(scene.views,fit.holdout_stride)
        if any(not np.any((scene.views[i].mask>0)&(True if scene.views[i].valid_mask is None else scene.views[i].valid_mask>0)) for i in train):
            raise ValueError('insufficient_data: no observed foreground in a training silhouette')
        provenance['unknown_coverage']={v.name:float((v.valid_mask==0).mean()) if v.valid_mask is not None else None for v in scene.views}
        provenance.update(training=[scene.views[i].name for i in train],heldout=[scene.views[i].name for i in held],
                          resolved_fit=fit.to_dict(),pose_file=str(pose_file) if pose_file else str(source/'frames.json'))
        consistency=consistency_warning=None
        if consistency_options['enabled']:
            # Poses as given to fitting, before any silhouette-driven correction.
            from transparent3d.pose_consistency import check_scene,message
            consistency=check_scene(scene,consistency_options,cancelled);consistency_warning=message(consistency)
            write_json(out/'pose_consistency.json',consistency)
            provenance['pose_consistency']={k:consistency.get(k) for k in ('status','reasons','offset_mm','median_iou','suspect_views')}
        write_json(out/'service.json',provenance)
        if consistency and consistency['status']=='inconsistent' and consistency_options['action']=='block':
            raise ValueError('needs_review: '+consistency_warning)
        mesh,report=reconstruct_routed(scene,fit,device,out,progress,cancelled,
            mode=selected_mode,
            consensus_mode=consensus_mode,contour_on=contour_on,resolved_config=True)
        from transparent3d.quality import capture_quality
        report['capture_quality']=capture_quality([v.pose for v in scene.views],scene.height,cfg.get('capture',{}))
        if reviewed and 'routing' in report:
            report['routing'].update(no_reference_or_GT=False,GT_masks_used_for_diagnostic_fitting=True)
            write_json(out/'routing.json',report['routing'])
        if sensor_check['unknown'] or any(row['unknown'] for row in provenance['metadata_checks'].values()):
            quality=report.setdefault('quality',{})
            quality['status']='needs_review'
            quality.setdefault('reasons',[]).append('Capture metadata incomplete; unknown sensor evidence is not PASS.')
        if consistency is not None:report['pose_consistency']=provenance['pose_consistency']
        if reliability is not None:
            report['mask_reliability']=provenance['mask_reliability'];note=reliability_message(reliability)
            if note:
                quality=report.setdefault('quality',{});reasons=quality.setdefault('reasons',[])
                # A completed triage is information; missing trust is a reason to rescan.
                reasons.append(note) if reliability['applied'] else reasons.insert(0,note)
                if not reliability['applied'] or reliability['dropped'] or reliability['repaired']:quality['status']='needs_review'
        if consistency_warning:
            quality=report.setdefault('quality',{});quality['status']='needs_review'
            quality['reasons']=[consistency_warning]+quality.get('reasons',[])
        from transparent3d.top_bound import message as top_message
        top_warning=top_message(report.get('top_constraint'))
        if top_warning:
            quality=report.setdefault('quality',{});quality['status']='needs_review'
            quality.setdefault('reasons',[]).append(top_warning)
        provenance['status']=report.get('quality',{}).get('status','needs_review')
        report['service']=provenance;write_json(out/'service.json',provenance);write_json(out/'report.json',report)
        return mesh,report
    except (ValueError,RuntimeError,InterruptedError) as exc:
        provenance.update(status='recapture_required' if 'recapture_required' in str(exc) else 'insufficient_data' if 'insufficient_data' in str(exc) else 'needs_review',error=str(exc))
        write_json(out/'service.json',provenance)
        raise
