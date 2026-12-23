#!/usr/bin/env python3
"""Run one local RGB-D dataset in an isolated session, then export visual results.

Raw files are linked read-only by convention, never modified. Reviewed labels are
opened only after inference/reconstruction. Plotly is used for the offline viewer.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import numpy as np
    import torch
    import yaml
    from transparent3d.config import load_config, select_device
    from transparent3d.scene import read_json, write_json
    from transparent3d.annotations import prediction_index
    from transparent3d.geotrans_cli import protected_files, evaluate_run
    from transparent3d.reconstruction_service import run_reconstruction
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    parser.add_argument('--iterations', type=int, default=800)
    parser.add_argument('--resume', action='store_true', help='Reuse completed poses/masks; restart geometry optimizer from scratch')
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    if (out.exists() and not args.resume) or source == out or source in out.parents:
        raise ValueError('Use a new output directory outside the original scan.')
    select_device(args.device)
    before = protected_files(source)
    session = out/'session'
    if args.resume:
        original = read_json(out/'source_manifest.json')
        if original['source']!=str(source) or original['input_sha256']!=before:
            raise ValueError('Protected source no longer matches the interrupted run.')
        if (out/'reconstruction/mesh.ply').exists():raise ValueError('A completed mesh already exists; use a new output.')
        cfg = load_config(out/'config.yaml')
        write_json(out/'interrupted_run.json',{'status':'interrupted_before_mesh_export',
            'previous_configuration':cfg,'restart_uses_cached_predictions':True,'optimizer_state_resumed':False})
        cfg['reconstruction']['iterations']=args.iterations
    else:
        out.mkdir(parents=True);session.mkdir()
        for name in ('color','depth_raw','depth_native_raw','roi','background','background.png','initialization'):
            path = source/name
            if path.exists():(session/name).symlink_to(path, target_is_directory=path.is_dir())
        for name in ('frames.json','intrinsics.json','workspace.json','capture_manifest.json'):
            if (source/name).exists():shutil.copy2(source/name, session/name)
        cfg = load_config(ROOT/'configs/geotrans.yaml')
        cfg.update(allow_estimated_poses=True, ignore_manual_labels=True)
        cfg['reconstruction'].update(iterations=args.iterations, grid_resolution=48, fine_grid_resolution=64,
            image_size=160, fine_image_size=224, hidden_width=96, batch_views=2,
            learning_rate=.0005, learning_rate_end_ratio=.2, gradient_clip_norm=1.,
            hull_initialization_steps=200, optimise_estimated_poses=True,
            pose_translation_limit_m=.005, pose_rotation_limit_deg=1., pose_prior_weight=.05)
    (out/'config.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
    if not args.resume:
        write_json(out/'source_manifest.json', {'source':str(source), 'input_sha256':before,
            'isolation':'derived session with raw input symlinks, no labels in inference session',
            'reference_used_for_inference':False, 'configuration':cfg})
    started = time.monotonic()
    write_json(out/'status.json', {'phase':'reconstruction','source':str(source)})
    try:
        if args.resume:
            from transparent3d.scene import load_scene
            from transparent3d.reconstruction import reconstruct
            from transparent3d.config import FitConfig
            from transparent3d.reconstruction_service import input_digest
            pose_file=out/'reconstruction/pose_refinement/refined_frames.json'
            if not pose_file.is_file() or not (session/'predictions.json').is_file():
                raise ValueError('Cannot resume: completed pose file and predictions are required.')
            scene=load_scene(session,cfg,device=args.device,artifacts=out/'reconstruction',pose_file=pose_file)
            mesh,report=reconstruct(scene,FitConfig.from_dict(cfg['reconstruction']),args.device,out/'reconstruction',
                progress=lambda i,n,q:print(f'SDF {i}/{n} training_iou={q:.4f}',flush=True))
            service=read_json(out/'reconstruction/service.json')
            if service.get('sensor_metadata_check',{}).get('unknown') or any(
                    row.get('unknown') for row in service.get('metadata_checks',{}).values()):
                report.setdefault('quality',{}).update(status='needs_review')
                report['quality'].setdefault('reasons',[]).append('Capture metadata incomplete; unknown sensor evidence is not PASS.')
            service.update(configuration=cfg,input_sha256=input_digest(session,cfg),
                status=report.get('quality',{}).get('status','needs_review'),
                geometry_restarted_after_interruption=True,optimizer_state_resumed=False)
            report['service']=service
            routing_path=out/'reconstruction/routing.json'
            if routing_path.exists():
                routing=read_json(routing_path)
                routing.update(sdf_settings=cfg['reconstruction'],geometry_restarted_after_interruption=True)
                report['routing']=routing
                write_json(routing_path,routing)
            write_json(out/'reconstruction/service.json',service)
            write_json(out/'reconstruction/report.json',report)
        else:
            mesh, report = run_reconstruction(session,cfg,args.device,out/'reconstruction',
                progress=lambda i,n,q: print(f'SDF {i}/{n} training_iou={q:.4f}',flush=True),
                segmentation_progress=lambda i,n,name: print(f'MASK {i}/{n} {name}',flush=True))
        segmentation = out/'segmentation';segmentation.mkdir()
        entries = prediction_index(session)
        for folder in ('masks','baseline_masks','overlays'):(segmentation/folder).mkdir()
        for name, entry in entries.items():
            import cv2
            mask = cv2.imread(str(session/entry['path']),0)
            from transparent3d.scene import write_image
            write_image(segmentation/'masks'/(name+'.png'),mask)
            with np.load(session/entry['auxiliary_path'],allow_pickle=False) as aux:
                baseline = np.uint8(aux['initial_probability']>.5)*255
            write_image(segmentation/'baseline_masks'/(name+'.png'),baseline)
            shutil.copy2(session/entry['overlay_path'],segmentation/'overlays'/(name+'.png'))
            entry['path']='masks/'+name+'.png'
            entry['overlay_path']='overlays/'+name+'.png'
            entry['auxiliary_path']='../session/'+entry['auxiliary_path']
        write_json(segmentation/'predictions.json',entries)
        after = protected_files(source)
        if before != after:raise RuntimeError('Protected source inputs changed.')
        segmentation_report = {'source':str(source),'inputs_sha256':before,'predicted':len(entries),
            'failed':read_json(session/'prediction_report.json').get('failed',{}),
            'configuration':cfg,'human_labels_used_for_inference':False,'inputs_preserved':True,
            'scope':'same_scene_regression_not_unseen_objects','metric_accuracy_verified':False}
        write_json(segmentation/'run.json',segmentation_report)
        evaluation = evaluate_run(source,segmentation,segmentation/'evaluation.json') if (source/'labels.json').exists() else None
        summary = {'source':str(source),'elapsed_seconds':time.monotonic()-started,'device':args.device,
            'predicted_views':len(entries),'inputs_preserved':True,'segmentation':evaluation,
            'geometry':{key:report.get(key) for key in ('median_iou','heldout_mean_iou','heldout_median_iou',
                'training_views','independent_test_views','extent_mm','watertight','self_intersecting','object_count',
                'quality','initialization','joint_pose_corrections','capture_quality')},
            'metric_accuracy_verified':False,'segmentation_pretrained':True,'geometry_pretrained':False,
            'adapter_used':False,'configuration':cfg,
            'cuda_peak_allocated_mb':torch.cuda.max_memory_allocated()/1024**2 if args.device=='cuda' else None}
        write_json(out/'summary.json',summary)
        write_json(out/'status.json',{'phase':'rendering','source':str(source)})
        gc.collect()
        from geotrans_dataset_report import build_report
        build_report(out)
        write_json(out/'status.json',{'phase':'complete','source':str(source),'summary':'summary.json','viewer':'index.html'})
        print(json.dumps({k:summary[k] for k in ('device','predicted_views','inputs_preserved','elapsed_seconds')},indent=2))
        print(out/'index.html')
    except Exception as exc:
        write_json(out/'status.json',{'phase':'failed','error':str(exc),'source':str(source),
                                    'inputs_preserved':before==protected_files(source)})
        raise


if __name__ == '__main__':main()
