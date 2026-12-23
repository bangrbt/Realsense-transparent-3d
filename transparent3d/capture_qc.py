"""Evidence-only extensions to capture-report; no label/model/reference access."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from transparent3d.capture_metadata import validate_record,validate_sensor_metadata
from transparent3d.geometry import validate_pose
from transparent3d.scene import read_json,write_image,write_json
from transparent3d.tracking import pose_distance


def extend_report(root,out,records,intr,report,options):
    checks={};duplicates=[];bad={};seen={};last=None;last_time=None;jumps=[];loops=[]
    sensor_check=validate_sensor_metadata(intr);missing_intr=sensor_check['unknown']+sensor_check['errors']
    images=[];sync=[];unknown=[];lost=[];nonmonotonic=[]
    for record in records:
        name=record.get('stem','<missing>')
        if not isinstance(name,str) or Path(name).name!=name or name in ('.','..'):bad[str(name)]=['invalid_frame_name'];continue
        check=validate_record(record,options.get('max_sync_skew_ms',20.));checks[name]=check
        if check['errors']:bad[name]=check['errors'].copy()
        if check['unknown']:unknown.append(name)
        if check['sync_skew_ms'] is not None:sync.append(check['sync_skew_ms'])
        if 'tracking_lost' in check['errors']:lost.append(name)
        image=cv2.imread(str(root/'color'/(name+'.png')))
        if image is None:bad.setdefault(name,[]).append('missing_RGB');continue
        digest=hashlib.sha256(image.tobytes()).hexdigest()
        if digest in seen:duplicates.append(dict(view=name,duplicate_of=seen[digest]));bad.setdefault(name,[]).append('duplicate_RGB')
        seen[digest]=name
        t=record.get('rgb_timestamp_ms');d=record.get('rgb_timestamp_domain')
        if isinstance(t,(int,float)) and np.isfinite(t):
            if last_time and last_time[1]==d and t<=last_time[0]:nonmonotonic.append(name);bad.setdefault(name,[]).append('nonmonotonic_timestamp')
            last_time=(t,d)
        if record.get('pose_valid'):
            try:
                pose=validate_pose(record['T_cam_from_world'])
                if last is not None:
                    metres,degrees=pose_distance(last,pose)
                    # Sparse keyframes can legitimately span large distances; flag for review only.
                    if metres>options.get('max_keyframe_translation_m',.5) or degrees>options.get('max_keyframe_rotation_deg',80):
                        jumps.append(dict(view=name,translation_m=metres,rotation_deg=degrees));bad.setdefault(name,[]).append('possible_keyframe_pose_jump')
                last=pose
            except (ValueError,KeyError,TypeError):bad.setdefault(name,[]).append('invalid_pose')
        quality=record.get('pose_quality',{})
        if 'loop_consistency_ok' in quality:loops.append(dict(view=name,quality=quality))
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        if (gray>=250).mean()>options.get('max_saturated_fraction',.15):bad.setdefault(name,[]).append('saturation')
        if (gray<=5).mean()>options.get('max_underexposed_fraction',.25):bad.setdefault(name,[]).append('underexposure')
        thumb=cv2.resize(image,(200,112));cv2.putText(thumb,name,(5,16),0,.5,(0,255,255),1);images.append(thumb)
    observation_files=[root/'capture_observations.jsonl',root/'object_observations/capture_observations.jsonl']
    observed=tracking_lost_observations=0
    for path in observation_files:
        if path.is_file():
            for line in path.read_text().splitlines():
                try:
                    row=json.loads(line);observed+=1
                    tracking_lost_observations+=row.get('tracking_status')!='tracked'
                except (ValueError,TypeError):report['issues'].append('Malformed capture observation log')
    registration=None
    if (root/'session.json').is_file():
        meta=read_json(root/'session.json')
        if meta.get('format')=='transparent3d-table-labels-v1':
            registration={name:{k:row.get(k) for k in ('registration_rms_px','registration_coverage','qc_accepted')} for name,row in meta.get('accepted',{}).items()}
    unknown_metrics=[]
    for absent,name in ((bool(missing_intr),'sensor_calibration'),(bool(unknown),'timestamp_or_tracking_metadata'),
                        (not observed,'continuous_tracking_log'),(not loops,'loop_closure'),
                        (registration is None,'background_registration'),(True,'body_bottom_visibility')):
        if absent:unknown_metrics.append(name)
    for field,reason in (('blur_or_low_texture_views','blur_or_low_texture'),('workspace_clipped_views','workspace_clipped'),
                         ('missing_depth_or_background_views','missing_depth')):
        for name in report[field]:bad.setdefault(name,[]).append(reason)
    for name,error in report['rejected'].items():bad.setdefault(name,[]).append(error)
    severe=(bool(sensor_check['errors']) or len(report['per_view'])<3 or bool(report['rejected']) or any('invalid_pose' in e or 'rgb_depth_timestamp_mismatch' in e or 'loop_inconsistency' in e for e in bad.values()))
    status='recapture_required' if severe else ('needs_review' if bad or report['issues'] or unknown_metrics else 'ready')
    report.update(status=status,sensor_metadata_check=sensor_check,metadata_checks=checks,missing_sensor_metadata=missing_intr,unknown_metrics=unknown_metrics,
        duplicates=duplicates,possible_pose_jumps=jumps,nonmonotonic_timestamps=nonmonotonic,
        timestamp_skew_ms=sync,loop_closure=loops or None,background_registration=registration,
        body_bottom_visibility=None,bad_frames=bad,raw_frames_observed=observed or None,keyframe_count=len(records),
        tracking_lost_observations=tracking_lost_observations if observed else None,
        requested_views=report['capture_quality']['capture_plan'].get('missing_views',[]),
        criteria='project heuristics; unknown evidence never PASS; ready does not prove metric 3D accuracy')
    write_json(out/'bad_frames.json',bad);write_json(out/'requested_views.json',report['requested_views'])
    if images:
        columns=4;rows=(len(images)+columns-1)//columns;canvas=np.zeros((rows*112,columns*200,3),np.uint8)
        for i,im in enumerate(images):canvas[(i//columns)*112:(i//columns+1)*112,(i%columns)*200:(i%columns+1)*200]=im
        write_image(out/'overview.jpg',canvas)
    lines=['# Capture report',f"Status: **{status}**",f'Keyframes: {len(records)}; processed raw frames: {observed or "unknown"}.',
        '', 'Unknown/unavailable: '+', '.join(unknown_metrics), 'Missing sensor metadata: '+', '.join(missing_intr),'',
        '## Issues', *['- '+item for item in report['issues']], '', '## Bad frames',
        *[f'- {name}: '+', '.join(errors) for name,errors in bad.items()], '',
        '## Requested views',*[f"- Ring {v['ring']}, elevation {v['elevation_deg']}°, azimuth relative to first view {v['relative_azimuth_deg']}°" for v in report['requested_views']],
        '', 'No raw images, depth, poses or labels were modified. No measured surface accuracy is inferred.']
    (out/'capture_report.md').write_text('\n'.join(lines)+'\n')
