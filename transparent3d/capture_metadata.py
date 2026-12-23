"""Additive sensor provenance shared by live Studio and two-pass capture."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from transparent3d.geometry import validate_pose

SCHEMA_VERSION=1
POSE_CONVENTION='T_cam_from_world; meters; OpenCV camera x-right y-down z-forward; table world z-up'


def manifest(object_id,scene_id,session_id,background_id,lighting_id,config,phase='object'):
    ids=dict(object_id=object_id,scene_id=scene_id,session_id=session_id,background_id=background_id,lighting_id=lighting_id)
    if any(not isinstance(v,str) or not v.strip() for v in ids.values()):raise ValueError('Capture identities must be non-empty strings')
    return dict(ids,schema_version=SCHEMA_VERSION,phase=phase,pose_convention=POSE_CONVENTION,
        coordinate_units='meters',depth_units='sensor_Z16_times_depth_scale_m',source='D455_self_capture',
        label_role='unlabeled',configuration=config,
        configuration_sha256=hashlib.sha256(json.dumps(config,sort_keys=True,default=str).encode()).hexdigest())


def frame_metadata(frame,tracking_status='tracked'):
    keys=('timestamp_ms','rgb_timestamp_ms','depth_timestamp_ms','rgb_timestamp_domain','depth_timestamp_domain',
          'depth_frame_number','frame_number','host_timestamp_unix','host_monotonic_s','capture_controls')
    return dict({k:frame[k] for k in keys if k in frame},tracking_status=tracking_status,
        depth_raw_semantics='SDK aligned-to-color Z16; no hole fill; native sensor raster in depth_native_raw when available')


def validate_record(record,max_sync_ms=20.):
    """Missing legacy evidence is unknown, never a silently successful check."""
    errors=[];unknown=[]
    try:validate_pose(record['T_cam_from_world'])
    except (ValueError,KeyError,TypeError):errors.append('invalid_pose')
    for name in ('rgb_timestamp_ms','depth_timestamp_ms','rgb_timestamp_domain','depth_timestamp_domain','tracking_status'):
        value=record.get(name)
        if value is None:unknown.append(name)
        elif name.endswith('_ms') and (not isinstance(value,(float,int)) or not np.isfinite(value) or value<0):errors.append('invalid_'+name)
    a,b=record.get('rgb_timestamp_ms'),record.get('depth_timestamp_ms')
    domains=[record.get('rgb_timestamp_domain'),record.get('depth_timestamp_domain')]
    skew=None
    if all(isinstance(v,(float,int)) and np.isfinite(v) for v in (a,b)):
        if None not in domains and domains[0]==domains[1]:
            skew=abs(a-b)
            if skew>max_sync_ms:errors.append('rgb_depth_timestamp_mismatch')
        else:unknown.append('timestamp_comparable_domain')
    if record.get('tracking_status') not in (None,'tracked'):errors.append('tracking_lost')
    if record.get('pose_quality',{}).get('loop_consistency_ok') is False:errors.append('loop_inconsistency')
    return dict(errors=errors,unknown=unknown,sync_skew_ms=skew,status='invalid' if errors else 'unknown' if unknown else 'measured')


def save_native_depth(folder,name,frame):
    if 'depth_native_raw' in frame:
        from transparent3d.scene import write_image
        path=Path(folder)/'depth_native_raw'/(name+'.png')
        if path.exists():raise ValueError('Refusing to overwrite native raw depth')
        write_image(path,frame['depth_native_raw'])


def validate_sensor_metadata(intrinsics):
    errors=[];unknown=[]
    for key in ('depth_scale','native_depth_intrinsics','depth_to_color_extrinsics','depth_alignment'):
        if key not in intrinsics:unknown.append(key)
    if 'depth_scale' in intrinsics:
        value=intrinsics['depth_scale']
        if not isinstance(value,(int,float)) or not np.isfinite(value) or value<=0:errors.append('invalid_depth_scale')
    if 'depth_alignment' in intrinsics and intrinsics['depth_alignment']!='color':errors.append('depth_not_aligned_to_RGB')
    if 'native_depth_intrinsics' in intrinsics:
        try:
            data=intrinsics['native_depth_intrinsics'];values=np.array([data[k] for k in ('width','height','fx','fy','cx','cy')],float)
            if not np.isfinite(values).all() or np.any(values[:4]<=0):raise ValueError()
        except (KeyError,ValueError,TypeError):errors.append('invalid_native_depth_intrinsics')
    if 'depth_to_color_extrinsics' in intrinsics:
        try:
            data=intrinsics['depth_to_color_extrinsics'];R=np.asarray(data['rotation_column_major'],float).reshape(3,3,order='F')
            t=np.asarray(data['translation_m'],float)
            if t.shape!=(3,) or not np.isfinite(t).all() or not np.isfinite(R).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-4) or abs(np.linalg.det(R)-1)>1e-4:raise ValueError()
        except (KeyError,ValueError,TypeError):errors.append('invalid_depth_to_color_extrinsics')
    return dict(errors=errors,unknown=unknown,status='invalid' if errors else 'unknown' if unknown else 'measured')
