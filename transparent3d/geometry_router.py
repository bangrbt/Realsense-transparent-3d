"""Conservative prediction-only routing. No reference, label or model loading."""
from dataclasses import dataclass,asdict
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter,binary_erosion,binary_dilation
from transparent3d.contour_field import consensus,azimuth_sectors,extract_surface,stabilize_round_sections
from transparent3d.quality import geometry_view_split
from transparent3d.scene import write_json
from transparent3d.mesh_check import topology


@dataclass(frozen=True)
class RoutingPolicy:
    coarse_step_m:float=.003
    fine_step_m:float=.0008
    padding_m:float=.012
    min_donors:int=12
    min_sectors:int=6
    max_open_gap:float=.05
    max_disagreement:float=.10
    min_vertical_continuity:float=.98


def open_gap(mask):
    m=mask>0;yy,xx=np.where(m)
    if not len(yy):return 1.
    lo,hi=int(yy.min()),int(yy.max()+1);lo,hi=lo+int(.2*(hi-lo)),hi-int(.2*(hi-lo))
    gaps=total=0
    for row in m[lo:hi]:
        ids=np.flatnonzero(row)
        if len(ids):
            span=int(ids[-1]-ids[0]+1);gaps+=span-len(ids);total+=span
    return float(gaps/max(1,total))


def inspect_support(scene,stride=5,policy=RoutingPolicy(),cancelled=None):
    training,held=geometry_view_split(scene.views,stride);views=[scene.views[i] for i in training]
    r=scene.radius*1.4
    axes=[np.arange(-r,r,policy.coarse_step_m,dtype='f'),np.arange(-r,r,policy.coarse_step_m,dtype='f'),
          np.arange(-.03,scene.height*1.2,policy.coarse_step_m,dtype='f')]
    info=dict(policy=asdict(policy),training=[v.name for v in views],heldout=[scene.views[i].name for i in held],
              no_reference_or_GT=True,heldout_masks_used=False,reasons=[])
    if len(views)<policy.min_donors:
        info['reasons'].append('insufficient_donors');info['passed']=False;return info,axes,None
    sectors=len(set(azimuth_sectors(views).tolist()))
    legacy=consensus(axes,views,scene.K,cancelled,mode='rank_trim')
    robust=consensus(axes,views,scene.K,cancelled,mode='sector_agreement')
    floor=-axes[2]-.001;legacy=np.maximum(legacy,floor);robust=np.maximum(robust,floor)
    inside=np.isfinite(legacy)&(legacy<0);liberal=np.isfinite(robust)&(robust<0)
    mass=inside.sum((0,1));active=np.flatnonzero(mass>0)
    continuity=float(np.count_nonzero(mass[active[0]:active[-1]+1]>0)/len(mass[active[0]:active[-1]+1])) if len(active) else 0.
    # Ignore a one-coarse-voxel aliasing shell, not missing interior volume.
    core_a,core_b=binary_erosion(inside),binary_erosion(liberal)
    disputed=(core_a&~binary_dilation(liberal))|(core_b&~binary_dilation(inside))
    disagreement=float(np.count_nonzero(disputed)/max(1,np.count_nonzero(core_a|core_b)))
    gap=float(np.quantile([open_gap(v.mask) for v in views],.9))
    info.update(sectors=sectors,coarse_negative_nodes=int(inside.sum()),vertical_continuity=continuity,
                silhouette_disagreement=disagreement,open_gap_p90=gap,
                zero_mask_count=sum(not np.any(v.mask) for v in views))
    for failed,reason in [(not inside.any(),'empty_coarse_hull'),(sectors<policy.min_sectors,'insufficient_azimuth_sectors'),
        (continuity<policy.min_vertical_continuity,'vertical_mass_gap'),(gap>policy.max_open_gap,'fragmented_silhouettes'),
        (disagreement>policy.max_disagreement,'inter_view_disagreement'),(not np.isfinite(legacy).all(),'unobserved_coarse_nodes')]:
        if failed:info['reasons'].append(reason)
    info['passed']=not info['reasons']
    return info,axes,legacy


def contour_surface(scene,training,mode='rank_trim',stabilize=False,policy=RoutingPolicy(),cancelled=None,constrain_top=False,rim=None):
    views=[scene.views[i] for i in training];r=scene.radius*1.4
    axes=[np.arange(-r,r,.003,dtype='f'),np.arange(-r,r,.003,dtype='f'),np.arange(-.03,scene.height*1.2,.003,dtype='f')]
    field=np.maximum(consensus(axes,views,scene.K,cancelled,mode=mode),-axes[2]-.001)
    inside=np.argwhere(np.isfinite(field)&(field<0))
    if not len(inside):raise ValueError('No mask-supported coarse hull')
    points=np.column_stack([a[inside[:,k]] for k,a in enumerate(axes)])
    low,high=points.min(0)-policy.padding_m,points.max(0)+policy.padding_m
    axes=[np.arange(a,b,policy.fine_step_m,dtype='f') for a,b in zip(low,high)]
    if np.prod(list(map(len,axes)))>12_000_000:raise ValueError('Contour lattice exceeds safe node budget')
    field=consensus(axes,views,scene.K,cancelled,mode=mode)
    if not np.isfinite(field).all():raise ValueError('Unobserved fine contour nodes')
    field=gaussian_filter(field,1.);count=0
    if stabilize:field,count=stabilize_round_sections(field,axes)
    field=np.maximum(field,-axes[2]-.001)
    if any(np.take(field,[0,-1],axis=k).min()<=0 for k in range(3)):raise ValueError('Truncated contour field')
    mesh,cleanup=extract_surface(field,axes);top=None
    if constrain_top:
        from transparent3d.top_bound import estimate_top
        top=estimate_top(mesh,views,scene.K,rim)
        if top['applied']:mesh,cleanup=extract_surface(np.maximum(field,axes[2]-top['ceiling_m']),axes)
    return mesh,dict(top_constraint=top or dict(applied=False,reason='disabled'),consensus_mode=mode,contour_stabilization=stabilize,eligible_slices=count,cleanup=cleanup,
        step_mm=policy.fine_step_m*1000,bounds_m=[low.tolist(),high.tolist()],no_reference_or_GT=True)


def reconstruct_routed(scene,config,device,directory,progress=None,cancelled=None,mode='auto',consensus_mode='rank_trim',contour_on=False,resolved_config=False):
    from transparent3d.reconstruction import reconstruct
    import open3d as o3d
    if mode not in ('auto','learned_sdf','contour_field','legacy'):raise ValueError('Unknown geometry mode')
    directory=Path(directory)
    if resolved_config:
        from transparent3d.quality import reconstruction_preflight
        train,_=geometry_view_split(scene.views,config.holdout_stride)
        reconstruction_preflight([scene.views[i].pose for i in train],config.max_azimuth_gap_deg,config.allow_incomplete_coverage)
    if (directory/'mesh.ply').exists() or (directory/'routing.json').exists():raise ValueError('Use a fresh reconstruction output')
    gate,_,_=inspect_support(scene,config.holdout_stride,cancelled=cancelled) if mode in ('auto','contour_field') else (dict(passed=False,reasons=['explicit_learned_sdf']),None,None)
    selected='contour_field' if mode=='contour_field' or (mode=='auto' and gate['passed']) else 'learned_sdf'
    decision=dict(requested=mode,selected=selected,gate=gate,consensus_mode=consensus_mode,contour_on=contour_on,
                  no_reference_or_GT=True,scope='observable silhouette exterior; hidden cavities unverified')
    directory.mkdir(parents=True,exist_ok=True);write_json(directory/'routing.json',decision)
    if selected=='contour_field':
        try:
            train,_=geometry_view_split(scene.views,config.holdout_stride)
            rim=None
            if config.silhouette_top_constraint and config.rgb_rim_constraints:
                from transparent3d.rim_constraints import observed_rim
                rim=observed_rim(scene,train)
            mesh,info=contour_surface(scene,train,consensus_mode,contour_on,cancelled=cancelled,
                constrain_top=config.silhouette_top_constraint,rim=rim)
            if rim is not None:info['rgb_rim_constraint']=rim
            # Never publish disconnected artifacts through the automatic route.
            if topology(mesh)!=(True,False) or len(mesh.cluster_connected_triangles()[1])!=1:
                raise ValueError('Contour output failed topology/component guard')
            o3d.io.write_triangle_mesh(str(directory/'mesh.ply'),mesh)
            report=dict(info,device=device,median_iou=None,object_count=1,watertight=True,self_intersecting=False,elapsed_seconds=0.,routing=decision)
            write_json(directory/'report.json',report);return mesh,report
        except ValueError as exc:
            decision.update(selected='learned_sdf',fallback_reason=str(exc));write_json(directory/'routing.json',decision)
    if not any(np.any(v.mask) for v in scene.views):
        decision.update(status='insufficient_evidence');write_json(directory/'routing.json',decision)
        raise ValueError('No observed foreground: cannot reconstruct a verified object')
    if mode!='legacy' and not resolved_config:
        from transparent3d.config import FitConfig
        config=FitConfig.from_dict(dict(grid_resolution=32,fine_grid_resolution=48,image_size=96,fine_image_size=128,
            iterations=600,hull_initialization_steps=200,batch_views=2,workspace_bounds=True,auto_bounds=False,
            support_plane_weight=.1,learning_rate_end_ratio=.2,gradient_clip_norm=1.,holdout_stride=config.holdout_stride,
            refine_calibrated_contours=False,depth_weight=0.,predicted_normal_weight=0.,optimise_estimated_poses=False,
            allow_incomplete_coverage=config.allow_incomplete_coverage))
    decision['sdf_settings']=config.to_dict();write_json(directory/'routing.json',decision)
    mesh,report=reconstruct(scene,config,device,directory,progress,cancelled)
    report['routing']=decision;write_json(directory/'report.json',report)
    return mesh,report


def load_sensor_scene(path,out,checkpoint,config,device='cpu',masks_dir=None,allow_estimated=False,pose_file=None,reviewed=False):
    """Never consult labels.json, manual masks, CAD, QC meshes or scene models."""
    from transparent3d.scene import read_json,intrinsics_matrix,Scene,View,write_image
    from transparent3d.geometry import validate_pose,workspace_roi
    from transparent3d.segmentation import LearnedSegmenter
    from transparent3d.zero_label import session_features
    path=Path(path);out=Path(out);intr=read_json(path/'intrinsics.json');K=intrinsics_matrix(intr)
    records=read_json(pose_file or path/'frames.json');w=read_json(path/'workspace.json') if (path/'workspace.json').exists() else config['workspace']
    if masks_dir is not None and not reviewed and any('gt' in p.lower() or p.lower() in ('labels','ground_truth_masks') for p in Path(masks_dir).parts):
        raise ValueError('Only predicted masks may enter automatic reconstruction')
    net=None if masks_dir else LearnedSegmenter(checkpoint,device,tta_mode=config['segmentation'].get('tta_mode','hflip'))
    views=[];seen=set();frames=set()
    for i,row in enumerate(records):
        name=row['stem']
        if Path(name).name!=name or name in ('.','..') or name in seen:raise ValueError('Unsafe/duplicate frame')
        seen.add(name)
        if not row.get('pose_valid'):continue
        source=row.get('pose_source','unknown')
        if source not in ('calibrated','synthetic_ground_truth') and not allow_estimated:raise ValueError('Explicit --allow-estimated-poses required')
        if row.get('pose_frame_id'):frames.add(row['pose_frame_id'])
        if len(frames)>1:raise ValueError('Mixed world coordinate frames')
        pose=validate_pose(row['T_cam_from_world']);image=cv2.imread(str(path/'color'/(name+'.png')))
        if image is None:raise ValueError('Missing sensor RGB')
        roi=cv2.imread(str(path/'roi'/(name+'.png')),0)
        if roi is None:roi=workspace_roi(image.shape[:2],pose,K,w['radius_m'],w['height_m'])
        if masks_dir:
            mask=cv2.imread(str(Path(masks_dir)/(name+'.png')),0)
            provenance=dict(method='explicit_reviewed_mask' if reviewed else 'explicit_predicted_mask')
        else:
            maps=None
            if net.model.input_channels==7:
                maps=(np.zeros((7,*roi.shape),'f') if net.geometric_schema=='rgb_only_v1' else
                      session_features(path,row,records,geometric_schema=net.geometric_schema)[0])
            mask,provenance=net.segment(image,roi,geometric=maps)
        if mask is None or mask.shape!=image.shape[:2]:raise ValueError('Predicted raster mismatch')
        write_image(out/'predicted_masks'/(name+'.png'),mask)
        depth=None
        if config.get('reconstruction',{}).get('allow_interior_depth',False):
            scale=intr.get('depth_scale')
            if scale is None or not np.isfinite(scale) or scale<=0:raise ValueError('Missing/invalid depth scale')
            raster=cv2.imread(str(path/'depth_raw'/(name+'.png')),-1)
            if raster is not None:
                if raster.shape!=mask.shape:raise ValueError('Depth raster mismatch')
                depth=raster.astype('f')*scale
        D=np.asarray(intr.get('coeffs',[0.]*5))
        if np.any(D):
            a,b=cv2.initUndistortRectifyMap(K,D,None,K,image.shape[1::-1],cv2.CV_32FC1)
            image=cv2.remap(image,a,b,cv2.INTER_LINEAR);mask=cv2.remap(mask,a,b,cv2.INTER_NEAREST)
            if depth is not None:depth=cv2.remap(depth,a,b,cv2.INTER_NEAREST)
        views.append(View(name,image,mask,pose,provenance,pose_source=source,sequence_index=row.get('sequence_index',i),depth_m=depth,
            geometry_holdout=row.get('geometry_holdout',bool(config['reconstruction'].get('holdout_stride',5) and len(records)>=10 and row.get('sequence_index',i)%config['reconstruction'].get('holdout_stride',5)==config['reconstruction'].get('holdout_stride',5)-1))))
    refinement_path=Path(pose_file).parent/'report.json' if pose_file is not None else None
    refinement=read_json(refinement_path) if refinement_path is not None and refinement_path.is_file() else {}
    return Scene(K,views,w['radius_m'],w['height_m'],pose_refinement=refinement)
