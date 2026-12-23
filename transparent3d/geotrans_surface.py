"""Training-only metric contour refinement of a learned Transparent3DSDF scene.

Native contours supply detail; the project's SDF supplies a bounded weak prior.
Unknown/out-of-frame pixels abstain. A candidate touching unknown space, changing
components or failing topology/reprojection guards is retained only as a failed
experiment. No reference mask/mesh or shape-class template enters reconstruction.
"""
from pathlib import Path
import copy
import hashlib
import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter,binary_dilation

from transparent3d.scene import read_json,write_json
from transparent3d.quality import geometry_view_split,reconstruction_preflight
from transparent3d.contour_field import distance_map,extract_surface,score,azimuth_sectors,sector_field
from transparent3d.evaluation import raycast_silhouettes


def native_field(axes,views,K,min_fraction=.45,cancelled=None,mode='rank_trim'):
    """96th percentile with one-neighbour rank averaging; metric signed votes."""
    maps=[distance_map(v) for v in views]
    if mode not in ('rank_trim','sector_agreement'):raise ValueError('Unknown native contour consensus mode.')
    sectors=azimuth_sectors(views) if mode=='sector_agreement' else None
    matrices=[np.asarray(K@v.pose[:3],np.float64) for v in views]
    shape=tuple(map(len,axes));result=np.empty(shape,np.float32)
    counts=np.zeros(shape,np.uint16)
    xx,yy=np.meshgrid(*axes[:2],indexing='ij');xy=np.column_stack((xx.ravel(),yy.ravel()))
    focal=float(np.sqrt(K[0,0]*K[1,1]));minimum=max(6,int(np.ceil(min_fraction*len(views))))
    for begin in range(0,shape[2],4):
        if cancelled and cancelled():raise InterruptedError('Stopped metric contour fusion.')
        zz=axes[2][begin:begin+4];xyz=np.empty((len(xy),len(zz),3),np.float64)
        xyz[:,:,:2]=xy[:,None,:];xyz[:,:,2]=zz
        points=xyz.reshape(-1,3);votes=np.empty((len(points),len(views)),np.float32)
        for i,(matrix,plane) in enumerate(zip(matrices,maps)):
            camera=points@matrix[:,:3].T+matrix[:,3];depth=camera[:,2]
            uv=camera[:,:2]/np.maximum(depth[:,None],1e-8)
            h,w=plane.shape
            known=(depth>.02)&(uv[:,0]>=0)&(uv[:,1]>=0)&(uv[:,0]<w-1)&(uv[:,1]<h-1)
            x=np.clip(uv[:,0],0,w-1.0001);y=np.clip(uv[:,1],0,h-1.0001)
            x0,y0=np.floor(x).astype(int),np.floor(y).astype(int);dx,dy=x-x0,y-y0
            sample=((1-dx)*(1-dy)*plane[y0,x0]+dx*(1-dy)*plane[y0,x0+1]
                    +(1-dx)*dy*plane[y0+1,x0]+dx*dy*plane[y0+1,x0+1])
            votes[:,i]=np.where(known,sample*depth/focal,np.nan)
        valid=np.isfinite(votes).sum(1)
        if mode=='sector_agreement':value=sector_field(votes,sectors)
        else:
            votes.sort(axis=1)
            rank=np.maximum(0,valid-1-np.rint(.04*(valid-1)).astype(int))
            indices=np.clip(rank[:,None]+np.arange(-1,2),0,np.maximum(valid-1,0)[:,None])
            value=np.take_along_axis(votes,indices,axis=1).mean(1)
        value[valid<minimum]=np.nan
        result[:,:,begin:begin+len(zz)]=value.reshape(shape[0],shape[1],len(zz))
        counts[:,:,begin:begin+len(zz)]=valid.reshape(shape[0],shape[1],len(zz))
    return result,counts


def refined_surface(scene,prior_mesh,checkpoint,fit,out,device='cpu',allow_estimated=False,cancelled=None,mode='rank_trim'):
    import open3d as o3d
    from transparent3d.networks import Transparent3DSDF
    training,held=geometry_view_split(scene.views,fit.holdout_stride)
    donors=[scene.views[i] for i in training]
    if len(donors)<8:raise ValueError('Metric contour fusion requires >=8 independent training views.')
    if any(v.pose_source not in ('calibrated','robot_hand_eye','synthetic_ground_truth') for v in donors) and not allow_estimated:
        raise ValueError('Estimated-pose contour refinement requires explicit research opt-in.')
    reconstruction_preflight([v.pose for v in donors],fit.max_azimuth_gap_deg,False)
    vertices=np.asarray(prior_mesh.vertices)
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    center=np.asarray(state['center_m']);scale=np.broadcast_to(state['scale_m'],(3,)).copy()
    # Expand a clipped learned search volume instead of sealing its cut boundary.
    pad=max(.015,.10*float(np.ptp(vertices,axis=0).max()))
    low=np.minimum(vertices.min(0)-pad,center-scale*.95)
    high=np.maximum(vertices.max(0)+pad,center+scale*.95)
    floor=fit.support_plane_weight>0
    if floor:low[2]=min(low[2],-.01)
    info={'method':'SDF_guided_native_training_contour_fusion','training':[v.name for v in donors],
        'heldout':[scene.views[i].name for i in held],'heldout_masks_used':False,
        'reference_used':False,'estimated_pose_opt_in':allow_estimated,
        'checkpoint_sha256':hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        'consensus_mode':mode,'sdf_prior_weight':.05,'smoothing_sigma_voxels':.8,'metric_accuracy_verified':False}
    field=None
    for attempt in range(3):
        step=max(.0008,float((high-low).max()/200),float((high-low)[:2].max()/145))
        axes=[np.arange(a,b+step*.5,step,dtype=np.float32) for a,b in zip(low,high)]
        if np.prod(list(map(len,axes)))>7_000_000:raise ValueError('Metric contour node budget exceeded.')
        field,count=native_field(axes,donors,scene.K,cancelled=cancelled,mode=mode)
        if floor:field=np.maximum(field,-axes[2]-.001)
        occupied=np.isfinite(field)&(field<0)
        if not occupied.any():raise ValueError('No independently supported contour volume.')
        touched=any(np.take(occupied,[0,-1],axis=k).any() for k in range(3))
        if not touched:break
        middle=(low+high)/2;half=(high-low)*.7;low,high=middle-half,middle+half
    if touched:raise ValueError('Training-supported volume still touches search boundary; no artificial sealing.')
    finite=np.isfinite(field)
    if np.any(binary_dilation(occupied,structure=np.ones((3,3,3),bool),iterations=3)&~finite):
        raise ValueError('Unobserved pixels meet the candidate surface; no guessed background cap.')
    # Unknown nodes are far from any zero crossing, therefore this finite fill
    # cannot create/carve an observed surface. Record the fraction explicitly.
    field[~finite]=max(4*step,float(np.nanmax(field)))
    model=Transparent3DSDF(state['cell_size'],state.get('frequency_bands',2),state.get('hidden_width',96)).to(device)
    model.load_state_dict(state['state_dict']);model.eval()
    ids=np.flatnonzero(np.abs(field.ravel())<4*step)
    shape=field.shape;norm=float(np.prod(scale)**(1/3))
    with torch.no_grad():
        for start in range(0,len(ids),32768):
            selected=ids[start:start+32768];ijk=np.unravel_index(selected,shape)
            world=np.column_stack([a[i] for a,i in zip(axes,ijk)])
            points=torch.as_tensor((world-center)/scale,dtype=torch.float32,device=device)
            sdf,_=model(points);prior=sdf.cpu().numpy()*norm
            field.ravel()[selected]+=.05*np.clip(prior-field.ravel()[selected],-2*step,2*step)
    field=gaussian_filter(field,.8)
    if floor:field=np.maximum(field,-axes[2]-.001)
    candidate,cleanup=extract_surface(field,axes)
    before=score(prior_mesh,donors,scene.K,cancelled);after=score(candidate,donors,scene.K,cancelled)
    components_before=len(prior_mesh.cluster_connected_triangles()[1]);components_after=len(candidate.cluster_connected_triangles()[1])
    topology=bool(candidate.is_watertight() and not candidate.is_self_intersecting())
    accepted=topology and after>=before-.01 and components_after==components_before
    info.update(accepted=accepted,step_m=step,lattice_shape=list(field.shape),unknown_fraction=float((~finite).mean()),
        topology_passed=topology,components_before=components_before,components_after=components_after,
        training_iou_before=before,training_iou_after=after,cleanup=cleanup,
        reason='accepted_by_training_reprojection_and_topology' if accepted else 'candidate_not_promoted')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    o3d.io.write_triangle_mesh(str(out/'contour_candidate.ply'),candidate)
    write_json(out/'contour_refinement.json',info)
    return (candidate if accepted else prior_mesh),info


def regularized_surface(scene,mesh,fit,out):
    """Bounded local surface regularization; never fills missing boundaries."""
    import open3d as o3d
    train,held=geometry_view_split(scene.views,fit.holdout_stride)
    donors=[scene.views[i] for i in train];before=score(mesh,donors,scene.K,None)
    selected=mesh;best=-1.;trials=[];original=np.asarray(mesh.vertices)
    components=len(mesh.cluster_connected_triangles()[1]);out=Path(out);out.mkdir(exist_ok=True)
    for iterations in (1,3,5):
        candidate=mesh.filter_smooth_taubin(number_of_iterations=iterations)
        displacement=float(np.linalg.norm(np.asarray(candidate.vertices)-original,axis=1).max())
        topology=bool(candidate.is_watertight() and not candidate.is_self_intersecting())
        value=score(candidate,donors,scene.K,None)
        accepted=bool(topology and displacement<=.0005 and value>=before-.01 and len(candidate.cluster_connected_triangles()[1])==components)
        info=dict(method='bounded_local_Taubin_regularization',iterations=iterations,accepted=accepted,
            maximum_vertex_displacement_world_units=displacement,displacement_limit_world_units=.0005,
            world_unit='nominal_metre_not_independently_verified',connectivity_changed=False,
            boundary_filling=False,topology_passed=topology,training_iou_before=before,training_iou_after=value,
            heldout_masks_used=False,reference_used=False,reason='accepted_by_training_reprojection_and_topology' if accepted else 'candidate_not_promoted')
        trials.append(info);o3d.io.write_triangle_mesh(str(out/f'taubin_{iterations}.ply'),candidate)
        if accepted and value>best:selected=candidate;best=value;chosen=dict(info)
    if best<0:chosen=dict(method='bounded_local_Taubin_regularization',accepted=False,reason='No bounded topology-passed candidate',heldout_masks_used=False,reference_used=False)
    chosen['trials']=trials;write_json(out/'regularization.json',chosen)
    return selected,chosen


def run_geometry_comparison(out,scene_name,device='cuda',variant='improved'):
    import open3d as o3d
    from transparent3d.reconstruction import reconstruct
    from transparent3d.config import FitConfig,load_config,ROOT
    from transparent3d.geotrans_comparison import comparison_scene
    if variant=='joint' and scene_name!='d455':raise ValueError('Joint bounded pose ablation is only eligible for D455 background poses.')
    out=Path(out);scene=comparison_scene(out,scene_name,'improved' if variant=='joint' else variant)
    target=out/scene_name/('geometry_'+variant)
    if (target/'comparison_report.json').exists():raise ValueError('Completed geometry exists; preserve it.')
    cfg=FitConfig(grid_resolution=32,fine_grid_resolution=48,image_size=160,fine_image_size=224,
        iterations=400,hull_initialization_steps=150,hidden_width=96,frequency_bands=4,batch_views=2,
        focus_foreground=True,normalize_mask_loss=True,contour_weight=.05,edt_weight=.025,
        select_best_training=True,alpha_start=1.2,alpha_end=1.,learning_rate=.0005,
        learning_rate_end_ratio=.2,gradient_clip_norm=1.,holdout_stride=5,
        workspace_bounds=True,auto_bounds=True,optimise_estimated_poses=variant=='joint',
        pose_translation_limit_m=.008,pose_rotation_limit_deg=1.5,
        depth_weight=0,normal_weight=.03,support_plane_weight=.10 if scene_name=='d455' else 0,
        rgb_rim_constraints=False,refine_calibrated_contours=False,soft_hull_initialization=False)
    if (target/'mesh.ply').exists() and (target/'report.json').exists():
        mesh=o3d.io.read_triangle_mesh(str(target/'mesh.ply'));report=read_json(target/'report.json')
    else:
        mesh,report=reconstruct(scene,cfg,device,target,progress=lambda i,n,q:print(f'FIT {scene_name} {variant} {i}/{n} {q:.4f}',flush=True))
    if variant in ('improved','joint'):
        if variant=='joint':
            records=read_json(target/'optimized_frames.json');lookup={r['stem']:r for r in records}
            scene=copy.deepcopy(scene)
            for view in scene.views:
                view.pose=np.asarray(lookup[view.name]['T_cam_from_world']);view.pose_source='silhouette_joint_estimated'
        selected=mesh;trials=[];best=-1.
        for mode in ('rank_trim','sector_agreement'):
            folder=target/('contour_'+mode);folder.mkdir(exist_ok=True)
            try:
                candidate,info=refined_surface(scene,mesh,target/'transparent3d_scene_sdf.pt',cfg,folder,device,True,mode=mode)
            except ValueError as exc:
                info=dict(accepted=False,reason=str(exc),heldout_masks_used=False,reference_used=False,consensus_mode=mode)
                write_json(folder/'contour_refinement.json',info)
            trials.append(info)
            if info['accepted'] and info['training_iou_after']>best:
                selected=candidate;best=info['training_iou_after'];refinement=dict(info)
        candidate,info=regularized_surface(scene,mesh,cfg,target/'local_regularization');trials.append(info)
        if info['accepted'] and info['training_iou_after']>best:
            selected=candidate;best=info['training_iou_after'];refinement=dict(info)
        if best<0:refinement=dict(accepted=False,reason='No candidate passed train-only reprojection/topology guards',heldout_masks_used=False,reference_used=False)
        refinement.update(trials=trials,selection='highest_training_IoU_among_topology_passed_candidates',heldout_used_for_selection=False)
        write_json(target/'contour_refinement.json',refinement)
        o3d.io.write_triangle_mesh(str(target/'mesh_final.ply'),selected)
        report['native_contour_refinement']=refinement
        report['final_topology']={'watertight':selected.is_watertight(),'self_intersecting':selected.is_self_intersecting(),
            'components':len(selected.cluster_connected_triangles()[1])}
    report['camera_scope']='D455_background_estimated' if scene_name=='d455' else 'TORM_inferred_intrinsics_extrinsics_scale_unverified'
    report['segmentation_pretrained_weights_used']=True
    report['segmentation_learned_adapter_used']=variant!='baseline'
    report['pretrained_weights_used_scope']='Transparent3DSDF weights only; segmentation uses SAM2.1 pretrained and optional local adapter'
    report['differences_from_paper'][0]='Grounding DINO Tiny + SAM2.1 Large; improved branch adds project-trained crop BR-TEM/ABR'
    report['metric_accuracy_verified']=False
    write_json(target/'comparison_report.json',report)


def polish_geometry(out,scene_name,variant='improved'):
    """Additional bounded candidate after an archived fit, preserving its final."""
    import open3d as o3d
    from transparent3d.config import FitConfig
    from transparent3d.geotrans_comparison import comparison_scene
    if variant not in ('improved','joint'):raise ValueError('Only learned-mask experiments have this optional postprocess.')
    out=Path(out);target=out/scene_name/('geometry_'+variant)
    if (target/'postprocessing_selection.json').exists():raise ValueError('Preserve completed surface selection.')
    state=torch.load(target/'transparent3d_scene_sdf.pt',map_location='cpu',weights_only=True)
    scene=comparison_scene(out,scene_name,'improved');cfg=FitConfig(**state['settings'])
    if variant=='joint':
        lookup={r['stem']:r for r in read_json(target/'optimized_frames.json')}
        for view in scene.views:view.pose=np.asarray(lookup[view.name]['T_cam_from_world']);view.pose_source='silhouette_joint_estimated'
    mesh=o3d.io.read_triangle_mesh(str(target/'mesh.ply'))
    candidate,info=regularized_surface(scene,mesh,cfg,target/'additional_local_regularization')
    old=read_json(target/'contour_refinement.json')
    promote=info['accepted'] and (not old['accepted'] or info['training_iou_after']>old['training_iou_after'])
    selected=dict(info if promote else old)
    selected.update(previous_refinement=old,additional_regularization=info,
        selected_mesh='mesh_final_regularized.ply' if promote else 'mesh_final.ply',
        heldout_used_for_selection=False,selection='train_only_reprojection_with_bounded_motion_and_topology')
    if promote:o3d.io.write_triangle_mesh(str(target/'mesh_final_regularized.ply'),candidate)
    write_json(target/'postprocessing_selection.json',selected)


def quadric_surface(scene,mesh,fit,out):
    """Resolve sliver intersections on already closed manifold connectivity.

    Samples bound the change relative to the fitted surface, not to the true
    object. Open source surfaces are rejected instead of manufacturing caps.
    """
    import open3d as o3d
    out=Path(out);out.mkdir(exist_ok=True)
    if not mesh.is_edge_manifold(False) or not mesh.is_vertex_manifold():
        info=dict(method='guarded_quadric_retessellation',accepted=False,reason='Source has open/nonmanifold connectivity; no caps added',heldout_masks_used=False,reference_used=False,trials=[])
        write_json(out/'retessellation.json',info);return mesh,info
    def samples(m):
        vertices=np.asarray(m.vertices);tri=vertices[np.asarray(m.triangles)]
        return np.concatenate((vertices,tri.mean(1),(tri[:,0]+tri[:,1])*.5,(tri[:,1]+tri[:,2])*.5,(tri[:,2]+tri[:,0])*.5)).astype(np.float32)
    def distance(source,target):
        ray=o3d.t.geometry.RaycastingScene(nthreads=2);ray.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(target))
        return float(ray.compute_distance(o3d.core.Tensor(samples(source)),nthreads=2).numpy().max())
    train,_=geometry_view_split(scene.views,fit.holdout_stride);donors=[scene.views[i] for i in train]
    before=score(mesh,donors,scene.K,None);selected=mesh;best=-1.;trials=[];count=len(mesh.cluster_connected_triangles()[1])
    for fraction in (.8,.5):
        candidate=mesh.simplify_quadric_decimation(int(len(mesh.triangles)*fraction))
        candidate.remove_degenerate_triangles();candidate.remove_unreferenced_vertices();candidate.compute_vertex_normals()
        delta=max(distance(mesh,candidate),distance(candidate,mesh));value=score(candidate,donors,scene.K,None)
        topology=bool(candidate.is_watertight() and not candidate.is_self_intersecting())
        accepted=bool(topology and delta<=.0005 and value>=before-.01 and len(candidate.cluster_connected_triangles()[1])==count)
        info=dict(method='guarded_quadric_retessellation',accepted=accepted,target_triangle_fraction=fraction,
            topology_passed=topology,training_iou_before=before,training_iou_after=value,
            maximum_symmetric_sampled_surface_distance_world_units=delta,surface_deviation_limit_world_units=.0005,
            distance_is_exact_Hausdorff=False,world_unit='nominal_metre_not_independently_verified',
            boundary_filling=False,heldout_masks_used=False,reference_used=False,
            reason='accepted_by_bounded_surface_change_training_reprojection_and_topology' if accepted else 'candidate_not_promoted')
        trials.append(info);o3d.io.write_triangle_mesh(str(out/f'quadric_{fraction}.ply'),candidate)
        if accepted and value>best:best=value;selected=candidate;chosen=dict(info)
    if best<0:chosen=dict(method='guarded_quadric_retessellation',accepted=False,reason='No candidate passed bounded change/topology guards',heldout_masks_used=False,reference_used=False)
    chosen['trials']=trials;write_json(out/'retessellation.json',chosen);return selected,chosen


def retessellate_geometry(out,scene_name,variant='improved'):
    import open3d as o3d
    from transparent3d.config import FitConfig
    from transparent3d.geotrans_comparison import comparison_scene
    if variant not in ('improved','joint'):raise ValueError('Retessellate learned-mask experiments only.')
    out=Path(out);target=out/scene_name/('geometry_'+variant)
    if (target/'retessellation_selection.json').exists():raise ValueError('Preserve existing retessellation.')
    state=torch.load(target/'transparent3d_scene_sdf.pt',map_location='cpu',weights_only=True)
    scene=comparison_scene(out,scene_name,'improved');cfg=FitConfig(**state['settings'])
    if variant=='joint':
        lookup={r['stem']:r for r in read_json(target/'optimized_frames.json')}
        for view in scene.views:view.pose=np.asarray(lookup[view.name]['T_cam_from_world']);view.pose_source='silhouette_joint_estimated'
    previous=target/'postprocessing_selection.json'
    old=read_json(previous if previous.exists() else target/'contour_refinement.json')
    path=target/old.get('selected_mesh','mesh_final.ply')
    mesh=o3d.io.read_triangle_mesh(str(path));candidate,info=quadric_surface(scene,mesh,cfg,target/'retessellation')
    if info['accepted']:o3d.io.write_triangle_mesh(str(target/'mesh_final_retessellated.ply'),candidate)
    selected=dict(info if info['accepted'] else old)
    selected.update(previous_refinement=old,retessellation=info,
        selected_mesh='mesh_final_retessellated.ply' if info['accepted'] else path.name,heldout_used_for_selection=False)
    write_json(target/'retessellation_selection.json',selected)
