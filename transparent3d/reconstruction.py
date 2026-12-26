"""Self-supervised scene geometry trained from zero, following TORM Eq. 2–5."""
import copy
import csv
from pathlib import Path
import time
import math

import cv2
import numpy as np
import torch

from transparent3d.config import FitConfig, select_device
from transparent3d.geometry import project
from transparent3d.networks import Transparent3DSDF, eikonal_loss
from transparent3d.tetrahedra import Tetrahedra
from transparent3d.rendering import project_vertices, hard_silhouette, soft_silhouette,clip_mesh_near_plane
from transparent3d.evaluation import make_mesh, split_mesh, raycast_silhouettes, component_diagnostics, clean_surface
from transparent3d.scene import write_json
from transparent3d.quality import capture_quality, reconstruction_quality, geometry_view_split
from transparent3d.mesh_regularization import normal_consistency
from transparent3d.mesh_check import topology


def mask_mse(prediction, target, alpha, valid=None):
    error=(prediction-alpha*target).square()
    return (error if valid is None else error*valid).mean()


def decay_learning_rate(optimizer,previous,current):
    """Apply relative decay so previous feasibility backtracking stays in force."""
    for group in optimizer.param_groups:group['lr']*=current/previous


def support_field(sdf,positions,center,scale,tolerance_m=.001):
    """Intersect the learned volume with the measured table half-space.

    Linear tetrahedral interpolation preserves the plane inequality, so the
    exported surface cannot cross the support plane beyond this tolerance.
    This is a geometric constraint, not a measured object-accuracy claim.
    """
    world_z=positions[:,2]*scale[..., -1] + center[2] if scale.ndim else positions[:,2]*scale+center[2]
    normalizer=scale.prod().pow(1/3) if scale.ndim else scale
    return torch.maximum(sdf,-(world_z+tolerance_m)/normalizer)


def ceiling_field(sdf,positions,center,scale,ceiling_m):
    world_z=positions[:,2]*(scale[-1] if scale.ndim else scale)+center[2]
    normalizer=scale.prod().pow(1/3) if scale.ndim else scale
    return torch.maximum(sdf,(world_z-ceiling_m)/normalizer)


def training_view(view, K, size, device, bounds=None, focus=False):
    full_h, full_w = view.mask.shape
    x0, y0, x1, y1 = 0, 0, full_w, full_h
    if bounds is not None:
        center, extent = bounds
        extent=np.broadcast_to(extent,(3,))
        corners = np.array(np.meshgrid(*[[-v,v] for v in extent])).reshape(3,-1).T+center
        pixels, z = project(corners,view.pose,K)
        if (z>.02).all():
            lower,upper = pixels.min(0),pixels.max(0)
            # Include all target foreground, including masks exceeding the workspace.
            yy,xx = np.nonzero(view.mask)
            if len(xx):
                lower = np.minimum(lower,[xx.min(),yy.min()]); upper = np.maximum(upper,[xx.max()+1,yy.max()+1])
            margin = max(8., .06*float(np.max(upper-lower)))
            x0,y0 = np.maximum(np.floor(lower-margin),[0,0]).astype(int)
            x1,y1 = np.minimum(np.ceil(upper+margin),[full_w,full_h]).astype(int)
            if x1<=x0 or y1<=y0: x0,y0,x1,y1 = 0,0,full_w,full_h
    if focus:
        yy,xx=np.nonzero(view.mask)
        if len(xx):
            margin=max(12,int(.20*max(np.ptp(xx)+1,np.ptp(yy)+1)))
            x0=max(0,int(xx.min())-margin);y0=max(0,int(yy.min())-margin)
            x1=min(full_w,int(xx.max())+1+margin);y1=min(full_h,int(yy.max())+1+margin)
    cropped = view.mask[y0:y1,x0:x1]
    h,w = cropped.shape
    ratio = min(1., size/max(h, w))
    width, height = max(1, round(w*ratio)), max(1, round(h*ratio))
    intrinsic = K.copy(); intrinsic[0,2] -= x0; intrinsic[1,2] -= y0
    sx, sy = width/w, height/h
    intrinsic[0] *= sx; intrinsic[1] *= sy
    intrinsic[0, 2] += .5*sx-.5; intrinsic[1, 2] += .5*sy-.5
    # Match the half-pixel intrinsic transform above. Preserve subpixel coverage
    # and exclude unknown samples from both foreground and background.
    def coverage(binary):
        return cv2.resize(np.float32(binary > 0), (width, height), interpolation=cv2.INTER_AREA)
    if view.valid_mask is None:
        target = coverage(cropped)
        valid = np.ones_like(target)
    else:
        observed = view.valid_mask[y0:y1,x0:x1] > 0
        valid = coverage(observed)
        target = coverage((cropped > 0) & observed) / np.maximum(valid, 1e-8)
    distance = cv2.distanceTransform(np.uint8((target < .5)&(valid>.5)), cv2.DIST_L2, 5)
    inside_distance=cv2.distanceTransform(np.uint8(target>.5),cv2.DIST_L2,5)
    result={'crop_xywh': [int(x0),int(y0),int(w),int(h)], 'full_image_area_weight':float(w*h/(full_w*full_h)),
            'pose': torch.tensor(view.pose, dtype=torch.float32, device=device),
            'K': torch.tensor(intrinsic, dtype=torch.float32, device=device), 'shape': (height, width),
            'target': torch.tensor(target, device=device),
            'valid_mask':torch.tensor(valid,device=device),
            'distance': torch.tensor(distance/max(height, width), device=device),
            'edt_distance':torch.tensor((distance+inside_distance)/max(height,width),device=device)}
    if view.normal is not None:
        normal=np.stack([cv2.resize(c[y0:y1,x0:x1],(width,height)) for c in view.normal])
        normal/=np.maximum(np.linalg.norm(normal,axis=0,keepdims=True),1e-8)
        weight=np.clip(inside_distance/3,0,1)*valid
        glare=cv2.resize((view.image[y0:y1,x0:x1].max(-1)>245).astype(np.float32),(width,height))
        weight*=1-.8*glare
        if view.boundary is not None:weight*=1-np.clip(cv2.resize(view.boundary[0,y0:y1,x0:x1],(width,height)),0,1)
        if view.feature_confidence is not None:weight*=.2+.8*np.clip(cv2.resize(view.feature_confidence[y0:y1,x0:x1],(width,height)),0,1)
        result['normal']=torch.tensor(normal,device=device)
        result['normal_weight_map']=torch.tensor(weight,device=device)
    return result


@torch.no_grad()
def image_iou(vertices, faces, views):
    values = []
    for view in views:
        clipped,triangles=clip_mesh_near_plane(vertices,faces,view['pose'])
        predicted = hard_silhouette(project_vertices(clipped, view['pose'], view['K']), triangles, view['shape'])
        truth = view['target'] > .5
        valid=view.get('valid_mask',torch.ones_like(view['target']))>.5
        values.append(float((predicted & truth & valid).sum()/((predicted | truth)&valid).sum().clamp_min(1)))
    return float(np.mean(values))


def checked_step(model, optimizer, grid,center=None,scale=None,support_floor=True,ceiling_m=None):
    weights = [p.detach().clone() for p in model.parameters()]
    moments = copy.deepcopy(optimizer.state_dict())
    rates = [g['lr'] for g in optimizer.param_groups]
    for retry in range(11):
        optimizer.step()
        with torch.no_grad():
            sdf, delta = model(grid.points)
            if center is not None:
                if support_floor:sdf=support_field(sdf,grid.points+delta,center,scale)
                if ceiling_m is not None:sdf=ceiling_field(sdf,grid.points+delta,center,scale,ceiling_m)
            if bool(torch.isfinite(sdf).all() and (sdf < 0).any() and (sdf > 0).any()):
                return retry
            for parameter, weight in zip(model.parameters(), weights):
                parameter.copy_(weight)
        optimizer.load_state_dict(copy.deepcopy(moments))
        for group, rate in zip(optimizer.param_groups, rates):
            group['lr'] = rate*.5**(retry+1)
    raise ValueError('Tối ưu làm mất bề mặt. Kiểm tra ROI/pose/mask, hoặc giảm learning_rate.')


def reconstruct(scene, config, device_name, directory, progress=None, cancelled=None, refractive_hook=None):
    import open3d as o3d
    config.validate(); device = select_device(device_name)
    if config.refractive_weight and refractive_hook is None:
        raise ValueError('Cần cung cấp refractive_hook đã kiểm chứng hoặc giữ refractive_weight=0.')
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    if len(scene.views) < 3:
        raise ValueError('Cần ít nhất ba mask có pose khác nhau.')
    from transparent3d.quality import reconstruction_preflight
    preflight=reconstruction_preflight([v.pose for v in scene.views],config.max_azimuth_gap_deg,config.allow_incomplete_coverage)
    # Reserve observations by immutable capture order BEFORE pose-dependent
    # direction filtering, so changing pose estimates cannot change the test set.
    training,heldout=geometry_view_split(scene.views,config.holdout_stride)
    if len(training) < 3:
        raise ValueError('Ít hơn ba hướng camera độc lập, không thể tối ưu đa góc.')
    rim={'accepted':False,'reason':'disabled'}
    if config.rgb_rim_constraints:
        from transparent3d.rim_constraints import observed_rim
        rim=observed_rim(scene,training)
        if rim.get('accepted') and config.silhouette_top_constraint:
            # A shoulder or label ring must not cut off a neck that silhouettes require.
            from transparent3d.geometry_router import contour_surface,RoutingPolicy
            from transparent3d.top_bound import rim_is_top
            # A 2 mm lattice is enough for a comparison with a 5 mm tolerance.
            try:check=contour_surface(scene,training,policy=RoutingPolicy(fine_step_m=.002),cancelled=cancelled,constrain_top=True)[1]['top_constraint']
            except ValueError as exc:check={'reason':str(exc)}
            if not rim_is_top(rim,check):
                rim=dict(rim,accepted=False,reason='silhouettes_need_matter_above_this_circle',
                         silhouette_lower_bound_m=check['lower_bound_m'])
    ceiling_m=rim['height_m']+.001 if rim.get('accepted') else None
    from transparent3d.depth_constraints import reliable_depth,surface_depth_loss
    depth_evidence=reliable_depth(scene,training,cancelled=cancelled,allow_interior_depth=config.allow_interior_depth) if config.depth_weight else None
    center = np.array([0.,0.,scene.height*.5],np.float32)
    scale = float(np.sqrt(scene.radius**2+(scene.height*.5)**2)/.72)
    if config.workspace_bounds:
        scale=np.array([scene.radius*1.4,scene.radius*1.4,scene.height*.7],np.float32)
    if scene.geometry_bounds is not None:
        center,scale=[np.asarray(v,np.float32) for v in scene.geometry_bounds]
    bounds_report={}
    if config.auto_bounds:
        from transparent3d.volume import fit_volume
        center,scale,bounds_report=fit_volume(scene,training,center,scale,device,cancelled)
    bounds = (center,scale*(1+.4/config.grid_resolution)) if config.crop_to_volume else None
    views = [training_view(scene.views[i],scene.K,config.image_size,device,bounds) for i in training]
    grid = Tetrahedra(config.grid_resolution, device)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type == 'cuda' else []):
        torch.manual_seed(config.seed)
        model = Transparent3DSDF(2/config.grid_resolution,config.frequency_bands,config.hidden_width).to(device)
    # Volume comes from calibrated workspace dimensions, not a guessed 3D template.
    center_t = torch.tensor(center, device=device)
    scale_t=torch.as_tensor(scale,device=device,dtype=torch.float32)
    if config.ray_fit:
        initialize=lambda *a,**k:{'method':'training_silhouette_consensus_distance','steps':config.hull_initialization_steps}
    elif config.soft_hull_initialization:
        from transparent3d.geotrans_initialization import initialize_soft_hull as initialize
    else:
        from transparent3d.initialization import initialize_hull as initialize
    initialization=initialize(model,grid,scene,training,center_t,scale_t,config.hull_initialization_steps,
        config.seed,cancelled,progress=lambda i,n:progress(0,config.iterations,0.) if progress else None)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    pose_model=None;pose_optimizer=None;best_pose_state=None
    eligible_poses=all(v.pose_source in ('rgbd_background_estimated','rgbd_background_pose_graph_estimated') for v in scene.views)
    eligible_fiducial=all(v.pose_source=='fiducial_board_estimated' for v in scene.views)
    if (config.optimise_estimated_poses and eligible_poses) or (config.optimise_fiducial_poses and eligible_fiducial):
        from transparent3d.pose_optimization import PoseCorrections
        pose_model=PoseCorrections(np.array([v.pose for v in scene.views]),device,
            translation_limit=config.pose_translation_limit_m,rotation_limit_deg=config.pose_rotation_limit_deg,
            lock_support_plane=bool(scene.pose_refinement.get('support_plane_constraints') and scene.pose_refinement.get('accepted')))
        pose_optimizer=torch.optim.Adam(pose_model.parameters(),lr=.003)
    rng = np.random.default_rng(config.seed)
    history, iou_history = [], []
    retries = 0; started = time.perf_counter();best_state=None;best_score=-1.;best_iteration=None
    fine_start=round(config.iterations*config.refine_after_fraction)
    focus_start=round(config.iterations*.25)
    grid_resolution=config.grid_resolution;previous_lr_factor=1.;clipped_steps=0;maximum_gradient_norm=0.
    def prepare_views(size,focus):
        result=[]
        for index in training:
            v=training_view(scene.views[index],scene.K,size,device,bounds,focus)
            if focus: v['coarse']=training_view(scene.views[index],scene.K,min(96,size),device,bounds)
            result.append(v)
        return result
    ray_report={'enabled':False};floor_m=.001 if config.support_plane_weight else None
    if config.ray_fit:
        from transparent3d.ray_fit import fit as fit_rays,export_surface,EXPORT_STEP_M
        def monitor(iteration):
            # Training IoU for the progress bar and iou.csv; it selects nothing.
            if iteration%100==0 or iteration==config.iterations-1:
                with torch.no_grad():
                    sdf,_=model(grid.points)
                    if floor_m is not None:sdf=support_field(sdf,grid.points,center_t,scale_t)
                    if ceiling_m is not None:sdf=ceiling_field(sdf,grid.points,center_t,scale_t,ceiling_m)
                    checked=views if pose_model is None else [dict(v,pose=pose_model.pose(i)) for i,v in zip(training,views)]
                    surface,faces=grid.surface(grid.points,sdf)
                    iou_history.append({'iteration':iteration,'training_iou':image_iou(surface*scale_t+center_t,faces,checked) if len(faces) else 0.})
            if progress:progress(iteration,config.iterations,iou_history[-1]['training_iou'])
        history,ray_report=fit_rays(model,scene,training,center_t,scale_t,config,pose_model,floor_m,ceiling_m,cancelled,monitor)
        ray_report=dict(ray_report,enabled=True)
    for iteration in range(0 if config.ray_fit else config.iterations+1):
        if cancelled and cancelled():
            raise InterruptedError('Đã hủy tối ưu theo yêu cầu.')
        lr_factor=config.learning_rate_end_ratio+(1-config.learning_rate_end_ratio)*.5*(1+math.cos(math.pi*iteration/config.iterations))
        decay_learning_rate(optimizer,previous_lr_factor,lr_factor)
        if pose_optimizer is not None:decay_learning_rate(pose_optimizer,previous_lr_factor,lr_factor)
        previous_lr_factor=lr_factor
        if iteration==focus_start and config.focus_foreground:
            views=prepare_views(config.image_size,True)
        if iteration==fine_start and (config.fine_grid_resolution or config.fine_image_size):
            grid_resolution=config.fine_grid_resolution or config.grid_resolution
            grid=Tetrahedra(grid_resolution,device);model.cell_size=2/grid_resolution
            views=prepare_views(config.fine_image_size or config.image_size,config.focus_foreground)
        sdf, deformation = model(grid.points)
        deformed = grid.points+deformation
        if config.support_plane_weight:sdf=support_field(sdf,deformed,center_t,scale_t)
        if ceiling_m is not None:sdf=ceiling_field(sdf,deformed,center_t,scale_t,ceiling_m)
        surface, faces = grid.surface(deformed, sdf)
        world = surface*scale_t+center_t
        if iteration % 25 == 0 or iteration == config.iterations:
            checked_views=views if pose_model is None else [dict(v,pose=pose_model.pose(index).detach()) for index,v in zip(training,views)]
            score = image_iou(world, faces, checked_views)
            iou_history.append({'iteration': iteration, 'training_iou': score})
            if config.select_best_training and iteration>=max(fine_start,config.iterations//2) and score>best_score:
                best_score=score;best_iteration=iteration
                best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
                if pose_model is not None:best_pose_state=pose_model.offsets.detach().clone()
            if progress:
                progress(iteration, config.iterations, score)
        if iteration == config.iterations:
            break
        selected = rng.choice(len(views), min(config.batch_views, len(views)), replace=False)
        sigma = 1.25-.65*iteration/config.iterations
        mask_value=0.;contour_value=0.;edt_value=0.;world_gradient=torch.zeros_like(world)
        predicted_normal_loss=world.sum()*0
        pose_gradient=torch.zeros_like(pose_model.offsets) if pose_model is not None else None
        fit_poses=pose_model is not None and iteration>=focus_start
        for i in selected:
            base=views[i]
            passes=[(base,1.)] if 'coarse' not in base else [(base,.8),(base['coarse'],.2)]
            for view,weight in passes:
                active_pose=pose_model.pose(training[i]) if fit_poses else view['pose']
                prediction=soft_silhouette(world,faces,active_pose,view['K'],view['shape'],sigma)
                normalizer=view['target'].mean().clamp_min(1e-4) if config.normalize_mask_loss else 1.
                area_weight=1. if config.normalize_mask_loss else view['full_image_area_weight']
                term=weight*area_weight*mask_mse(prediction,view['target'],config.alpha(iteration),view['valid_mask'])/normalizer
                contour=weight*area_weight*(prediction*view['distance']*view['valid_mask']).mean()/normalizer
                from transparent3d.detail_losses import edt_loss,field_normal_loss
                edt=weight*area_weight*edt_loss(prediction,view['target'],view['edt_distance'],view['valid_mask'])/normalizer
                value=term+config.contour_weight*contour+config.edt_weight*edt
                if fit_poses:
                    gradient,pose_derivative=torch.autograd.grad(value,(world,pose_model.offsets))
                    pose_gradient+=pose_derivative.detach()
                else:gradient=torch.autograd.grad(value,world)[0]
                world_gradient+=gradient.detach()
                mask_value+=float(term.detach());contour_value+=float(contour.detach())
                edt_value+=float(edt.detach())
                if config.predicted_normal_weight:
                    normal_pose=pose_model.pose(training[i]) if fit_poses else view['pose']
                    predicted_normal_loss=predicted_normal_loss+weight*field_normal_loss(model,surface,view,center_t,scale_t,normal_pose)
        regularizer=eikonal_loss(model,surface,scale_t if config.workspace_bounds else None)
        normal_loss=normal_consistency(world,faces) if config.normal_weight else world.sum()*0
        pose_loss=pose_model.regularizer() if fit_poses else world.sum()*0
        below=torch.relu(-world[:,2]-.001)
        plane_loss=(below/.005).square().sum()/(below>0).sum().clamp_min(1)+torch.relu((world[:,2].min()-.002)/.01).square()
        depth_loss=world.sum()*0
        from transparent3d.detail_losses import refractive_extension
        refraction=refractive_extension(refractive_hook,config.refractive_weight,model=model,scene=scene,surface=world,iteration=iteration)
        if depth_evidence is not None and len(depth_evidence.view_ids):
            ids=rng.choice(len(depth_evidence.view_ids),min(256,len(depth_evidence.view_ids)),replace=False)
            points=depth_evidence.world_points(scene,pose_model if fit_poses else None,device,ids)
            depth_loss=surface_depth_loss(model,points,center_t,scale_t)
        total_value=(mask_value+config.contour_weight*contour_value+config.eikonal_weight*float(regularizer.detach())
                     +config.normal_weight*float(normal_loss.detach())+config.pose_prior_weight*float(pose_loss.detach())
                     +config.support_plane_weight*float(plane_loss.detach())+config.depth_weight*float(depth_loss.detach())
                     +config.edt_weight*edt_value+config.predicted_normal_weight*float(predicted_normal_loss.detach())
                     +config.refractive_weight*float(refraction.detach()))
        if not np.isfinite(total_value): raise ValueError('Loss không hữu hạn. Kiểm tra dữ liệu và learning_rate.')
        # Each renderer graph is freed before the next view. Backpropagate the
        # accumulated vector-Jacobian product through the shared field once.
        proxy=((world*world_gradient).sum()+config.eikonal_weight*regularizer+config.normal_weight*normal_loss
               +config.support_plane_weight*plane_loss+config.depth_weight*depth_loss
               +config.predicted_normal_weight*predicted_normal_loss+config.refractive_weight*refraction)
        if fit_poses:
            proxy=proxy+(pose_model.offsets*pose_gradient).sum()+config.pose_prior_weight*pose_loss
            pose_optimizer.zero_grad(set_to_none=True)
        optimizer.zero_grad(set_to_none=True);proxy.backward()
        parameters=list(model.parameters())+([] if pose_model is None else list(pose_model.parameters()))
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in parameters):
            raise ValueError('Gradient hình học/pose không hữu hạn. Giảm learning_rate và kiểm tra pose/ROI.')
        if config.gradient_clip_norm:
            norm=float(torch.nn.utils.clip_grad_norm_(parameters,config.gradient_clip_norm,error_if_nonfinite=True))
            maximum_gradient_norm=max(maximum_gradient_norm,norm);clipped_steps+=int(norm>config.gradient_clip_norm)
        retries += checked_step(model, optimizer, grid,center_t,scale_t,bool(config.support_plane_weight),ceiling_m)
        if fit_poses:pose_optimizer.step()
        if iteration % 25 == 0 or iteration == config.iterations-1:
            history.append({'iteration': iteration, 'alpha': config.alpha(iteration),
                            'total': total_value, 'mask': mask_value,
                            'eikonal': float(regularizer.detach()), 'contour': contour_value,
                            'normal_consistency':float(normal_loss.detach()),'pose_prior':float(pose_loss.detach()),
                            'support_plane':float(plane_loss.detach()),'validated_depth':float(depth_loss.detach()),
                            'edt':edt_value,'predicted_normal':float(predicted_normal_loss.detach()),'refraction':float(refraction.detach())})
    if best_state is not None:
        model.load_state_dict(best_state)
        if best_pose_state is not None:
            with torch.no_grad():pose_model.offsets.copy_(best_pose_state)
        with torch.no_grad():
            sdf,deformation=model(grid.points);deformed=grid.points+deformation
            if config.support_plane_weight:sdf=support_field(sdf,deformed,center_t,scale_t)
            if ceiling_m is not None:sdf=ceiling_field(sdf,deformed,center_t,scale_t,ceiling_m)
    narrow_band={'enabled':False}
    if config.narrow_band_export_resolution:
        from transparent3d.narrow_band import NarrowBandGrid,evaluate_field
        coarse=Tetrahedra(config.grid_resolution,device)
        with torch.no_grad():
            coarse_sdf,coarse_delta=evaluate_field(model,coarse.points)
            if config.support_plane_weight:coarse_sdf=support_field(coarse_sdf,coarse.points+coarse_delta,center_t,scale_t)
            if ceiling_m is not None:coarse_sdf=ceiling_field(coarse_sdf,coarse.points+coarse_delta,center_t,scale_t,ceiling_m)
            grid=NarrowBandGrid(coarse,coarse_sdf,config.narrow_band_export_resolution,config.narrow_band_epsilon)
            sdf,deformation=evaluate_field(model,grid.points);deformed=grid.points+deformation
            if config.support_plane_weight:sdf=support_field(sdf,deformed,center_t,scale_t)
            if ceiling_m is not None:sdf=ceiling_field(sdf,deformed,center_t,scale_t,ceiling_m)
        grid_resolution=grid.resolution;narrow_band=dict(grid.report,enabled=True,coarse_resolution=config.grid_resolution)
    def exported(ceiling=None):
        if config.ray_fit:return export_surface(model,center,scale,floor_m,ceiling if ceiling is not None else ceiling_m)
        field=sdf if ceiling is None else ceiling_field(sdf,deformed,center_t,scale_t,ceiling)
        # Intersections in float64 avoid rounding tiny neighbouring mesh edges together.
        precise,triangles=grid.surface(deformed.detach().double(),field.detach().double())
        return clean_surface(make_mesh((precise*scale_t.double()+center_t.double()).cpu().numpy(),triangles.cpu().numpy()))
    mesh,mesh_cleanup=exported()
    if config.ray_fit:ray_report['export']={k:mesh_cleanup[k] for k in ('lattice_step_mm','triangle_limit','triangles_before_quadric_decimation','filled_void_mm3')}
    top={'applied':False,'reason':'disabled'}
    if config.silhouette_top_constraint and mesh.has_triangles():
        from transparent3d.top_bound import estimate_top
        # Judge the fitted shape in the same corrected poses it was fitted to.
        fitted=[copy.copy(scene.views[i]) for i in training]
        if pose_model is not None:
            for index,view in zip(training,fitted):view.pose=pose_model.pose(index).detach().cpu().numpy()
        top=estimate_top(mesh,fitted,scene.K,rim)
        if top['applied']:
            ceiling_m=top['ceiling_m']
            mesh,mesh_cleanup=exported(ceiling_m)
    detail={'accepted':False,'reason':'disabled'}
    detail_surface=None
    if config.refine_calibrated_contours:
        from transparent3d.contour_field import refine
        mesh,detail=refine(mesh,scene,training,center,scale,bool(config.support_plane_weight),ceiling_m,cancelled)
        if detail['accepted']:
            detail_surface={'vertices_m':torch.from_numpy(np.asarray(mesh.vertices).copy()),
                            'faces':torch.from_numpy(np.asarray(mesh.triangles).copy())}
            detail['prior_cleanup']=mesh_cleanup
            mesh_cleanup=detail['cleanup']
    if depth_evidence is not None and len(depth_evidence.view_ids):
        points=depth_evidence.world_points(scene,pose_model,device).detach().cpu().numpy()
        cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points));cloud.paint_uniform_color([.2,.8,.3])
        o3d.io.write_point_cloud(str(directory/'validated_depth_points.ply'),cloud)
    if not mesh.has_triangles():
        raise ValueError('Mesh xuất rỗng.')
    vertices=np.asarray(mesh.vertices)
    pose_corrections={'requested':bool(config.optimise_estimated_poses),'applied':False,
                      'reason':'Only original handheld RGB-D background estimates are eligible; calibrated, robot and already corrected poses stay fixed.'}
    input_pose_sources=sorted({v.pose_source for v in scene.views})
    if pose_model is not None:
        pose_corrections=pose_model.report([v.name for v in scene.views])
        pose_corrections.update(requested=True,applied=True)
        records=[]
        for index,view in enumerate(scene.views):
            pose=pose_model.pose(index).detach().cpu().numpy()
            records.append({'stem':view.name,'T_cam_from_world':pose.tolist(),
                            'geometry_holdout':index in heldout,
                            'sequence_index':view.sequence_index if view.sequence_index is not None else index,
                            'input_T_cam_from_world':view.pose.tolist(),'pose_valid':True,
                            'pose_source':'silhouette_joint_estimated','pose_quality':pose_corrections['per_view'][view.name]})
            # Keep the caller's scene immutable and save corrected poses separately.
        evaluation_views=[copy.copy(v) for v in scene.views]
        for view,record in zip(evaluation_views,records):
            view.pose=np.array(record['T_cam_from_world'])
            view.pose_source='silhouette_joint_estimated'
            view.pose_quality={'input':view.pose_quality,'correction':record['pose_quality']}
        scene=copy.copy(scene);scene.views=evaluation_views
        write_json(directory/'optimized_frames.json',records)
        write_json(directory/'pose_corrections.json',pose_corrections)
    from transparent3d.evidence import surface_evidence
    trusted_points=(depth_evidence.world_points(scene,None,device).detach().cpu().numpy()
                    if depth_evidence is not None and len(depth_evidence.view_ids) else None)
    evidence_mesh,evidence_report=surface_evidence(mesh,scene,trusted_points)
    o3d.io.write_triangle_mesh(str(directory/'surface_evidence.ply'),evidence_mesh)
    masks = list(raycast_silhouettes(mesh, [(v.mask.shape, v.pose) for v in scene.views], scene.K))
    per_view = {}
    for view, predicted in zip(scene.views, masks):
        truth = view.mask > 0
        known=np.ones_like(truth) if view.valid_mask is None else view.valid_mask>0
        iou = float((truth & predicted & known).sum()/max(((truth | predicted)&known).sum(), 1))
        per_view[view.name] = {'iou': iou, 'segmentation': view.provenance, 'pose_source': view.pose_source, 'pose_quality': view.pose_quality,
                               'split': 'held_out_view' if view.name in {scene.views[i].name for i in heldout}
                               else ('train' if view.name in {scene.views[i].name for i in training} else 'duplicate_direction_not_trained')}
        folder = directory/'reprojections'; folder.mkdir(exist_ok=True)
        overlay = view.image.copy()
        for binary, color in ((truth, (255, 220, 0)), (predicted, (0, 110, 255))):
            cs, _ = cv2.findContours(np.uint8(binary), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, cs, -1, color, 1)
        cv2.imwrite(str(folder/f'{view.name}.png'), overlay)
    objects = split_mesh(mesh)
    folder = directory/'objects'; folder.mkdir(exist_ok=True)
    for old in folder.glob('object_*.ply'): old.unlink()
    for i, component in enumerate(objects, 1):
        o3d.io.write_triangle_mesh(str(folder/f'object_{i:02d}.ply'), component)
        o3d.io.write_point_cloud(str(folder/f'object_{i:02d}_points.ply'), component.sample_points_uniformly(10000))
    for extension in ('ply', 'obj'):
        if not o3d.io.write_triangle_mesh(str(directory/f'mesh.{extension}'), mesh):
            raise OSError('Không xuất được mesh.')
    o3d.io.write_point_cloud(str(directory/'points.ply'), mesh.sample_points_uniformly(20000))
    torch.save({'format': Transparent3DSDF.format_name, 'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'cell_size': model.cell_size, 'center_m': center.tolist(), 'scale_m': np.asarray(scale).tolist(),'narrow_band':narrow_band,
                'frequency_bands':model.frequency_bands,'hidden_width':model.hidden_width,'mesh_grid_resolution':grid_resolution,
                'iso_export_step_m':EXPORT_STEP_M if config.ray_fit else None,
                'mesh_cleanup':mesh_cleanup,'refined_surface':detail_surface,'contour_refinement':detail,
                'support_plane_clip_m':.001 if config.support_plane_weight else None,
                'rgb_rim_ceiling_m':ceiling_m,
                'settings': config.to_dict(), 'pretrained_weights_used': False}, directory/'transparent3d_scene_sdf.pt')
    for filename, rows in (('loss.csv', history), ('iou.csv', iou_history)):
        with (directory/filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    ious = [value['iou'] for value in per_view.values() if value['split'] == 'train']
    test_ious = [value['iou'] for value in per_view.values() if value['split'] == 'held_out_view']
    report = {'capture_quality': capture_quality([v.pose for v in scene.views],scene.height),
              'coverage_preflight':preflight,
              'contour_refinement':detail,
              'auto_qc':scene.auto_qc,'narrow_band':narrow_band,
              'detail_supervision':{'predicted_normal_views':sum(v.normal is not None for v in scene.views),
                                    'interior_depth_allowed':config.allow_interior_depth,'refractive_hook_enabled':bool(config.refractive_weight)},
              'pose_refinement':scene.pose_refinement,
              'joint_pose_corrections':pose_corrections,
              'mesh_cleanup':mesh_cleanup,
              'volume_estimation':bounds_report,
              'initialization':initialization,
              'ray_fit':ray_report,
              'surface_evidence':evidence_report,
              'support_plane_clip_m':.001 if config.support_plane_weight else None,
              'renderer_camera_near_clip_m':.0101,
              'rgb_rim_constraint':rim,
              'rgb_rim_ceiling_m':ceiling_m,
              'top_constraint':top,
              'depth_evidence':depth_evidence.report if depth_evidence is not None else {'status':'disabled'},
              'observability':{'scope':'silhouette_exterior_and_validated_depth_patches' if depth_evidence is not None and len(depth_evidence.view_ids) else 'silhouette_exterior',
                               'hidden_cavities_and_wall_thickness_verified':False,'unseen_real_object_generalization_verified':False},
              'input_pose_sources':input_pose_sources,
              'model': 'Transparent3DSDF_from_random_initialization', 'device': str(device),
              'pretrained_weights_used': False, 'renderer': 'own_ray_minimum_of_signed_distance' if config.ray_fit else 'own_torch_edge_distance_surrogate',
              'reference': 'TORM Eq. 2–5, DOI 10.1109/LRA.2025.3632680',
              'differences_from_paper': (['Silhouettes are compared as metric distances along camera rays of all training views; no mesh renderer in the loop',
                                         'The surface is exported on an even lattice without learned vertex offsets'] if config.ray_fit else [])+['Project classical/own-trained segmentation replaces Grounding DINO and SAM',
                                         'Project PyTorch silhouette gradient surrogate',
                                         'Fourier features, MLP width and optimizer settings are project choices',
                                         'Optional bounded-volume/foreground crops; sampling and soft tails differ from full-image loss',
                                         'Optional object-normalised mask loss, multiresolution grid and anisotropic workspace bounds',
                                         'Optional adjacent-face normal regularisation to limit unsupported surface folds',
                                         'Optional bounded joint correction of handheld poses with metric/temporal priors',
                                         'Opaque support-plane registration, locked tilt/height and table contact/nonpenetration constraints',
                                         'Optional training-only silhouette volume bounds and consistent RGB-D surface samples'],
              'selected_iteration':best_iteration if best_iteration is not None else config.iterations,
              'mesh_grid_resolution':None if config.ray_fit else grid_resolution,
              'grid_cell_mm':[ray_report['export']['lattice_step_mm']]*3 if config.ray_fit else (np.broadcast_to(scale,(3,))*2/grid_resolution*1000).tolist(),
              'iterations': config.iterations, 'elapsed_seconds': round(time.perf_counter()-started, 3),
              'settings': config.to_dict(), 'per_view': per_view, 'median_iou': float(np.median(ious)),
              'mean_iou': float(np.mean(ious)), 'max_azimuth_gap_deg': preflight['max_azimuth_gap_deg'],
              **dict(zip(('watertight', 'self_intersecting'), topology(mesh))),
              'object_count': len(objects), 'components': component_diagnostics(objects), 'optimizer_backtracks': retries,
              'optimizer_stability':{'cosine_end_ratio':config.learning_rate_end_ratio,'gradient_clip_norm':config.gradient_clip_norm,
                  'clipped_steps':clipped_steps,'maximum_gradient_norm_before_clip':maximum_gradient_norm,
                  'final_learning_rate':ray_report.get('final_learning_rate',optimizer.param_groups[0]['lr'])},
              'workspace_edge_touched': bool(np.any(np.abs((vertices-center)/scale) > .98)),
              'extent_mm': (np.ptp(np.asarray(mesh.vertices), axis=0)*1000).tolist(),
              'surface_z_bounds_mm':(np.array([np.asarray(mesh.vertices)[:,2].min(),np.asarray(mesh.vertices)[:,2].max()])*1000).tolist(),
              'training_views': [scene.views[i].name for i in training],
              'training_crops_xywh': {scene.views[i].name:v['crop_xywh'] for i,v in zip(training,views)},
              'independent_test_views': [scene.views[i].name for i in heldout],
              'heldout_mean_iou': float(np.mean(test_ious)) if test_ious else None,
              'heldout_median_iou': float(np.median(test_ious)) if test_ious else None,
              'evaluation_scope': 'Unseen camera views of this scene, not unseen-object generalization',
              'holdout_selection':'immutable_capture_sequence_before_pose_direction_filtering',
              'pose_sources': sorted({v.pose_source for v in scene.views}),
              'contains_estimated_poses': any(v.pose_source not in ('calibrated','robot_hand_eye','synthetic_ground_truth') for v in scene.views),
              'note': 'Training silhouette IoU is not metric accuracy. Inner cavities and thickness are not observed.'}
    report['quality']=reconstruction_quality(per_view,report['workspace_edge_touched'],report['contains_estimated_poses'],
        report['watertight'],report['self_intersecting'],report['surface_z_bounds_mm'] if config.support_plane_weight else None,
        capture_information=report['capture_quality'])
    from transparent3d.auto_qc import coverage
    report['cavity_view_coverage']=coverage(scene.views)
    report['cavity_view_warning']=('Thiếu góc cao 60–85° phía trên mặt bàn; lòng sâu và độ dày chưa được xác nhận.'
        if report['cavity_view_coverage']['high_elevation_views']==0 else None)
    proposed_counts=sorted({int(v.provenance['object_count']) for v in scene.views
                           if v.provenance.get('method') in ('own_RGBD_multiview_graphcut','own_RGBD_multiview_geometric') and 'object_count' in v.provenance})
    report['automatic_proposal_object_counts']=proposed_counts
    if len(proposed_counts)==1 and len(objects)!=proposed_counts[0]:
        report['quality']['status']='needs_review'
        report['quality']['reasons'].append('Số thành phần mặt khác số vùng vật RGB-D đã chọn; kiểm tra mặt rời và hốc bên trong.')
    weak_rgbd={v.name:v.provenance['rgbd_selection_issues'] for v in scene.views if v.provenance.get('rgbd_selection_issues')}
    if len(weak_rgbd)>.1*len(scene.views):
        report['quality']['status']='needs_review'
        report['quality']['reasons'].append('Trên 10% góc có bằng chứng RGB-D/biên vật chưa ổn định; bổ sung góc hoặc kiểm tra ROI.')
        report['quality']['weak_rgbd_views']=weak_rgbd
    if bounds_report.get('search_boundary_touched'):
        report['quality']['status']='needs_review';report['quality']['reasons'].append('Vật chạm biên vùng tìm kiếm ban đầu; cần tăng vùng quét và chụp lại phần thiếu.')
    uncertain=[v.name for v in scene.views if v.provenance.get('ambiguous_interiors')]
    if uncertain:
        report['quality']['status']='needs_review'
        report['quality']['reasons'].append('Phân đoạn còn vùng kính/lỗ xuyên chưa xác minh; kiểm tra nhãn các góc được liệt kê.')
        report['quality']['ambiguous_topology_views']=uncertain
    if evidence_report['prior_only_area_fraction']>.35:
        report['quality']['status']='needs_review'
        report['quality']['reasons'].append('Trên 35% diện tích bề mặt còn thiếu ràng buộc quan sát; bổ sung góc nhìn và kiểm tra các mặt suy đoán.')
    write_json(directory/'report.json', report)
    _plot_history(directory, history, iou_history)
    return mesh, report


def _plot_history(directory, history, iou_history):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure = Figure(figsize=(11, 3.5), constrained_layout=True); FigureCanvasAgg(figure)
    losses, alpha, iou = figure.subplots(1, 3)
    for key in ('total', 'mask', 'silhouette', 'hidden_hull', 'eikonal', 'normal_consistency', 'pose_prior','support_plane','validated_depth','edt','predicted_normal'):
        if any(row.get(key,0) for row in history):
            losses.plot([v['iteration'] for v in history], [v.get(key,0) for v in history], label=key)
    losses.legend(); losses.set(xlabel='Step', ylabel='Raw loss terms')
    key,label=('alpha','Envelope alpha') if 'alpha' in history[0] else ('outline_error_mm','Median outline error (mm)')
    alpha.plot([v['iteration'] for v in history], [v[key] for v in history]); alpha.set(xlabel='Step', ylabel=label)
    iou.plot([v['iteration'] for v in iou_history], [v['training_iou'] for v in iou_history]); iou.set(xlabel='Step', ylabel='Training IoU', ylim=(0, 1))
    figure.savefig(Path(directory)/'optimization.png', dpi=140)


def mesh_from_checkpoint(checkpoint, resolution=None, device_name='cpu'):
    device = select_device(device_name)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state.get('format') != Transparent3DSDF.format_name or state.get('pretrained_weights_used') is not False:
        raise ValueError('Checkpoint không phải Transparent3DSDF của dự án.')
    if state.get('refined_surface') is not None:
        if resolution is not None:
            raise ValueError('Mesh tinh chỉnh dùng lưới riêng. Bỏ resolution để khôi phục đúng bề mặt đã xuất.')
        surface=state['refined_surface']
        return make_mesh(surface['vertices_m'].numpy(),surface['faces'].numpy())
    if state.get('iso_export_step_m') is not None:
        from transparent3d.ray_fit import export_surface
        model=Transparent3DSDF(state['cell_size'],state['frequency_bands'],state['hidden_width']).to(device);model.load_state_dict(state['state_dict'])
        step=2*max(np.broadcast_to(state['scale_m'],(3,)))/resolution if resolution else state['iso_export_step_m']
        return export_surface(model,state['center_m'],state['scale_m'],state.get('support_plane_clip_m'),state.get('rgb_rim_ceiling_m'),step)[0]
    band=state.get('narrow_band',{})
    grid = (None if resolution is None and band.get('enabled') else
            Tetrahedra(resolution or state.get('mesh_grid_resolution',state['settings']['grid_resolution']), device))
    model = Transparent3DSDF(state['cell_size'],state.get('frequency_bands',2),state.get('hidden_width',96)).to(device); model.load_state_dict(state['state_dict'])
    with torch.no_grad():
        from transparent3d.narrow_band import evaluate_field,NarrowBandGrid
        band=state.get('narrow_band',{})
        if resolution is None and band.get('enabled'):
            coarse=Tetrahedra(band['coarse_resolution'],device)
            values,offsets=evaluate_field(model,coarse.points)
            if state.get('support_plane_clip_m') is not None:
                values=support_field(values,coarse.points+offsets,torch.as_tensor(state['center_m'],device=device),
                    torch.as_tensor(state['scale_m'],device=device),state['support_plane_clip_m'])
            if state.get('rgb_rim_ceiling_m') is not None:
                values=ceiling_field(values,coarse.points+offsets,torch.as_tensor(state['center_m'],device=device),
                    torch.as_tensor(state['scale_m'],device=device),state['rgb_rim_ceiling_m'])
            grid=NarrowBandGrid(coarse,values,band['resolution'],band['epsilon'])
        sdf, delta = evaluate_field(model,grid.points)
        if state.get('support_plane_clip_m') is not None:
            sdf=support_field(sdf,grid.points+delta,torch.as_tensor(state['center_m'],device=device),
                              torch.as_tensor(state['scale_m'],device=device),state['support_plane_clip_m'])
        if state.get('rgb_rim_ceiling_m') is not None:
            sdf=ceiling_field(sdf,grid.points+delta,torch.as_tensor(state['center_m'],device=device),
                              torch.as_tensor(state['scale_m'],device=device),state['rgb_rim_ceiling_m'])
        vertices, faces = grid.surface((grid.points+delta).double(), sdf.double())
    vertices = vertices.cpu().numpy()*state['scale_m']+np.asarray(state['center_m'])
    mesh,_=clean_surface(make_mesh(vertices, faces.cpu().numpy()))
    return mesh
