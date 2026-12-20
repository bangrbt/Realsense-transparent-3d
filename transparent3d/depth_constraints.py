"""Conservative RGB-D evidence: reject support-plane returns and view-unique ghosts.

Agreement is a sensor consistency test, never independent surface ground truth.
Missing depth stays missing; no network or depth-hole filling is used here.
"""
from dataclasses import dataclass
import cv2
import numpy as np
import torch
from transparent3d.depth_processing import filter_depth


@dataclass
class DepthConstraints:
    camera_points: np.ndarray
    view_ids: np.ndarray
    report: dict

    def world_points(self,scene,pose_model=None,device='cpu',indices=None):
        indices=np.arange(len(self.view_ids)) if indices is None else indices
        ids=self.view_ids[indices];points=torch.as_tensor(self.camera_points[indices],device=device)
        output=torch.zeros_like(points)
        for index in np.unique(ids):
            take=torch.as_tensor(ids==index,device=device)
            pose=(pose_model.pose(int(index)) if pose_model is not None else
                  torch.as_tensor(scene.views[index].pose,device=device,dtype=points.dtype))
            output[take]=(points[take]-pose[:3,3])@pose[:3,:3]
        return output


def reliable_depth(scene,training,max_points=4096,cancelled=None,allow_interior_depth=False):
    if not allow_interior_depth:
        return DepthConstraints(np.empty((0,3),np.float32),np.empty(0,int),
            {'status':'disabled_inside_transparent_mask','accepted_points':0,
             'interior_depth_used':False,'free_space_carving_used':False,
             'note':'Depth anomalies are segmentation inputs only. Opaque background anchors pose/table/scale.'})
    K=scene.K;pool=[];sources=[];candidates=0
    prepared={i:filter_depth(scene.views[i].depth_m).depth_m for i in training if scene.views[i].depth_m is not None}
    for i,z in prepared.items():
        if scene.views[i].valid_mask is not None:z[scene.views[i].valid_mask==0]=0
    for index in training:
        if cancelled and cancelled():raise InterruptedError('Đã dừng kiểm tra RGB-D.')
        view=scene.views[index];z=prepared.get(index)
        if z is None:continue
        roi=cv2.erode(np.uint8(view.mask>0),np.ones((3,3),np.uint8))>0
        high=cv2.dilate(z,np.ones((3,3),np.uint8));low=cv2.erode(z,np.ones((3,3),np.uint8))
        valid=roi&np.isfinite(z)&(z>.1)&(z<2)&((high-low)<.012)
        yy,xx=np.nonzero(valid);selection=np.arange(0,len(xx),max(1,len(xx)//1500+1));yy,xx=yy[selection],xx[selection]
        cam=np.c_[(xx-K[0,2])/K[0,0]*z[yy,xx],(yy-K[1,2])/K[1,1]*z[yy,xx],z[yy,xx]].astype(np.float32)
        world=(cam-view.pose[:3,3])@view.pose[:3,:3]
        # An IR ray passing through glass to the table is NOT an object surface.
        inside=(world[:,2]>.008)&(world[:,2]<scene.height*1.2)&(np.linalg.norm(world[:,:2],axis=1)<scene.radius*1.2)
        cam,world=cam[inside],world[inside];candidates+=len(cam)
        if not len(cam):continue
        confirmations=np.zeros(len(cam),int)
        origin=-view.pose[:3,:3].T@view.pose[:3,3]
        ray=world-origin;ray/=np.linalg.norm(ray,axis=1,keepdims=True)
        for other in training:
            if other==index:continue
            target=scene.views[other]
            if other not in prepared:continue
            transformed=world@target.pose[:3,:3].T+target.pose[:3,3]
            depth=transformed[:,2];uv=transformed[:,:2]/depth[:,None]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
            xy=np.rint(uv).astype(int);h,w=target.mask.shape
            visible=(depth>.05)&(xy[:,0]>0)&(xy[:,0]<w-1)&(xy[:,1]>0)&(xy[:,1]<h-1)
            ids=np.flatnonzero(visible);x,y=xy[ids].T
            measured=prepared[other][y,x]
            target_origin=-target.pose[:3,:3].T@target.pose[:3,3]
            target_ray=world[ids]-target_origin;target_ray/=np.linalg.norm(target_ray,axis=1,keepdims=True)
            baseline=(target_ray*ray[ids]).sum(1)<np.cos(np.radians(5))
            good=(target.mask[y,x]>0)&(measured>.1)&(abs(measured-depth[ids])<np.maximum(.003,.008*depth[ids]))&baseline
            confirmations[ids[good]]+=1
        keep=confirmations>=2  # source + at least two distinct viewing directions
        pool.extend(cam[keep]);sources.extend([index]*int(keep.sum()))
    points=np.asarray(pool,np.float32).reshape(-1,3);ids=np.asarray(sources,int)
    spatial_removed=0
    if len(points)>=32:
        import open3d as o3d
        world=np.stack([(p-scene.views[i].pose[:3,3])@scene.views[i].pose[:3,:3] for p,i in zip(points,ids)])
        cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(world))
        _,retained=cloud.remove_statistical_outlier(nb_neighbors=min(20,len(points)-1),std_ratio=2.)
        if len(retained)>=32:
            spatial_removed=len(points)-len(retained);points,ids=points[retained],ids[retained]
    if len(points)>max_points:
        selected=np.random.default_rng(17).choice(len(points),max_points,replace=False);points,ids=points[selected],ids[selected]
    report={'method':'support_exclusion_local_depth_continuity_and_three_view_agreement',
            'candidate_points':candidates,'accepted_points':len(points),'minimum_confirming_other_views':2,
            'minimum_view_baseline_deg':5,'source_views':sorted({scene.views[i].name for i in ids}),
            'heldout_depth_used':False,'hole_filling_used':False,'surface_ground_truth_verified':False,
            'local_depth_filter':'valid_only_no_hole_filling','spatial_outliers_removed':spatial_removed,
            'status':'available' if len(points)>=32 else 'insufficient_reliable_depth',
            'note':'Consistent returns are estimated evidence; transparent surfaces may have none. No raw glass-depth fusion.'}
    if len(points)<32:points=np.empty((0,3),np.float32);ids=np.empty(0,int)
    return DepthConstraints(points,ids,report)


def surface_depth_loss(model,world,center,scale):
    sdf,_=model((world-center)/scale)
    metric=sdf*(scale if scale.ndim==0 else scale.prod().pow(1/3))
    # Smooth robust L1 in metric units; 4 mm is a scale, not claimed accuracy.
    return (torch.sqrt(metric.square()+.001**2)-.001).mean()/.004
