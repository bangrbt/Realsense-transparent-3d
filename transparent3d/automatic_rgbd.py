"""Automatic RGB-D silhouettes from sensor failure, metric ROI and view agreement.

No manual labels, CAD, shape class, pretrained weights or filled object depth.
Depth failures are 2D cues, never measured 3D points. A coarse voxel proposal
selects consistent regions; per-image GrabCut places boundaries on RGB edges.
Only the geometry training views construct the shared proposal, including its
RGB refinement stage. Held-out views query it but never update it.
"""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from scipy import ndimage
from transparent3d.calibration import unproject
from transparent3d.depth_processing import filter_depth
from transparent3d.geometry import workspace_roi,validate_pose
from transparent3d.quality import geometry_view_split

_CACHE={}
VERSION='own-rgbd-multiview-v1'


def project_voxels(world,pose,K,D):
    """OpenCV Brown-Conrady projection, with CUDA support and no gradient graph."""
    camera=world@pose[:3,:3].T+pose[:3,3];z=camera[:,2]
    xy=camera[:,:2]/z.clamp_min(1e-6)[:,None];x,y=xy.unbind(1);r2=x*x+y*y
    k1,k2,p1,p2,k3=D
    radial=1+k1*r2+k2*r2*r2+k3*r2*r2*r2
    u=(x*radial+2*p1*x*y+p2*(r2+2*x*x))*K[0,0]+K[0,2]
    v=(y*radial+p1*(r2+2*y*y)+2*p2*x*y)*K[1,1]+K[1,2]
    return torch.stack((u,v),1),z


def depth_cue(image,raw,pose,K,D,radius,height,roi,options=None):
    options=options or {};filtered=filter_depth(raw,options.get('depth_filter'))
    h,w=raw.shape;yy,xx=np.indices((h,w))
    rays=unproject(np.c_[xx.ravel(),yy.ravel()],np.ones(h*w),K,D).reshape(h,w,3)
    z=filtered.depth_m;world=(rays*z[:,:,None]-pose[:3,3])@pose[:3,:3]
    elevated=filtered.measured&(world[:,:,2]>.012)&(world[:,:,2]<height*1.1)
    elevated&=np.linalg.norm(world[:,:,:2],axis=2)<radius*1.15
    # Ignore background holes whose ray never passes through the selected ROI.
    measured_failure=filtered.raw_missing&(roi>0)
    evidence=np.uint8((measured_failure|elevated)&(roi>0))*255
    evidence=cv2.morphologyEx(evidence,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(evidence,8);result=np.zeros_like(evidence)
    minimum=int(options.get('cue_min_area',40))
    for label in range(1,count):
        if stats[label,cv2.CC_STAT_AREA]>=minimum:result[labels==label]=255
    return result,dict(filtered.report,raw_missing_in_roi=int(measured_failure.sum()),
                       elevated_measured_in_roi=int((elevated&(roi>0)).sum()),roi_pixels=int(np.count_nonzero(roi)))


def refine_rgb(image,proposal,roi,options=None,foreground_seed=None):
    """Geometric proposal by default; opt-in per-image GMM graph cut."""
    options=options or {};proposal=np.uint8((proposal>0)&(roi>0))*255
    mode=options.get('rgb_refinement','geometric')
    if mode not in ('geometric','grabcut'):raise ValueError('rgb_refinement cần geometric hoặc grabcut.')
    if np.count_nonzero(proposal)<25:return np.zeros_like(proposal),{'accepted':False,'reason':'No RGB-D proposal'}
    if mode=='geometric':
        # Preserve holes/components from multiview consensus. No per-image
        # color-model fit or unobserved surface is invented here.
        return proposal,{'accepted':True,'method':'multiview_geometric_proposal','grabcut_used':False,'proposal_iou':1.}
    y,x=np.nonzero(proposal);margin=int(options.get('boundary_search_px',12))
    x0,y0=max(0,int(x.min())-margin-4),max(0,int(y.min())-margin-4)
    x1,y1=min(image.shape[1],int(x.max())+margin+5),min(image.shape[0],int(y.max())+margin+5)
    mask=proposal[y0:y1,x0:x1];allowed=roi[y0:y1,x0:x1]>0
    labels=np.full(mask.shape,cv2.GC_BGD,np.uint8)
    expanded=cv2.dilate(mask,np.ones((margin*2+1,margin*2+1),np.uint8))>0
    labels[expanded&allowed]=cv2.GC_PR_BGD;labels[mask>0]=cv2.GC_PR_FGD
    # Every disconnected proposal gets its own core; never keep only the largest
    # image component or fill every hole (handles and multiple objects survive).
    count,components,stats,_=cv2.connectedComponentsWithStats(mask,8)
    for i in range(1,count):
        region=np.uint8(components==i);distance=cv2.distanceTransform(region,cv2.DIST_L2,5)
        core=(distance>=max(1.,float(distance.max())*.55))&(region>0)
        if foreground_seed is not None:core&=foreground_seed[y0:y1,x0:x1]>0
        labels[core]=cv2.GC_FGD
    if not (labels==cv2.GC_FGD).any():
        return proposal,{'accepted':False,'reason':'No independent RGB-D foreground seed'}
    if not (labels==cv2.GC_BGD).any():return proposal,{'accepted':False,'reason':'No observed background border'}
    cv2.setRNGSeed(17)
    cv2.grabCut(image[y0:y1,x0:x1],labels,None,np.zeros((1,65)),np.zeros((1,65)),
                int(options.get('graphcut_iterations',5)),cv2.GC_INIT_WITH_MASK)
    selected=(labels==cv2.GC_FGD)|(labels==cv2.GC_PR_FGD)
    full=np.zeros_like(proposal);full[y0:y1,x0:x1]=np.uint8(selected&allowed)*255
    union=np.count_nonzero((full>0)|(proposal>0))
    return full,{'accepted':True,'method':'RGB_GMM_graph_cut_with_automatic_multiview_seeds',
                'proposal_iou':float(np.count_nonzero((full>0)&(proposal>0))/max(1,union))}


class RGBDSelector:
    def __init__(self,root,records,K,intrinsics,volume,options,device,holdout_stride,key,progress=None,cancelled=None):
        self.root=Path(root);self.records=records;self.K=K;self.D=np.asarray(intrinsics.get('coeffs',[0.]*5),float)
        if self.D.shape!=(5,):raise ValueError('RGB-D selector hiện cần 5 hệ số méo OpenCV.')
        self.options=options;self.radius=float(volume['radius_m']);self.height=float(volume['height_m']);self.key=key
        self.device=torch.device(device);self.scale=float(intrinsics.get('depth_scale',.001));self.progress=progress;self.cancelled=cancelled
        views=[SimpleNamespace(pose=validate_pose(r['T_cam_from_world']),sequence_index=r.get('sequence_index',i),
                               geometry_holdout=r.get('geometry_holdout')) for i,r in enumerate(records)]
        self.training,self.heldout=geometry_view_split(views,holdout_stride)
        if len(self.training)<3:raise ValueError('RGB-D tự động cần ít nhất ba hướng camera độc lập.')
        resolution=int(options.get('selection_resolution',80))
        if not 24<=resolution<=128:raise ValueError('selection_resolution cần 24–128.')
        self.resolution=resolution
        axis=torch.linspace(-self.radius,self.radius,resolution,device=self.device)
        vertical=torch.linspace(.001,self.height,resolution,device=self.device)
        self.world=torch.stack(torch.meshgrid(axis,axis,vertical,indexing='ij'),-1).reshape(-1,3)
        self.Kt=torch.tensor(K,device=self.device,dtype=torch.float32);self.Dt=torch.tensor(self.D,device=self.device,dtype=torch.float32)
        cues={};self.depth_reports={};self.masks={};self.metadata={}
        for n,i in enumerate(self.training):
            self.check();image,raw,roi,pose=self.inputs(records[i])
            cue,report=depth_cue(image,raw,pose,K,self.D,self.radius,self.height,roi,options)
            cues[i]=cue;self.depth_reports[records[i]['stem']]=report
            if progress:progress(n+1,len(self.training),'depth_cues')
        missing=sum(r['raw_missing_in_roi'] for r in self.depth_reports.values())
        elevated=sum(r['elevated_measured_in_roi'] for r in self.depth_reports.values())
        roi_pixels=sum(r['roi_pixels'] for r in self.depth_reports.values())
        dense=(missing/max(1,missing+elevated)<.1 and elevated/max(1,roi_pixels)>.05)
        # With dense measured cues, a loose vote merges adjacent objects across
        # background rays. Glass failure cues need a more tolerant proposal.
        depth_threshold=max(float(options.get('depth_consensus',.75)),.9 if dense else 0.)
        silhouette_threshold=max(float(options.get('silhouette_consensus',.7)),.9 if dense else 0.)
        occupied=self.consensus(cues,depth_threshold,4.)
        self.depth_proposal_nodes=int(occupied.sum())
        training_masks={}
        for n,i in enumerate(self.training):
            self.check();image,_,roi,pose=self.inputs(records[i]);proposal=self.project(occupied,pose,image.shape[:2])
            training_masks[i],_=refine_rgb(image,proposal,roi,options,foreground_seed=cues[i])
            if progress:progress(n+1,len(self.training),'RGB_boundaries')
        occupied=self.consensus(training_masks,silhouette_threshold,2.)
        points=self.world[torch.tensor(occupied,device=self.device)].cpu().numpy()
        self.objects=self.components(occupied)
        search_boundary=bool((points[:,2]>=self.height*.985).any() or
                             (np.linalg.norm(points[:,:2],axis=1)>=self.radius*.985).any())
        for n,record in enumerate(records):
            self.check();image,raw,roi,pose=self.inputs(record);proposal=self.project(occupied,pose,image.shape[:2])
            seed=(cues[n] if n in cues else depth_cue(image,raw,pose,K,self.D,self.radius,self.height,roi,options)[0])
            mask,refinement=refine_rgb(image,proposal,roi,options,foreground_seed=seed)
            issues=[]
            if refinement.get('proposal_iou',0)<.65:issues.append('Biên RGB còn khác nhiều với đề xuất đa góc')
            if np.count_nonzero(mask)<options.get('min_area',100):issues.append('Thiếu bằng chứng RGB-D cho vật')
            if search_boundary:issues.append('Đề xuất vật chạm biên vùng quét; kiểm tra toàn bộ vật nằm trong ROI')
            self.masks[record['stem']]=mask
            method='own_RGBD_multiview_geometric' if options.get('rgb_refinement','geometric')=='geometric' else 'own_RGBD_multiview_graphcut'
            self.metadata[record['stem']]={'method':method,'automatic_object_selection':True,
                'manual_labels_used':False,'pretrained_weights_used':False,'shape_class_assumed':None,
                'object_count':len(self.objects),'objects':self.objects,'depth_surface_invented':False,
                'geometry_proposal_training_views':[records[i]['stem'] for i in self.training],
                'heldout_views_excluded_from_shared_proposal':True,'RGB_refinement':refinement,
                'rgbd_selection_issues':issues,'selection_context_sha256':key}
            if progress:progress(n+1,len(records),'final_masks')
        self.report={'method':VERSION,'training_views':[records[i]['stem'] for i in self.training],
            'heldout_views':[records[i]['stem'] for i in self.heldout],'depth_proposal_nodes':self.depth_proposal_nodes,
            'final_proposal_nodes':int(occupied.sum()),'objects':self.objects,'resolution':resolution,
            'search_boundary_touched':search_boundary,
            'raw_depth_filtering':self.depth_reports,'manual_labels_used':False,'external_weights_used':False,
            'dense_measured_cues':dense,'depth_consensus_used':depth_threshold,'silhouette_consensus_used':silhouette_threshold,
            'consensus_thresholds_are_project_heuristics':True,
            'heldout_views_excluded_from_shared_proposal':True,'metric_surface_accuracy_verified':False,
            'note':'Depth failures localize a proposal; they do not measure transparent surface depth.'}
        self.points=points
        # Keep only CPU results in the cross-command cache; release GPU scratch.
        del self.world,self.Kt,self.Dt

    def check(self):
        if self.cancelled and self.cancelled():raise InterruptedError('Đã dừng chọn vật RGB-D.')

    def inputs(self,record):
        name=record['stem'];image=cv2.imread(str(self.root/'color'/f'{name}.png'))
        raw=cv2.imread(str(self.root/'depth_raw'/f'{name}.png'),-1)
        if image is None or raw is None or raw.shape!=image.shape[:2]:raise ValueError(f'Thiếu RGB-D cùng kích thước: {name}')
        pose=np.asarray(record['T_cam_from_world'],float)
        roi=workspace_roi(raw.shape,pose,self.K,self.radius,self.height)
        if record.get('user_box_xywh'):
            x,y,w,h=map(int,record['user_box_xywh']);box=np.zeros_like(roi);box[max(0,y):y+h,max(0,x):x+w]=255;roi&=box
        return image,raw.astype(np.float32)*self.scale,roi,pose

    @torch.no_grad()
    def consensus(self,masks,threshold,tolerance):
        votes=torch.zeros(len(self.world),device=self.device);visible=torch.zeros_like(votes)
        for i,mask in masks.items():
            self.check();pose=torch.tensor(self.records[i]['T_cam_from_world'],device=self.device,dtype=torch.float32)
            uv,z=project_voxels(self.world,pose,self.Kt,self.Dt);h,w=mask.shape
            coordinates=uv/uv.new_tensor([w-1,h-1])*2-1
            observed=(z>.05)&torch.isfinite(coordinates).all(1)&(coordinates.abs()<=1).all(1)
            coordinates=torch.where(observed[:,None],coordinates,coordinates.new_full((),2.))
            distance=cv2.distanceTransform(np.uint8(mask==0),cv2.DIST_L2,5)
            probability=np.exp(-.5*(distance/tolerance)**2).astype(np.float32)
            sample=F.grid_sample(torch.tensor(probability,device=self.device)[None,None],coordinates[None,None],align_corners=True)[0,0,0]
            votes+=sample*observed;visible+=observed
        keep=((votes/visible.clamp_min(1))>=threshold)&(visible>=max(3,.7*len(masks)))
        keep&=self.world[:,:2].square().sum(1)<=self.radius**2
        occupied=keep.cpu().numpy().reshape((self.resolution,)*3)
        labels,_=ndimage.label(occupied);sizes=np.bincount(labels.ravel())
        retained=np.flatnonzero((sizes>=32)&(np.arange(len(sizes))>0));occupied=np.isin(labels,retained)
        if occupied.sum()<32:raise ValueError('RGB-D chưa xác định được vật nhất quán giữa các góc. Kiểm tra depth/pose hoặc thu thêm góc.')
        return occupied.ravel()

    @torch.no_grad()
    def project(self,occupied,pose,shape):
        selected=self.world[torch.as_tensor(occupied,device=self.device)]
        uv,z=project_voxels(selected,torch.tensor(pose,device=self.device,dtype=torch.float32),self.Kt,self.Dt)
        xy=uv.round().long();h,w=shape;visible=(z>.05)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        xy=xy[visible].cpu().numpy();mask=np.zeros(shape,np.uint8);mask[xy[:,1],xy[:,0]]=255
        mask=cv2.dilate(mask,np.ones((3,3),np.uint8))
        return cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))

    def components(self,occupied):
        labels,n=ndimage.label(occupied.reshape((self.resolution,)*3));world=self.world.cpu().numpy();objects=[]
        for i in range(1,n+1):
            points=world[labels.ravel()==i]
            objects.append({'id':i,'proposal_bounds_m':[points.min(0).tolist(),points.max(0).tolist()],
                            'voxel_count':len(points),'surface_accuracy_verified':False})
        return objects


def build_selector(directory,records,K,intrinsics,volume,config,device='cpu',progress=None,cancelled=None):
    options=config.get('segmentation',{})
    if not options.get('automatic_rgbd',False):return None
    root=Path(directory)
    excluded=[r['stem'] for r in records if not r.get('pose_valid')]
    stride=int(config.get('reconstruction',{}).get('holdout_stride',5))
    # Preserve capture indices before dropping invalid poses: the hold-out split
    # must not shift when a tracker rejects an intermediate frame.
    records=[dict(r,sequence_index=r.get('sequence_index',i),geometry_holdout=r.get('geometry_holdout',
        bool(stride and r.get('sequence_index',i)%stride==stride-1) if len(records)>=10 else None))
        for i,r in enumerate(records) if r.get('pose_valid')]
    if len(records)<3:return None
    files=[root/folder/f"{r['stem']}.png" for r in records for folder in ['color','depth_raw']]
    if not all(p.is_file() for p in files):return None
    stats=[(str(p.resolve()),p.stat().st_mtime_ns,p.stat().st_size) for p in files]
    key=hashlib.sha256(json.dumps([VERSION,records,intrinsics,volume,options,stride,stats],sort_keys=True).encode()).hexdigest()
    if key not in _CACHE:
        selector=RGBDSelector(root,records,K,intrinsics,volume,options,device,stride,key,progress,cancelled)
        selector.report['excluded_invalid_pose_frames']=excluded
        if len(_CACHE)>=2:_CACHE.pop(next(iter(_CACHE)))
        _CACHE[key]=selector
    return _CACHE[key]


def export_selection(selector,output):
    """Explicit, reviewable masks/contours; no write to capture RGB/depth/labels."""
    from transparent3d.scene import write_image,write_json
    output=Path(output);metadata={}
    for record in selector.records:
        name=record['stem'];mask=selector.masks[name]
        image=cv2.imread(str(selector.root/'color'/f'{name}.png'));overlay=image.copy()
        overlay[mask>0]=(.65*overlay[mask>0]+.35*np.array([0,200,255])).astype(np.uint8)
        contours=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(overlay,contours,-1,(0,220,255),1)
        write_image(output/'masks'/f'{name}.png',mask);write_image(output/'overlays'/f'{name}.png',overlay)
        metadata[name]=dict(selector.metadata[name],source='automatic_prediction',human_reviewed=False,
                            contours_xy=[c[:,0].tolist() for c in contours])
    write_json(output/'report.json',selector.report);write_json(output/'predictions.json',metadata)
