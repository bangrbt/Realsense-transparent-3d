"""Object-class independent search-volume refinement from training silhouettes."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F


@torch.no_grad()
def fit_volume(scene,training,center,scale,device,cancelled=None):
    center=np.asarray(center,np.float32);scale=np.broadcast_to(scale,(3,)).astype(np.float32)
    axis=torch.linspace(-1,1,33,device=device)
    points=torch.stack(torch.meshgrid(axis,axis,axis,indexing='ij'),-1).reshape(-1,3)
    world=points*torch.tensor(scale,device=device)+torch.tensor(center,device=device)
    votes=torch.zeros(len(world),device=device);visible=torch.zeros_like(votes)
    for index in training:
        if cancelled and cancelled():raise InterruptedError('Đã dừng ước lượng vùng vật.')
        v=scene.views[index];pose=torch.tensor(v.pose,device=device,dtype=torch.float32)
        cam=world@pose[:3,:3].T+pose[:3,3]
        uv=cam[:,:2]/cam[:,2:]*world.new_tensor([scene.K[0,0],scene.K[1,1]])+world.new_tensor([scene.K[0,2],scene.K[1,2]])
        h,w=v.mask.shape;coordinates=uv/world.new_tensor([w-1,h-1])*2-1
        in_view=(coordinates.abs()<=1).all(1)&(cam[:,2]>.05)
        if v.valid_mask is not None:
            in_view&=F.grid_sample(torch.tensor(v.valid_mask,device=device,dtype=torch.float32)[None,None],
                coordinates[None,None],mode='nearest',align_corners=True)[0,0,0]>.5
        expanded=cv2.dilate(np.uint8(v.mask>0),np.ones((5,5),np.uint8))
        image=torch.tensor(expanded,device=device,dtype=torch.float32)
        inside=F.grid_sample(image[None,None],coordinates[None,None],align_corners=True)[0,0,0]>.5
        visible+=in_view;votes+=inside&in_view
    keep=(votes/visible.clamp_min(1)>=.8)&(visible>=max(3,len(training)*.7))&(world[:,2]>=-.005)
    if keep.sum()<12:return center,scale,{'accepted':False,'reason':'Silhouette/pose chưa xác định được một vùng thể tích ổn định.'}
    occupancy=float(keep.float().mean())
    if occupancy>.5:return center,scale,{'accepted':False,'reason':'Mask chiếm quá nhiều vùng tìm kiếm; cần kiểm tra phân đoạn.'}
    selected=world[keep].cpu().numpy();low=selected.min(0);high=selected.max(0)
    step=2*scale/32
    low-=step;high+=step
    new_center=(low+high)*.5
    half=np.maximum((high-low)*.5,np.array([.012,.012,.02]))
    new_scale=half*1.4
    # Keep the calibrated support surface and allow later bounded pose updates.
    new_scale=np.maximum(new_scale,np.array([.025,.025,.035]))
    new_scale[2]=max(new_scale[2],new_center[2]+.008)
    return new_center.astype(np.float32),new_scale.astype(np.float32),{
        'accepted':True,'method':'robust_training_silhouette_volume_bounds','heldout_masks_used':False,
        'object_class_assumed':None,'occupancy_fraction':occupancy,
        'center_m':new_center.tolist(),'scale_m':new_scale.tolist(),
        'search_boundary_touched':bool(np.any(np.abs((selected-center)/scale)>.98))}
