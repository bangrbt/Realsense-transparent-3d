"""Scene-derived visual-hull initialization: supports holes/disconnected objects.

This trains the project's field from random weights on the current training
silhouettes. It never accesses a reference mesh, held-out mask or pretrained net.
"""
import cv2
import numpy as np
import torch
from torch.nn import functional as F


def initialize_hull(model,grid,scene,training,center,scale,steps,seed=17,cancelled=None,progress=None):
    if not steps:return {'enabled':False}
    device=grid.points.device
    with torch.no_grad():
        world=grid.points*scale+center;fields=[]
        for index in training:
            if cancelled and cancelled():raise InterruptedError('Đã dừng khởi tạo hình học đa góc.')
            v=scene.views[index];pose=torch.tensor(v.pose,device=device,dtype=torch.float32)
            camera=world@pose[:3,:3].T+pose[:3,3]
            uv=camera[:,:2]/camera[:,2:]*world.new_tensor([scene.K[0,0],scene.K[1,1]])+world.new_tensor([scene.K[0,2],scene.K[1,2]])
            h,w=v.mask.shape;coordinates=uv/world.new_tensor([w-1,h-1])*2-1
            inside=cv2.distanceTransform(np.uint8(v.mask>0),cv2.DIST_L2,5)
            outside=cv2.distanceTransform(np.uint8(v.mask==0),cv2.DIST_L2,5)
            image=torch.tensor(inside-outside,device=device)
            signed=F.grid_sample(image[None,None],coordinates[None,None],align_corners=True)[0,0,0]
            metric=signed*camera[:,2]/float((scene.K[0,0]+scene.K[1,1])/2)
            invalid=(coordinates.abs()>1).any(1)|(camera[:,2]<.05)
            if v.valid_mask is not None:
                known=F.grid_sample(torch.tensor(v.valid_mask,device=device,dtype=torch.float32)[None,None],
                    coordinates[None,None],mode='nearest',align_corners=True)[0,0,0]>.5
                invalid|=~known
            metric[invalid]=torch.nan;fields.append(metric)
        # Cropped publisher views carry no observation outside the image.
        # Treating that space as background would carve away real surfaces.
        target=-torch.nanquantile(torch.stack(fields),.1,dim=0)
        target=torch.nan_to_num(target,nan=.1)
        target=torch.maximum(target,-world[:,2]-.001)
        normalizer=scale if scale.ndim==0 else scale.prod().pow(1/3)
        target=(target/normalizer).clamp(-.7,.7)
        negative=torch.nonzero(target<0).flatten();positive=torch.nonzero(target>=0).flatten()
    if len(negative)<12 or not len(positive):
        return {'enabled':True,'accepted':False,'reason':'Không có giao thể tích ổn định từ các silhouette.'}
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    rng=np.random.default_rng(seed);initial=None;last=None
    for step in range(steps):
        if cancelled and cancelled():raise InterruptedError('Đã dừng khởi tạo trường SDF.')
        ids=torch.cat([group[torch.as_tensor(rng.integers(len(group),size=2048),device=device)] for group in (negative,positive)])
        predicted,_=model(grid.points[ids]);loss=(predicted-target[ids]).square().mean()
        if not bool(torch.isfinite(loss)):raise ValueError('Khởi tạo SDF không hữu hạn; kiểm tra pose/mask.')
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        last=float(loss.detach())
        if initial is None:initial=last
        if progress and step%100==0:progress(step,steps)
    with torch.no_grad():
        sdf,_=model(grid.points)
        valid=bool((sdf<0).any() and (sdf>0).any() and torch.isfinite(sdf).all())
    if not valid:raise ValueError('Khởi tạo đa góc chưa tạo được mặt SDF hợp lệ.')
    return {'enabled':True,'accepted':True,'method':'current_scene_robust_visual_hull_field_training',
            'steps':steps,'mse_initial':initial,'mse_final':last,'heldout_masks_used':False,
            'reference_mesh_used':False,'pretrained_external_weights_used':False,
            'negative_nodes':len(negative),'positive_nodes':len(positive),
            'note':'Visual-hull concavities hidden in every silhouette remain unobserved.'}
