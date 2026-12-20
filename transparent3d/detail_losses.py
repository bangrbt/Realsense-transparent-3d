"""Selective field losses; missing normal supervision contributes zero."""
import torch
from torch.nn import functional as F


def edt_loss(prediction,target,distance,valid=None):
    known=torch.ones_like(target) if valid is None else valid
    return ((prediction-target).abs()*distance*known).sum()/known.sum().clamp_min(1)


def field_normal_loss(model,local_surface,view,center,scale,pose=None,max_samples=256):
    if view.get('normal') is None:return local_surface.sum()*0
    step=max(1,len(local_surface)//max_samples)
    points=local_surface[::step][:max_samples].detach().requires_grad_(True)
    sdf,_=model(points);gradient=torch.autograd.grad(sdf.sum(),points,create_graph=True)[0]
    world_normal=F.normalize(gradient/scale,dim=-1,eps=1e-8)
    world=points*scale+center;pose=view['pose'] if pose is None else pose
    camera=world@pose[:3,:3].T+pose[:3,3]
    uv=camera[:,:2]/camera[:,2:].clamp_min(.001)@view['K'][:2,:2].T+view['K'][:2,2]
    h,w=view['shape'];grid=(uv/uv.new_tensor([max(w-1,1),max(h-1,1)])*2-1).view(1,-1,1,2)
    normal=F.grid_sample(view['normal'][None],grid,align_corners=True)[0,:,:,0].T
    weight=F.grid_sample(view['normal_weight_map'][None,None],grid,align_corners=True)[0,0,:,0]
    valid=(camera[:,2]>.02)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)&(normal.norm(dim=-1)>.5)
    # Nearest projected sample per pixel suppresses occluded back surfaces.
    xy=uv.detach().round().long();xy[:,0].clamp_(0,w-1);xy[:,1].clamp_(0,h-1);ids=xy[:,1]*w+xy[:,0]
    buffer=torch.full((h*w,),torch.inf,device=points.device)
    buffer.scatter_reduce_(0,ids,camera[:,2].detach(),reduce='amin',include_self=True)
    valid&=camera[:,2].detach()<=buffer[ids]+.002
    predicted=world_normal@pose[:3,:3].T
    # Use visible outward-facing normals, including inward-facing cavity walls
    # when they face this camera. Back-facing surfaces are not supervised.
    valid&=(predicted.detach()*camera.detach()).sum(-1)<0
    cosine=1-(predicted*F.normalize(normal,dim=-1,eps=1e-8)).sum(-1).clamp(-1,1)
    weight=weight*valid
    return (cosine*weight).sum()/weight.sum().clamp_min(1)


def refractive_extension(hook,weight,**context):
    if not weight:return context['surface'].sum()*0
    if hook is None:raise ValueError('Refractive Snell Loss chưa có implementation được xác nhận; giữ refractive_weight=0.')
    value=hook(**context)
    if value.ndim or not bool(torch.isfinite(value)):raise ValueError('Refractive hook phải trả scalar tensor hữu hạn.')
    return value
