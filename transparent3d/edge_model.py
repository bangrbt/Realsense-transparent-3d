"""Two-stage MaskNet. Coordinates of boxes are half-open, in original pixels."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F

from transparent3d.geometric_features import local_rgb_gradient
from transparent3d.mask_features import prepare_mask_features


def features(image, maps, size=None):
    if size:
        x = prepare_mask_features(image,maps,size)
    else:
        rgb, grad = local_rgb_gradient(image)
        x = np.concatenate((rgb.transpose(2,0,1),grad[None],maps[4:])).astype('f')
        x[4:6] = np.clip(x[4:6],0,1)
        x[6] = np.clip(x[6]/.3,-1,1)
    if not np.isfinite(x).all():
        raise ValueError('Invalid sensor features')
    # Bound unreliable sensor cues. Missing depth is different from an absent stream.
    if np.all(x[5]>.99):
        x[5:] = 0
    x[4:] *= .5
    return x


def boxes(prob, centers=(), margin=.18):
    h,w = prob.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(prob>=.42))
    candidates = []
    for i in range(1,n):
        x,y,bw,bh,area = stats[i]
        if area < max(12,.0008*h*w):
            continue
        yy,xx = np.where(labels[y:y+bh,x:x+bw]==i)
        xx,yy = xx+x,yy+y
        seeds = [(u,v) for u,v in centers if x<=u<x+bw and y<=v<y+bh]
        groups = np.zeros(len(xx),int)
        if len(seeds)>1:
            groups = np.argmin([(xx-u)**2+(yy-v)**2 for u,v in seeds],axis=0)
        for group in np.unique(groups):
            a,b = xx[groups==group],yy[groups==group]
            dx = int(np.ceil((np.ptp(a)+1)*margin))
            dy = int(np.ceil((np.ptp(b)+1)*margin))
            candidates.append((len(a),(max(0,a.min()-dx),max(0,b.min()-dy),
                                       min(w,a.max()+1+dx),min(h,b.max()+1+dy))))
    return [tuple(map(int,b)) for _,b in sorted(candidates,reverse=True)[:16]]


def loss(out, target):
    """Targets: mask, 4-px boundary, shape weight, camera normals, valid raster."""
    mask, edge, weight, normal, valid = target[:,:1],target[:,1:2],target[:,2:3],target[:,3:6],target[:,6:7]
    def average(value, weights):
        return (value*weights).sum()/weights.sum().clamp_min(1)
    p = out['mask'].sigmoid()
    bce = F.binary_cross_entropy_with_logits
    weighted = weight*valid
    dice = 1-(2*(p*mask*weighted).sum()+1)/(((p+mask)*weighted).sum()+1)
    boundary = average(bce(out['boundary'],edge,reduction='none'),(1+4*edge)*valid)
    cosine = F.cosine_similarity(out['normal'],normal,dim=1,eps=1e-6)[:,None]
    normals = average(1-cosine, mask*valid*(normal.norm(dim=1,keepdim=True)>.5))
    return average(bce(out['mask'],mask,reduction='none'),weighted)+dice+.6*boundary+.15*normals


def supervision(mask, normal):
    m = np.uint8(mask)
    e = cv2.morphologyEx(m,cv2.MORPH_GRADIENT,np.ones((5,5),np.uint8))
    thin = m-cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    weight = np.float32(1+3*thin+e)
    _,y,_,h = cv2.boundingRect(m)
    band = max(1,h//5)
    weight[y:y+band] += 2*m[y:y+band]
    weight[y+h-band:y+h] += 2*m[y+h-band:y+h]
    return np.concatenate((m[None],e[None],weight[None],normal,np.ones_like(weight)[None])).astype('f')


@torch.inference_mode()
def tta(model, x, second_scale=1.25, mode=None):
    tensor = torch.as_tensor(np.ascontiguousarray(x[None]),device=next(model.parameters()).device)
    dims = tensor.shape[-2:]
    mode=mode or getattr(model,'tta_mode','hflip')
    if mode not in ('none','hflip','legacy_multiscale'):
        raise ValueError('Unknown TTA mode')
    outputs = []
    for scale in ((1.,second_scale) if mode=='legacy_multiscale' else (1.,)):
        a = tensor if scale==1 else F.interpolate(tensor, size=[max(4,round(n*scale)) for n in dims],
                                                  mode='bilinear',align_corners=False)
        out = model(a if mode=='none' else torch.cat((a,a.flip(-1))))
        values = torch.cat((out['mask'].sigmoid(),out['boundary'].sigmoid(),out['normal']),1)
        if mode=='none':mean=values
        else:
            values[1,2] *= -1  # mirrored camera x
            mean = (values[:1]+values[1:].flip(-1))*.5
        outputs.append(F.interpolate(mean,size=dims,mode='bilinear',align_corners=False))
    return torch.stack(outputs).mean(0)[0].cpu().numpy()


def coarse(model, image, maps, roi, size):
    p = tta(model,features(image,maps,size),1.25)[0]
    return cv2.resize(p,image.shape[1::-1])*(roi>0)


def refine(model, image, maps, roi, proposals, centers=()):
    output = np.zeros((5,*roi.shape),np.float32)
    crops = boxes(proposals,centers)
    for x,y,u,v in crops:
        if min(u-x,v-y)<4:
            continue
        pred = tta(model,features(image[y:v,x:u],maps[:,y:v,x:u]),.8)
        region = output[:,y:v,x:u]
        take = pred[0]>region[0]
        region[:,take] = pred[:,take]
    output[:,roi==0] = 0
    output[2:] /= np.maximum(1e-8,np.linalg.norm(output[2:],axis=0))
    return output,crops
