"""RGB and gradient only. Native tile corrections retain the global mask prior."""
import cv2
import numpy as np
import torch
from scipy import ndimage
from torch.nn import functional as F

from transparent3d.edge_model import boxes, tta
from transparent3d.geometric_features import local_rgb_gradient
from transparent3d.segmentation import roi_bounds

SCHEMA = 'rgb_gradient_residual_v1'
TILE = 144
SIZE = 192


def inputs(image, size=None):
    if size is not None:
        image = cv2.resize(image,(size,size),interpolation=cv2.INTER_AREA)
    rgb,grad = local_rgb_gradient(image)
    x = np.zeros((7,*image.shape[:2]),np.float32)
    x[:3],x[3] = rgb.transpose(2,0,1),grad
    return x


def proposal(model,image,roi,size):
    # The same workspace convention as the original project checkpoint.
    x,y,u,v = roi_bounds(roi)
    p = np.zeros(roi.shape,np.float32)
    small = tta(model,inputs(image[y:v,x:u],size),1.25)
    p[y:v,x:u] = cv2.resize(small[0],(u-x,v-y))
    window=int(getattr(model,'coarse_window',0))
    if window:
        if window<32:raise ValueError('Coarse window too small')
        accum=np.zeros_like(p);weight=np.zeros_like(p)
        # Fixed windows use image geometry only, never target masks or boxes.
        def positions(length):
            end=max(0,length-window);stride=max(1,3*window//4)
            return list(range(0,end,stride))+[end]
        for top in positions(v-y):
            for left in positions(u-x):
                a,b=x+left,y+top;c,d=min(u,a+window),min(v,b+window)
                if not np.any(roi[b:d,a:c]):continue
                value=tta(model,inputs(image[b:d,a:c],size),1.25)[0]
                accum[b:d,a:c]+=cv2.resize(value,(c-a,d-b))
                weight[b:d,a:c]+=1
        use=weight>0
        p[use]=.25*p[use]+.75*accum[use]/weight[use]
    p[roi==0] = 0
    return p


def correct(logits,prior,bound=1.5):
    # RGB-only native head corrects the coarse log odds by at most +/-1.5.
    if bound==0:return torch.logit(prior,eps=.001)+logits*0
    return torch.logit(prior,eps=.001)+bound*torch.tanh(logits/bound)


def tiles(shape,crops):
    h,w = shape
    def starts(n):
        end = max(n-TILE,0)
        return list(range(0,end,TILE-24))+[end]
    for y in starts(h):
        for x in starts(w):
            if any(x<u and y<v and x+TILE>a and y+TILE>b for a,b,u,v in crops):
                yield x,y


@torch.inference_mode()
def native(model,image,roi,p,centers=()):
    crops = boxes(p,centers)
    coords = list(tiles(roi.shape,crops))
    h,w = roi.shape
    out = np.zeros((5,h,w),'f')
    out[0] = p
    if not coords:
        return out,crops
    # The normal head is unsupervised on the real images and is not exported.
    device = next(model.parameters()).device
    selected = np.zeros_like(p,dtype=bool)
    for x,y,u,v in crops:
        selected[y:v,x:u] = True
    accum = np.zeros((3,h,w),'f')
    taper = np.maximum(np.hanning(TILE),.08).astype('f')
    weight = np.outer(taper,taper)
    for i in range(0,len(coords),8):
        part = coords[i:i+8]
        patches,prior = [],[]
        for x,y in part:
            crop = image[y:y+TILE,x:x+TILE]
            rh,rw = crop.shape[:2]
            tile = cv2.copyMakeBorder(crop,0,TILE-rh,0,TILE-rw,cv2.BORDER_REPLICATE)
            if getattr(model,'global_context',False):
                from transparent3d.step2_masks import context
                patches.append(context(image,p,x,y)[0])
            else:
                patches.append(inputs(tile))
            prior.append(np.pad(p[y:y+rh,x:x+rw],((0,TILE-rh),(0,TILE-rw))))
        values = torch.as_tensor(np.stack(patches),device=device)
        base = torch.as_tensor(np.stack(prior)[:,None],device=device)
        result = []
        for scale in ((TILE,120) if getattr(model,'tta_mode','hflip')=='legacy_multiscale' else (TILE,)):
            a = values if scale==TILE else F.interpolate(values,size=(scale,scale),mode='area')
            pred = model(a if getattr(model,'tta_mode','hflip')=='none' else torch.cat((a,a.flip(-1))))
            logits = torch.cat((pred['mask'],pred['boundary']),1)
            if getattr(model,'tta_mode','hflip')!='none':logits = (logits[:len(part)]+logits[len(part):].flip(-1))*.5
            result.append(F.interpolate(logits,size=(TILE,TILE),mode='bilinear',align_corners=False))
        mean = torch.stack(result).mean(0)
        combined = torch.cat((correct(mean[:,:1],base,getattr(model,'residual_bound',1.5)).sigmoid(),mean[:,1:].sigmoid()),1).cpu().numpy()
        for (x,y),a in zip(part,combined):
            region = accum[:,y:y+TILE,x:x+TILE]
            rh,rw = region.shape[1:]
            region[:2] += a[:,:rh,:rw]*weight[:rh,:rw]
            region[2] += weight[:rh,:rw]
    use = selected & (accum[2]>0)
    out[:2,use] = accum[:2,use]/accum[2,use]
    out[:,roi==0] = 0
    return out,crops


def safe_vote(mask,p,boundary,support):
    """Abstain under disagreement. Only complete small enclosed uncertain gaps.
    Invariant: voting never removes a single foreground pixel.
    """
    raw = mask>0
    if support is None or not raw.any() or not np.any(support):
        return raw
    support = support>0
    agreement = (raw & support).sum()/(raw | support).sum()
    if agreement<.80 or not np.isfinite(p[raw]).all() or p[raw].mean()<.8:
        return raw
    holes = ndimage.binary_fill_holes(raw) & ~raw
    if not holes.any():
        return raw
    n,labels,stats,_ = cv2.connectedComponentsWithStats(np.uint8(holes))
    good = (stats[:,cv2.CC_STAT_AREA]<=max(4,raw.sum()*.001))
    eligible = support & (p>=.4) & (boundary<.35)
    good[np.unique(labels[~eligible])] = False
    good[0] = False
    candidate = good[labels]
    return raw | candidate if candidate.sum()<=max(4,.002*raw.sum()) else raw
