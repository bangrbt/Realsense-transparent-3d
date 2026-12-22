"""Explicit global probability, distance and wide context in native RGB tiles."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from transparent3d.real_masks import inputs, TILE

SCHEMA='rgb_gradient_global_context_v2'


def context(image,p,x,y):
    h,w=p.shape
    ph,pw=min(TILE,h-y),min(TILE,w-x)
    region=np.s_[y:y+ph,x:x+pw]
    result=inputs(cv2.copyMakeBorder(image[region],0,TILE-ph,0,TILE-pw,cv2.BORDER_REPLICATE))
    prior=np.pad(p[region],((0,TILE-ph),(0,TILE-pw)),mode='edge').astype('f')
    fg=np.uint8(p>=.42)
    distance=(cv2.distanceTransform(fg,cv2.DIST_L2,5)-cv2.distanceTransform(1-fg,cv2.DIST_L2,5))/32
    result[4]=prior
    result[5]=np.pad(np.clip(distance[region],-1,1),((0,TILE-ph),(0,TILE-pw)),mode='edge')
    wide=image[max(0,y-TILE):min(h,y+2*TILE),max(0,x-TILE):min(w,x+2*TILE)]
    result[6]=cv2.resize(cv2.cvtColor(wide,cv2.COLOR_BGR2GRAY),(TILE,TILE)).astype('f')/255
    return result,prior[None]


def correction(logits,prior,bound=4.):
    return torch.logit(prior,eps=.001)+bound*torch.tanh(logits/bound)


def patch(image,mask,p,rng):
    from transparent3d.train_real_edges import target
    h,w=mask.shape
    yy,xx=np.where(p>.3)
    if len(xx) and rng.random()<.8:
        idx=rng.integers(len(xx));x=int(np.clip(xx[idx]*w/p.shape[1]-TILE/2,0,w-TILE))
        y=int(np.clip(yy[idx]*h/p.shape[0]-TILE/2,0,h-TILE))
    else:x,y=int(rng.integers(w-TILE+1)),int(rng.integers(h-TILE+1))
    v,prior=context(image,cv2.resize(p,(w,h)),x,y)
    return v,target(mask[y:y+TILE,x:x+TILE]),prior


def synthetic(pair,rng):
    image,mask=pair
    image=image.copy();mask=mask.copy()
    yy,xx=np.indices(mask.shape)
    spacing=int(rng.integers(4,20))
    pattern=((xx//spacing+yy//spacing)%2)*210+20
    warped=cv2.remap(pattern.astype('f'),(xx+5*np.sin(yy/12)).astype('f'),
                    (yy+3*np.sin(xx/9)).astype('f'),cv2.INTER_LINEAR)
    if rng.random()<.7:
        for c in range(3):image[:,:,c][mask>0]=np.uint8(.55*image[:,:,c][mask>0]+.45*warped[mask>0])
    x,y,w,h=cv2.boundingRect(mask)
    if w and h and rng.random()<.8:
        for start in (y,y+h-max(2,h//12)):
            area=(mask[start:start+max(2,h//12)]>0)
            image[start:start+max(2,h//12)][area]=rng.choice([35,200,245])
    # Place the whole rendered scene at random distance against unrelated texture.
    if rng.random()<.65:
        canvas=rng.integers(20,235,(360,640,3),dtype='uint8')
        canvas=cv2.GaussianBlur(canvas,(5,5),1)
        scale=rng.uniform(.25,1.2)
        a=cv2.resize(image,None,fx=scale,fy=scale)
        m=cv2.resize(mask,a.shape[1::-1],interpolation=cv2.INTER_NEAREST)
        h,w=a.shape[:2];x,y=int(rng.integers(640-w+1)),int(rng.integers(360-h+1))
        canvas[y:y+h,x:x+w]=a
        mask=np.zeros((360,640),'uint8');mask[y:y+h,x:x+w]=m
        image=canvas
    return image,mask
