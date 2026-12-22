"""Declared-source synthetic training augmentation; never used in inference."""
import cv2
import numpy as np


def distractors(image,mask,rng,bars=False,base_mat=False):
    paint=image.copy();h,w=mask.shape;background=mask==0
    if bars:
        for _ in range(4):
            x,y=int(rng.integers(w)),int(rng.integers(h));color=(245,245,245) if rng.random()<.5 else (8,8,8)
            end=(w-1,y) if rng.random()<.5 else (x,h-1)
            cv2.line(paint,(x,0) if end[0]==x else (0,y),end,color,max(1,int(rng.integers(2,8))))
        cv2.rectangle(paint,(w//8,h//8),(7*w//8,7*h//8),(240,240,240),3)
    if base_mat:
        yy,xx=np.indices((h,w));pattern=np.uint8(25+210*((xx//7+yy//7)%2))
        zone=yy>=int(h*.65);paint[zone]=np.repeat(pattern[:,:,None],3,axis=2)[zone]
    result=image.copy();result[background]=paint[background]
    return result,mask.copy()
