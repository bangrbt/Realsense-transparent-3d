"""Short-lived optical flow of existing metric background landmarks.

This accelerates BackgroundTracker between ORB checks. It never invents camera
motion, lifts glass depth, or reinitializes world coordinates on tracking loss.
All tracked correspondences must still pass the parent's two PnP/ROI checks.
"""
import cv2
import numpy as np


class BackgroundFlow:
    def __init__(self,max_size=640,max_tracks=400):
        self.max_size=int(max_size);self.max_tracks=int(max_tracks);self.clear()
    def clear(self):self.gray=None;self.world=None;self.pixels=None;self.scale=None
    def prepare(self,image):
        h,w=image.shape[:2];ratio=min(1.,self.max_size/max(h,w))
        size=(max(1,round(w*ratio)),max(1,round(h*ratio)))
        small=cv2.resize(image,size,interpolation=cv2.INTER_AREA) if size!=(w,h) else image
        return cv2.cvtColor(small,cv2.COLOR_BGR2GRAY),np.array([size[0]/w,size[1]/h],dtype='f')
    def remember(self,gray,scale,world,pixels):
        if len(world)<24:self.clear();return
        ids=np.linspace(0,len(world)-1,min(len(world),self.max_tracks)).astype(int)
        self.gray=gray.copy();self.scale=scale.copy();self.world=np.asarray(world)[ids].copy()
        self.pixels=np.float32(pixels)[ids]*scale
    def correspondences(self,gray,scale):
        if self.gray is None or self.gray.shape!=gray.shape or not np.allclose(self.scale,scale):raise ValueError('No compatible temporal background tracks')
        before=self.pixels.reshape(-1,1,2)
        after,status,error=cv2.calcOpticalFlowPyrLK(self.gray,gray,before,None,winSize=(21,21),maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,20,.01))
        if after is None:raise ValueError('Temporal flow unavailable')
        back,back_status,_=cv2.calcOpticalFlowPyrLK(gray,self.gray,after,None,winSize=(21,21),maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,20,.01))
        if back is None:raise ValueError('Backward flow unavailable')
        p=after.reshape(-1,2);h,w=gray.shape
        keep=(status.ravel()>0)&(back_status.ravel()>0)&np.isfinite(p).all(1)&np.isfinite(back.reshape(-1,2)).all(1)
        keep &= (np.linalg.norm(back.reshape(-1,2)-self.pixels,axis=1)<=.75)
        keep &= (error.ravel()<25)&(p[:,0]>=1)&(p[:,0]<w-1)&(p[:,1]>=1)&(p[:,1]<h-1)
        if keep.sum()<40:raise ValueError('Too few forward-backward-consistent background tracks')
        return self.world[keep],p[keep]/scale
