"""Deterministic mathematical/sensor fixtures; no external data or weights."""
import cv2
import numpy as np
from transparent3d.geometry import orbit_pose
from transparent3d.scene import View,Scene


def solid(points,kind='spouted'):
    x,y,z=points[...,0],points[...,1],points[...,2]
    body=(np.hypot(x,y)<.025)&(z>.005)&(z<.085)
    if kind=='concave':return body&~((x>.005)&(z>.055))
    if kind=='ring':return (np.hypot(np.hypot(x,z-.05)-.025,y)<.008)
    return body|((np.hypot(x-.012,y)<.0045)&(z>.080)&(z<.110))


def geometry_fixture(kind='spouted',fragmented=False,views=64):
    K=np.array([[180.,0,80],[0,180.,80],[0,0,1.]])
    yy,xx=np.indices((160,160));rays=np.stack((xx,yy,np.ones_like(xx)),-1)@np.linalg.inv(K).T
    result=[]
    for i,angle in enumerate(np.linspace(0,2*np.pi,views,endpoint=False)):
        pose=orbit_pose(angle,.24,.11,.05);origin=-pose[:3,:3].T@pose[:3,3]
        direction=rays@pose[:3,:3]
        mask=np.zeros((160,160),bool)
        for start in np.arange(.15,.36,.005):mask|=solid(origin+direction*start,kind)
        if fragmented and i%5==0:
            p=K@(pose[:3,:3]@np.array([0,0,.05])+pose[:3,3]);row=int(round(p[1]/p[2]))
            mask[max(0,row-6):row+7]=False
        result.append(View(str(i),np.zeros((160,160,3),'uint8'),np.uint8(mask)*255,pose,{},
            pose_source='synthetic_ground_truth',sequence_index=i,geometry_holdout=i%5==4))
    return Scene(K,result,.04,.12)


def table_fixture(seed=17,shift=True,light=True):
    rng=np.random.default_rng(seed);yy,xx=np.indices((260,360))
    texture=30+40*((xx//13+yy//13)%2)
    empty=np.uint8(texture[:,:,None]+rng.integers(0,90,(260,360,3)))
    cv2.rectangle(empty,(270,0),(278,259),(5,5,5),-1) # static straight background bar
    H=np.float64([[1,-.003,4],[.003,1,-2],[0,0,1]]) if shift else np.eye(3)
    registered=cv2.warpPerspective(empty,H,(360,260),borderMode=cv2.BORDER_REFLECT)
    current=registered.astype('f')
    shadow=np.exp(-((xx-243)**2/23**2+(yy-193)**2/18**2)/2)
    caustic=np.exp(-((xx-110)**2/20**2+(yy-183)**2/18**2)/2)
    if light:current*= (1-.48*shadow+.55*caustic)[...,None]
    current=np.uint8(np.clip(current,0,255))
    glass=np.zeros((260,360),'uint8');cv2.ellipse(glass,(178,130),(30,70),0,0,360,1,-1)
    warped=cv2.remap(registered,(xx+7*np.sin(yy/15)).astype('f'),(yy+4*np.sin(xx/13)).astype('f'),cv2.INTER_LINEAR)
    current[glass>0]=np.uint8(.65*warped[glass>0]+.35*235)
    base=(glass>0)&(yy>181);current[base]=245
    roi=np.zeros(glass.shape,'uint8');roi[40:230,80:290]=255
    negative=(glass==0)&(roi>0)
    return current,empty,roi,dict(glass=glass>0,base=base,shadow=(shadow>.35)&negative,
        caustic=(caustic>.35)&negative,bar=(xx>=274)&(xx<=278)&negative)
