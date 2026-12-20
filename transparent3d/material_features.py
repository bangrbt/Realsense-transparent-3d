"""Measured-depth reprojection cues for separating opaque clutter from glass.

Depth only predicts correspondence/visibility; it never becomes glass geometry.
This schema is opt-in checkpoint metadata. Legacy plane cues stay unchanged.
"""
import cv2
import numpy as np
from transparent3d.geometric_features import local_rgb_gradient,depth_anomaly,homography_residual,ncc_residual
from transparent3d.geometry import validate_pose

SCHEMA='rgbd_reprojection_v1'


def _small_view(image,depth,K,max_size):
    h,w=image.shape[:2];ratio=min(1.,max_size/max(h,w));size=(round(w*ratio),round(h*ratio))
    small=cv2.resize(image,size,interpolation=cv2.INTER_AREA)
    z=None if depth is None else cv2.resize(depth,size,interpolation=cv2.INTER_NEAREST)
    local=np.asarray(K,float).copy();sx,sy=size[0]/w,size[1]/h
    local[0]*=sx;local[1]*=sy;local[0,2]+=.5*sx-.5;local[1,2]+=.5*sy-.5
    return small,z,local


def rgbd_residual(image,depth,K,pose,neighbors,distortion=None):
    """Compare RGB after reprojecting measured 3D points into other cameras.

    Ignore points hidden by nearer measured surfaces. A missing donor depth is
    unknown, not a free-space or foreground label. Local NCC tolerates exposure.
    """
    h,w=image.shape[:2];D=np.asarray(distortion if distortion is not None else np.zeros(5),float)
    mx,my=cv2.initUndistortRectifyMap(K,D,None,K,(w,h),cv2.CV_32FC1)
    rect=cv2.remap(image,mx,my,cv2.INTER_LINEAR)
    z=cv2.remap(depth.astype(np.float32),mx,my,cv2.INTER_NEAREST)
    yy,xx=np.indices((h,w),np.float32);rays=np.stack(((xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones((h,w))),-1)
    points=rays*z[...,None];measured=np.isfinite(z)&(z>.05)&(z<3.)
    results=[];weights=[];origin=-pose[:3,:3].T@pose[:3,3]
    for other in neighbors[:4]:
        P=validate_pose(other['pose']);baseline=np.linalg.norm(-P[:3,:3].T@P[:3,3]-origin)
        if not .01<=baseline<=.35:continue
        Kj=np.asarray(other.get('K',K),float);color=other['image'];hj,wj=color.shape[:2]
        jx,jy=cv2.initUndistortRectifyMap(Kj,D,None,Kj,(wj,hj),cv2.CV_32FC1)
        donor=cv2.remap(color,jx,jy,cv2.INTER_LINEAR)
        relative=P@np.linalg.inv(pose);target=points@relative[:3,:3].T+relative[:3,3]
        safe=np.maximum(target[:,:,2],.001)
        u=(target[:,:,0]/safe*Kj[0,0]+Kj[0,2]).astype(np.float32)
        v=(target[:,:,1]/safe*Kj[1,1]+Kj[1,2]).astype(np.float32)
        visible=measured&(target[:,:,2]>.02)&(u>=2)&(v>=2)&(u<wj-2)&(v<hj-2)
        confidence=np.ones((h,w),np.float32)*.35
        if other.get('depth_m') is not None:
            donor_z=cv2.remap(np.float32(other['depth_m']),jx,jy,cv2.INTER_NEAREST)
            observed=cv2.remap(donor_z,u,v,cv2.INTER_NEAREST)
            known=np.isfinite(observed)&(observed>.05)&(observed<3.)
            tolerance=np.maximum(.01,.025*safe)
            visible&=~known|(observed>=target[:,:,2]-tolerance)
            consistent=known&(abs(observed-target[:,:,2])<=tolerance)
            confidence=np.where(consistent,1.,np.where(known,.5,.35)).astype(np.float32)
        visible=cv2.erode(visible.astype(np.uint8),np.ones((3,3),np.uint8))>0
        warped=cv2.remap(donor,u,v,cv2.INTER_LINEAR)
        residual,texture=ncc_residual(rect,warped)
        results.append(np.where(visible,residual,np.nan));weights.append(texture*confidence*visible*float(other.get('pose_confidence',1.)))
    if not results:return np.zeros((h,w),np.float32),np.zeros((h,w),np.float32)
    values=np.stack(results);count=np.isfinite(values).sum(0)
    ordered=np.sort(np.where(np.isfinite(values),values,np.inf),axis=0)
    lo=np.take_along_axis(ordered,np.maximum((count-1)//2,0)[None],0)[0]
    hi=np.take_along_axis(ordered,np.maximum(count//2,0)[None],0)[0]
    median=np.where(count>0,(lo+hi)*.5,0).astype(np.float32)
    confidence=np.mean(weights,axis=0)*np.minimum(count/2.,1.)
    raw_uv=cv2.undistortPoints(np.stack((xx,yy),-1).reshape(-1,1,2),K,D,P=K).reshape(h,w,2)
    remap=lambda a:cv2.remap(np.float32(a),raw_uv[:,:,0],raw_uv[:,:,1],cv2.INTER_LINEAR)
    return remap(median),remap(confidence)


def material_feature_maps(image,depth_m,K,pose,neighbors=(),distortion=None,plane_available=True,max_size=640):
    small,z,local=_small_view(image,depth_m,K,max_size);h,w=image.shape[:2]
    rgb,gradient=local_rgb_gradient(small)
    if z is None:
        residual=np.zeros(small.shape[:2],np.float32);confidence=residual.copy();holes=residual.copy();difference=residual.copy()
    else:
        views=[]
        for other in neighbors:
            color,depth,intr=_small_view(other['image'],other.get('depth_m'),other.get('K',K),max_size)
            views.append(dict(other,image=color,depth_m=depth,K=intr))
        holes=(~np.isfinite(z)|(z<=0)).astype(np.float32)
        residual,confidence=rgbd_residual(small,z,local,pose,views,distortion)
        difference=np.zeros_like(z,dtype=np.float32)
        if plane_available:
            difference=depth_anomaly(z,local,pose,distortion)['signed_plane_diff']
            fallback,fc=homography_residual(small,local,pose,views,distortion)
            residual=np.where(holes>0,fallback,residual);confidence=np.where(holes>0,fc,confidence)
    stack=np.concatenate((rgb,gradient[...,None],(residual*confidence)[...,None],holes[...,None],difference[...,None]),-1)
    features=np.stack([cv2.resize(c,(w,h),interpolation=cv2.INTER_LINEAR) for c in stack.transpose(2,0,1)]).astype(np.float32)
    if depth_m is not None:features[5]=np.float32(~np.isfinite(depth_m)|(depth_m<=0))
    maps=dict(gradient=cv2.resize(gradient,(w,h)),homography_residual=cv2.resize(residual,(w,h)),
              rgbd_residual=cv2.resize(residual,(w,h)),confidence=cv2.resize(confidence,(w,h)),
              hole_flag=features[5],signed_plane_diff=features[6])
    if not np.isfinite(features).all():raise ValueError('Đặc trưng reprojection chứa NaN/Inf.')
    return features,maps
