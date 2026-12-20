"""Explainable segmentation cues; depth anomalies are NEVER surface targets.

All poses map world -> camera in meters. Homographies operate in rectified
coordinates. Returned maps use the original RGB pixel coordinates, like masks.
"""
import cv2
import numpy as np
from transparent3d.geometry import validate_pose

FEATURE_NAMES = ('red_local', 'green_local', 'blue_local', 'gradient',
                 'homography_residual', 'depth_hole', 'signed_plane_diff')


def camera_plane(pose):
    pose=validate_pose(pose);normal=pose[:3,2]
    return normal, float(-normal@pose[:3,3])


def plane_homography(Ki, Kj, pose_i, pose_j):
    n,d=camera_plane(pose_i)
    if abs(d)<.01: raise ValueError('Camera quá sát mặt phẳng để tính homography.')
    relative=validate_pose(pose_j)@np.linalg.inv(validate_pose(pose_i))
    H=np.asarray(Kj)@(relative[:3,:3]-np.outer(relative[:3,3],n)/d)@np.linalg.inv(Ki)
    if not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:
        raise ValueError('Homography mặt bàn suy biến.')
    return H


def depth_anomaly(depth_m, K, pose, distortion=None):
    z=np.asarray(depth_m,np.float32);h,w=z.shape
    yy,xx=np.indices((h,w),dtype=np.float32)
    pixels=np.stack((xx,yy),-1).reshape(-1,1,2)
    rays=cv2.undistortPoints(pixels,np.asarray(K,float),np.asarray(distortion if distortion is not None else np.zeros(5))).reshape(h,w,2)
    n,d=camera_plane(pose)
    denom=rays[:,:,0]*n[0]+rays[:,:,1]*n[1]+n[2]
    safe=np.abs(denom)>1e-6
    expected=np.divide(-d,denom,out=np.zeros_like(denom),where=safe)
    valid=safe&(expected>0)&np.isfinite(expected)&(abs(d)>=.01)
    holes=~np.isfinite(z)|(z<=0)
    difference=np.where(valid&~holes,np.clip(z-expected,-.3,.3),0).astype(np.float32)
    return {'hole_flag':holes.astype(np.float32),'signed_plane_diff':difference,
            'plane_valid':valid.astype(np.float32),'plane_depth_m':np.where(valid,expected,0).astype(np.float32)}


def local_rgb_gradient(bgr):
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB).astype(np.float32)/255
    mean=cv2.GaussianBlur(rgb,(0,0),5)
    variance=np.maximum(cv2.GaussianBlur(rgb*rgb,(0,0),5)-mean*mean,0)
    normalized=np.clip((rgb-mean)/np.sqrt(variance+.0025),-3,3)/6+.5
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    dx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)/8
    dy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)/8
    return normalized, np.clip(np.hypot(dx,dy)*4,0,1)


def ncc_residual(first,second,window=9):
    a=cv2.cvtColor(first,cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    b=cv2.cvtColor(second,cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    box=lambda v:cv2.boxFilter(v,-1,(window,window),normalize=True)
    ma,mb=box(a),box(b)
    va=np.maximum(box(a*a)-ma*ma,0);vb=np.maximum(box(b*b)-mb*mb,0)
    correlation=(box(a*b)-ma*mb)/np.sqrt(va*vb+1e-9)
    confidence=np.clip(np.minimum(va,vb)/.002,0,1)
    return np.clip((1-correlation)/2,0,1),confidence


def homography_residual(image, K, pose, neighbors, distortion=None, max_neighbors=4):
    """Neighbors: dicts with image, pose, optional K and pose_confidence.

    Require useful translated baselines, not frame-number adjacency. Confidence
    is lowered with fewer than three observations or little local texture.
    """
    D=np.asarray(distortion if distortion is not None else np.zeros(5),float)
    h,w=image.shape[:2];rectified=cv2.undistort(image,K,D)
    center=-pose[:3,:3].T@pose[:3,3];candidates=[]
    for view in neighbors:
        other=validate_pose(view['pose']);distance=float(np.linalg.norm(-other[:3,:3].T@other[:3,3]-center))
        if .01<=distance<=.35:candidates.append((distance,view))
    results=[];confidences=[]
    expected=depth_anomaly(np.zeros((h,w),np.float32),K,pose)
    yy,xx=np.indices((h,w));rays=np.stack(((xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones((h,w))),-1)
    for _,view in sorted(candidates,key=lambda p:p[0])[:max_neighbors]:
        try:H=plane_homography(K,view.get('K',K),pose,view['pose'])
        except ValueError:continue
        otherK=view.get('K',K)
        source=cv2.undistort(view['image'],otherK,D)
        warped=cv2.warpPerspective(source,H,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        known=cv2.warpPerspective(np.ones(source.shape[:2],np.uint8),H,(w,h),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
        relative=view['pose']@np.linalg.inv(pose)
        points=rays*expected['plane_depth_m'][...,None]
        target_z=(points@relative[:3,:3].T+relative[:3,3])[...,2]
        known&=(expected['plane_valid']>0)&(target_z>.01)
        known=cv2.erode(known.astype(np.uint8),np.ones((9,9),np.uint8))>0
        residual,confidence=ncc_residual(rectified,warped)
        results.append(np.where(known,residual,np.nan))
        confidences.append(confidence*known*float(view.get('pose_confidence',1)))
    if not results:
        return np.zeros((h,w),np.float32),np.zeros((h,w),np.float32)
    values=np.stack(results);count=np.isfinite(values).sum(0)
    # Masked median without all-NaN warnings; unavailable pixels remain unknown.
    ordered=np.sort(np.where(np.isfinite(values),values,np.inf),axis=0)
    lower=np.take_along_axis(ordered,np.maximum((count-1)//2,0)[None],axis=0)[0]
    upper=np.take_along_axis(ordered,np.maximum(count//2,0)[None],axis=0)[0]
    residual=np.where(count>0,(lower+upper)/2,0).astype(np.float32)
    confidence=np.mean(confidences,axis=0)*np.minimum(count/3,1)
    # Raw RGB pixels -> rectified image coordinates for sampling rectified maps.
    pixels=np.stack((xx,yy),-1).astype(np.float32).reshape(-1,1,2)
    uv=cv2.undistortPoints(pixels,K,D,P=K).reshape(h,w,2)
    remap=lambda v:cv2.remap(v.astype(np.float32),uv[:,:,0],uv[:,:,1],cv2.INTER_LINEAR)
    return remap(residual),remap(confidence)


def feature_maps(image,depth_m,K,pose,neighbors=(),distortion=None):
    rgb,gradient=local_rgb_gradient(image)
    anomaly=depth_anomaly(depth_m,K,pose,distortion)
    residual,confidence=homography_residual(image,K,pose,neighbors,distortion)
    features=np.concatenate((rgb,gradient[...,None],(residual*confidence)[...,None],
                             anomaly['hole_flag'][...,None],anomaly['signed_plane_diff'][...,None]),-1)
    return features.transpose(2,0,1).astype(np.float32),dict(anomaly,gradient=gradient,
        homography_residual=residual,confidence=confidence)
