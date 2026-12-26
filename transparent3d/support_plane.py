"""Metric support-plane observations from opaque background, excluding glass."""
import cv2
import numpy as np
from transparent3d.calibration import unproject


def fit_plane(points, expected_normal, threshold=.004, seed=17):
    points=np.asarray(points,float);expected=None if expected_normal is None else np.asarray(expected_normal,float)
    if expected is not None:expected=expected/np.linalg.norm(expected)
    if len(points)<300:raise ValueError('Thiếu depth nền đục để xác định mặt bàn.')
    rng=np.random.default_rng(seed)
    sample=points[rng.choice(len(points),min(5000,len(points)),replace=False)]
    best=np.zeros(len(sample),bool)
    for _ in range(250):
        a,b,c=sample[rng.choice(len(sample),3,replace=False)]
        n=np.cross(b-a,c-a);length=np.linalg.norm(n)
        if length<1e-6:continue
        n/=length
        if expected is not None and abs(n@expected)<np.cos(np.radians(20)):continue
        inside=np.abs((sample-a)@n)<threshold
        if inside.sum()>best.sum():best=inside
    if best.mean()<.45 or best.sum()<300:raise ValueError('Nền không có mặt bàn phẳng đủ lớn, gần hướng khởi tạo.')
    for _ in range(3):
        selected=sample[best];center=selected.mean(0)
        _,s,vt=np.linalg.svd(selected-center,full_matrices=False);n=vt[-1]
        if s[1]/np.sqrt(len(selected))<.04:raise ValueError('Depth mặt bàn thiếu phân bố không gian.')
        if (expected is not None and n@expected<0) or (expected is None and n@center>0):n=-n
        d=-n@center;best=np.abs(sample@n+d)<threshold
    rms=float(np.sqrt(np.mean((sample[best]@n+d)**2)))
    if not .05<d<2 or rms>.003:raise ValueError('Mặt bàn không phù hợp chiều cao/độ phẳng của phiên quét.')
    return {'normal_camera':n.tolist(),'camera_height_m':float(d),
            'rms_mm':rms*1000,'inlier_fraction':float(best.mean()),'inlier_points':int(best.sum())}


def depth_support_plane(depth, object_mask, K, D, depth_scale, pose,
                        support_radius_m=None, distortion_model='brown_conrady'):
    h,w=depth.shape;yy,xx=np.mgrid[0:h:4,0:w:4]
    z=depth[yy,xx].astype(float)*depth_scale
    excluded=cv2.dilate(np.uint8(object_mask>0),np.ones((31,31),np.uint8))>0
    valid=(z>.15)&(z<1.5)&~excluded[yy,xx]
    if np.count_nonzero(valid)<300:raise ValueError('Thiếu depth nền đục để xác định mặt bàn.')
    points=unproject(np.column_stack((xx[valid],yy[valid])),z[valid],K,D,distortion_model)
    normal=pose[:3,2]
    if support_radius_m is not None:
        radius=float(support_radius_m)
        if not np.isfinite(radius) or radius<=0:raise ValueError('Invalid support search radius')
        world=(points-pose[:3,3])@pose[:3,:3]
        distance=np.linalg.norm(world[:,:2],axis=1)
        # The support is local to the chosen EMPTY-table origin. A broad global
        # z slab includes the vertical sides of raised stands at grazing views.
        # This spatial prior selects measured points; it does not set the plane.
        keep=(distance>radius*1.25)&(distance<max(.22,radius*3))&(abs(world[:,2])<.03)
        local=points[keep];reserved=np.arange(len(local))%5==0
        observation=fit_plane(local[~reserved],normal)
        test=local[reserved]
        if len(test)<60:raise ValueError('Thiếu pixel depth mặt đỡ giữ lại để kiểm chứng')
        residual=np.abs(test@np.asarray(observation['normal_camera'])+observation['camera_height_m'])
        fraction=float(np.mean(residual<.004));median=float(np.median(residual)*1000)
        if fraction<.75 or median>3.:
            raise ValueError('Mặt đỡ cục bộ không qua kiểm tra pixel giữ lại')
        observation.update(method='opaque_support_local_RANSAC_reserved_pixels',
            support_region='annulus_around_empty_table_origin',inner_radius_m=radius*1.25,
            outer_radius_m=max(.22,radius*3),height_prior_half_width_m=.03,
            reserved_points=len(test),reserved_inlier_fraction=fraction,
            reserved_median_mm=median,object_labels_used=False,distortion_model=distortion_model)
        return observation
    # Broad prior removes walls/furniture, while retaining up to 12 cm drift.
    floor=np.abs((points-pose[:3,3])@normal)<.12
    observation=fit_plane(points[floor],normal)
    observation['method']='opaque_support_depth_RANSAC_SVD'
    return observation
