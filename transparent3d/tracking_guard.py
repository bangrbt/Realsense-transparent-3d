"""Independent RGB-D checks for live background poses, never glass supervision.

PnP's image residual alone does not certify a metric pose. Compare its background
landmarks with this frame's depth, and test the fixed support plane established
on the empty table. These are rejection tests, not pose smoothing or GT fitting.
"""
import cv2
import numpy as np
from transparent3d.calibration import unproject
from transparent3d.geometry import validate_pose,workspace_roi
from transparent3d.geotrans_geometry import camera_pixels


class PoseVerificationError(ValueError):
    def __init__(self,message,metrics=None):
        super().__init__(message);self.metrics=dict(metrics or {})


class BackgroundMetricGuard:
    def __init__(self,K,distortion,depth_scale,radius,height,options=None,
                 distortion_model='brown_conrady'):
        self.K=np.asarray(K,float);self.distortion=np.asarray(distortion,float)
        self.depth_scale=float(depth_scale);self.radius=radius;self.height=height
        self.options=dict(options or {});self.support=None
        self.distortion_model=distortion_model

    def unproject(self,pixels,z):
        return unproject(pixels,z,self.K,self.distortion,self.distortion_model)

    def project(self,world,pose):
        return camera_pixels(world@pose[:3,:3].T+pose[:3,3],self.K,self.distortion,self.distortion_model)

    def sample(self,depth,pixels):
        if depth is None or np.asarray(depth).ndim!=2:raise ValueError('Thiếu depth nền để kiểm chứng pose')
        pixels=np.asarray(pixels,float).reshape(-1,2);h,w=depth.shape
        valid=np.isfinite(pixels).all(1)&(pixels[:,0]>=0)&(pixels[:,0]<w)&(pixels[:,1]>=0)&(pixels[:,1]<h)
        xy=np.zeros(pixels.shape,int)
        xy[valid]=np.rint(pixels[valid]).astype(int)
        valid&=(xy[:,0]>=1)&(xy[:,0]<w-1)&(xy[:,1]>=1)&(xy[:,1]<h-1)
        ids=np.flatnonzero(valid);z=np.zeros(len(pixels),float)
        if len(ids):
            offsets=np.array([(x,y) for y in (-1,0,1) for x in (-1,0,1)])
            patch=xy[ids,None,:]+offsets
            values=np.asarray(depth)[patch[:,:,1],patch[:,:,0]].astype(float)*self.depth_scale
            stable=np.isfinite(values).all(1)&(values.min(1)>.15)&(values.max(1)<2.)&(np.ptp(values,axis=1)<.012)
            valid[ids[~stable]]=False;z[ids]=np.median(values,axis=1)
        return z,valid

    def excluded(self,shape,pose):
        mask=workspace_roi(shape,pose,self.K,self.radius*1.25,self.height*1.1)
        return cv2.dilate(mask,np.ones((17,17),'uint8'))

    def initialise(self,depth,pose):
        """Fix actual support samples once; never regenerate them from drifted poses."""
        pose=validate_pose(pose);h,w=depth.shape;step=max(4,min(h,w)//48)
        yy,xx=np.mgrid[1:h-1:step,1:w-1:step];pixels=np.column_stack((xx.ravel(),yy.ravel()))
        z,valid=self.sample(depth,pixels)
        valid&=self.excluded(depth.shape,pose)[pixels[:,1],pixels[:,0]]==0
        if valid.sum()<16:raise ValueError('Thiếu depth mặt bàn ngoài ROI để khởi tạo kiểm chứng pose')
        camera=self.unproject(pixels[valid],z[valid])
        world=(camera-pose[:3,3])@pose[:3,:3]
        radius=np.linalg.norm(world[:,:2],axis=1)
        keep=(abs(world[:,2])<.006)&(radius>self.radius*1.25)&(radius<max(.22,self.radius*3))
        points=world[keep]
        if len(points)<16:
            raise ValueError('Thiếu vùng mặt đỡ phẳng ngoài ROI để kiểm chứng tracking; chọn tâm khi thấy rõ mặt bàn quanh vật')
        # Uniform raster samples, bounded independently of sensor resolution.
        ids=np.linspace(0,len(points)-1,min(256,len(points))).astype(int)
        self.support=points[ids].copy()

    def verify(self,pose,world,pixels,depth):
        pose=validate_pose(pose);world=np.asarray(world,float);pixels=np.asarray(pixels,float)
        z,valid=self.sample(depth,pixels)
        if valid.sum()<16 or valid.mean()<.4:
            raise ValueError('Thiếu depth nền ổn định tại các điểm bám; chưa xác nhận pose')
        observed=self.unproject(pixels[valid],z[valid])
        predicted=world[valid]@pose[:3,:3].T+pose[:3,3]
        error=np.linalg.norm(observed-predicted,axis=1)
        # Conservative sensor allowance growing with range; not an accuracy claim.
        tolerance=self.options.get('depth_base_tolerance_m',.010)+self.options.get('depth_range_tolerance',.005)*z[valid]**2
        fraction=float(np.mean(error<=tolerance))
        report=dict(metric_depth_consistency_ok=fraction>=.6,metric_depth_pairs=int(valid.sum()),
            metric_depth_inlier_fraction=fraction,metric_depth_median_mm=float(np.median(error)*1000))
        if fraction<.6:
            raise PoseVerificationError(f'Pose lệch depth nền: chỉ {fraction:.0%} điểm khớp; dừng lưu và quay về góc đã bám',report)
        report.update(self.verify_support(pose,depth))
        return report

    def refine(self,pose,world,pixels,depth):
        """Bounded recovery of a rejected PnP pose using the SAME background pairs.

        Robust rigid alignment, unit scale, no ICP, new points or glass samples.
        The result must still pass native-pixel reprojection and fixed-plane checks.
        """
        pose=validate_pose(pose);world=np.asarray(world,float);pixels=np.asarray(pixels,float)
        z,valid=self.sample(depth,pixels)
        if valid.sum()<24:raise ValueError('Too few stable background pairs for metric refinement')
        source=np.asarray(world,float)[valid]
        target=self.unproject(pixels[valid],z[valid]);weights=np.ones(len(source))
        for _ in range(5):
            weights/=weights.sum();a=weights@source;b=weights@target
            covariance=((source-a)*weights[:,None]).T@(target-b)
            u,s,vt=np.linalg.svd(covariance)
            if s[1]<1e-8:raise ValueError('Background geometry is degenerate')
            correction=np.eye(3);correction[2,2]=np.linalg.det(vt.T@u.T)
            rotation=vt.T@correction@u.T;translation=b-rotation@a
            error=np.linalg.norm(source@rotation.T+translation-target,axis=1)
            allowance=.010+.005*z[valid]**2
            weights=np.minimum(1.,allowance/np.maximum(error,1e-9))
        refined=np.eye(4);refined[:3,:3]=rotation;refined[:3,3]=translation
        previous_center=-pose[:3,:3].T@pose[:3,3];center=-rotation.T@translation
        distance=float(np.linalg.norm(center-previous_center))
        angle=float(np.degrees(np.linalg.norm(cv2.Rodrigues(rotation@pose[:3,:3].T)[0])))
        if distance>.03 or angle>3.:raise ValueError('Metric correction exceeds its safe bound')
        uv=self.project(world,refined)
        rms=float(np.sqrt(np.mean(np.sum((uv-pixels)**2,axis=1))))
        if rms>2.:raise ValueError('Metric correction fails native image reprojection')
        report=self.verify(refined,world,pixels,depth)
        report.update(metric_pose_refined=True,metric_pose_correction_mm=distance*1000,
            metric_pose_correction_deg=angle,reprojection_rms_px=rms)
        return refined,report

    def verify_support(self,pose,depth):
        """Also usable in a read-only audit of cached estimated poses."""
        pose=validate_pose(pose)
        if self.support is None:raise ValueError('Chưa có mặt đỡ tham chiếu để kiểm chứng pose')
        uv=self.project(self.support,pose)
        camera_support=self.support@pose[:3,:3].T+pose[:3,3]
        zsupport,visible=self.sample(depth,uv);visible&=camera_support[:,2]>.15
        ids=np.flatnonzero(visible)
        if len(ids):
            xy=np.rint(uv[ids]).astype(int);mask=self.excluded(depth.shape,pose)
            visible[ids[mask[xy[:,1],xy[:,0]]>0]]=False
        if visible.sum()<12:raise ValueError('Không thấy đủ mặt đỡ ngoài ROI; chưa xác nhận pose')
        measured=self.unproject(uv[visible],zsupport[visible])
        measured_world=(measured-pose[:3,3])@pose[:3,:3]
        plane_error=abs(measured_world[:,2])
        plane_tolerance=self.options.get('plane_base_tolerance_m',.008)+.005*zsupport[visible]**2
        plane_fraction=float(np.mean(plane_error<=plane_tolerance))
        report=dict(support_plane_consistency_ok=plane_fraction>=.6,support_plane_pairs=int(visible.sum()),
            support_plane_inlier_fraction=plane_fraction,support_plane_median_mm=float(np.median(plane_error)*1000))
        if plane_fraction<.6:
            raise PoseVerificationError(f'Pose trôi khỏi mặt đỡ ban đầu: chỉ {plane_fraction:.0%} điểm khớp; quay về góc đã bám',report)
        return report
