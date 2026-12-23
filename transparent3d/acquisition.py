"""Frame selection while the operator moves a camera around a static workspace."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def frame_quality(image,roi=None,sharpness_region=None):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    # uint8 4-neighbour Laplacian is integer-valued in [-1020,1020].
    # int16 avoids an 8-byte raster while NumPy variance still uses float64.
    laplacian=cv2.Laplacian(gray,cv2.CV_16S if gray.dtype==np.uint8 else cv2.CV_64F)
    result={'global_laplacian_variance':float(laplacian.var()),'mean_luminance':float(gray.mean()),
        'saturated_fraction':float((gray>=250).mean()),'underexposed_fraction':float((gray<=5).mean())}
    if roi is not None:result['workspace_visible']=bool(np.count_nonzero(roi)>100)
    if roi is not None and np.count_nonzero(roi)>100:
        yy,xx=np.nonzero(roi)
        result.update(roi_laplacian_variance=float(laplacian[roi>0].var()),
            projected_workspace_span_px=[int(np.ptp(xx)+1),int(np.ptp(yy)+1)],
            projected_workspace_touches_image=bool(any(np.any(e) for e in [roi[0],roi[-1],roi[:,0],roi[:,-1]])))
    if sharpness_region is not None:
        region=np.asarray(sharpness_region,bool)
        if region.shape!=gray.shape:raise ValueError('Sharpness region raster mismatch')
        result['capture_sharpness']=float(laplacian[region].var()) if region.any() else 0.
        result['sharpness_region_pixels']=int(region.sum())
    return result


class CapturePolicy:
    def __init__(self,options=None):
        self.options=options or {};self.last=None;self.stable=0;self.saved_time=-1e9
        self.stable_since=None

    def reset(self):self.last=None;self.stable=0;self.saved_time=-1e9;self.stable_since=None

    def consider(self,image,pose,timestamp,saved_poses,height,roi=None,quality=None,coverage=None):
        if pose is None:self.last=None;self.stable=0;self.stable_since=None;return False,'Mất pose'
        C=-pose[:3,:3].T@pose[:3,3]
        speed=angular=0.
        if self.last is not None:
            old,time=self.last;dt=max(timestamp-time,1e-3)
            previous=-old[:3,:3].T@old[:3,3]
            speed=np.linalg.norm(C-previous)/dt
            angular=np.degrees(Rotation.from_matrix(pose[:3,:3]@old[:3,:3].T).magnitude())/dt
        self.last=(pose.copy(),timestamp)
        if speed>self.options.get('max_speed_m_s',.2) or angular>self.options.get('max_angular_speed_deg_s',20):
            self.stable=0;self.stable_since=None;return False,'Di chuyển chậm hoặc dừng nhẹ để ảnh rõ'
        self.stable+=1
        if self.stable_since is None:self.stable_since=timestamp
        if timestamp-self.stable_since<self.options.get('stationary_dwell_s',0):return False,f"Giữ chuyển động ổn định {self.options.get('stationary_dwell_s',0):.2f} giây để ảnh rõ"
        if self.stable<2 or timestamp-self.saved_time<self.options.get('interval_s',.7):return False,'Đang chờ ảnh ổn định'
        quality=frame_quality(image,roi) if quality is None else quality
        if roi is not None and not quality.get('workspace_visible'):return False,'Quay camera về vật; ROI nằm ngoài ảnh'
        if quality.get('projected_workspace_touches_image') and self.options.get('reject_clipped_workspace',False):
            return False,'ROI chạm mép ảnh; lùi camera hoặc chỉnh hướng để thấy trọn vật'
        if quality.get('capture_sharpness',quality.get('roi_laplacian_variance',quality['global_laplacian_variance']))<self.options.get('min_sharpness',20):return False,'Vùng vật đang mờ'
        if self.options.get('prefer_coverage_cells',False) and saved_poses:
            from transparent3d.quality import capture_plan
            before=coverage.plan() if coverage is not None else capture_plan(saved_poses,height,self.options)
            if before['complete']:return False,'Đã đủ ô góc; dùng Thêm góc khi muốn kiểm tra khép vòng'
            if coverage is not None:
                cell,_,el=coverage.locate(pose)
                if cell is None:return False,f'Góc cao {el:.0f}° nằm ngoài các vòng thu; đổi độ cao camera'
                improves=before['counts'][cell[0]][cell[1]]==0
            else:
                after=capture_plan(saved_poses+[pose],height,self.options);improves=after['covered_cells']>before['covered_cells']
            if not improves:
                target=before['suggested_next_view']
                return False,f"Ô này đã lưu; thêm vòng {target['elevation_deg']:.0f}°, phương vị {target['world_azimuth_deg']:.0f}°"
        origin=np.array([0.,0.,height*.5]);direction=C-origin
        if np.linalg.norm(direction)<1e-6:return False,'Camera ở trong tâm thể tích quét'
        direction/=np.linalg.norm(direction)
        for previous in saved_poses:
            P=-previous[:3,:3].T@previous[:3,3];d=P-origin
            if np.linalg.norm(d)<1e-6:continue
            d/=np.linalg.norm(d)
            if direction@d>np.cos(np.radians(self.options.get('min_angle_deg',8))):return False,'Cần thêm góc hoặc đổi độ cao'
        return True,'Góc mới, ảnh ổn định'

    def saved(self,timestamp):
        self.saved_time=timestamp
        if self.options.get('reset_stability_after_save',True):self.stable=0;self.stable_since=None
