"""Frame selection while the operator moves a camera around a static workspace."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def frame_quality(image,roi=None):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);laplacian=cv2.Laplacian(gray,cv2.CV_64F)
    result={'global_laplacian_variance':float(laplacian.var())}
    if roi is not None:result['workspace_visible']=bool(np.count_nonzero(roi)>100)
    if roi is not None and np.count_nonzero(roi)>100:
        yy,xx=np.nonzero(roi)
        result.update(roi_laplacian_variance=float(laplacian[roi>0].var()),
            projected_workspace_span_px=[int(np.ptp(xx)+1),int(np.ptp(yy)+1)],
            projected_workspace_touches_image=bool(any(np.any(e) for e in [roi[0],roi[-1],roi[:,0],roi[:,-1]])))
    return result


class CapturePolicy:
    def __init__(self,options=None):
        self.options=options or {};self.last=None;self.stable=0;self.saved_time=-1e9
        self.stable_since=None

    def reset(self):self.last=None;self.stable=0;self.saved_time=-1e9;self.stable_since=None

    def consider(self,image,pose,timestamp,saved_poses,height,roi=None):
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
        if timestamp-self.stable_since<self.options.get('stationary_dwell_s',0):return False,'Dừng camera khoảng 0,3 giây để ảnh rõ'
        if self.stable<2 or timestamp-self.saved_time<self.options.get('interval_s',.7):return False,'Đang chờ ảnh ổn định'
        quality=frame_quality(image,roi)
        if roi is not None and not quality.get('workspace_visible'):return False,'Quay camera về vật; ROI nằm ngoài ảnh'
        if quality.get('projected_workspace_touches_image') and self.options.get('reject_clipped_workspace',False):
            return False,'ROI chạm mép ảnh; lùi camera hoặc chỉnh hướng để thấy trọn vật'
        if quality.get('roi_laplacian_variance',quality['global_laplacian_variance'])<self.options.get('min_sharpness',20):return False,'Vùng vật đang mờ'
        if self.options.get('prefer_coverage_cells',False) and saved_poses:
            from transparent3d.quality import capture_plan
            before=capture_plan(saved_poses,height,self.options);after=capture_plan(saved_poses+[pose],height,self.options)
            if before['complete']:return False,'Đã phủ 72 ô góc; quay lại góc đầu kiểm tra khép vòng, rồi tái tạo'
            if after['covered_cells']<=before['covered_cells']:
                target=before['suggested_next_view']
                return False,f"Góc này chưa bổ sung ô kế hoạch; thêm vòng {target['elevation_deg']:.0f}°, phương vị tương đối {target['relative_azimuth_deg']:.0f}°"
        origin=np.array([0.,0.,height*.5]);direction=C-origin
        if np.linalg.norm(direction)<1e-6:return False,'Camera ở trong tâm thể tích quét'
        direction/=np.linalg.norm(direction)
        for previous in saved_poses:
            P=-previous[:3,:3].T@previous[:3,3];d=P-origin
            if np.linalg.norm(d)<1e-6:continue
            d/=np.linalg.norm(d)
            if direction@d>np.cos(np.radians(self.options.get('min_angle_deg',8))):return False,'Cần thêm góc hoặc đổi độ cao'
        return True,'Góc mới, ảnh ổn định'

    def saved(self,timestamp):self.saved_time=timestamp;self.stable=0;self.stable_since=None
