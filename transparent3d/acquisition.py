"""Frame selection while the operator moves a camera around a static workspace."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


class CapturePolicy:
    def __init__(self,options=None):
        self.options=options or {};self.last=None;self.stable=0;self.saved_time=-1e9

    def reset(self):self.last=None;self.stable=0;self.saved_time=-1e9

    def consider(self,image,pose,timestamp,saved_poses,height):
        if pose is None:self.last=None;self.stable=0;return False,'Mất pose'
        C=-pose[:3,:3].T@pose[:3,3]
        speed=angular=0.
        if self.last is not None:
            old,time=self.last;dt=max(timestamp-time,1e-3)
            previous=-old[:3,:3].T@old[:3,3]
            speed=np.linalg.norm(C-previous)/dt
            angular=np.degrees(Rotation.from_matrix(pose[:3,:3]@old[:3,:3].T).magnitude())/dt
        self.last=(pose.copy(),timestamp)
        if speed>self.options.get('max_speed_m_s',.2) or angular>self.options.get('max_angular_speed_deg_s',20):
            self.stable=0;return False,'Di chuyển chậm hoặc dừng nhẹ để ảnh rõ'
        self.stable+=1
        if self.stable<2 or timestamp-self.saved_time<self.options.get('interval_s',.7):return False,'Đang chờ ảnh ổn định'
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        if cv2.Laplacian(gray,cv2.CV_64F).var()<self.options.get('min_sharpness',20):return False,'Ảnh đang mờ'
        origin=np.array([0.,0.,height*.5]);direction=C-origin
        if np.linalg.norm(direction)<1e-6:return False,'Camera ở trong tâm thể tích quét'
        direction/=np.linalg.norm(direction)
        for previous in saved_poses:
            P=-previous[:3,:3].T@previous[:3,3];d=P-origin
            if np.linalg.norm(d)<1e-6:continue
            d/=np.linalg.norm(d)
            if direction@d>np.cos(np.radians(self.options.get('min_angle_deg',8))):return False,'Cần thêm góc hoặc đổi độ cao'
        return True,'Góc mới, ảnh ổn định'

    def saved(self,timestamp):self.saved_time=timestamp;self.stable=0
