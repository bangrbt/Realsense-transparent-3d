"""Bounded, sensor-derived scan preview. No reconstruction, inferred pose or GT.

Stored pose: T_cam_from_world. Row-vector inverse is (P_camera-t) @ R.
Depth is aligned-to-color Z16; native depth must not be projected with RGB K.
"""
from collections import deque
from functools import lru_cache
from pathlib import Path
import time
import cv2
import numpy as np
from transparent3d.calibration import unproject
from transparent3d.scene import intrinsics_matrix,read_json
from transparent3d.geometry import validate_pose,workspace_roi
from transparent3d.quality import capture_plan
from transparent3d.acquisition import frame_quality
from transparent3d.capture_metadata import validate_record


PILOT_PLAN=dict(elevation_reference='table_origin',elevation_levels_deg=[15.,37.5,62.5,80.],
    elevation_ranges_deg=[[10,20],[30,45],[55,70],[75,85]],ring_azimuth_sectors=[16,16,16,4])


def camera_to_world(points,pose):
    T=validate_pose(pose)
    return (np.asarray(points)-T[:3,3])@T[:3,:3]


def camera_center(pose):
    T=validate_pose(pose);return -T[:3,:3].T@T[:3,3]


def sensor_deproject(pixels,depth_m,intr):
    """Respect the SDK's inverse Brown model; never reinterpret its coefficients.

    Brown/legacy sources retain the existing OpenCV unprojection convention.
    Inverse Brown uses the installed RealSense SDK's calibrated primitive.
    """
    model=str(intr.get('distortion_model','brown_conrady')).split('.')[-1]
    if model not in ('brown_conrady','inverse_brown_conrady','modified_brown_conrady','none'):
        raise ValueError('Unsupported projection distortion model; no guessed point cloud')
    if model!='inverse_brown_conrady':
        return unproject(pixels,depth_m,intrinsics_matrix(intr),intr.get('coeffs',[0.]*5))
    import pyrealsense2 as rs
    calibration=rs.intrinsics();calibration.width=int(intr['width']);calibration.height=int(intr['height'])
    calibration.fx=float(intr['fx']);calibration.fy=float(intr['fy']);calibration.ppx=float(intr['cx']);calibration.ppy=float(intr['cy'])
    calibration.coeffs=list(intr.get('coeffs',[0.]*5));calibration.model=rs.distortion.inverse_brown_conrady
    rays=np.asarray([rs.rs2_deproject_pixel_to_point(calibration,[float(p[0]),float(p[1])],1.) for p in pixels],dtype='f').reshape(-1,3)
    return rays*np.asarray(depth_m,dtype='f')[:,None]


@lru_cache(maxsize=8)
def sampled_rays(width,height,fx,fy,cx,cy,coeffs,model,step):
    yy,xx=np.mgrid[0:height:step,0:width:step];pixels=np.column_stack((xx.ravel(),yy.ravel()))
    intr=dict(width=width,height=height,fx=fx,fy=fy,cx=cx,cy=cy,coeffs=coeffs,distortion_model=model)
    rays=sensor_deproject(pixels,np.ones(len(pixels)),intr).reshape(*xx.shape,3).astype('f')
    rays.setflags(write=False);return rays


def rgbd_cloud(image,depth,intr,step=5,near=.15,far=2.,exclude=None,max_points=18000):
    if depth is None:return np.empty((0,3),'f'),np.empty((0,3),'uint8')
    if image is None or depth.ndim!=2 or depth.shape!=image.shape[:2]:raise ValueError('RGB/depth rasters must be aligned and equal size')
    if intr.get('depth_alignment') not in (None,'color'):raise ValueError('Native depth needs depth intrinsics/extrinsics; expected SDK alignment to color')
    scale=intr.get('depth_scale')
    if scale is None or not np.isfinite(scale) or scale<=0:raise ValueError('Depth scale unavailable; no metric point cloud')
    if step<1 or not 0<near<far or max_points<1:raise ValueError('Invalid preview sampling/range')
    yy,xx=np.mgrid[0:depth.shape[0]:step,0:depth.shape[1]:step]
    z=depth[yy,xx].astype('f')*scale;good=np.isfinite(z)&(z>=near)&(z<=far)
    if exclude is not None:
        if exclude.shape!=depth.shape:raise ValueError('ROI raster differs from aligned depth')
        good &= exclude[yy,xx]==0
    h,w=depth.shape
    if (intr.get('width',w),intr.get('height',h))!=(w,h):raise ValueError('Calibration resolution does not match raw raster')
    rays=sampled_rays(w,h,float(intr['fx']),float(intr['fy']),float(intr['cx']),float(intr['cy']),
        tuple(intr.get('coeffs',[0.]*5)),str(intr.get('distortion_model','brown_conrady')),step)[good]
    z=z[good];color=image[yy[good],xx[good]]
    if len(z)>max_points:
        ids=np.linspace(0,len(z)-1,max_points).astype(int);rays,z,color=rays[ids],z[ids],color[ids]
    points=rays*z[:,None]
    return points.astype('f'),color.copy()


def frustum(intr,pose=None,length=.08):
    w,h=intr['width'],intr['height'];K=intrinsics_matrix(intr)
    corners=sensor_deproject(np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]),np.full(4,length),intr)
    points=np.vstack((np.zeros(3),corners))
    if pose is not None:points=camera_to_world(points,pose)
    edges=np.array([[0,1],[0,2],[0,3],[0,4],[1,2],[2,3],[3,4],[4,1]])
    return points.astype('f'),edges


def voxel_preview(points,colors,voxel=.006,limit=60000):
    if not len(points):return points,colors
    _,ids=np.unique(np.floor(points/voxel).astype('int64'),axis=0,return_index=True)
    if len(ids)>limit:ids=ids[np.linspace(0,len(ids)-1,limit).astype(int)]
    return points[ids].copy(),colors[ids].copy()


class Coverage:
    def __init__(self,height,options=None):
        self.height=height;self.options=dict(PILOT_PLAN if options is None else options)
        self.saved=[];self.names=set();self.low={};self.anchor=None;self.accepted={};self._plan=None;self._gap=None

    def plan(self):
        if self._plan is None:
            self._plan=capture_plan(self.saved,self.height,self.options)
            angles=np.sort([np.degrees(np.arctan2(*camera_center(p)[1::-1]))%360 for p in self.saved])
            self._gap=float(np.diff(np.r_[angles,angles[0]+360]).max()) if len(angles) else None
        return self._plan

    def locate(self,pose):
        center=camera_center(pose);reference=0. if self.options.get('elevation_reference','volume_center')=='table_origin' else self.height/2
        relative=center-np.array([0,0,reference]);az=float(np.degrees(np.arctan2(relative[1],relative[0]))%360)
        el=float(np.degrees(np.arctan2(relative[2],np.linalg.norm(relative[:2]))))
        plan=self.plan()
        anchor=self.options.get('anchor_world_azimuth_deg',plan['anchor_world_azimuth_deg'] if self.saved else (az if self.anchor is None else self.anchor))
        levels=np.asarray(plan['elevation_levels_deg']);ring=int(np.argmin(abs(levels-el)))
        ranges=plan.get('elevation_ranges_deg')
        eligible=(ranges[ring][0]<=el<=ranges[ring][1]) if ranges is not None else abs(levels[ring]-el)<=plan['elevation_tolerance_deg']
        n=plan['ring_azimuth_sectors'][ring];sector=int(np.floor(((az-anchor)%360)/(360/n)+.5))%n
        return (ring,sector) if eligible else None,az,el

    def observe(self,pose,good):
        if pose is None:return
        if self.anchor is None:self.anchor=float(np.degrees(np.arctan2(*camera_center(pose)[1::-1]))%360)
        cell,_,_=self.locate(pose)
        if cell is not None and not good:self.low[cell]='low'

    def commit(self,name,pose,good=True):
        if name in self.names:return False
        self.names.add(name)
        if good:
            if not self.saved and not self.accepted:
                self.low.clear();self.options.setdefault('anchor_world_azimuth_deg',float(np.degrees(np.arctan2(*camera_center(pose)[1::-1]))%360))
            self.saved.append(validate_pose(pose).copy());self.accepted[name]=validate_pose(pose).copy()
        else:
            cell,_,_=self.locate(pose)
            if cell is not None:self.low[cell]='recapture'
        self._plan=None
        return True

    def flag(self,name):
        pose=self.accepted.pop(name,None)
        if pose is None:return False
        cell,_,_=self.locate(pose)
        if cell is not None:self.low[cell]='recapture'
        self.saved=list(self.accepted.values());self._plan=None;return True

    def snapshot(self,pose=None):
        plan=self.plan()
        if not self.saved and self.anchor is not None:
            plan['anchor_world_azimuth_deg']=float(self.anchor)
            target=plan['suggested_next_view']
            if target is not None:target['world_azimuth_deg']=float((target['relative_azimuth_deg']+self.anchor)%360)
        gap=self._gap
        states=[['good' if n else self.low.get((i,j),'missing') for j,n in enumerate(counts)] for i,counts in enumerate(plan['counts'])]
        current=None;az=el=None
        if pose is not None:
            current,az,el=self.locate(pose)
            if current and states[current[0]][current[1]]=='missing':states[current[0]][current[1]]='observing'
        return dict(plan=plan,states=states,height_m=self.height,current=current,azimuth_deg=az,elevation_deg=el,
            percent=100*plan['covered_cells']/max(1,plan['target_cells']),
            needs_recapture=sum(s=='recapture' for row in states for s in row),
            depth_surface_coverage=None,verified_object_surface_coverage=None,max_azimuth_gap_deg=gap)


class PreviewMap:
    """Only committed, good poses. Bounded local clouds can be re-posed exactly."""
    def __init__(self,max_keyframes=100,max_points=60000,max_trajectory=2048):
        self.clouds=deque(maxlen=max_keyframes);self.trajectory=deque(maxlen=max_trajectory)
        self.max_points=max_points;self.world_id=None;self.segment=0;self.was_lost=True;self.revision=0
        self.keyframe_poses=deque(maxlen=max_keyframes)

    def track(self,pose,world_id):
        if pose is None:self.was_lost=True;return False
        pose=validate_pose(pose)
        if not world_id:raise ValueError('World frame identity required')
        if self.world_id is not None and world_id!=self.world_id:
            self.clouds.clear();self.trajectory.clear();self.keyframe_poses.clear();self.segment+=1
        self.world_id=world_id
        if self.was_lost:self.segment+=1
        center=camera_center(pose)
        if not self.trajectory or np.linalg.norm(center-self.trajectory[-1][0])>.002:
            self.trajectory.append((center.astype('f'),self.segment))
        self.was_lost=False;return True

    def commit(self,name,points,colors,pose,world_id,good=True):
        if pose is None or not good:return False
        if self.world_id!=world_id:raise ValueError('Cannot merge keyframes from different world frames')
        if any(c['name']==name for c in self.clouds):return False
        self.clouds.append(dict(name=name,points=points.copy(),colors=colors.copy(),pose=validate_pose(pose).copy()))
        self.keyframe_poses.append(dict(name=name,pose=validate_pose(pose).copy()))
        self.revision+=1;return True

    def update_poses(self,poses,world_id):
        if world_id!=self.world_id:raise ValueError('Pose revision changed world frame')
        validated={c['name']:validate_pose(poses.get(c['name'],c['pose'])).copy() for c in self.clouds}
        for c in self.clouds:c['pose']=validated[c['name']]
        for c in self.keyframe_poses:c['pose']=validated.get(c['name'],c['pose'])
        self.trajectory.clear();self.was_lost=True;self.revision+=1

    def cloud(self):
        if not self.clouds:return np.empty((0,3),'f'),np.empty((0,3),'uint8')
        # Bound work before sorting voxels, not just the final point count.
        per_cloud=max(1,self.max_points//len(self.clouds));points=[];colors=[]
        for c in self.clouds:
            ids=np.arange(len(c['points'])) if len(c['points'])<=per_cloud else np.linspace(0,len(c['points'])-1,per_cloud).astype(int)
            points.append(camera_to_world(c['points'][ids],c['pose']));colors.append(c['colors'][ids])
        points=np.concatenate(points);colors=np.concatenate(colors)
        return voxel_preview(points,colors,limit=self.max_points)

    def clear_visualization(self):
        self.clouds.clear();self.trajectory.clear();self.keyframe_poses.clear();self.was_lost=True;self.revision+=1


def assess_frame(frame,pose,intr,pose_quality,radius,height,options,phase='object'):
    roi=workspace_roi(frame['color'].shape[:2],pose,intrinsics_matrix(intr),radius,height) if pose is not None else None
    sharpness_region=(roi==0) if phase=='empty' and roi is not None else None
    quality=frame_quality(frame['color'],roi,sharpness_region=sharpness_region);reasons=[]
    quality['sharpness_source']='opaque_background_outside_workspace' if phase=='empty' else 'workspace'
    if pose is None:reasons.append('Mất tracking; quay lại góc nền vừa thấy')
    if pose_quality.get('loop_consistency_ok') is False:reasons.append('Khép vòng không nhất quán')
    minimum_inliers=12 if pose_quality.get('pose_source')=='fiducial_board_estimated' else 24
    if pose_quality.get('inliers',24)<minimum_inliers or pose_quality.get('reprojection_rms_px',0)>2:reasons.append('Pose chưa đủ inlier hoặc sai số tái chiếu cao')
    if quality.get('capture_sharpness',quality.get('roi_laplacian_variance',quality['global_laplacian_variance']))<options.get('min_sharpness',20):reasons.append('Ảnh mờ hoặc thiếu họa tiết; giữ camera ổn định')
    if quality['saturated_fraction']>options.get('max_saturated_fraction',.15):reasons.append('Ảnh cháy sáng')
    if quality['underexposed_fraction']>options.get('max_underexposed_fraction',.25):reasons.append('Ảnh quá tối')
    if roi is not None and (not quality.get('workspace_visible') or quality.get('projected_workspace_touches_image')):reasons.append('Hướng camera về tâm; lùi để thấy trọn ROI')
    if pose is not None:
        check=validate_record(dict(frame,T_cam_from_world=pose.tolist(),tracking_status='tracked'),options.get('max_sync_skew_ms',20))
        if check['errors']:reasons+=check['errors']
        quality['sync_skew_ms']=check['sync_skew_ms'];quality['sync_status']=check['status']
    depth=frame.get('depth');quality['depth_valid_fraction']=float((np.isfinite(depth)&(depth>0)).mean()) if depth is not None else None
    quality['registration_quality']='unavailable_until_empty_pass_registration'
    return not reasons,quality,reasons,roi


class Guidance:
    def __init__(self):self.last='';self.changed=0.
    def suggest(self,coverage,pose,reasons,now=None):
        now=time.monotonic() if now is None else now
        if reasons:self.last=reasons[0];self.changed=now;return self.last,None
        plan=coverage['plan'];target=plan['suggested_next_view']
        if target is None:return 'Đủ ô góc mục tiêu; quay lại góc đầu kiểm tra khép vòng',None
        if pose is None:return 'Chưa có world pose; chọn tâm bàn trống',None
        delta=(target['world_azimuth_deg']-coverage['azimuth_deg']+180)%360-180
        de=target['elevation_deg']-coverage['elevation_deg']
        if abs(de)>10:text='Nâng camera lên' if de>0 else 'Hạ camera xuống'
        elif abs(delta)>8:text=f'Di chuyển quanh tâm theo phương vị {target["world_azimuth_deg"]:.0f}°'
        else:text='Giữ camera ổn định để lưu keyframe'
        if text!=self.last and now-self.changed>.8:self.last=text;self.changed=now
        center=camera_center(pose);radius=max(.3,np.linalg.norm(center))
        az,el=np.radians([target['world_azimuth_deg'],target['elevation_deg']])
        origin=np.array([0,0,0 if plan['elevation_reference']=='table_origin' else coverage.get('height_m',0.)/2])
        target_point=origin+radius*np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
        return self.last or text,target_point


class ReplaySource:
    def __init__(self,path,pose_file=None):
        self.path=Path(path);self.records=read_json(pose_file or self.path/'frames.json');self.intr=read_json(self.path/'intrinsics.json')
        self.volume=read_json(self.path/'workspace.json') if (self.path/'workspace.json').is_file() else dict(radius_m=.15,height_m=.3)
        names=[r['stem'] for r in self.records]
        if not names or len(set(names))!=len(names) or any(Path(n).name!=n or n in ('.','..') for n in names):raise ValueError('Empty/unsafe/duplicate replay frame list')
        self.world_id=str(self.path.resolve())
        first=self.path/'color'/(names[0]+'.png')
        if 'width' not in self.intr or 'height' not in self.intr:
            image=cv2.imread(str(first))
            if image is None:raise ValueError('Missing replay RGB')
            self.intr=dict(self.intr,width=image.shape[1],height=image.shape[0])

    def read(self,index):
        row=self.records[index];name=row['stem'];image=cv2.imread(str(self.path/'color'/(name+'.png')))
        if image is None:raise ValueError('Missing replay RGB: '+name)
        p=self.path/'depth_raw'/(name+'.png');depth=cv2.imread(str(p),-1) if p.is_file() else None
        frame=dict(row,color=image,depth=depth,frame_number=row.get('frame_number',index),replay=True)
        frame.setdefault('host_timestamp_unix',time.time())
        pose=None
        if row.get('pose_valid'):
            try:pose=validate_pose(row['T_cam_from_world'])
            except (ValueError,KeyError,TypeError):pass
        return frame,pose,row.get('pose_quality',{}),row.get('pose_frame_id') or self.world_id
