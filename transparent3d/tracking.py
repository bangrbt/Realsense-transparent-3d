"""Project markerless RGB-D background tracking: ORB, mutual matching, PnP/RANSAC.

Raw depth supplies metric BACKGROUND landmarks only. The object is stationary;
transparent pixels and the whole projected reconstruction volume are excluded.
This is an estimated pose source, with drift, not robot-calibrated ground truth.
"""
from dataclasses import dataclass
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from transparent3d.calibration import unproject, robot_camera_pose, ur_pose_to_matrix
from transparent3d.geometry import validate_pose, workspace_roi
from transparent3d.geotrans_geometry import camera_pixels, camera_rays
from transparent3d.tracking_reference import (reference_order, prune_reference,
    inherit_landmarks, roi_pose_disagreement, pooled_correspondences, ReferenceIndex)


def pose_distance(a, b):
    delta = validate_pose(a)@np.linalg.inv(validate_pose(b))
    return float(np.linalg.norm(delta[:3,3])), float(np.degrees(Rotation.from_matrix(delta[:3,:3]).magnitude()))


def solve_background_pose(world, pixels, K, distortion, image_shape, min_inliers=24,
                          return_inliers=False, distortion_model='brown_conrady'):
    world = np.asarray(world, np.float64); pixels = np.asarray(pixels, np.float64)
    if len(world) < min_inliers: raise ValueError('Không đủ đặc trưng nền đục để xác định pose.')
    # D455 inverse-Brown coefficients are not OpenCV forward-Brown coefficients.
    normalized=camera_rays(pixels.reshape(-1,1,2),K,distortion,distortion_model)
    rectified=normalized*np.array([K[0,0],K[1,1]])+np.array([K[0,2],K[1,2]])
    ok, r, t, indices = cv2.solvePnPRansac(world, rectified, K, None, iterationsCount=250,
                                          reprojectionError=2.5, confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or indices is None or len(indices) < min_inliers or len(indices) < .4*len(world):
        raise ValueError('Mất dấu: PnP không đủ inlier. Quay lại góc vừa chụp, giữ vật và nền cố định.')
    selected = indices.ravel()
    ok, r, t = cv2.solvePnP(world[selected], rectified[selected], K, None, r, t, True, flags=cv2.SOLVEPNP_ITERATIVE)
    uv = camera_pixels(world[selected]@cv2.Rodrigues(r)[0].T+t.ravel(),K,distortion,distortion_model)
    error = float(np.sqrt(np.mean(np.sum((uv-pixels[selected])**2,axis=1))))
    h,w = image_shape
    area = cv2.contourArea(cv2.convexHull(pixels[selected].astype(np.float32)))/(h*w)
    if not ok or error > 2 or area < .025: raise ValueError('Đặc trưng nền thiếu phân bố hoặc lỗi chiếu >2 px.')
    pose = np.eye(4); pose[:3,:3] = cv2.Rodrigues(r)[0]; pose[:3,3] = t.ravel(); validate_pose(pose)
    if np.min((world[selected]@pose[:3,:3].T+pose[:3,3])[:,2]) <= .1: raise ValueError('Nghiệm PnP nằm sau camera.')
    report={'inliers':len(selected), 'matches':len(world), 'reprojection_rms_px':error,
            'background_hull_fraction':float(area), 'inlier_pixels':pixels[selected][:256].tolist()}
    return (pose,report,selected) if return_inliers else (pose,report)


@dataclass
class Keyframe:
    descriptors: np.ndarray
    world: np.ndarray
    pose: np.ndarray
    inherited_points: int = 0


class BackgroundTracker:
    def __init__(self, K, distortion, depth_scale, radius, height, online_options=None,
                 distortion_model='brown_conrady'):
        self.K = np.asarray(K, float); self.distortion = np.asarray(distortion, float)
        self.distortion_model=distortion_model
        self.depth_scale = depth_scale; self.radius = radius; self.height = height
        self.orb = cv2.ORB_create(nfeatures=1800, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.keyframes = []; self.last_pose = None
        self.online_options=online_options;self.flow=None;self.frame_index=0
        self.metric_guard=None;self.last_descriptor_frame=0;self.last_descriptor_time=None
        self.reference_options=dict(online_options or {})
        self.phase='preview';self.fixed_background_count=0;self.learning_enabled=True
        self.reference_index=ReferenceIndex();self.was_lost=False
        if online_options is not None and online_options.get('enabled',True):
            from transparent3d.tracking_flow import BackgroundFlow
            self.flow=BackgroundFlow(online_options.get('max_size',640),online_options.get('max_tracks',400))
            self.orb=cv2.ORB_create(nfeatures=int(online_options.get('orb_features',1000)),fastThreshold=12)
        if online_options is not None and online_options.get('metric_guard',True) is not False:
            from transparent3d.tracking_guard import BackgroundMetricGuard
            guard_options=online_options.get('metric_guard',{})
            self.metric_guard=BackgroundMetricGuard(self.K,self.distortion,depth_scale,radius,height,
                guard_options if isinstance(guard_options,dict) else {},distortion_model=distortion_model)

    def set_phase(self,phase):
        if phase not in ('preview','empty','object'):raise ValueError('Unknown tracking phase')
        if phase=='object' and self.phase!='object':
            self.fixed_background_count=len(self.keyframes) if self.phase=='empty' else min(1,len(self.keyframes))
        self.phase=phase;self.learning_enabled=True

    def set_learning_enabled(self,enabled):
        # Tracking continues while paused; placing the object must not grow a map.
        self.learning_enabled=bool(enabled)

    def features(self, image, pose=None, object_mask=None):
        mask = np.full(image.shape[:2], 255, np.uint8)
        if object_mask is not None:
            if object_mask.shape!=image.shape[:2]:raise ValueError('Mask loại ORB không khớp RGB.')
            mask[cv2.dilate(np.uint8(object_mask>0),np.ones((25,25),np.uint8))>0]=0
        if pose is not None:
            excluded = workspace_roi(image.shape[:2], pose, self.K, self.radius*1.25, self.height*1.1)
            mask[cv2.dilate(excluded, np.ones((17,17),np.uint8)) > 0] = 0
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);scale=np.ones(2,'f')
        if self.flow is not None:
            gray,scale=self.flow.prepare(image)
            if gray.shape!=mask.shape:mask=cv2.resize(mask,gray.shape[::-1],interpolation=cv2.INTER_NEAREST)
        keys, descriptors = self.orb.detectAndCompute(gray,mask)
        pixels = np.array([k.pt for k in keys], np.float32).reshape(-1,2)/scale
        return pixels, descriptors

    def add_keyframe(self, image, depth, pose, object_mask=None, landmarks=None):
        if not self.learning_enabled:return
        pixels, descriptors = self.features(image,pose,object_mask)
        if descriptors is None: raise ValueError('Nền quá ít hoa văn; thêm vật đục/giấy có họa tiết quanh vùng quét.')
        xy = np.rint(pixels).astype(int); zimage = depth.astype(np.float32)*self.depth_scale
        z = zimage[xy[:,1],xy[:,0]]
        # Reject depth holes and mixed foreground/background depth boundaries.
        high = cv2.dilate(zimage,np.ones((3,3),np.uint8)); low = cv2.erode(zimage,np.ones((3,3),np.uint8))
        valid = np.isfinite(z) & (z > .15) & (z < 2.) & ((high-low)[xy[:,1],xy[:,0]] < .012)
        camera = unproject(pixels[valid],z[valid],self.K,self.distortion,self.distortion_model)
        world = (camera-pose[:3,3])@pose[:3,:3]
        descriptors=descriptors[valid];pixels=pixels[valid]
        known_world,known_pixels=landmarks if landmarks is not None else (np.empty((0,3)),np.empty((0,2)))
        allow_new=not(self.phase=='object' and self.fixed_background_count>=3)
        world,keep,inherited=inherit_landmarks(world,pixels,known_world,known_pixels,allow_new)
        world=world[keep];descriptors=descriptors[keep]
        if len(world) < 40: raise ValueError('Cần ≥40 đặc trưng nền đục có depth ổn định, bên ngoài vùng vật.')
        self.keyframes.append(Keyframe(descriptors,world,pose.copy(),int(inherited[keep].sum())))
        limit=max(8,int(self.reference_options.get('max_reference_keyframes',96)))
        if self.fixed_background_count>=3:
            limit=self.fixed_background_count+max(1,int(self.reference_options.get('object_reference_keyframes',8)))
        prune_reference(self.keyframes,limit,self.fixed_background_count)

    def initialise(self, image, depth, pose):
        if self.metric_guard is not None:self.metric_guard.initialise(depth,pose)
        self.phase='preview';self.fixed_background_count=0;self.learning_enabled=True
        self.reference_index=ReferenceIndex();self.was_lost=False
        self.keyframes = []; self.add_keyframe(image,depth,pose); self.last_pose = pose.copy()
        self.frame_index=0;self.last_descriptor_frame=0;self.last_descriptor_time=time.monotonic()
        if self.flow is not None:self.flow.clear()

    def solve_candidate(self,world,pixels,image_shape,object_mask=None):
        pose,_=solve_background_pose(world,pixels,self.K,self.distortion,image_shape,
                                     distortion_model=self.distortion_model)
        excluded=workspace_roi(image_shape,pose,self.K,self.radius*1.25,self.height*1.1)
        excluded=cv2.dilate(excluded,np.ones((17,17),np.uint8))
        if object_mask is not None:excluded|=cv2.dilate(np.uint8(object_mask>0)*255,np.ones((25,25),np.uint8))
        xy=np.rint(pixels).astype(int);h,w=image_shape
        valid=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        ids=np.flatnonzero(valid);ids=ids[excluded[xy[ids,1],xy[ids,0]]==0]
        pose,report,selected=solve_background_pose(world[ids],pixels[ids],self.K,self.distortion,image_shape,
            return_inliers=True,distortion_model=self.distortion_model)
        selected=ids[selected]
        return pose,report,world[selected],pixels[selected]

    def checked_candidate(self,world,pixels,image_shape,depth,object_mask=None):
        pose,report,world,pixels=self.solve_candidate(world,pixels,image_shape,object_mask)
        if self.metric_guard is not None:
            try:report.update(self.metric_guard.verify(pose,world,pixels,depth),metric_pose_refined=False)
            except ValueError as rejected:
                if not self.metric_guard.options.get('refine_on_reject',True):raise
                try:refined,checks=self.metric_guard.refine(pose,world,pixels,depth)
                except (ValueError,cv2.error,np.linalg.LinAlgError):raise rejected
                # Recheck exclusions under the refined pose before remembering pairs.
                xy=np.rint(pixels).astype(int);mask=self.metric_guard.excluded(image_shape,refined)
                if np.any(mask[xy[:,1],xy[:,0]]>0):raise rejected
                pose=refined;report.update(checks)
        return pose,report,world,pixels

    def accept_temporal(self,temporal,gray,scale,refresh):
        age=self.frame_index-self.last_descriptor_frame
        limit=max(refresh,int(self.online_options.get('max_unverified_frames',refresh*2)))
        elapsed=time.monotonic()-self.last_descriptor_time if self.last_descriptor_time is not None else float('inf')
        if age>=limit or elapsed>float(self.online_options.get('max_unverified_s',1.)):
            raise ValueError('Tracking chưa được ORB xác nhận lại; dừng lưu và quay về góc nền đã bám')
        pose,report,world,pixels=temporal
        self.last_pose=pose.copy();self.flow.remember(gray,scale,world,pixels)
        report.update(method='ORB_background_RGBD_PnP',tracking_frontend='LK_forward_backward_PnP',
            anchor_relocalized=False,anchor_checked=False,keyframes=len(self.keyframes),
            frozen_background_keyframes=self.fixed_background_count,
            distortion_model=self.distortion_model,
            descriptor_check_age_frames=age,descriptor_check_age_s=float(elapsed),pose_verified_for_mapping=True,
            low_background_overlap_warning=report['background_hull_fraction']<.05,
            metric_accuracy_independently_verified=False,tracking_warnings=[])
        if report['low_background_overlap_warning']:report['tracking_warnings'].append('Ít overlap nền đục; giữ nền có họa tiết trong ảnh.')
        return pose,report

    def motion_compatible(self,pose):
        center=-pose[:3,:3].T@pose[:3,3]
        if center[2]<=.02:return False
        if self.last_pose is not None:
            translation,angle=pose_distance(pose,self.last_pose)
            if translation>.20 or angle>40:return False
        return True

    def needs_keyframe(self,pose):
        if not self.keyframes:return True
        translation,angle=pose_distance(pose,self.keyframes[-1].pose)
        return translation>.035 or angle>10

    def track(self, image, depth, object_mask=None):
        try:
            result=self._track(image,depth,object_mask);self.was_lost=False
            return result
        except (ValueError,cv2.error):
            self.was_lost=True
            if self.flow is not None:self.flow.clear()
            raise

    def _track(self, image, depth, object_mask=None):
        if not self.keyframes: raise ValueError('Chọn tâm trên bàn trống để khởi tạo hệ tọa độ trước.')
        provider=getattr(self,'mask_provider',None)
        if object_mask is None and provider is not None and self.last_pose is not None:
            object_mask=provider(image,depth,self.last_pose)
        self.frame_index+=1;gray=scale=None;temporal=None;failures=[]
        if self.flow is not None:
            gray,scale=self.flow.prepare(image)
            world=None
            try:
                world,pixels=self.flow.correspondences(gray,scale)
                temporal=self.checked_candidate(world,pixels,image.shape[:2],depth,object_mask)
                if not self.motion_compatible(temporal[0]):temporal=None
            except (ValueError,cv2.error) as exc:
                if world is not None:failures.append(exc)
            refresh=max(1,int(self.online_options.get('orb_interval',8)))
            elapsed=time.monotonic()-self.last_descriptor_time
            if (temporal is not None and self.frame_index%refresh!=0
                    and elapsed<.5*float(self.online_options.get('max_unverified_s',1.))
                    and not self.needs_keyframe(temporal[0])):
                return self.accept_temporal(temporal,gray,scale,refresh)
        pixels, descriptors = self.features(image,object_mask=object_mask)
        if descriptors is None: raise ValueError('Không tìm thấy đặc trưng nền.')
        candidates = [];tracks={}
        recent_count=int(self.online_options.get('recent_keyframes',2)) if self.flow is not None else 4
        bank=self.keyframes[:self.fixed_background_count] if self.fixed_background_count>=3 else self.keyframes
        retrieved=self.reference_index.rank(bank,descriptors,int(self.reference_options.get('appearance_references',3)))
        references=list(dict.fromkeys([*retrieved,*reference_order(self.keyframes,self.last_pose,
            nearby=self.reference_options.get('nearby_references',3),recent=recent_count)]))
        for index in references:
            key = self.keyframes[index]
            forward = self.matcher.knnMatch(key.descriptors,descriptors,k=2)
            reverse = self.matcher.match(descriptors,key.descriptors)
            reverse_map = {m.queryIdx:m.trainIdx for m in reverse}
            matches = [pair[0] for pair in forward if len(pair)==2 and pair[0].distance < .75*pair[1].distance
                       and reverse_map.get(pair[0].trainIdx)==pair[0].queryIdx]
            if len(matches) < 24: continue
            world = key.world[[m.queryIdx for m in matches]]; uv = pixels[[m.trainIdx for m in matches]]
            try:
                pose,report,tracked_world,tracked_pixels=self.checked_candidate(world,uv,image.shape[:2],depth,object_mask)
                tracks[index]=(tracked_world,tracked_pixels)
                candidates.append((index,pose,report))
            except (ValueError,cv2.error) as exc:failures.append(exc);continue
        if not candidates and temporal is not None:
            pose,report=self.accept_temporal(temporal,gray,scale,refresh)
            report['tracking_warnings'].append('ORB refresh chưa khớp; đang dùng landmark nền đã kiểm depth trong thời gian giới hạn.')
            return pose,report
        if not candidates:
            if failures:raise failures[-1]
            raise ValueError('Mất dấu nền: quay lại góc trước, di chuyển chậm, thêm họa tiết trên vật đục quanh bàn.')
        # A distant anchor can produce a bad planar PnP solution. Check motion
        # BEFORE preferring an anchor, so it cannot suppress a valid recent pose.
        compatible = []
        for candidate in candidates:
            candidate_pose = candidate[1]
            camera_center = -candidate_pose[:3,:3].T@candidate_pose[:3,3]
            if camera_center[2] <= .02: continue  # Acquisition is above the table.
            if self.last_pose is not None:
                translation, angle = pose_distance(candidate_pose,self.last_pose)
                if translation > .20 or angle > 40:
                    if not(self.was_lost and candidate[0]<self.fixed_background_count and self.metric_guard is not None):continue
            compatible.append(candidate)
        if not compatible: raise ValueError('Pose nhảy quá xa hoặc xuống dưới bàn. Di chuyển camera chậm về view trước.')
        anchor_rejected = any(v[0]==0 for v in candidates) and not any(v[0]==0 for v in compatible)
        roi_limit=float(self.reference_options.get('max_reference_roi_disagreement_px',6.))*max(image.shape[:2])/1280
        roi_limit=max(3.,roi_limit)
        def roi_error(a,b):
            return roi_pose_disagreement(a,b,self.K,self.radius,self.height,self.distortion,self.distortion_model)
        # Select agreement of fixed references in current image space, not just
        # camera translation: 2 cm can already move a small object's ROI far away.
        clusters={v[0]:[other for other in compatible if roi_error(v[1],other[1])<=roi_limit] for v in compatible}
        def score(v):
            group=clusters[v[0]]
            fixed=sum(other[0]<self.fixed_background_count for other in group)
            return fixed,len(group),v[0]==0,v[2]['inliers']
        chosen=max(compatible,key=score);consistent=clusters[chosen[0]]
        if len(compatible)>1 and len(consistent)<2:
            raise ValueError('Mốc nền lệch nhau tại ROI; dừng lưu và quay về góc nền đã bám')
        if self.phase=='object' and self.fixed_background_count>=3 and not any(v[0]<self.fixed_background_count for v in consistent):
            raise ValueError('Chưa khớp lại mốc nền cố định; không dùng mốc mới để kéo ROI theo vật')
        index, pose, report = chosen
        reacquired=not self.motion_compatible(pose)
        if reacquired and sum(v[0]<self.fixed_background_count for v in consistent)<2:
            raise ValueError('Cần hai mốc nền cố định nhất quán để khôi phục sau khi camera đổi góc lớn')
        confirmed_world,confirmed_pixels=tracks[index]
        pooled=False
        if len(consistent)>1:
            world,uv=pooled_correspondences([tracks[v[0]] for v in sorted(consistent,key=lambda v:v[0])])
            if len(world)>1.1*max(len(tracks[v[0]][0]) for v in consistent):
                joint=self.checked_candidate(world,uv,image.shape[:2],depth,object_mask)
                if (not reacquired and not self.motion_compatible(joint[0])) or any(roi_error(joint[0],v[1])>roi_limit for v in consistent):
                    raise ValueError('Pose từ nhiều mốc chưa nhất quán tại ROI; dừng lưu để kiểm tra nền')
                pose,report,confirmed_world,confirmed_pixels=joint;pooled=True
        report.update(reference_keyframes_checked=len(references),reference_consensus_count=len(consistent),
            frozen_background_keyframes=self.fixed_background_count,pooled_background_pose=pooled,
            reference_roi_limit_px=roi_limit,
            reference_roi_disagreement_px=max(roi_error(pose,v[1]) for v in consistent),
            distortion_model=self.distortion_model,reference_relocalized_after_loss=reacquired,
            appearance_reference_candidates=retrieved)
        report['anchor_candidate_rejected'] = anchor_rejected or (any(v[0]==0 for v in compatible) and not any(v[0]==0 for v in consistent))
        report['predicted_mask_excluded']=object_mask is not None
        report['object_mask_dilation_px']=12
        report['low_background_overlap_warning']=report['background_hull_fraction']<.05
        recent = [v for v in consistent if v[0] != 0]
        if index == 0 and recent:
            other = max(recent,key=lambda v:v[2]['inliers'])
            metres,degrees = pose_distance(pose,other[1])
            report.update(anchor_recent_disagreement_mm=metres*1000,
                          anchor_recent_disagreement_deg=degrees,
                          loop_consistency_ok=metres<=.02 and degrees<=3. and roi_error(pose,other[1])<=roi_limit)
        if self.flow is not None and report.get('loop_consistency_ok') is False:
            raise ValueError('Khép vòng không nhất quán; chưa dùng flow để tiếp tục pose này.')
        if self.flow is not None and temporal is not None:
            metres,degrees=pose_distance(pose,temporal[0])
            roi_delta=roi_error(pose,temporal[0])
            report.update(orb_flow_disagreement_mm=metres*1000,orb_flow_disagreement_deg=degrees,
                orb_flow_roi_disagreement_px=roi_delta)
            if len(consistent)<2 and (metres>.02 or degrees>3. or roi_delta>roi_limit):
                raise ValueError('ORB và LK lệch nhau; dừng lưu và quay về góc đã bám')
        if self.flow is not None:self.flow.remember(gray,scale,confirmed_world,confirmed_pixels)
        self.last_descriptor_frame=self.frame_index;self.last_descriptor_time=time.monotonic()
        self.last_pose = pose.copy()
        if self.needs_keyframe(pose):
            try: self.add_keyframe(image,depth,pose,object_mask,landmarks=(confirmed_world,confirmed_pixels))
            except ValueError: pass  # The current pose remains valid; no fabricated landmarks.
        report.update(method='ORB_background_RGBD_PnP', tracking_frontend='ORB_relocalization',anchor_checked=True,reference_keyframe=index, anchor_relocalized=index==0,
                      keyframes=len(self.keyframes),descriptor_check_age_frames=0,pose_verified_for_mapping=True,
                      metric_accuracy_independently_verified=False)
        report['tracking_warnings']=[]
        if report['low_background_overlap_warning']:
            report['tracking_warnings'].append('Ít overlap nền đục; di chuyển chậm và quay lại góc có nhiều họa tiết.')
        if report.get('loop_consistency_ok') is False:
            report['tracking_warnings'].append('Khép vòng không nhất quán; không lưu view này, cần kiểm tra drift nền.')
        return pose, report


def read_robot_packet(packet, calibration, frame_time, max_skew=.5):
    """Consume a STOPPED UR capture packet; host UNIX timestamps, no robot commands.

    The producer must publish atomically and declare the configured TCP frame.
    A stopped capture is required because this file bridge is not hardware sync.
    """
    if calibration.get('format') != 'transparent3d-eye-in-hand-v1': raise ValueError('Sai định dạng hiệu chuẩn tay–mắt.')
    if packet.get('tcp_frame') != calibration.get('tcp_frame') or not packet.get('tcp_frame'):
        raise ValueError('TCP frame của robot không khớp hiệu chuẩn.')
    if packet.get('stationary') is not True: raise ValueError('Chỉ chụp khi robot đã dừng (stationary=true).')
    timestamp = float(packet.get('timestamp_unix',0))
    skew = abs(timestamp-float(frame_time))
    if not np.isfinite(skew) or skew > max_skew or abs(time.time()-timestamp) > 2:
        raise ValueError('Robot pose cũ/lệch thời gian ảnh; cần xuất packet mới khi robot dừng.')
    tcp = ur_pose_to_matrix(packet['actual_TCP_pose']) if 'actual_TCP_pose' in packet else validate_pose(packet['T_base_from_tcp'])
    pose = robot_camera_pose(tcp,calibration['T_tcp_from_camera'],calibration['T_base_from_world'])
    return pose, {'method':'robot_hand_eye','timestamp_skew_s':skew,'tcp_frame':packet['tcp_frame'],
                  'T_base_from_tcp':tcp.tolist(), 'calibration':calibration,
                  'synchronization':'host_timestamp_stopped_capture_not_hardware_sync'}
