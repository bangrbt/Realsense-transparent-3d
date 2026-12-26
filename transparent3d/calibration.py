"""Metric table frame and eye-in-hand calibration; no fiducial detector."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from transparent3d.geometry import validate_pose


def unproject(pixels, depth_m, K, distortion=None, distortion_model='brown_conrady'):
    from transparent3d.geotrans_geometry import camera_rays
    rays = camera_rays(np.asarray(pixels, np.float64).reshape(-1, 1, 2), K,
                       np.asarray(distortion if distortion is not None else np.zeros(5)), distortion_model)
    return np.column_stack((rays, np.ones(len(rays))))*np.asarray(depth_m)[:, None]


def table_frame(depth, K, depth_scale, center_pixel, distortion=None, patch_radius=90,
                distortion_model='brown_conrady'):
    """Select the future object's centre on an EMPTY opaque table; robust plane in metres.

    Table +z points towards the camera, +x follows projected image-right. This is a
    depth-based metric initialisation, not an independently surveyed calibration.
    """
    depth = np.asarray(depth)
    if depth.ndim != 2 or not np.isfinite(depth_scale) or depth_scale <= 0:
        raise ValueError('Depth phải là ảnh 2D với depth_scale dương, theo mét.')
    h, w = depth.shape; x, y = map(int, center_pixel)
    if not (0 <= x < w and 0 <= y < h): raise ValueError('Tâm nằm ngoài ảnh.')
    yy, xx = np.mgrid[max(0,y-patch_radius):min(h,y+patch_radius), max(0,x-patch_radius):min(w,x+patch_radius)]
    z = depth[yy, xx].astype(float)*depth_scale
    good = np.isfinite(z) & (z > .15) & (z < 2.)
    pixels = np.column_stack((xx[good], yy[good])); z = z[good]
    if len(z) < 200: raise ValueError('Không đủ depth trên mặt bàn đục. Dọn vùng tâm trước khi đặt vật.')
    rng = np.random.default_rng(17); keep = rng.choice(len(z), min(2500, len(z)), replace=False)
    points = unproject(pixels[keep], z[keep], K, distortion, distortion_model)
    best = np.zeros(len(points), bool)
    for _ in range(120):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b-a, c-a); length = np.linalg.norm(normal)
        if length < 1e-8: continue
        normal /= length
        inside = np.abs((points-a)@normal) < .003
        if inside.sum() > best.sum(): best = inside
    if best.mean() < .7: raise ValueError('Mặt bàn không đủ phẳng/đục hoặc có vật che; cần ≥70% điểm đồng phẳng.')
    selected = points[best]; centroid = selected.mean(0)
    _, singular, vectors = np.linalg.svd(selected-centroid, full_matrices=False)
    if singular[1]/np.sqrt(len(selected)) < .015: raise ValueError('Vùng mặt bàn quá nhỏ/hẹp.')
    normal = vectors[-1]
    if normal@centroid > 0: normal = -normal
    ray = unproject([[x, y]], [1.], K, distortion, distortion_model)[0]
    if abs(normal@ray)/np.linalg.norm(ray) < .25: raise ValueError('Góc nhìn mặt bàn quá xiên.')
    origin = ray*(normal@centroid)/(normal@ray)
    nearby = z[(pixels[:,0]-x)**2+(pixels[:,1]-y)**2 < 15**2]
    if len(nearby) < 20 or abs(np.median(nearby)-origin[2]) > .008:
        raise ValueError('Điểm tâm không nằm trên mặt phẳng trống đã chọn.')
    right = np.array([1.,0,0])-normal*normal[0]; right /= np.linalg.norm(right)
    pose = np.eye(4); pose[:3,:3] = np.column_stack((right, np.cross(normal, right), normal)); pose[:3,3] = origin
    validate_pose(pose)
    residual = np.abs((selected-centroid)@normal)
    return pose, {'method':'opaque_table_depth_RANSAC', 'inlier_fraction':float(best.mean()),
                  'plane_rms_mm':float(np.sqrt(np.mean(residual**2))*1000),
                  'origin_pixel':[x,y], 'depth_scale_m':float(depth_scale),
                  'distortion_model':distortion_model,
                  'metric_accuracy_independently_verified':False}


def robot_camera_pose(T_base_from_tcp, T_tcp_from_camera, T_base_from_world):
    """T_camera_from_world = inv(T_base_from_tcp @ T_tcp_from_camera) @ T_base_from_world."""
    return validate_pose(np.linalg.inv(validate_pose(T_base_from_tcp)@validate_pose(T_tcp_from_camera))
                         @validate_pose(T_base_from_world))


def ur_pose_to_matrix(values):
    """UR actual_TCP_pose: [x,y,z,rx,ry,rz], metres and rotation VECTOR radians."""
    values = np.asarray(values, float)
    if values.shape != (6,) or not np.isfinite(values).all(): raise ValueError('UR pose cần 6 số hữu hạn (m, rad).')
    result = np.eye(4); result[:3,:3] = Rotation.from_rotvec(values[3:]).as_matrix(); result[:3,3] = values[:3]
    return result


def calibrate_hand_eye(samples):
    """Stationary target, moving eye-in-hand camera. Target poses supplied by user.

    Detecting a particular target is deliberately not required. Samples may come
    from ordinary checkerboard PnP or another measured calibration target.
    """
    if len(samples) < 8: raise ValueError('Tay–mắt cần ≥8 pose, quay quanh ít nhất hai trục.')
    tcp = [validate_pose(s['T_base_from_tcp']) for s in samples]
    target = [validate_pose(s['T_camera_from_target']) for s in samples]
    excitation = np.array([Rotation.from_matrix(tcp[0][:3,:3].T@p[:3,:3]).as_rotvec() for p in tcp[1:]])
    if np.linalg.svd(excitation, compute_uv=False)[1] < np.radians(15):
        raise ValueError('Thiếu kích thích quay độc lập; cần đổi hướng quanh ≥2 trục, không chỉ tịnh tiến.')
    R, t = cv2.calibrateHandEye([p[:3,:3] for p in tcp], [p[:3,3] for p in tcp],
                               [p[:3,:3] for p in target], [p[:3,3] for p in target], method=cv2.CALIB_HAND_EYE_PARK)
    result = np.eye(4); result[:3,:3] = R; result[:3,3] = t.ravel(); validate_pose(result)
    stationary = np.array([a@result@b for a,b in zip(tcp,target)])
    mean_R = Rotation.from_matrix(stationary[:,:3,:3]).mean()
    translations = stationary[:,:3,3]
    trans_rms = float(np.sqrt(np.mean(np.sum((translations-translations.mean(0))**2,axis=1)))*1000)
    angles = (mean_R.inv()*Rotation.from_matrix(stationary[:,:3,:3])).magnitude()
    rot_rms = float(np.degrees(np.sqrt(np.mean(angles**2))))
    if trans_rms > 5 or rot_rms > 2: raise ValueError(f'Tay–mắt không nhất quán: {trans_rms:.2f} mm, {rot_rms:.2f}°.')
    return {'T_tcp_from_camera':result.tolist(), 'samples':len(samples),
            'stationary_target_rms_mm':trans_rms, 'stationary_target_rms_deg':rot_rms,
            'method':'Park_eye_in_hand', 'independent_accuracy_verified':False}
