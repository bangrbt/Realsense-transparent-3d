"""Optional ArUco board pose, measured in metres, never synthetic ground truth.

Uses the project's printable board layout. Pose is solved from multiple markers
and checked on whole markers omitted from fitting. The board stays fixed beside
the object; missing markers cause tracking loss, not reuse of the previous pose.
"""
import hashlib
from itertools import combinations
from pathlib import Path
import cv2
import numpy as np

from transparent3d.geometry import validate_pose
from transparent3d.geotrans_geometry import camera_pixels, camera_rays
from transparent3d.scene import read_json, write_json, intrinsics_matrix


class ArucoBoardPose:
    def __init__(self, layout, intrinsics, options=None):
        self.options = dict(options or {})
        self.path = Path(layout)
        self.layout = read_json(self.path)
        if self.layout.get('schema') != 'transparent3d_print_aruco_v1':
            raise ValueError('Cần layout bảng in transparent3d_print_aruco_v1.')
        self.K = intrinsics_matrix(intrinsics)
        self.distortion = np.asarray(intrinsics.get('coeffs', [0.]*5), np.float64)
        self.model = intrinsics.get('distortion_model', 'brown_conrady')
        self.points = {}
        for marker in self.layout['markers']:
            identity = int(marker['id'])
            points = np.asarray(marker['world_corners_mm'], np.float64)/1000.
            if identity in self.points or points.shape != (4, 3) or not np.isfinite(points).all() or np.any(np.abs(points[:, 2]) > 1e-8):
                raise ValueError('ID/corners bảng ArUco không hợp lệ; cần bảng phẳng z=0.')
            self.points[identity] = points
        if len(self.points) < 3:
            raise ValueError('Bảng pose cần ít nhất ba marker có vị trí đo trước.')
        dictionary_name = self.layout['dictionary']
        if not dictionary_name.startswith('DICT_') or not hasattr(cv2.aruco, dictionary_name):
            raise ValueError('Dictionary ArUco không được hỗ trợ.')
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, parameters)
        self.layout_sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.T_board_from_world = np.eye(4)
        if 'T_board_from_world' in self.options:
            self.T_board_from_world = validate_pose(self.options['T_board_from_world'])
            if not np.allclose(self.T_board_from_world[:3, 2], [0, 0, 1], atol=1e-6) or abs(self.T_board_from_world[2, 3]) > 1e-6:
                raise ValueError('World mặt bàn phải giữ z=0 và z-up của bảng; chỉ dịch XY/xoay yaw.')
        self.radius = float(self.options.get('radius_m', .15))
        self.height = float(self.options.get('height_m', .3))
        self.last_quality = {}

    def detect(self, image):
        corners, identities, _ = self.detector.detectMarkers(image)
        if identities is None:
            raise ValueError('Không thấy marker bảng; không tái dùng pose cũ.')
        if len(set(map(int, identities.ravel()))) != len(identities):
            raise ValueError('Có ID ArUco lặp trong ảnh; không xác định duy nhất bảng pose.')
        return {int(identity): np.asarray(corner, np.float64).reshape(4, 2)
                for corner, identity in zip(corners, identities.ravel()) if int(identity) in self.points}

    def solve(self, detections):
        ids = sorted(set(detections) & set(self.points))
        minimum = int(self.options.get('min_markers', 3))
        if minimum < 3 or len(ids) < minimum:
            raise ValueError(f'Cần ít nhất {max(3, minimum)} marker bảng độc lập, thấy {len(ids)}.')
        object_points = np.concatenate([self.points[i] for i in ids])
        image_points = np.concatenate([np.asarray(detections[i]).reshape(4, 2) for i in ids]).astype(np.float64)
        if not np.isfinite(image_points).all():
            raise ValueError('Corner marker không hữu hạn.')
        if cv2.contourArea(cv2.convexHull(image_points.astype(np.float32))) < self.options.get('min_image_hull_px2', 500.):
            raise ValueError('Marker quá nhỏ/cụm quá hẹp để ước lượng pose bảng.')
        normalized = camera_rays(image_points.reshape(-1, 1, 2), self.K, self.distortion, self.model)
        pixel_threshold = float(self.options.get('max_reprojection_px', 2.))
        # Marker-level deterministic RANSAC. OpenCV's minimal EPNP RANSAC is
        # unstable for some front-facing coplanar configurations. IPPE returns
        # both plane hypotheses; score whole markers and enforce cheirality.
        best = None
        pairs = list(combinations(range(len(ids)), 2))
        if len(pairs) > 64:
            pairs = [pairs[i] for i in np.linspace(0, len(pairs)-1, 64).astype(int)]
        for pair in pairs:
            subset = np.concatenate([np.arange(i*4, i*4+4) for i in pair])
            ok, rotations, translations, _ = cv2.solvePnPGeneric(object_points[subset], normalized[subset],
                np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
            if not ok:continue
            for rotation, translation in zip(rotations, translations):
                R = cv2.Rodrigues(rotation)[0]
                camera = object_points@R.T+translation.ravel()
                if np.any(camera[:, 2] <= .03) or (-R.T@translation.ravel())[2] <= .02:continue
                errors = np.linalg.norm(camera_pixels(camera, self.K, self.distortion, self.model)-image_points, axis=1)
                marker_good = np.max(errors.reshape(-1, 4), axis=1) <= 2*pixel_threshold
                score = (int(marker_good.sum()), -float(np.minimum(errors, 2*pixel_threshold).mean()))
                if best is None or score > best[0]:best = (score, rotation, translation, errors)
        if best is None or best[0][0] < minimum:
            raise ValueError('PnP marker không đủ inlier; kiểm tra bảng và camera.')
        _, rotation, translation, errors = best
        accepted = [i for j, i in enumerate(ids) if np.max(errors[j*4:j*4+4]) <= 2*pixel_threshold]
        if len(accepted) < minimum:
            raise ValueError('Quá ít marker nhất quán sau khi loại ngoại lai.')
        selected = np.concatenate([np.arange(ids.index(i)*4, ids.index(i)*4+4) for i in accepted])
        r, t = cv2.solvePnPRefineLM(object_points[selected], normalized[selected], np.eye(3), None, rotation, translation)
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
        if np.any((object_points[selected]@pose[:3, :3].T+pose[:3, 3])[:, 2] <= .03):
            raise ValueError('Nghiệm pose đặt bảng sau camera.')
        if (-pose[:3, :3].T@pose[:3, 3])[2] <= .02:
            raise ValueError('Camera ở mặt sau bảng in; nghiệm phẳng không phù hợp.')
        predicted = camera_pixels(object_points[selected]@pose[:3, :3].T+pose[:3, 3], self.K, self.distortion, self.model)
        rms = float(np.sqrt(np.mean(np.sum((predicted-image_points[selected])**2, axis=1))))
        # Independent corner residual from leave-one-marker-out fits. Two donor
        # markers provide eight coplanar correspondences; held marker is never fit.
        cross_errors = []
        for excluded in accepted:
            train = np.concatenate([np.arange(ids.index(i)*4, ids.index(i)*4+4) for i in accepted if i != excluded])
            test = np.arange(ids.index(excluded)*4, ids.index(excluded)*4+4)
            ok, rr, tt = cv2.solvePnP(object_points[train], normalized[train], np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                raise ValueError('Kiểm tra leave-one-marker-out thất bại.')
            uv = camera_pixels(object_points[test]@cv2.Rodrigues(rr)[0].T+tt.ravel(), self.K, self.distortion, self.model)
            cross_errors.extend(np.linalg.norm(uv-image_points[test], axis=1).tolist())
        cross_rms = float(np.sqrt(np.mean(np.square(cross_errors))))
        if rms > pixel_threshold or cross_rms > self.options.get('max_cross_marker_px', 3.):
            raise ValueError(f'Pose marker chưa đạt: RMS={rms:.2f}px, held-marker={cross_rms:.2f}px.')
        quality = {'method': 'aruco_board_multimarker_PnP_LOMO', 'pose_source': 'fiducial_board_estimated',
            'marker_ids': accepted, 'rejected_marker_ids': sorted(set(ids)-set(accepted)),
            'inliers': len(selected), 'matches': len(object_points), 'reprojection_rms_px': rms,
            'held_marker_reprojection_rms_px': cross_rms, 'pose_verified_for_mapping': True,
            'board_layout_sha256': self.layout_sha256, 'board_coordinate_units': 'meters',
            'metric_accuracy_independently_verified': False,
            'world_frame': 'board x-right y-up z-out; optionally translated to selected table centre',
            'T_board_from_world': self.T_board_from_world.tolist()}
        return validate_pose(pose@self.T_board_from_world), quality

    def initialize(self, image, center_pixel=None):
        self.T_board_from_world = np.eye(4)
        board_pose, quality = self.solve(self.detect(image))
        if center_pixel is not None:
            ray2 = camera_rays(np.asarray(center_pixel, np.float64).reshape(1, 1, 2), self.K, self.distortion, self.model)[0]
            ray = np.r_[ray2, 1.]@board_pose[:3, :3]
            origin = -board_pose[:3, :3].T@board_pose[:3, 3]
            if abs(ray[2]) < .05:
                raise ValueError('Tia chọn tâm quá xiên với mặt bảng.')
            distance = -origin[2]/ray[2]
            point = origin+distance*ray
            if distance <= 0 or np.linalg.norm(point[:2]) > 1.:
                raise ValueError('Tâm chọn không nằm trên vùng bảng hợp lệ.')
            self.T_board_from_world[:3, 3] = [point[0], point[1], 0.]
            board_pose = board_pose@self.T_board_from_world
        quality['T_board_from_world'] = self.T_board_from_world.tolist()
        self.last_quality = quality
        return board_pose, quality

    def track(self, image, depth=None):
        pose, quality = self.solve(self.detect(image))
        self.last_quality = quality
        return pose, quality


def export_board_poses(source, out, layout, options=None):
    source, out = Path(source), Path(out)
    if out.exists():
        raise ValueError('Pose output phải là thư mục mới; giữ nguyên frames.json nguồn.')
    if out.resolve() == source.resolve() or source.resolve() in out.resolve().parents:
        raise ValueError('Lưu pose riêng ở outputs/experiments, ngoài phiên quét gốc.')
    intrinsics = read_json(source/'intrinsics.json')
    records = read_json(source/'frames.json')
    tracker = ArucoBoardPose(layout, intrinsics, options)
    rows, failures = [], {}
    for record in records:
        row = dict(record)
        name = row['stem']
        if not isinstance(name, str) or Path(name).name != name or name in ('.', '..'):
            raise ValueError('Tên view không hợp lệ.')
        image = cv2.imread(str(source/'color'/(name+'.png')))
        try:
            if image is None:
                raise ValueError('Không đọc được RGB.')
            pose, quality = tracker.track(image)
            row.update(T_cam_from_world=pose.tolist(), pose_valid=True, pose_source='fiducial_board_estimated',
                       pose_quality=quality, original_pose_source=record.get('pose_source'),
                       pose_frame_id='aruco-board:'+tracker.layout_sha256+':'+hashlib.sha256(tracker.T_board_from_world.tobytes()).hexdigest())
        except (ValueError, cv2.error) as exc:
            failures[name] = str(exc)
            # A failed marker view is not mislabeled as fiducial pose.
            row.update(pose_valid=False, pose_quality=dict(reason=str(exc), method='aruco_board_failed'))
        rows.append(row)
    report = {'source': str(source.resolve()), 'board_layout_sha256': tracker.layout_sha256,
              'estimated': len(rows)-len(failures), 'failed': failures,
              'source_frames_sha256': hashlib.sha256((source/'frames.json').read_bytes()).hexdigest(),
              'pose_source': 'fiducial_board_estimated', 'metric_accuracy_verified': False,
              'world_transform': tracker.T_board_from_world.tolist()}
    write_json(out/'refined_frames.json', rows)
    write_json(out/'report.json', report)
    return report
