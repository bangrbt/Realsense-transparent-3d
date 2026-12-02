"""Acquisition geometry diagnostics, not a claim of reconstruction accuracy."""
import numpy as np
from transparent3d.geometry import validate_pose


def geometry_view_split(views, holdout_stride):
    """A pose update or rejected observation cannot move another frame into test."""
    heldout = []
    if holdout_stride and len(views) >= 10:
        heldout = [i for i, view in enumerate(views)
                   if (view.sequence_index if view.sequence_index is not None else i)
                   % holdout_stride == holdout_stride - 1]
    centers = np.array([-v.pose[:3, :3].T @ v.pose[:3, 3] for v in views])
    norms = np.linalg.norm(centers, axis=1, keepdims=True)
    if np.any(norms < 1e-6):
        raise ValueError('Camera trùng gốc vùng quét; cần kiểm tra pose.')
    directions = centers / norms
    training = []
    for index, direction in enumerate(directions):
        if index not in heldout and not any(direction @ directions[j] > np.cos(np.radians(5)) for j in training):
            training.append(index)
    return training, heldout


def reconstruction_quality(per_view, workspace_edge_touched, estimated_poses, watertight=None, self_intersecting=None,
                           support_z_bounds_mm=None):
    """Flag geometric evidence needing review; never convert IoU to mm."""
    fitted = {name: row for name, row in per_view.items() if row['split'] != 'duplicate_direction_not_trained'}
    poor = [name for name, row in fitted.items() if row['iou'] < .5]
    test = [row['iou'] for row in fitted.values() if row['split'] == 'held_out_view']
    reasons = []
    if workspace_edge_touched:
        reasons.append('Bề mặt chạm biên thể tích quét; có thể bị cắt.')
    if self_intersecting:
        reasons.append('Mesh có mặt tự giao nhau; cần kiểm tra hình học.')
    if watertight is False:
        reasons.append('Mesh chưa kín; kiểm tra vùng quét và các lỗ bất thường.')
    if support_z_bounds_mm is not None:
        if support_z_bounds_mm[0]<-3:
            reasons.append('Đáy vật còn xuyên mặt bàn trên 3 mm.')
        if support_z_bounds_mm[0]>5:
            reasons.append('Vật chưa tiếp xúc mặt bàn trong hệ tọa độ quét.')
    if len(poor) > .1 * len(fitted):
        reasons.append('Trên 10% góc có IoU dưới 0,5; cần kiểm tra pose và silhouette.')
    if test and np.mean(test) < .8:
        reasons.append('Silhouette ở góc giữ lại chưa đạt IoU trung bình 0,8.')
    if not test:
        reasons.append('Chưa có góc giữ riêng để đánh giá.')
    return {'status': 'needs_review' if reasons else 'silhouette_checks_passed',
            'reasons': reasons, 'low_iou_views': poor,
            'thresholds_are_project_heuristics': True,
            'estimated_poses': bool(estimated_poses),
            'metric_accuracy_verified': False,
            'note': 'Passing silhouette checks does not verify 3D surface accuracy, concavities or dimensions.'}


def capture_quality(poses, height):
    if not poses: return {'views':0,'recommended_views':50}
    poses = [validate_pose(p) for p in poses]
    centers = np.array([-p[:3,:3].T@p[:3,3] for p in poses])
    relative = centers-np.array([0.,0.,height*.5])
    azimuth = np.sort(np.degrees(np.arctan2(relative[:,1],relative[:,0]))%360)
    gaps = np.diff(np.r_[azimuth,azimuth[0]+360]); index = np.argmax(gaps)
    elevation = np.degrees(np.arctan2(relative[:,2],np.linalg.norm(relative[:,:2],axis=1)))
    return {'views':len(poses),'recommended_views':50,'max_azimuth_gap_deg':float(gaps[index]),
            'suggested_next_azimuth_deg':float((azimuth[index]+gaps[index]/2)%360),
            'elevation_range_deg':[float(elevation.min()),float(elevation.max())],
            'distance_to_volume_center_m':[float(v) for v in [np.linalg.norm(relative,axis=1).min(),np.linalg.norm(relative,axis=1).max()]],
            'multiple_elevations':bool(np.ptp(elevation)>=15),
            'azimuth_coverage_adequate':bool(len(poses)>=12 and gaps[index]<=45),
            'note':'Capture coverage is not metric accuracy. Use multiple heights and revisit the first view.'}
