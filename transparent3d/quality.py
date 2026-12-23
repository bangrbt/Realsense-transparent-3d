"""Acquisition geometry diagnostics, not a claim of reconstruction accuracy."""
import numpy as np
from transparent3d.geometry import validate_pose


def reconstruction_preflight(poses,max_gap_deg=120.,allow_incomplete=False):
    if not 30<=max_gap_deg<=180:raise ValueError('Ngưỡng gap tái tạo cần thuộc [30,180] độ.')
    centers=np.array([-validate_pose(p)[:3,:3].T@np.asarray(p)[:3,3] for p in poses])
    if len(centers)<3:raise ValueError('Cần ít nhất ba vị trí camera.')
    azimuth=np.sort(np.degrees(np.arctan2(centers[:,1],centers[:,0]))%360)
    gap=float(np.diff(np.r_[azimuth,azimuth[0]+360]).max());incomplete=gap>max_gap_deg+2.
    report=dict(max_azimuth_gap_deg=gap,max_allowed_gap_deg=max_gap_deg,numerical_tolerance_deg=2.,
                mode='partial_coverage_diagnostic' if incomplete else 'coverage_checked',minimum_azimuth_coverage_passed=not incomplete,
                partial_run_explicitly_requested=bool(allow_incomplete and incomplete))
    if incomplete and not allow_incomplete:
        raise ValueError(f'Thiếu góc nhìn: gap phương vị {gap:.1f}° vượt {max_gap_deg:.0f}°. Chụp thêm phía còn thiếu; chưa chạy tái tạo hoàn chỉnh. Lượt chẩn đoán thiếu góc phải bật allow-incomplete-coverage tường minh.')
    return report


def capture_plan(poses,height,options=None):
    """Coverage guide, not an accuracy estimate; azimuth is relative to view 1."""
    options=options or {};levels=np.asarray(options.get('elevation_levels_deg',[20.,40.,60.]),float)
    sizes=options.get('ring_azimuth_sectors',[options.get('azimuth_sectors',24)]*len(levels))
    tolerance=float(options.get('elevation_tolerance_deg',10.))
    ranges=options.get('elevation_ranges_deg')
    if not 1<=len(levels)<=8 or len(sizes)!=len(levels) or not np.isfinite(levels).all() or any(not isinstance(n,int) or not 4<=n<=72 for n in sizes):
        raise ValueError('Invalid elevation rings or azimuth sectors (4–72 per ring)')
    if ranges is not None and (np.asarray(ranges).shape!=(len(levels),2) or not np.isfinite(ranges).all() or any(a>b for a,b in ranges)):
        raise ValueError('Invalid elevation ranges')
    reference=options.get('elevation_reference','volume_center')
    if reference not in ('volume_center','table_origin'):raise ValueError('Unknown elevation reference')
    counts=[np.zeros(n,int) for n in sizes];anchor=0.
    centers=np.array([-validate_pose(p)[:3,:3].T@np.asarray(p)[:3,3] for p in poses])
    if len(centers):
        relative=centers-np.array([0.,0.,height*.5 if reference=='volume_center' else 0.])
        azimuth=np.degrees(np.arctan2(relative[:,1],relative[:,0]))%360;anchor=float(options.get('anchor_world_azimuth_deg',azimuth[0]))%360
        elevation=np.degrees(np.arctan2(relative[:,2],np.linalg.norm(relative[:,:2],axis=1)))
        for az,el in zip(azimuth,elevation):
            ring=int(np.argmin(abs(levels-el)))
            eligible=(ranges[ring][0]<=el<=ranges[ring][1]) if ranges is not None else abs(levels[ring]-el)<=tolerance
            if eligible:
                n=sizes[ring];sector=int(np.floor(((az-anchor)%360)/(360/n)+.5))%n
                counts[ring][sector]+=1
    observed=[c>0 for c in counts];ring_counts=[int(o.sum()) for o in observed]
    missing=[dict(ring=i+1,elevation_deg=float(levels[i]),relative_azimuth_deg=float(j*360/sizes[i]))
             for i,o in enumerate(observed) for j in np.flatnonzero(~o)]
    next_view=None
    if missing:
        ring=min((i for i,o in enumerate(observed) if not o.all()),key=lambda i:ring_counts[i]/sizes[i])
        candidates=np.flatnonzero(~observed[ring]);covered=np.flatnonzero(observed[ring]);n=sizes[ring]
        if len(covered):
            distances=abs(candidates[:,None]-covered[None]);distances=np.minimum(distances,n-distances)
            sector=int(candidates[np.argmax(distances.min(1))])
        else:sector=int(candidates[0])
        az=float(sector*360/n)
        next_view=dict(relative_azimuth_deg=az,world_azimuth_deg=float((az+anchor)%360),elevation_deg=float(levels[ring]),ring=ring+1)
    return dict(azimuth_sectors=int(options.get('azimuth_sectors',24)),ring_azimuth_sectors=list(sizes),
        elevation_levels_deg=levels.tolist(),elevation_ranges_deg=ranges,elevation_reference=reference,
        elevation_tolerance_deg=tolerance,anchor_world_azimuth_deg=anchor,covered_cells=sum(ring_counts),target_cells=sum(sizes),
        ring_covered_cells=ring_counts,counts=[c.tolist() for c in counts],complete=not bool(missing),
        missing_views=missing,suggested_next_view=next_view,accuracy_probability=False,
        note='Independent angular cells, not raw frame count or guaranteed 3D accuracy.')


def geometry_view_split(views, holdout_stride):
    """A pose update or rejected observation cannot move another frame into test."""
    heldout = []
    if holdout_stride and views and all(getattr(v,'geometry_holdout',None) is not None for v in views):
        heldout=[i for i,v in enumerate(views) if v.geometry_holdout]
    elif holdout_stride and len(views) >= 10:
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
                           support_z_bounds_mm=None, capture_information=None):
    """Flag geometric evidence needing review; never convert IoU to mm."""
    fitted = {name: row for name, row in per_view.items() if row['split'] != 'duplicate_direction_not_trained'}
    poor = [name for name, row in fitted.items() if row['iou'] < .5]
    test = [row['iou'] for row in fitted.values() if row['split'] == 'held_out_view']
    reasons = []
    if capture_information is not None:
        if not capture_information.get('azimuth_coverage_adequate',False):
            reasons.append('Chưa phủ đủ quanh vật; bổ sung phía có khoảng trống phương vị trước khi kết luận hình học.')
        if not capture_information.get('multiple_elevations',False):
            reasons.append('Các vị trí camera còn gần cùng độ cao; bổ sung vòng thấp và cao để ràng buộc hình dạng.')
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


def capture_quality(poses, height,options=None):
    plan=capture_plan(poses,height,options)
    if not poses: return {'views':0,'recommended_views':plan['target_cells'],'capture_plan':plan}
    poses = [validate_pose(p) for p in poses]
    centers = np.array([-p[:3,:3].T@p[:3,3] for p in poses])
    relative = centers-np.array([0.,0.,height*.5])
    azimuth = np.sort(np.degrees(np.arctan2(relative[:,1],relative[:,0]))%360)
    gaps = np.diff(np.r_[azimuth,azimuth[0]+360]); index = np.argmax(gaps)
    elevation = np.degrees(np.arctan2(relative[:,2],np.linalg.norm(relative[:,:2],axis=1)))
    above_table=np.degrees(np.arctan2(centers[:,2],np.linalg.norm(centers[:,:2],axis=1)))
    high=((above_table>=60)&(above_table<=85))
    return {'views':len(poses),'recommended_views':plan['target_cells'],'capture_plan':plan,'max_azimuth_gap_deg':float(gaps[index]),
            'suggested_next_azimuth_deg':float((azimuth[index]+gaps[index]/2)%360),
            'elevation_range_deg':[float(elevation.min()),float(elevation.max())],
            'above_table_elevation_range_deg':[float(above_table.min()),float(above_table.max())],
            'cavity_high_elevation_views':int(high.sum()),'missing_cavity_high_views':not bool(high.any()),
            'distance_to_volume_center_m':[float(v) for v in [np.linalg.norm(relative,axis=1).min(),np.linalg.norm(relative,axis=1).max()]],
            'multiple_elevations':bool(np.ptp(elevation)>=15),
            'azimuth_coverage_adequate':bool(len(poses)>=12 and gaps[index]<=45),
            'note':'Capture coverage is not metric accuracy. Use multiple heights and revisit the first view.'}
