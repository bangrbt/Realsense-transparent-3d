"""Read-only capture audit and a concrete plan for the next camera views."""
from pathlib import Path
import csv
import cv2
import numpy as np
from transparent3d.scene import read_json,write_json,intrinsics_matrix
from transparent3d.geometry import workspace_roi,validate_pose
from transparent3d.quality import capture_quality
from transparent3d.acquisition import frame_quality


def audit_capture(directory,output,config,pose_file=None):
    root=Path(directory);output=Path(output)
    if output.resolve()==root.resolve() or root.resolve() in output.resolve().parents:
        raise ValueError('Lưu báo cáo ở outputs/, tách khỏi dữ liệu quét gốc.')
    if output.exists() and any(output.iterdir()):raise ValueError('Use a fresh report directory; earlier reports are preserved')
    records=read_json(pose_file or root/'frames.json');intr=read_json(root/'intrinsics.json')
    volume=read_json(root/'workspace.json');K=intrinsics_matrix(intr);rows=[];poses=[];rejected={}
    for record in records:
        name=record.get('stem','')
        if not name or Path(name).name!=name or name in ('.','..'):rejected[str(name)]='Invalid frame name';continue
        if not record.get('pose_valid'):rejected[name]='Pose không hợp lệ';continue
        image=cv2.imread(str(root/'color'/f'{name}.png'));depth=cv2.imread(str(root/'depth_raw'/f'{name}.png'),-1)
        if image is None:rejected[name]='Thiếu RGB';continue
        try:
            pose=validate_pose(record['T_cam_from_world']);roi=workspace_roi(image.shape[:2],pose,K,volume['radius_m'],volume['height_m'])
        except (ValueError,KeyError,TypeError) as exc:rejected[name]=str(exc);continue
        q=frame_quality(image,roi)
        outside=roi==0
        fraction=float((depth[outside]>0).mean()) if depth is not None and depth.shape==roi.shape and outside.any() else None
        rows.append({'view':name,**q,'opaque_background_depth_valid_fraction':fraction,
            'pose_source':record.get('pose_source'),'capture_controls':record.get('capture_controls',intr.get('capture_controls'))})
        poses.append(pose)
    quality=capture_quality(poses,float(volume['height_m']),config.get('capture',{}));plan=quality['capture_plan'];issues=[]
    if quality.get('missing_cavity_high_views',True):
        issues.append('Thiếu góc nhìn cao 60–85° phía trên mặt bàn để quan sát lòng vật; chưa xác nhận hốc trong hoặc độ dày.')
    if quality.get('max_azimuth_gap_deg',360)>45:
        issues.append(f"Thiếu vùng phương vị lớn nhất {quality.get('max_azimuth_gap_deg',360):.1f}°; thu thêm phía còn lại.")
    for elevation,count,target in zip(plan['elevation_levels_deg'],plan['ring_covered_cells'],plan['ring_azimuth_sectors']):
        if count<target:issues.append(f'Vòng {elevation:.0f}° mới phủ {count}/{target} ô; bổ sung góc ở độ cao này.')
    blurred=[r['view'] for r in rows if r.get('roi_laplacian_variance',0)<config.get('capture',{}).get('min_sharpness',20)]
    clipped=[r['view'] for r in rows if r.get('projected_workspace_touches_image')]
    weak_depth=[r['view'] for r in rows if r['opaque_background_depth_valid_fraction'] is not None and r['opaque_background_depth_valid_fraction']<.6]
    missing_depth=[r['view'] for r in rows if r['opaque_background_depth_valid_fraction'] is None]
    if blurred:issues.append(f'{len(blurred)} góc có vùng quét ít nét; kiểm tra blur và tương phản, không suy ra blur chỉ từ nền phòng.')
    if clipped:issues.append(f'{len(clipped)} góc có thể tích ROI chạm mép ảnh; kiểm tra vật có bị cắt không.')
    if weak_depth:issues.append(f'{len(weak_depth)} góc có ít depth nền đục; kiểm tra cự ly, ánh sáng và mặt bàn.')
    if missing_depth:issues.append(f'{len(missing_depth)} góc thiếu depth phù hợp hoặc không có nền ngoài ROI để kiểm tra.')
    report={'scene':str(root),'pose_file':str(pose_file or root/'frames.json'),'capture_quality':quality,
        'per_view':rows,'rejected':rejected,'issues':issues,'blur_or_low_texture_views':blurred,
        'workspace_clipped_views':clipped,'weak_background_depth_views':weak_depth,
        'missing_depth_or_background_views':missing_depth,
        'manual_labels_used':False,'images_depth_poses_labels_modified':False,
        'metric_3D_accuracy_verified':False,'scope':'Capture evidence only. ROI sharpness also depends on texture; angular coverage does not prove metric accuracy.'}
    output.mkdir(parents=True,exist_ok=True)
    from transparent3d.capture_qc import extend_report
    extend_report(root,output,records,intr,report,config.get('capture',{}))
    write_json(output/'capture_report.json',report)
    with (output/'views.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['view','roi_laplacian_variance','opaque_background_depth_valid_fraction','projected_workspace_touches_image'])
        writer.writeheader()
        for row in rows:writer.writerow({key:row.get(key) for key in writer.fieldnames})
    plot_plan(plan,output/'capture_plan.png')
    return report


def plot_plan(plan,path):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(12,4),constrained_layout=True);FigureCanvasAgg(fig)
    for i,(elevation,counts) in enumerate(zip(plan['elevation_levels_deg'],plan['counts']),1):
        ax=fig.add_subplot(1,len(plan['counts']),i,projection='polar');width=2*np.pi/len(counts)
        theta=np.arange(len(counts))*width
        ax.bar(theta,np.ones(len(counts)),width=width*.9,color=['#555555' if n else '#eeeeee' for n in counts],edgecolor='black',linewidth=.3)
        ax.set_yticks([]);ax.set_title(f'Elevation {elevation:.0f}°: {sum(n>0 for n in counts)}/{len(counts)} cells')
        ax.set_theta_zero_location('N');ax.set_theta_direction(-1)
    fig.suptitle('Azimuth relative to the first view · Dark = observed · Light = missing\nCapture coverage is not 3D accuracy')
    fig.savefig(path,dpi=140)
