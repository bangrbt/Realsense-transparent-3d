"""Mask/mesh consistency is QC, not independent accuracy or a reviewed label."""
import copy
from pathlib import Path
import hashlib
import numpy as np
from transparent3d.scene import write_json
from transparent3d.auto_labels import mesh_labels
from transparent3d.quality import geometry_view_split


def coverage(views):
    if not views:return dict(views=0,max_azimuth_gap_deg=360.,high_elevation_views=0)
    centers=np.array([-v.pose[:3,:3].T@v.pose[:3,3] for v in views])
    az=np.sort(np.degrees(np.arctan2(centers[:,1],centers[:,0]))%360)
    elevation=np.degrees(np.arctan2(centers[:,2],np.linalg.norm(centers[:,:2],axis=1)))
    return dict(views=len(views),max_azimuth_gap_deg=float(np.diff(np.r_[az,az[0]+360]).max()),
                high_elevation_views=int(((elevation>=60)&(elevation<=85)).sum()))


def classify_iou(iou,options=None):
    options=options or {};accept=float(options.get('accept_iou',.9));drop=float(options.get('drop_iou',.75))
    if not 0<=drop<accept<=1:raise ValueError('Ngưỡng Auto-QC cần 0 ≤ drop < accept ≤ 1.')
    if not np.isfinite(iou) or not 0<=iou<=1:raise ValueError('IoU Auto-QC phải hữu hạn trong [0,1].')
    if iou>=accept:return 'auto_accept'
    if iou<drop:return 'auto_drop'
    return 'warning'


def check_scene(scene,mesh,options=None,output=None,mesh_path=None):
    options=options or {};rows={};kept=[]
    if not mesh.has_triangles():raise ValueError('Auto-QC cần mesh coarse có tam giác.')
    _,heldout=geometry_view_split(scene.views,int(options.get('holdout_stride',5)))
    for index,view in enumerate(scene.views):
        predicted,_,_=mesh_labels(mesh,view.mask.shape,view.pose,scene.K)
        truth=view.mask>0;known=np.ones_like(truth) if view.valid_mask is None else view.valid_mask>0
        iou=float((truth&predicted&known).sum()/max(1,((truth|predicted)&known).sum()))
        status=classify_iou(iou,options)
        rows[view.name]=dict(iou=iou,status=status,mask_sha256=hashlib.sha256(view.mask.tobytes()).hexdigest(),
            pose_sha256=hashlib.sha256(view.pose.tobytes()).hexdigest(),human_reviewed=False,
            source_context_sha256=view.provenance.get('context_sha256'),
            retained_for_heldout_evaluation=index in heldout,
            excluded_from_optimization=status=='auto_drop' or index in heldout)
        if status!='auto_drop' or index in heldout:
            retained=copy.copy(view);retained.geometry_holdout=index in heldout;kept.append(retained)
    before,after=coverage(scene.views),coverage(kept);warnings=[]
    train_ids,_=geometry_view_split(kept,int(options.get('holdout_stride',5))) if kept else ([],[])
    optimization_after=coverage([kept[i] for i in train_ids])
    if optimization_after['views']<int(options.get('min_views',6)):warnings.append('Sau Auto-QC không đủ số góc train độc lập an toàn.')
    if optimization_after['max_azimuth_gap_deg']>float(options.get('max_gap_deg',120)):warnings.append('Sau Auto-QC còn khoảng trống phương vị quá lớn ở tập train.')
    if after['high_elevation_views']==0:warnings.append('Thiếu góc cao 60–85° để quan sát lòng vật; chưa xác nhận hốc trong.')
    safe=optimization_after['views']>=int(options.get('min_views',6)) and optimization_after['max_azimuth_gap_deg']<=float(options.get('max_gap_deg',120))
    report=dict(method='mask_vs_backprojected_mesh_consistency',views=rows,before=before,after=after,
                optimization_after=optimization_after,warnings=warnings,safe_to_optimize=safe,independent_accuracy_verified=False,
                consistency_may_be_in_sample=True,auto_accept_means_human_reviewed=False,
                heldout_evaluation_views_never_removed=True,
                mesh_sha256=hashlib.sha256(Path(mesh_path).read_bytes()).hexdigest() if mesh_path else None)
    result=copy.copy(scene);result.views=kept
    if output:write_json(output,report)
    return result,report
