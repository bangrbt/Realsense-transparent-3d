"""Offline label sources with explicit confidence and provenance, no hand labels."""
from pathlib import Path
import hashlib
import cv2
import numpy as np
import open3d as o3d
from transparent3d.scene import read_json,write_json,write_image,intrinsics_matrix
from transparent3d.geometry import validate_pose,workspace_roi
from transparent3d.zero_label import session_features,save_sample,reference_mask,boundary_target


def mesh_labels(mesh,shape,pose,K,distortion=None):
    caster=o3d.t.geometry.RaycastingScene(nthreads=2)
    caster.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    h,w=shape;yy,xx=np.indices(shape,dtype=np.float32)
    xy=np.stack((xx,yy),-1).reshape(-1,1,2)
    uv=cv2.undistortPoints(xy,K,np.asarray(distortion if distortion is not None else np.zeros(5))).reshape(h,w,2)
    camera=np.concatenate((uv,np.ones((h,w,1))),-1)
    origin=-pose[:3,:3].T@pose[:3,3];directions=camera@pose[:3,:3]
    rays=np.concatenate((np.broadcast_to(origin,directions.shape),directions),-1).astype(np.float32)
    hit=caster.cast_rays(o3d.core.Tensor(rays),nthreads=2)
    z=hit['t_hit'].numpy();mask=np.isfinite(z)&(z>.01)
    normal=hit['primitive_normals'].numpy()@pose[:3,:3].T;normal[~mask]=0
    return mask,normal.transpose(2,0,1),np.where(mask,z,0).astype(np.float32)


def label_scene(directory,output,partition='train',reference=None,mesh_path=None,handheld=False,pose_file=None,source='sdf_pseudo'):
    if partition not in ('train','validation'):raise ValueError('Partition phải là train hoặc validation.')
    root=Path(directory);output=Path(output)
    if output.resolve()==root.resolve():raise ValueError('Lưu nhãn tự động ở output riêng, không ghi vào phiên gốc.')
    manifest_path=output/'dataset.json'
    manifest=read_json(manifest_path) if manifest_path.exists() else dict(format='transparent3d-zero-label-data-v1',samples={},split={'train':[],'validation':[]})
    records=read_json(pose_file or root/'frames.json');intr=read_json(root/'intrinsics.json');K=intrinsics_matrix(intr)
    volume=read_json(root/'workspace.json');scene_id=hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
    other='validation' if partition=='train' else 'train'
    if any(manifest['samples'][n].get('scene_id')==scene_id for n in manifest['split'][other]):
        raise ValueError('Một phiên không được đồng thời thuộc train và validation.')
    mesh=o3d.io.read_triangle_mesh(str(mesh_path)) if mesh_path else None
    if mesh is not None and not mesh.has_triangles():raise ValueError('Mesh tham chiếu rỗng.')
    refs=[]
    if reference is not None and Path(reference).is_dir():
        for r in read_json(Path(reference)/'frames.json'):
            if r.get('pose_valid'):refs.append(r)
        ref_intr=read_json(Path(reference)/'intrinsics.json')
        if not np.allclose(intrinsics_matrix(ref_intr),K):raise ValueError('Hai phiên bàn trống/vật cần cùng nội tại hoặc khử méo trước.')
    report={'created':[],'skipped':{},'manual_labels_used':False,'independent_ground_truth':source=='synthetic_geometry',
            'source':source,'source_scan_modified':False}
    for record in records:
        if not record.get('pose_valid',False):continue
        stem=record['stem'];name=f'{scene_id}_{stem}'
        if name in manifest['samples']:raise ValueError('Mẫu đã tồn tại; không ghi đè dataset.')
        image=cv2.imread(str(root/'color'/f'{stem}.png'));pose=validate_pose(record['T_cam_from_world'])
        features,_=session_features(root,record,records)
        roi=workspace_roi(image.shape[:2],pose,K,volume['radius_m'],volume['height_m'])
        meta={};valid=np.ones(image.shape[:2],np.float32)
        if mesh is not None:
            mask,normal,_=mesh_labels(mesh,image.shape[:2],pose,K,intr.get('coeffs'))
            normal_valid=mask.astype(np.float32)*(1. if source=='synthetic_geometry' else .2)
            meta['mesh_sha256']=hashlib.sha256(Path(mesh_path).read_bytes()).hexdigest()
        else:
            if reference is None:raise ValueError('Cần ảnh/phiên bàn trống hoặc mesh.')
            ref_path=Path(reference)
            if refs:
                center=-pose[:3,:3].T@pose[:3,3]
                nearest=min(refs,key=lambda r:np.linalg.norm(-np.asarray(r['T_cam_from_world'])[:3,:3].T@np.asarray(r['T_cam_from_world'])[:3,3]-center))
                ref_path=ref_path/'color'/f"{nearest['stem']}.png"
            ref=cv2.imread(str(ref_path))
            if ref is None or ref.shape!=image.shape:raise ValueError('Ảnh bàn trống không khớp RGB.')
            try:mask,confidence,meta=reference_mask(image,ref,roi,handheld)
            except ValueError as exc:report['skipped'][stem]=str(exc);continue
            valid=np.float32(confidence>.5);normal=None;normal_valid=None
            if valid[roi>0].mean()<.6:report['skipped'][stem]='Nền tham chiếu không đủ confidence';continue
            write_image(output/'confidence'/f'{name}.png',np.uint8(confidence*255))
            meta.update(reference_path=str(ref_path.resolve()),reference_sha256=hashlib.sha256(ref_path.read_bytes()).hexdigest())
        meta.update(pose_source=record.get('pose_source','unknown'),T_cam_from_world=pose.tolist(),
                    intrinsics_sha256=hashlib.sha256((root/'intrinsics.json').read_bytes()).hexdigest(),
                    image_sha256=hashlib.sha256(image.tobytes()).hexdigest())
        mask=np.uint8(mask>0)*255;write_image(output/'masks'/f'{name}.png',mask)
        write_image(output/'boundary'/f'{name}.png',np.uint8(boundary_target(mask)*255))
        row=save_sample(output,name,features,mask,normal,normal_valid,source=source,mask_valid=valid,
            scene_id=scene_id,source_scan=str(root.resolve()),source_view=stem,provenance=meta)
        manifest['samples'][name]=row;manifest['split'][partition].append(name);report['created'].append(name)
    write_json(manifest_path,manifest);write_json(output/f'{scene_id}_label_report.json',report);return report


def opaque_cloud(directory,limit_views=8):
    from transparent3d.calibration import unproject
    root=Path(directory);intr=read_json(root/'intrinsics.json');K=intrinsics_matrix(intr);records=read_json(root/'frames.json')
    volume=read_json(root/'workspace.json');points=[]
    valid=[r for r in records if r.get('pose_valid')]
    for i in np.linspace(0,max(len(valid)-1,0),min(limit_views,len(valid))).astype(int):
        record=valid[i];pose=validate_pose(record['T_cam_from_world'])
        z=cv2.imread(str(root/'depth_raw'/f"{record['stem']}.png"),-1)
        if z is None:continue
        excluded=workspace_roi(z.shape,pose,K,volume['radius_m']*1.2,volume['height_m']*1.1)
        yy,xx=np.indices(z.shape);keep=(z>0)&(excluded==0)&(yy%4==0)&(xx%4==0)
        camera=unproject(np.c_[xx[keep],yy[keep]],z[keep]*intr['depth_scale'],K,intr.get('coeffs'))
        points.append((camera-pose[:3,3])@pose[:3,:3])
    if not points:raise ValueError('Không đủ depth nền đục để căn hai phiên.')
    cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(points)))
    return cloud.voxel_down_sample(.006)


def align_coated(coated,transparent,reference_mesh,output):
    """Background ORB + table frames + rigid metric ICP; no scale fitting."""
    from transparent3d.pose_refinement import extract_features,match_pair
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    roots=[Path(coated),Path(transparent)];intrs=[read_json(p/'intrinsics.json') for p in roots]
    K=intrinsics_matrix(intrs[0]);D=np.asarray(intrs[0].get('coeffs',[0.]*5))
    if not np.allclose(K,intrinsics_matrix(intrs[1])):raise ValueError('Căn ORB cần cùng nội tại; rectify hai phiên trước.')
    groups=[]
    for root,intr in zip(roots,intrs):
        records=[r for r in read_json(root/'frames.json') if r.get('pose_valid')]
        volume=read_json(root/'workspace.json');features=[]
        for record in records[::max(1,len(records)//4)][:4]:
            name=record['stem'];image=cv2.imread(str(root/'color'/f'{name}.png'));depth=cv2.imread(str(root/'depth_raw'/f'{name}.png'),-1)
            pose=validate_pose(record['T_cam_from_world']);mask=workspace_roi(image.shape[:2],pose,K,volume['radius_m']*1.2,volume['height_m']*1.1)
            try:features.append((extract_features(name,image,depth,mask,K,D,intr['depth_scale'],3000,'orb'),pose))
            except ValueError:continue
        groups.append(features)
    candidates=[]
    for a,pa in groups[0]:
        for b,pb in groups[1]:
            try:
                edge=match_pair(a,b,K,D)
                candidates.append((edge['validation_median_px'],np.linalg.inv(pb)@edge['T']@pa))
            except (ValueError,cv2.error):continue
    if not candidates:raise ValueError('Không có matching ORB nền đáng tin giữa hai phiên.')
    initial=min(candidates,key=lambda row:row[0])[1]
    source,target=opaque_cloud(coated),opaque_cloud(transparent)
    result=o3d.pipelines.registration.registration_icp(source,target,.025,initial,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False))
    transform=validate_pose(result.transformation)
    tilt=np.degrees(np.arccos(np.clip(transform[2,2],-1,1)))
    if result.fitness<.5 or result.inlier_rmse>.012 or tilt>5 or abs(transform[2,3])>.02:
        raise ValueError('Căn hai phiên không qua kiểm tra overlap/mặt bàn; không tạo GT giả.')
    mesh=o3d.io.read_triangle_mesh(str(reference_mesh));mesh.transform(transform)
    if not mesh.has_triangles():raise ValueError('Mesh coated rỗng.')
    o3d.io.write_triangle_mesh(str(output/'aligned_reference.ply'),mesh)
    report=dict(T_transparent_world_from_coated_world=transform.tolist(),scale=1.,fitness=result.fitness,
                inlier_rmse_m=result.inlier_rmse,table_tilt_deg=float(tilt),method='background_ORB_table_frames_rigid_ICP',
                coated_surface_is_independent_metrology=False,warning='Coating thickness and depth reconstruction errors remain.')
    write_json(output/'alignment.json',report);return report
