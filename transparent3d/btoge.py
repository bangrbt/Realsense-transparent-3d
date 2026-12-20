"""B-TOGE data adapter: one physical object, measured RGB-D and robot cameras.

Publisher meshes are reference data, never SDF initialization or fit targets.
No external network, backbone, checkpoint or marker detector is downloaded.
"""
from pathlib import Path
import re
import hashlib
import zipfile
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from transparent3d.public_data import HTTPRangeFile,extract_members
from transparent3d.scene import read_json,write_json
from transparent3d.geometry import validate_pose

SOURCE='https://researchdata.tuwien.at/records/3b85h-y6t96'
ARCHIVE=SOURCE+'/files/depth-estimation-of-transparent-objects.zip?download=1'
PREFIX='depth-estimation-of-transparent-objects/'


def single_object(library,annotations):
    if not isinstance(annotations,list) or len(annotations)!=1:raise ValueError('Bộ test này cần đúng một vật trong metadata cảnh gốc.')
    entry=annotations[0];matches=[r for r in library if str(r['id'])==str(entry['id'])]
    if len(matches)!=1:raise ValueError('Object ID không duy nhất trong thư viện nguồn.')
    obj=matches[0];mesh=Path(obj['mesh'])
    if mesh.is_absolute() or '..' in mesh.parts or mesh.suffix!='.ply':raise ValueError('Mesh tham chiếu nguồn không hợp lệ.')
    scale=float(obj['scale'])
    if not np.isfinite(scale) or scale<=0:raise ValueError('Scale nguồn phải dương, đổi mesh sang mét.')
    pose=validate_pose(np.array(entry['pose'],float).reshape(4,4))
    return obj,pose


def camera_records(path):
    rows=np.loadtxt(path,ndmin=2)
    if rows.shape[1]!=8 or not np.isfinite(rows).all():raise ValueError('Pose camera cần TUM id tx ty tz qx qy qz qw.')
    result={}
    for row in rows:
        name=int(row[0])
        if row[0]!=int(row[0]) or name in result:raise ValueError('Frame ID TUM phải là số nguyên duy nhất.')
        q=row[4:];length=np.linalg.norm(q)
        if abs(length-1)>.001:raise ValueError('Quaternion camera không chuẩn hóa.')
        world_from_camera=np.eye(4);world_from_camera[:3,:3]=Rotation.from_quat(q).as_matrix();world_from_camera[:3,3]=row[1:4]
        result[name]=np.linalg.inv(validate_pose(world_from_camera))
    return result


def fetch_single(output,scene='j_002',progress=None):
    if not re.fullmatch(r'[jnpv]_\d{3}',scene):raise ValueError('Tên scene B-TOGE không hợp lệ.')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    reader=HTTPRangeFile(ARCHIVE,budget=320*1024**2)
    with zipfile.ZipFile(reader) as archive:
        base=PREFIX+f'scenes/{scene}/'
        metadata=[PREFIX+'objects/object_library.yaml']+[base+n for n in ('poses.yaml','camera_d435.yaml','groundtruth_handeye.txt','associations.txt')]
        if base+'groundtruth.txt' in archive.namelist():metadata.append(base+'groundtruth.txt')
        files=extract_members(archive,metadata,output)
        library=yaml.safe_load((output/metadata[0]).read_text());annotations=yaml.safe_load((output/base/'poses.yaml').read_text())
        obj,_=single_object(library,annotations)
        names=sorted(n for n in archive.namelist() if n.startswith(base+'rgb/') and n.endswith('.png'))
        depths=sorted(n for n in archive.namelist() if n.startswith(base+'depth/') and n.endswith('.png'))
        if len(names)<32 or {Path(n).stem for n in names}!={Path(n).stem for n in depths}:raise ValueError('Thiếu chuỗi RGB-D nhiều góc khớp frame ID.')
        selected=names+depths+[PREFIX+'objects/'+obj['mesh']]
        reader.prefetch_members(archive,selected,output,workers=4,progress=progress)
        files+=extract_members(archive,selected,output)
    result=dict(dataset_id='btoge',source_url=SOURCE,doi='10.48436/3b85h-y6t96',license='CC-BY-4.0',
        archive_url=ARCHIVE,archive_bytes=reader.size,network_bytes=reader.transferred,scene=scene,physical_objects=1,
        object=obj,views=len(names),all_source_views_kept=True,files=files,
        role='fixed-checkpoint evaluation only; no MaskNet training or threshold tuning',
        reference_mesh_role='publisher scanned mesh for evaluation and projected reference masks only; never SDF input',
        external_pretrained_weights_downloaded=False)
    write_json(output/'provenance.json',result);return result


def measured_table(folder,poses,K):
    """Strict measured-depth fits in the publisher's robot world, no GT mesh/mask."""
    import cv2
    from transparent3d.calibration import unproject
    from transparent3d.support_plane import fit_plane
    files=sorted((folder/'depth').glob('*.png'));candidates=[]
    for index in np.unique(np.linspace(0,len(files)-1,min(12,len(files))).astype(int)):
        path=files[index];pose=poses[int(path.stem)];depth=cv2.imread(str(path),-1)
        yy,xx=np.mgrid[0:depth.shape[0]:6,0:depth.shape[1]:6];z=depth[yy,xx].astype(float)*.001
        valid=(z>.1)&(z<2.)
        try:plane=fit_plane(unproject(np.c_[xx[valid],yy[valid]],z[valid],K),pose[:3,2])
        except ValueError:continue
        n=np.array(plane['normal_camera']);nw=pose[:3,:3].T@n;dw=plane['camera_height_m']+float(n@pose[:3,3])
        candidates.append(dict(plane,normal_world=nw.tolist(),offset_world_m=dw,view=path.stem))
    if len(candidates)<3:raise ValueError('Ít hơn ba quan sát bàn đủ chuẩn; không bù bằng GT mesh/mask.')
    normals=np.array([r['normal_world'] for r in candidates]);d=np.array([r['offset_world_m'] for r in candidates])
    agree=(normals@normals.T>np.cos(np.radians(5)))&(abs(d[:,None]-d[None,:])<.015)
    keep=agree[int(np.argmax(agree.sum(1)))]
    if keep.sum()<3:raise ValueError('Plane depth và pose robot không đồng thuận ít nhất ba góc.')
    n=normals[keep].mean(0);n/=np.linalg.norm(n)
    return dict(normal_world=n.tolist(),offset_world_m=float(np.median(d[keep])),
        measured_views=[r for r,k in zip(candidates,keep) if k],no_GT_mask_or_mesh_used=True,
        depth_scale_m=.001,depth_unit_source='3D-DAT dataset convention: OpenNI uint16 millimetres',
        depth_format_reference='https://github.com/markus-suchi/3D-DAT',multiview_metric_plane_audited=True)


def import_single(source,output,radius=.06,height=.20):
    import shutil
    import cv2
    import open3d as o3d
    from transparent3d.geometry import workspace_roi
    from transparent3d.quality import capture_quality
    from transparent3d.evaluation import raycast_silhouettes
    source=Path(source);output=Path(output)
    if output.exists():raise ValueError('Chọn session mới; không ghi đè input/nhãn/kết quả.')
    provenance=read_json(source/'provenance.json');scene=provenance['scene'];base=source/PREFIX;folder=base/'scenes'/scene
    library=yaml.safe_load((base/'objects/object_library.yaml').read_text());obj,object_pose=single_object(library,yaml.safe_load((folder/'poses.yaml').read_text()))
    camera=yaml.safe_load((folder/'camera_d435.yaml').read_text());K=np.array(camera['camera_matrix'],float).reshape(3,3)
    poses=camera_records(folder/'groundtruth_handeye.txt');images=sorted((folder/'rgb').glob('*.png'))
    if {int(p.stem) for p in images}!=set(poses):raise ValueError('RGB và TUM không cùng tập ID; không nội suy hoặc tạo quỹ đạo.')
    table=measured_table(folder,poses,K);n=np.array(table['normal_world']);d=table['offset_world_m']
    origin=object_pose[:3,3]-n*(n@object_pose[:3,3]+d)
    right=np.array([1.,0,0])-n*n[0];right/=np.linalg.norm(right)
    world_from_scan=np.eye(4);world_from_scan[:3,:3]=np.column_stack((right,np.cross(n,right),n));world_from_scan[:3,3]=origin
    transformed={name:validate_pose(pose@world_from_scan) for name,pose in poses.items()}
    output.mkdir(parents=True)
    for name in ('color','depth_raw','roi','labels'):(output/name).mkdir()
    records=[];source_hashes={}
    for index,path in enumerate(images):
        name=path.stem;image=cv2.imread(str(path));depth=folder/'depth'/path.name;raw=cv2.imread(str(depth),-1)
        if image is None or raw is None or image.shape[:2]!=raw.shape or raw.dtype!=np.uint16:raise ValueError('B-TOGE RGB/depth không khớp hoặc depth không uint16.')
        if image.shape[:2]!=(camera['image_height'],camera['image_width']):raise ValueError('RGB không khớp K nguồn.')
        pose=transformed[int(name)];shutil.copy2(path,output/'color'/path.name);shutil.copy2(depth,output/'depth_raw'/path.name)
        roi=workspace_roi(raw.shape,pose,K,radius,height);cv2.imwrite(str(output/'roi'/path.name),roi)
        records.append(dict(stem=name,pose_valid=True,pose_source='calibrated',pose_frame_id=f'btoge_{scene}_measured_table',
            T_cam_from_world=pose.tolist(),source_frame_id=int(name),sequence_index=index,allow_partial_silhouette=True,
            pose_quality=dict(method='publisher_robot_handeye_TUM_camera_to_world_inverted',accuracy_verified_by_project=False)))
        for p in (path,depth):source_hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    mesh_path=base/'objects'/obj['mesh'];mesh=o3d.io.read_triangle_mesh(str(mesh_path));mesh.scale(float(obj['scale']),center=np.zeros(3))
    mesh.transform(np.linalg.inv(world_from_scan)@object_pose);mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(output/'reference.ply'),mesh)
    intr=dict(width=camera['image_width'],height=camera['image_height'],fx=K[0,0],fy=K[1,1],cx=K[0,2],cy=K[1,2],
        coeffs=[0.]*5,depth_scale=.001,support_plane_available=True,rgb_available=True,
        name=camera.get('name'),distortion_source='No distortion coefficients in publisher calibration; use supplied pinhole K')
    write_json(output/'intrinsics.json',intr);write_json(output/'workspace.json',dict(radius_m=radius,height_m=height))
    write_json(output/'frames.json',records);write_json(output/'capture_quality.json',capture_quality(list(transformed.values()),height))
    labels={};panels=[];audit={};shape=(intr['height'],intr['width'])
    sampled=set(np.linspace(0,len(records)-1,8).astype(int))
    for index,(record,binary) in enumerate(zip(records,raycast_silhouettes(mesh,[(shape,np.array(r['T_cam_from_world'])) for r in records],K))):
        name=record['stem'];mask=np.uint8(binary)*255;cv2.imwrite(str(output/'labels'/f'{name}.png'),mask)
        labels[name]=dict(source='dataset_ground_truth',dataset_id='btoge',path=f'labels/{name}.png',human_reviewed=False,
            annotation_origin='rendered publisher scanned mesh using publisher object/robot camera poses',independent_manual_mask=False)
        roi=cv2.imread(str(output/'roi'/f'{name}.png'),0);audit[name]=dict(reference_pixels=int(binary.sum()),reference_pixels_outside_ROI=int((binary&(roi==0)).sum()))
        if index in sampled:
            image=cv2.imread(str(output/'color'/f'{name}.png'));cv2.drawContours(image,cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(0,220,0),2)
            cv2.putText(image,'REFERENCE PROJECTION '+name,(10,28),0,.65,(0,0,0),2);panels.append(cv2.resize(image,(640,360)))
    cv2.imwrite(str(output/'reference_projection_audit.jpg'),np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)]))
    write_json(output/'labels.json',labels)
    result=dict(dataset_id='btoge',source_url=SOURCE,license='CC-BY-4.0',scene_id=scene,physical_objects=1,object_id=obj['id'],
        frames=len(records),official_partition='publisher evaluation scene; never used in own MaskNet training',
        table=table,T_publisher_world_from_scan=world_from_scan.tolist(),
        workspace_origin='provided object-pose origin projected onto raw-depth measured table; no GT bounds or masks',
        workspace_dimensions=f'generic {radius*100:g} cm radius, {height*100:g} cm height fixed before inference; no reference-mesh bounds',
        reference_mask_origin='publisher CAD projection, not independent manual silhouettes',reference_mesh_role='evaluation_only',
        source_mesh_scale_to_m=float(obj['scale']),GT_used_to_fit_table=False,reference_ROI_audit=audit,
        reference_z_bounds_mm=(np.array([np.asarray(mesh.vertices)[:,2].min(),np.asarray(mesh.vertices)[:,2].max()])*1000).tolist())
    write_json(output/'dataset_provenance.json',result)
    for path in [folder/'poses.yaml',folder/'camera_d435.yaml',folder/'groundtruth_handeye.txt',base/'objects/object_library.yaml',mesh_path]:source_hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(output/'source_provenance.json',dict(source=str(source),original_source_files=source_hashes,publisher_inputs_modified=False))
    return result
