"""Explicit public ground truth, preserving official splits and calibration roles."""
import os
from pathlib import Path
import shutil
import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation
from transparent3d.scene import read_json,write_json,intrinsics_matrix,write_image
from transparent3d.geometry import validate_pose,workspace_roi
from transparent3d.calibration import unproject
from transparent3d.support_plane import fit_plane
from transparent3d.public_data import CATALOG


def _new_directory(output):
    output=Path(output)
    if (output/'labels.json').exists() or (output/'frames.json').exists():raise ValueError('Dataset đích đã tồn tại; không ghi đè dữ liệu/nhãn.')
    for name in ['color','labels']:(output/name).mkdir(parents=True,exist_ok=True)
    return output


def _label(dataset,split,path,source):
    return {'source':'dataset_ground_truth','dataset_id':dataset,'official_partition':split,
            'official_annotation':True,'human_reviewed':False,'path':path,'source_file':str(source),
            'pretrained_weights_used':False}


def import_cleargrasp(source,output):
    source=Path(source);folder=source/'data/sample_dataset/real-val/d435'
    if not folder.exists():folder=source
    files=sorted(folder.glob('*-mask.png'))
    if not files:raise ValueError('Không có mẫu ClearGrasp real-val D435.')
    output=_new_directory(output);annotations={}
    os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
    for mask_path in files:
        name=mask_path.name.removesuffix('-mask.png');rgb=folder/f'{name}-transparent-rgb-img.jpg'
        image=cv2.imread(str(rgb));mask=cv2.imread(str(mask_path),0)
        if image is None or mask is None or image.shape[:2]!=mask.shape:raise ValueError('Ảnh/mask ClearGrasp không khớp.')
        write_image(output/'color'/f'{name}.png',image);write_image(output/'labels'/f'{name}.png',np.uint8(mask>0)*255)
        annotations[name]=_label('cleargrasp','validation',f'labels/{name}.png',mask_path)
        for raw,subfolder in [('transparent','raw_depth_m'),('opaque','ground_truth_depth_m')]:
            depth=cv2.imread(str(folder/f'{name}-{raw}-depth-img.exr'),cv2.IMREAD_UNCHANGED)
            if depth is None:raise ValueError('OpenCV chưa đọc được EXR của ClearGrasp.')
            if depth.ndim==3:depth=depth[:,:,2]  # OpenCV BGR -> official R channel
            (output/subfolder).mkdir(exist_ok=True)
            np.save(output/subfolder/f'{name}.npy',np.nan_to_num(depth,nan=0,posinf=0,neginf=0).astype(np.float32),allow_pickle=False)
    write_json(output/'labels.json',annotations);write_json(output/'split.json',{'train':[],'validation':list(annotations)})
    provenance={'dataset_id':'cleargrasp','source_url':CATALOG['cleargrasp']['url'],
        'license':CATALOG['cleargrasp']['dataset_terms'],'repository_license':'Apache-2.0',
        'official_partition':'validation','role':'evaluation_only','annotation_origin':'publisher_ground_truth',
        'verified_shared_camera_poses_available':False,'can_reconstruct_multiview':False,
        'note':'No camera poses are invented. Samples cannot be fused as a rigid multiview scan.'}
    write_json(output/'dataset_provenance.json',provenance);return provenance


def import_transcg(source,scene_id,output):
    source=Path(source)
    if (source/'transcg').exists():source=source/'transcg'
    scene=source/f'scene{int(scene_id)}';metadata=read_json(scene/'metadata.json')
    K=np.load(source/'camera_intrinsics/1-camIntrinsics-D435.npy',allow_pickle=False).astype(float)
    folders=sorted([p for p in scene.iterdir() if p.is_dir() and p.name.isdigit() and (p/'rgb1.png').exists()],key=lambda p:int(p.name))
    if len(folders)<3:raise ValueError('Cần ít nhất ba góc TransCG đã tải.')
    objects=metadata['model_list']
    first={i:validate_pose(np.load(folders[0]/f'corrected_pose/{i}.npy',allow_pickle=False)) for i in objects}
    image=cv2.imread(str(folders[0]/'rgb1.png'));raw=cv2.imread(str(folders[0]/'depth1.png'),-1)
    mask=cv2.imread(str(folders[0]/'depth1-gt-mask.png'),0)
    if image is None or raw is None or mask is None:raise ValueError('Thiếu RGB-D/mask D435.')
    yy,xx=np.mgrid[0:raw.shape[0]:4,0:raw.shape[1]:4];z=raw[yy,xx].astype(float)*.001
    valid=(z>.15)&(z<2)&(cv2.dilate(mask,np.ones((11,11),np.uint8))[yy,xx]==0)
    plane=fit_plane(unproject(np.c_[xx[valid],yy[valid]],z[valid],K),None)
    normal=np.array(plane['normal_camera']);d=plane['camera_height_m']
    origin=np.mean([p[:3,3] for p in first.values()],axis=0);origin-=normal*(normal@origin+d)
    right=np.array([1.,0,0])-normal*normal[0];right/=np.linalg.norm(right)
    T0=np.eye(4);T0[:3,:3]=np.column_stack((right,np.cross(normal,right),normal));T0[:3,3]=origin
    center_positions=np.array([(p[:3,3]-origin)@T0[:3,:3] for p in first.values()])
    radius=max(.2,float(np.linalg.norm(center_positions[:,:2],axis=1).max())+.12);height=.3
    output=_new_directory(output)
    for name in ['depth_raw','ground_truth_depth_m','roi']:(output/name).mkdir(exist_ok=True)
    records=[];annotations={};rejected={}
    for folder in folders:
        candidates=[]
        for obj in objects:
            path=folder/f'corrected_pose/{obj}.npy'
            if path.exists():candidates.append(validate_pose(np.load(path,allow_pickle=False))@np.linalg.inv(first[obj]))
        if not candidates:rejected[folder.name]='Thiếu pose vật cố định';continue
        candidates=np.array(candidates);dist=np.linalg.norm(candidates[:,None,:3,3]-candidates[None,:,:3,3],axis=2)
        angles=np.array([[Rotation.from_matrix(a[:3,:3]@b[:3,:3].T).magnitude() for b in candidates] for a in candidates])
        consistent=(dist<.015)&(angles<np.radians(3));best=int(np.argmax(consistent.sum(1)));keep=consistent[best]
        if keep.sum()<min(2,len(objects)):rejected[folder.name]='Các pose vật không xác nhận cùng một chuyển động camera';continue
        relative=np.eye(4);relative[:3,:3]=Rotation.from_matrix(candidates[keep,:3,:3]).mean().as_matrix();relative[:3,3]=np.median(candidates[keep,:3,3],axis=0)
        pose=validate_pose(relative@T0);name=f'{int(folder.name):04d}'
        image=cv2.imread(str(folder/'rgb1.png'));target=cv2.imread(str(folder/'depth1-gt-mask.png'),0)
        if image is None or target is None:raise ValueError('Thiếu RGB/mask của góc dữ liệu.')
        try:roi=workspace_roi(image.shape[:2],pose,K,radius,height)
        except ValueError:
            rejected[folder.name]='Thể tích quét đi qua mặt phẳng camera';continue
        if np.count_nonzero((target>0)&(roi==0))>max(20,.001*np.count_nonzero(target)):
            rejected[folder.name]='Thể tích cấu hình cắt mất nhãn vật';continue
        write_image(output/'color'/f'{name}.png',image);shutil.copy2(folder/'depth1.png',output/'depth_raw'/f'{name}.png')
        write_image(output/'labels'/f'{name}.png',np.uint8(target>0)*255)
        gt=cv2.imread(str(folder/'depth1-gt.png'),-1).astype(np.float32)*.001
        np.save(output/'ground_truth_depth_m'/f'{name}.npy',gt,allow_pickle=False)
        write_image(output/'roi'/f'{name}.png',roi)
        records.append({'stem':name,'pose_valid':True,'pose_source':'calibrated','pose_frame_id':f'transcg_scene{scene_id}',
            'allow_partial_silhouette':True,
            'T_cam_from_world':pose.tolist(),'pose_quality':{'method':'publisher_fixed_object_pose_consensus',
            'consistent_objects':int(keep.sum()),'metric_accuracy_independently_verified':False}})
        annotations[name]=_label('transcg',metadata['split'],f'labels/{name}.png',folder/'depth1-gt-mask.png')
    if len(records)<3:raise ValueError('Ít hơn ba pose camera nhất quán; chưa thể nhập scene đa góc.')
    h,w=image.shape[:2]
    write_json(output/'intrinsics.json',{'width':w,'height':h,'fx':K[0,0],'fy':K[1,1],'cx':K[0,2],'cy':K[1,2],'coeffs':[0.]*5,'depth_scale':.001,'name':'TransCG D435'})
    write_json(output/'workspace.json',{'radius_m':radius,'height_m':height});write_json(output/'frames.json',records)
    write_json(output/'labels.json',annotations);write_json(output/'import_rejections.json',rejected)
    partition='train' if metadata['split']=='train' else 'validation'
    write_json(output/'split.json',{'train':list(annotations) if partition=='train' else [],'validation':list(annotations) if partition=='validation' else []})
    reference=o3d.geometry.TriangleMesh()
    for obj in objects:
        files=list((source/'models').glob(f'{obj}-*.ply'))
        if len(files)!=1:raise ValueError(f'Thiếu mesh chuẩn của vật {obj}.')
        mesh=o3d.io.read_triangle_mesh(str(files[0]))
        extent=np.ptp(np.asarray(mesh.vertices),axis=0)
        if extent.max()>2 or extent.max()<.001:raise ValueError('Đơn vị mesh không phù hợp mét; không tự scale để khớp.')
        mesh.transform(np.linalg.inv(T0)@first[obj]);reference+=mesh
    o3d.io.write_triangle_mesh(str(output/'reference.ply'),reference)
    provenance={'dataset_id':'transcg','source_url':CATALOG['transcg']['url'],'license':CATALOG['transcg']['license'],
        'official_partition':metadata['split'],'object_ids':objects,'scene_id':int(scene_id),
        'annotation_origin':'publisher_ground_truth','camera':'D435','depth_unit_m':.001,
        'camera_pose_source':'consensus of provided poses of fixed objects; no invented orbit poses',
        'support_plane':plane,'reference_mesh_role':'evaluation_only_not_reconstruction_input',
        'ground_truth_depth_role':'evaluation_only_never_raw_depth_input','frames':len(records)}
    provenance['partial_views']='Publisher masks may touch image borders; off-image pixels are unknown, not background.'
    write_json(output/'dataset_provenance.json',provenance);return provenance
