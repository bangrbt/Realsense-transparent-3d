"""Offline RGB-D background pose graph. Object depth never supplies its surface.

Relative SE(3) edges use SIFT matches on opaque background and robust 3D/3D
alignment. A robust pose graph anchors the empty-table frame. Held-out matches
measure consistency; they are not independent metric ground truth.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation
from transparent3d.calibration import unproject
from transparent3d.geometry import validate_pose,workspace_roi
from transparent3d.scene import read_json,write_json
from transparent3d.support_plane import depth_support_plane


@dataclass
class Features:
    name: str
    pixels: np.ndarray
    xyz: np.ndarray
    descriptors: np.ndarray
    context: str = ''


def rigid_alignment(source,target):
    a=np.asarray(source,float);b=np.asarray(target,float)
    ca,cb=a.mean(0),b.mean(0);u,_,vt=np.linalg.svd((a-ca).T@(b-cb))
    fix=np.eye(3);fix[2,2]=np.linalg.det(vt.T@u.T)
    R=vt.T@fix@u.T;T=np.eye(4);T[:3,:3]=R;T[:3,3]=cb-R@ca
    return T


def robust_alignment(source,target,threshold=.012,min_inliers=24,seed=17):
    source=np.asarray(source,float);target=np.asarray(target,float)
    if len(source)<min_inliers: raise ValueError('Không đủ cặp điểm 3D nền.')
    rng=np.random.default_rng(seed);best=np.zeros(len(source),bool)
    for _ in range(250):
        ids=rng.choice(len(source),3,replace=False)
        if np.linalg.norm(np.cross(source[ids[1]]-source[ids[0]],source[ids[2]]-source[ids[0]]))<1e-5: continue
        T=rigid_alignment(source[ids],target[ids]);inside=np.linalg.norm(source@T[:3,:3].T+T[:3,3]-target,axis=1)<threshold
        if inside.sum()>best.sum():best=inside
    if best.sum()<min_inliers or best.mean()<.3: raise ValueError('RANSAC 3D không nhất quán.')
    for _ in range(3):
        T=rigid_alignment(source[best],target[best]);best=np.linalg.norm(source@T[:3,:3].T+T[:3,3]-target,axis=1)<threshold
        if best.sum()<min_inliers: raise ValueError('Thiếu inlier sau tinh chỉnh 3D.')
    return T,best


def extract_features(name,image,depth,mask,K,D,depth_scale,feature_count=2500,method='sift'):
    if image is None or depth is None or depth.shape!=image.shape[:2]: raise ValueError(f'Thiếu RGB-D đồng bộ: {name}')
    z=depth.astype(np.float32)*depth_scale
    spread=cv2.dilate(z,np.ones((3,3),np.uint8))-cv2.erode(z,np.ones((3,3),np.uint8))
    valid=(z>.15)&(z<3.)&(spread<.025)
    excluded=cv2.dilate(np.uint8(mask>0),np.ones((31,31),np.uint8))>0
    valid &= ~excluded
    detector=cv2.ORB_create(nfeatures=feature_count,fastThreshold=10) if method=='orb' else cv2.SIFT_create(nfeatures=feature_count,contrastThreshold=.02)
    keys,descriptors=detector.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),np.uint8(~excluded)*255)
    if descriptors is None or len(keys)<40: raise ValueError(f'Nền quá ít đặc trưng/depth ổn định: {name}')
    pixels=np.array([k.pt for k in keys],np.float32);xy=np.rint(pixels).astype(int)
    clean=cv2.medianBlur(depth,3).astype(float)*depth_scale;values=clean[xy[:,1],xy[:,0]]
    xyz=unproject(pixels,values,K,D)
    reliable=valid[xy[:,1],xy[:,0]] & (values>.15) & (values<3.)
    xyz[~reliable]=np.nan
    return Features(name,pixels,xyz.astype(np.float32),descriptors)


def camera_pixels(points,T,K,D):
    points=np.asarray(points,float)
    return cv2.projectPoints(points,cv2.Rodrigues(T[:3,:3])[0],T[:3,3],K,D)[0].reshape(-1,2)


def match_pair(first,second,K,D,seed=17):
    cv2.setRNGSeed(seed)
    orb=first.descriptors.dtype==np.uint8
    ratio=.8 if orb else .72;minimum=18 if orb else 24
    matcher=cv2.BFMatcher(cv2.NORM_HAMMING) if orb else cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=64))
    forward=matcher.knnMatch(first.descriptors,second.descriptors,k=2)
    reverse=matcher.knnMatch(second.descriptors,first.descriptors,k=2)
    backward={p[0].queryIdx:p[0].trainIdx for p in reverse if len(p)==2 and p[0].distance<ratio*p[1].distance}
    pairs=[p[0] for p in forward if len(p)==2 and p[0].distance<ratio*p[1].distance and backward.get(p[0].trainIdx)==p[0].queryIdx]
    if len(pairs)<(24 if orb else 35): raise ValueError('Không đủ matching SIFT hai chiều.')
    a=np.array([p.queryIdx for p in pairs]);b=np.array([p.trainIdx for p in pairs])
    held=np.arange(len(a))%5==0
    first_valid=np.isfinite(first.xyz[a]).all(1);second_valid=np.isfinite(second.xyz[b]).all(1)
    source_train=(~held)&first_valid
    source_test=held&first_valid
    if source_train.sum()<minimum or source_test.sum()<(3 if orb else 4): raise ValueError('Thiếu depth nguồn cho matching giữ lại.')
    candidates=[]
    both_train=(~held)&first_valid&second_valid
    if both_train.sum()>=24:
        try:
            T,inside=robust_alignment(first.xyz[a[both_train]],second.xyz[b[both_train]],seed=seed)
            candidates.append((T,int(inside.sum()),'rigid_RGBD'))
        except ValueError: pass
    ok,rvec,tvec,inside=cv2.solvePnPRansac(first.xyz[a[source_train]].astype(np.float64),second.pixels[b[source_train]].astype(np.float64),
        K,D,iterationsCount=300,reprojectionError=2.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if ok and inside is not None and len(inside)>=minimum:
        src=first.xyz[a[source_train]][inside.ravel()].astype(np.float64);dst=second.pixels[b[source_train]][inside.ravel()].astype(np.float64)
        ok,rvec,tvec=cv2.solvePnP(src,dst,K,D,rvec,tvec,True,flags=cv2.SOLVEPNP_ITERATIVE)
        T=np.eye(4);T[:3,:3]=cv2.Rodrigues(rvec)[0];T[:3,3]=tvec.ravel()
        if ok and (src@T[:3,:3].T+T[:3,3])[:,2].min()>.05:candidates.append((T,len(inside),'RGBD_source_PnP'))
    accepted=[]
    for T,inliers,method in candidates:
        ax,bx=a[source_test],b[source_test]
        validation=np.linalg.norm(camera_pixels(first.xyz[ax],T,K,D)-second.pixels[bx],axis=1)
        both_test=source_test&second_valid
        if both_test.sum()>=4:
            valid3=np.linalg.norm(first.xyz[a[both_test]]@T[:3,:3].T+T[:3,3]-second.xyz[b[both_test]],axis=1)
            if np.median(valid3)>.03:continue
        score=float(np.median(validation))
        if score<=3 and inliers>=minimum:
            accepted.append({'T':T,'inliers':int(inliers),'validation_median_px':score,'method':method,
                'source':first.xyz[ax],'target_pixels':second.pixels[bx],
                'weight':float(np.clip(np.sqrt(inliers/50),.5,2.))})
    if not accepted:raise ValueError('Matching giữ lại không xác nhận được cạnh pose graph.')
    result=min(accepted,key=lambda c:c['validation_median_px'])
    ba_ids=np.flatnonzero(source_train)
    ba_errors=np.linalg.norm(camera_pixels(first.xyz[a[ba_ids]],result['T'],K,D)-second.pixels[b[ba_ids]],axis=1)
    ba_ids=ba_ids[ba_errors<2.5]
    result.update(ba_source=first.xyz[a[ba_ids]],ba_target_pixels=second.pixels[b[ba_ids]],
                  ba_source_ids=a[ba_ids],ba_target_ids=b[ba_ids],ba_detector='orb' if orb else 'sift')
    return result


def optimise_graph(poses,edges,max_evaluations=150,support_planes=None):
    poses=np.asarray(poses);world=np.linalg.inv(poses);anchor=world[0]
    initial=np.concatenate((Rotation.from_matrix(world[1:,:3,:3]).as_rotvec(),world[1:,:3,3]),axis=1)
    indices=np.array([[e['i'],e['j']] for e in edges]);measured=np.array([e['T'] for e in edges]);weights=np.array([e.get('weight',1.) for e in edges])
    plane_ids=np.array([i for i,p in enumerate(support_planes or []) if p is not None and i>0],int)
    normals=np.array([support_planes[i]['normal_camera'] for i in plane_ids])
    heights=np.array([support_planes[i]['camera_height_m'] for i in plane_ids])
    def unpack(values):
        values=values.reshape(-1,6);R=np.concatenate((anchor[None,:3,:3],Rotation.from_rotvec(values[:,:3]).as_matrix()))
        p=np.concatenate((anchor[None,:3,3],values[:,3:]));return R,p
    def residual(values):
        R,p=unpack(values);i,j=indices.T
        relative=np.swapaxes(R[j],1,2)@R[i];translation=np.einsum('nij,nj->ni',np.swapaxes(R[j],1,2),p[i]-p[j])
        rotation=Rotation.from_matrix(np.swapaxes(measured[:,:3,:3],1,2)@relative).as_rotvec()/np.radians(.5)
        values=(np.concatenate((rotation,(translation-measured[:,:3,3])/.005),axis=1)*weights[:,None]).ravel()
        if len(plane_ids):
            plane_rotation=(R[plane_ids,2,:]-normals)/np.sin(np.radians(.5))
            plane_height=(p[plane_ids,2]-heights)/.003
            values=np.r_[values,np.column_stack((plane_rotation,plane_height)).ravel()]
        return values
    sparsity=lil_matrix((6*len(edges)+4*len(plane_ids),6*(len(poses)-1)),dtype=int)
    for row,e in enumerate(edges):
        for node in (e['i'],e['j']):
            if node: sparsity[row*6:row*6+6,(node-1)*6:node*6]=1
    for row,node in enumerate(plane_ids):sparsity[6*len(edges)+4*row:6*len(edges)+4*row+4,(node-1)*6:node*6]=1
    fitted=least_squares(residual,initial.ravel(),jac_sparsity=sparsity,loss='soft_l1',f_scale=1.,
                         max_nfev=max_evaluations,ftol=1e-7,xtol=1e-7,gtol=1e-7,x_scale='jac')
    R,p=unpack(fitted.x);result=np.tile(np.eye(4),(len(poses),1,1));result[:,:3,:3]=R;result[:,:3,3]=p
    return np.linalg.inv(result),{'cost':float(fitted.cost),'evaluations':fitted.nfev,'converged':bool(fitted.success)}


def initial_graph(anchor,edges,count):
    poses=[None]*count;poses[0]=anchor
    while any(p is None for p in poses):
        candidates=[]
        for edge in edges:
            i,j=edge['i'],edge['j']
            if (poses[i] is None)!=(poses[j] is None): candidates.append(edge)
        if not candidates: raise ValueError('Đồ thị nền bị rời; cần thêm ảnh có nền chồng lấp hoặc pose robot đã hiệu chuẩn.')
        edge=max(candidates,key=lambda e:e['weight']);i,j=edge['i'],edge['j']
        if poses[j] is None: poses[j]=edge['T']@poses[i]
        else: poses[i]=np.linalg.inv(edge['T'])@poses[j]
    return np.array(poses)


def optimise_support_graph(poses,edges,planes,max_evaluations=150):
    """Yaw/XY graph with observed camera tilt and metric height held fixed."""
    poses=np.asarray(poses);world=np.linalg.inv(poses);base=poses[:,:3,:3].copy()
    heights=world[:,2,3].copy()
    for index,plane in enumerate(planes):
        if index==0:continue  # fixed initial table coordinate system
        if plane is None:raise ValueError('Đồ thị khóa mặt bàn cần quan sát tại từng node.')
        n=np.array(plane['normal_camera']);x=base[index,:,0]-n*(base[index,:,0]@n)
        x/=np.linalg.norm(x);base[index]=np.column_stack((x,np.cross(n,x),n));heights[index]=plane['camera_height_m']
    initial=np.c_[np.zeros(len(poses)-1),world[1:,:2,3]].ravel()
    indices=np.array([[e['i'],e['j']] for e in edges]);measured=np.array([e['T'] for e in edges]);weights=np.array([e.get('weight',1.) for e in edges])
    def unpack(values):
        values=values.reshape(-1,3);angles=np.r_[0.,values[:,0]];c=np.cos(angles);s=np.sin(angles)
        yaw=np.zeros((len(poses),3,3));yaw[:,0,0]=c;yaw[:,1,1]=c;yaw[:,0,1]=-s;yaw[:,1,0]=s;yaw[:,2,2]=1
        camera_R=base@yaw;centers=np.c_[np.vstack((world[0,:2,3],values[:,1:])),heights]
        return camera_R,centers
    def residual(values):
        R,C=unpack(values);i,j=indices.T
        relative=R[j]@np.swapaxes(R[i],1,2);translation=np.einsum('nij,nj->ni',R[j],C[i]-C[j])
        rotation=Rotation.from_matrix(np.swapaxes(measured[:,:3,:3],1,2)@relative).as_rotvec()/np.radians(.5)
        return (np.c_[rotation,(translation-measured[:,:3,3])/.005]*weights[:,None]).ravel()
    sparse=lil_matrix((len(edges)*6,(len(poses)-1)*3),dtype=int)
    for row,e in enumerate(edges):
        for node in (e['i'],e['j']):
            if node:sparse[row*6:row*6+6,(node-1)*3:node*3]=1
    result=least_squares(residual,initial,jac_sparsity=sparse,loss='soft_l1',f_scale=1.,x_scale='jac',
                         max_nfev=max_evaluations,ftol=1e-7,xtol=1e-7,gtol=1e-7)
    R,C=unpack(result.x);output=np.tile(np.eye(4),(len(poses),1,1));output[:,:3,:3]=R;output[:,:3,3]=-np.einsum('nij,nj->ni',R,C)
    return output,{'cost':float(result.cost),'evaluations':result.nfev,'converged':bool(result.success),
                   'degrees_of_freedom_per_camera':3,'measured_support_height_and_tilt_fixed':True}


def heldout_errors(poses,edges,K,D):
    values=[]
    for edge in edges:
        relative=poses[edge['j']]@np.linalg.inv(poses[edge['i']])
        errors=np.linalg.norm(camera_pixels(edge['source'],relative,K,D)-edge['target_pixels'],axis=1)
        # Report per-edge median: robust to false descriptor matches held out.
        values.append(float(np.median(errors)))
    return np.array(values)


def workspace_exclusion(directory,record,image,K,config):
    """Exclude the complete object search volume without consulting labels."""
    path=Path(directory)/'workspace.json'
    volume=read_json(path) if path.is_file() else config['workspace']
    return workspace_roi(image.shape[:2],validate_pose(record['T_cam_from_world']),K,
                         float(volume['radius_m'])*1.1,float(volume['height_m'])*1.1)


def refine_scene_poses(directory,output,progress=None,cancelled=None,feature_count=2500,config=None,checkpoint=None):
    from transparent3d.annotations import AnnotationSession
    from transparent3d.config import load_config
    config=config if config is not None else load_config()
    directory=Path(directory);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    records=read_json(directory/'frames.json');intr=read_json(directory/'intrinsics.json')
    init=read_json(directory/'initialization/frame.json');anchor=validate_pose(init['T_cam_from_world'])
    K=np.array([[intr['fx'],0,intr['cx']],[0,intr['fy'],intr['cy']],[0,0,1.]],float);D=np.array(intr.get('coeffs',[0.]*5))
    region=config.get('pose_refinement',{}).get('support_plane_region','global')
    if region not in ('global','local_origin'):raise ValueError('Unknown support_plane_region')
    support_radius=None
    if region=='local_origin':
        volume=read_json(directory/'workspace.json') if (directory/'workspace.json').is_file() else config['workspace']
        support_radius=float(volume['radius_m'])
    exclude_workspace=config.get('pose_refinement',{}).get('exclude_workspace',False)
    session=None if exclude_workspace else AnnotationSession(directory,config,checkpoint)
    predicted_session=None
    if config.get('pose_refinement',{}).get('masknet_exclusion',False):
        from transparent3d.segmentation import resolve_mask_checkpoint
        resolved=resolve_mask_checkpoint(directory,checkpoint,config['segmentation'])
        if resolved:predicted_session=AnnotationSession(directory,config,resolved)
    labels={} if exclude_workspace else (read_json(directory/'labels.json') if (directory/'labels.json').exists() else {})
    frames=[];planes=[];original=[anchor];cache=output/'features';cache.mkdir(exist_ok=True)
    names=['__initialization__']+[r['stem'] for r in records]
    for index,name in enumerate(names):
        if cancelled and cancelled(): raise InterruptedError('Đã dừng hiệu chỉnh pose.')
        if index==0:
            image=cv2.imread(str(directory/'initialization/empty_table_color.png'));depth=cv2.imread(str(directory/'initialization/empty_table_depth.png'),-1)
            if image is None:raise ValueError('Thiếu ảnh khởi tạo bàn trống.')
            mask=np.zeros(image.shape[:2],np.uint8)
        else:
            record=records[index-1];image=cv2.imread(str(directory/'color'/f'{name}.png'));depth=cv2.imread(str(directory/'depth_raw'/f'{name}.png'),-1)
            if exclude_workspace and image is not None:mask=workspace_exclusion(directory,record,image,K,config)
            elif name in labels and labels[name].get('source')=='manual': mask=cv2.imread(str(directory/labels[name]['path']),0)
            else: mask,_=session.predict(record)
            if predicted_session is not None:
                prediction,_=predicted_session.predict(record)
                mask=cv2.bitwise_or(mask,cv2.dilate(np.uint8(prediction>0)*255,np.ones((25,25),np.uint8)))
            original.append(validate_pose(record['T_cam_from_world']))
        if image is None or depth is None or mask is None: raise ValueError(f'Thiếu ảnh/depth/mask {name}')
        try:planes.append(depth_support_plane(depth,mask,K,D,intr['depth_scale'],original[-1],
            support_radius_m=support_radius,distortion_model=intr.get('distortion_model','brown_conrady')))
        except ValueError as exc:planes.append(None)
        digest=hashlib.sha256(image.tobytes()+depth.tobytes()+mask.tobytes()+json.dumps(intr,sort_keys=True).encode()+str(feature_count).encode()+b'RGB_SIFT_depth_optional_v2').hexdigest()
        path=cache/f'{name}.npz'
        loaded=False
        if path.exists():
            with np.load(path,allow_pickle=False) as data:
                if str(data['context'])==digest:
                    frames.append(Features(name,data['pixels'],data['xyz'],data['descriptors']));loaded=True
        if not loaded:
            frame=extract_features(name,image,depth,mask,K,D,intr['depth_scale'],feature_count);frames.append(frame)
            np.savez_compressed(path,context=digest,pixels=frame.pixels,xyz=frame.xyz,descriptors=frame.descriptors)
        frames[-1].context=digest
        if progress:progress(index,len(names),'features')
    original=np.array(original);pairs=set()
    for i in range(len(frames)):
        for j in range(i+1,min(len(frames),i+4)):pairs.add((i,j))
        if i:pairs.add((0,i))
        delta=Rotation.from_matrix(original[:,:3,:3]@original[i,:3,:3].T).magnitude()
        centers=np.linalg.inv(original)[:,:3,3];distance=np.linalg.norm(centers-centers[i],axis=1)
        for j in np.argsort(delta+distance)[:6]:
            if i!=j:pairs.add(tuple(sorted((i,int(j)))))
    edges=[];rejected={};pair_cache=output/'pairs';pair_cache.mkdir(exist_ok=True)
    for index,(i,j) in enumerate(sorted(pairs)):
        if cancelled and cancelled(): raise InterruptedError('Đã dừng hiệu chỉnh pose.')
        try:
            context=hashlib.sha256((frames[i].context+frames[j].context+'pair_v4_BA_train_tracks').encode()).hexdigest()[:12]
            path=pair_cache/f'{i:03d}_{j:03d}_{context}.npz'
            if path.exists():
                with np.load(path,allow_pickle=False) as data:
                    if 'error' in data:raise ValueError(str(data['error']))
                    edge={k:data[k] for k in ('T','source','target_pixels')}
                    edge.update(inliers=int(data['inliers']),weight=float(data['weight']),validation_median_px=float(data['validation_median_px']))
                    edge.update({k:data[k] for k in ('ba_source','ba_target_pixels','ba_source_ids','ba_target_ids')})
                    edge['ba_detector']=str(data['ba_detector'])
            else:
                edge=match_pair(frames[i],frames[j],K,D,seed=17+i*len(frames)+j)
                np.savez_compressed(path,**{k:edge[k] for k in ('T','source','target_pixels','inliers','weight','validation_median_px',
                    'ba_source','ba_target_pixels','ba_source_ids','ba_target_ids','ba_detector')})
            edge.update(i=i,j=j);edges.append(edge)
        except (ValueError,cv2.error) as exc:
            rejected[f'{names[i]}->{names[j]}']=str(exc)
            np.savez_compressed(path,error=str(exc))
        if progress:progress(index+1,len(pairs),'matching')
    def reachable():
        seen={0};changed=True
        while changed:
            changed=False
            for e in edges:
                if e['i'] in seen or e['j'] in seen:
                    old=len(seen);seen.update((e['i'],e['j']));changed |= len(seen)>old
        return seen
    # Complement SIFT with ORB when smooth floors/blur leave isolated frames.
    orb_frames={}
    def orb_frame(index):
        if index in orb_frames:return orb_frames[index]
        name=names[index]
        if index==0:
            image=cv2.imread(str(directory/'initialization/empty_table_color.png'));depth=cv2.imread(str(directory/'initialization/empty_table_depth.png'),-1);mask=np.zeros(image.shape[:2],np.uint8)
        else:
            image=cv2.imread(str(directory/'color'/f'{name}.png'));depth=cv2.imread(str(directory/'depth_raw'/f'{name}.png'),-1)
            if exclude_workspace:mask=workspace_exclusion(directory,records[index-1],image,K,config)
            else:mask=cv2.imread(str(directory/labels[name]['path']),0) if name in labels and labels[name].get('source')=='manual' else session.predict(records[index-1])[0]
            if predicted_session is not None:
                prediction,_=predicted_session.predict(records[index-1])
                mask=cv2.bitwise_or(mask,cv2.dilate(np.uint8(prediction>0)*255,np.ones((25,25),np.uint8)))
        orb_frames[index]=extract_features(name,image,depth,mask,K,D,intr['depth_scale'],4000,'orb')
        return orb_frames[index]
    isolated=sorted(set(range(len(frames)))-reachable())
    for node in isolated:
        successes=0
        for other in sorted(reachable(),key=lambda j:abs(j-node)):
            if cancelled and cancelled():raise InterruptedError('Đã dừng hiệu chỉnh pose.')
            try:
                edge=match_pair(orb_frame(node),orb_frame(other),K,D,seed=31+node*len(frames)+other)
                edge.update(i=node,j=other);edges.append(edge);successes+=1
                if successes>=3:break
            except (ValueError,cv2.error):continue
        if progress:progress(node,len(frames),'recovering')
    keep=sorted(reachable());excluded=sorted(set(range(len(frames)))-set(keep))
    write_json(output/'matching_diagnostics.json',{'accepted_edges':len(edges),'rejected':rejected,
        'excluded_frames':[names[i] for i in excluded],'edges':[[names[e['i']],names[e['j']]] for e in edges]})
    if len(keep)<max(6,.75*len(frames)):raise ValueError('Quá nhiều ảnh không có matching nền đáng tin cậy; chưa hiệu chỉnh được pose.')
    remap={old:new for new,old in enumerate(keep)}
    local=[dict(e,i=remap[e['i']],j=remap[e['j']]) for e in edges if e['i'] in remap and e['j'] in remap]
    tree=initial_graph(anchor,local,len(keep))
    fitted,solver=optimise_graph(tree,local,support_planes=[planes[i] for i in keep])
    hard_support=all(planes[i] is not None for i in keep)
    if hard_support:fitted,solver=optimise_support_graph(fitted,local,[planes[i] for i in keep])
    bundle_report={'applied':False,'reason':'disabled'}
    if (config or {}).get('pose_refinement',{}).get('bundle_adjustment',False):
        from transparent3d.bundle_adjustment import bundle_from_edges
        candidate,bundle_report=bundle_from_edges(fitted,local,K,D,[planes[i] for i in keep],
            max_points=(config or {})['pose_refinement'].get('ba_max_points',200),
            max_evaluations=(config or {})['pose_refinement'].get('ba_max_evaluations',60))
        candidate_global=original.copy();candidate_global[keep]=candidate
        graph_global=original.copy();graph_global[keep]=fitted
        graph_error=heldout_errors(graph_global,edges,K,D);ba_error=heldout_errors(candidate_global,edges,K,D)
        if bundle_report.get('applied') and np.median(ba_error)<=np.median(graph_error)+.1 and np.percentile(ba_error,90)<=np.percentile(graph_error,90)+.2:
            fitted=candidate
        else:
            bundle_report.update(applied=False,fallback='refined_PnP_pose_graph',reason='nonconvergence_or_reserved_matches_worsened')
    refined=original.copy();refined[keep]=fitted
    before=heldout_errors(original,edges,K,D);after=heldout_errors(refined,edges,K,D)
    plane_count=sum(p is not None for i,p in enumerate(planes) if i in keep)
    plane_supported=plane_count>=.8*len(keep)
    accepted=bool((plane_supported or np.median(after)<np.median(before)) and np.median(after)<4 and
                  np.percentile(after,90)<=max(5.,np.percentile(before,90)))
    require_plane=(config or {}).get('pose_refinement',{}).get('require_support_plane',False)
    if require_plane and not plane_supported:accepted=False
    report={'method':'SIFT_ORB_opaque_background_RGBD_rigid_PnP_robust_pose_graph','accepted':accepted,
            'foreground_exclusion':'projected_workspace_without_labels' if exclude_workspace else 'segmentation_or_reviewed_masks',
            'predicted_mask_exclusion':predicted_session is not None,
            'predicted_mask_dilation_px':12 if predicted_session is not None else 0,
            'manual_labels_used':not exclude_workspace and bool(labels),
            'reference':'empty_table_initialization','views':len(records),'edges':len(edges),'candidate_pairs':len(pairs),
            'heldout_pair_median_px_before':float(np.median(before)),'heldout_pair_median_px_after':float(np.median(after)),
            'heldout_pair_p90_px_before':float(np.percentile(before,90)),'heldout_pair_p90_px_after':float(np.percentile(after,90)),
            'solver':solver,'bundle_adjustment':bundle_report,'excluded_frames':[names[i] for i in excluded],'rejected_pairs':rejected,'metric_accuracy_independently_verified':False,
            'support_plane_constraints':plane_supported,'support_plane_views':plane_count,
            'support_plane_region':region,
            'support_height_and_tilt_fixed':hard_support,
            'note':'Reserved background matches validate/select pair transforms and graph acceptance; they are not independent test data or metric ground truth. No object depth surface is fitted.'}
    write_json(output/'report.json',report)
    write_json(output/'support_planes.json',{name:p for name,p in zip(names,planes)})
    if require_plane and not plane_supported:
        raise ValueError('Ít hơn 80% view có mặt bàn đục đo được ổn định. Cần thấy nền bàn ở nhiều góc trước khi tái tạo có kiểm soát tỷ lệ.')
    if require_plane and not accepted:
        raise ValueError('Pose nền/mặt bàn chưa qua kiểm tra matching. Cần thêm góc chồng lấp hoặc nền đục có họa tiết ổn định.')
    result=[]
    for index,record in enumerate(records,1):
        r=dict(record);r['T_cam_from_world']=(refined[index] if accepted else original[index]).tolist()
        updated=accepted and index not in excluded
        r['pose_source']='rgbd_background_pose_graph_estimated' if updated else record['pose_source']
        r['pose_quality']={'method':'background_RGBD_pose_graph','pose_graph_refined':True,
            'capture_pose_quality':record.get('pose_quality',{}),'metric_accuracy_independently_verified':False} if updated else dict(record.get('pose_quality',{}))
        if accepted and index in excluded:
            r['pose_valid']=False;r['pose_quality']['reason']='Không có matching nền đủ tin cậy trong pose graph'
        result.append(r)
    write_json(output/'refined_frames.json',result)
    # Source frame/depth/label files are never modified.
    serial=[]
    for e,b,a in zip(edges,before,after):
        serial.append({'source':names[e['i']],'target':names[e['j']],'inliers':e['inliers'],
                       'heldout_px_before':float(b),'heldout_px_after':float(a),'T_target_from_source':e['T'].tolist()})
    write_json(output/'edges.json',serial)
    return output/'refined_frames.json',report


def prepare_scene_poses(directory,output,config,checkpoint=None,progress=None,cancelled=None):
    """Apply only to handheld captures with recorded background RGB-D evidence."""
    directory=Path(directory)
    if not config.get('pose_refinement',{}).get('enabled',False):return None,{}
    records=read_json(directory/'frames.json')
    if not records or any(r.get('pose_source')!='rgbd_background_estimated' for r in records):return None,{}
    if not (directory/'initialization/frame.json').is_file():
        raise ValueError('Phiên cầm tay thiếu khởi tạo RGB-D; chưa hiệu chỉnh được pose.')
    return refine_scene_poses(directory,output,progress,cancelled,
        config.get('pose_refinement',{}).get('feature_count',2500),config,checkpoint)
