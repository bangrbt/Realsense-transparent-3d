"""Sparse metric BA of static BACKGROUND tracks; first camera fixes the gauge."""
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


def bundle_adjust(poses,points,observations,K,D=None,planes=None,max_evaluations=60):
    """Observations are (view_id, point_id, u, v), never held-out matches."""
    poses=np.asarray(poses,float);points=np.asarray(points,float);obs=np.asarray(observations,float)
    if len(poses)<2 or len(points)<12 or len(obs)<24:
        return poses,dict(applied=False,reason='insufficient_background_tracks')
    count=len(poses);camera_variables=6*(count-1);ids=obs[:,0].astype(int);pids=obs[:,1].astype(int)
    if ids.min()<0 or ids.max()>=count or pids.min()<0 or pids.max()>=len(points):raise ValueError('BA track index không hợp lệ.')
    floor=np.flatnonzero(abs(points[:,2])<.008);planes=planes or [None]*count
    observed_planes=[i for i,p in enumerate(planes) if p is not None and i>0]
    hard_plane=all(p is not None for p in planes)
    def unpack(x):
        delta=x[:camera_variables].reshape(-1,6);result=poses.copy()
        rotations=Rotation.from_rotvec(delta[:,:3]).as_matrix()
        result[1:,:3,:3]=rotations@poses[1:,:3,:3]
        result[1:,:3,3]=np.einsum('nij,nj->ni',rotations,poses[1:,:3,3])+delta[:,3:]
        if hard_plane:
            for i in range(1,count):
                normal=np.asarray(planes[i]['normal_camera']);normal=normal/np.linalg.norm(normal)
                center=-result[i,:3,:3].T@result[i,:3,3];center[2]=planes[i]['camera_height_m']
                right=result[i,:3,0]-normal*(normal@result[i,:3,0]);right/=np.linalg.norm(right)
                result[i,:3,:3]=np.column_stack((right,np.cross(normal,right),normal))
                result[i,:3,3]=-result[i,:3,:3]@center
        return result,x[camera_variables:].reshape(-1,3)
    def residual(x):
        fitted,world=unpack(x);projected=np.zeros((len(obs),2))
        for index in np.unique(ids):
            rows=ids==index;pose=fitted[index]
            projected[rows]=cv2.projectPoints(world[pids[rows]],cv2.Rodrigues(pose[:3,:3])[0],pose[:3,3],K,D)[0].reshape(-1,2)
        delta=x[:camera_variables].reshape(-1,6)
        values=[(projected-obs[:,2:]).ravel(),((world-points)/.008).ravel(),world[floor,2]/.003,
                (delta/np.array([.02,.02,.02,.01,.01,.01])).ravel()]
        for i in observed_planes:
            normal=fitted[i,:3,2];d=-normal@fitted[i,:3,3];plane=planes[i]
            values.append(np.r_[(normal-np.asarray(plane['normal_camera']))/.01,(d-plane['camera_height_m'])/.003])
        return np.concatenate(values)
    initial=np.r_[np.zeros(camera_variables),points.ravel()];rows=len(residual(initial))
    sparse=lil_matrix((rows,len(initial)),dtype=int)
    for n,(i,p) in enumerate(zip(ids,pids)):
        if i:sparse[2*n:2*n+2,6*(i-1):6*i]=1
        sparse[2*n:2*n+2,camera_variables+3*p:camera_variables+3*p+3]=1
    offset=2*len(obs)
    for p in range(len(points)):sparse[offset+3*p:offset+3*p+3,camera_variables+3*p:camera_variables+3*p+3]=1
    offset+=3*len(points)
    for n,p in enumerate(floor):sparse[offset+n,camera_variables+3*p+2]=1
    offset+=len(floor)
    for i in range(count-1):sparse[offset+6*i:offset+6*i+6,6*i:6*i+6]=1
    offset+=camera_variables
    for n,i in enumerate(observed_planes):sparse[offset+4*n:offset+4*n+4,6*(i-1):6*i]=1
    bounds=np.r_[np.tile([.05,.05,.05,.03,.03,.03],count-1),np.full(points.size,.025)]
    lower=initial-bounds;upper=initial+bounds
    before=float(np.median(np.linalg.norm(residual(initial)[:2*len(obs)].reshape(-1,2),axis=1)))
    try:
        fit=least_squares(residual,initial,jac_sparsity=sparse,loss='soft_l1',f_scale=1.,
                          bounds=(lower,upper),max_nfev=max_evaluations,x_scale='jac')
        candidate,world=unpack(fit.x)
        after=float(np.median(np.linalg.norm(residual(fit.x)[:2*len(obs)].reshape(-1,2),axis=1)))
        front=all(((world[pids[ids==i]]@candidate[i,:3,:3].T+candidate[i,:3,3])[:,2]>.02).all() for i in np.unique(ids))
        applied=bool(fit.success and np.isfinite(fit.x).all() and after<=before+1e-6 and front)
        report=dict(applied=applied,converged=bool(fit.success),observations=len(obs),points=len(points),
                    median_reprojection_px_before=before,median_reprojection_px_after=after,
                    evaluations=fit.nfev,anchor=0,metric_point_prior_m=.008,heldout_matches_used=False)
        report['table_constraints']='hard_height_and_tilt' if hard_plane else 'soft_when_available'
        return candidate if applied else poses,report
    except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
        return poses,dict(applied=False,reason=str(exc),fallback='refined_PnP_pose_graph')


def bundle_from_edges(poses,edges,K,D=None,planes=None,max_points=300,max_evaluations=60):
    # Union feature IDs across edges; ORB and SIFT IDs inhabit separate namespaces.
    parent={};positions={};pixels={}
    def find(a):
        parent.setdefault(a,a)
        if parent[a]!=a:parent[a]=find(parent[a])
        return parent[a]
    for edge in edges:
        if 'ba_source' not in edge:continue
        method=edge.get('ba_detector','sift')
        for xyz,uv,source_id,target_id in zip(edge['ba_source'],edge['ba_target_pixels'],edge['ba_source_ids'],edge['ba_target_ids']):
            a=(edge['i'],method,int(source_id));b=(edge['j'],method,int(target_id));ra,rb=find(a),find(b)
            if ra!=rb:parent[rb]=ra
            pose=poses[edge['i']];positions.setdefault(a,[]).append((xyz-pose[:3,3])@pose[:3,:3])
            pixels[b]=uv
            pixels[a]=cv2.projectPoints(np.asarray(xyz,float)[None],np.zeros(3),np.zeros(3),K,D)[0][0,0]
    groups={}
    for key in parent:groups.setdefault(find(key),[]).append(key)
    points=[];observations=[]
    for keys in groups.values():
        if len({key[0] for key in keys})!=len(keys):continue
        estimates=[p for key in keys for p in positions.get(key,[])]
        if not estimates or len(keys)<2:continue
        point_id=len(points);points.append(np.median(estimates,axis=0))
        observations.extend((key[0],point_id,*pixels[key]) for key in keys if key in pixels)
        if len(points)>=max_points:break
    return bundle_adjust(poses,points,observations,K,D,planes,max_evaluations)
