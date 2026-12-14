"""Surface support diagnostics, not calibrated probabilities of 3D correctness."""
import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def surface_evidence(mesh,scene,depth_points=None):
    vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.triangles)
    triangles=vertices[faces];points=triangles.mean(1)
    area=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)/2
    caster=o3d.t.geometry.RaycastingScene(nthreads=2);caster.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    hits=np.zeros(len(points),int);first_direction=np.zeros_like(points);diverse=np.zeros(len(points),bool)
    K=scene.K
    for view in scene.views:
        camera=points@view.pose[:3,:3].T+view.pose[:3,3]
        uv=camera[:,:2]/camera[:,2:]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
        xy=np.rint(uv).astype(int);h,w=view.mask.shape
        valid=(camera[:,2]>.02)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        if view.valid_mask is not None:
            ids=np.flatnonzero(valid);valid[ids]&=view.valid_mask[xy[ids,1],xy[ids,0]]>0
        boundary=cv2.morphologyEx(np.uint8(view.mask>0),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
        distance=cv2.distanceTransform(np.uint8(boundary==0),cv2.DIST_L2,5)
        origin=-view.pose[:3,:3].T@view.pose[:3,3];directions=points-origin
        rays=np.c_[np.broadcast_to(origin,points.shape),directions].astype(np.float32)
        t=caster.cast_rays(o3d.core.Tensor(rays),nthreads=2)['t_hit'].numpy()
        visible=np.isfinite(t)&(abs(t-1)*np.linalg.norm(directions,axis=1)<.003)
        ids=np.flatnonzero(valid&visible);x,y=xy[ids].T
        ids=ids[distance[y,x]<=3]
        normalised=directions[ids]/np.linalg.norm(directions[ids],axis=1,keepdims=True)
        previous=hits[ids]>0
        diverse[ids[previous]]|=np.sum(normalised[previous]*first_direction[ids[previous]],axis=1)<np.cos(np.radians(10))
        first_direction[ids[~previous]]=normalised[~previous];hits[ids]+=1
    outline=(hits>=2)&diverse
    depth=np.zeros(len(points),bool)
    if depth_points is not None and len(depth_points):depth=cKDTree(depth_points).query(points)[0]<=.004
    labels=np.zeros(len(points),np.uint8);labels[outline]=1;labels[depth]=2
    total=max(float(area.sum()),1e-12)
    report={'method':'visible_triangle_centroid_outline_baseline_and_depth_proximity',
            'prior_only_area_fraction':float(area[labels==0].sum()/total),
            'outline_supported_area_fraction':float(area[labels==1].sum()/total),
            'depth_supported_area_fraction':float(area[labels==2].sum()/total),
            'scope':'Post-fit diagnostic on available views; all masks may be used, no geometry change.',
            'calibrated_accuracy_probability':False,'surface_ground_truth_verified':False,
            'note':'Silhouette support constrains exterior outline, not hidden concavities, refraction or wall thickness.'}
    palette=np.array([[1.,.65,.1],[.2,.65,.9],[.2,.85,.3]])
    colors=np.zeros_like(vertices);counts=np.zeros(len(vertices))
    for column in range(3):np.add.at(colors,faces[:,column],palette[labels]);np.add.at(counts,faces[:,column],1)
    colored=o3d.geometry.TriangleMesh(mesh);colored.vertex_colors=o3d.utility.Vector3dVector(colors/np.maximum(1,counts[:,None]))
    return colored,report
