"""Orthographic Studio preview with actual closest-surface visibility.

Keep the existing camera, blue material and headlight. Open3D supplies the ray
intersection primitive; no mesh smoothing, shape repair or reference is used.
"""
import numpy as np


class OrthographicPreview:
    def __init__(self,vertices,faces):
        import open3d as o3d
        vertices=np.asarray(vertices,np.float64);faces=np.asarray(faces,np.int64)
        if vertices.ndim!=2 or vertices.shape[1]!=3 or not len(vertices) or not np.isfinite(vertices).all():
            raise ValueError('Mesh preview cần đỉnh hữu hạn Nx3.')
        if faces.ndim!=2 or faces.shape[1]!=3 or not len(faces) or faces.min()<0 or faces.max()>=len(vertices):
            raise ValueError('Mesh preview cần tam giác/chỉ số hợp lệ.')
        self.vertices=vertices.copy();self.faces=faces.copy()
        self.center=(vertices.min(0)+vertices.max(0))*.5
        self.scene=o3d.t.geometry.RaycastingScene(nthreads=2)
        self.scene.add_triangles(o3d.core.Tensor(np.float32(vertices)),o3d.core.Tensor(np.uint32(faces)))

    def render(self,width,height,angle):
        import open3d as o3d
        if width<1 or height<1 or not np.isfinite(angle):raise ValueError('Kích thước/góc preview không hợp lệ.')
        c,s=np.cos(angle),np.sin(angle)
        rotation=np.array([[c,-s,0],[.35*s,.35*c,-.94],[.94*s,.94*c,.35]])
        rotated=(self.vertices-self.center)@rotation.T
        scale=.8*min(width,height)/max(np.ptp(rotated[:,0]),np.ptp(rotated[:,1]),1e-6)
        yy,xx=np.indices((height,width),dtype=np.float32)
        margin=max(float(np.ptp(rotated,axis=0).max()),1e-3)
        origins=np.stack(((xx-width/2)/scale,(yy-height/2)/scale,
            np.full((height,width),rotated[:,2].max()+margin,np.float32)),-1)
        inverse=np.linalg.inv(rotation);origins=origins@inverse.T+self.center
        direction=-inverse[:,2];direction/=np.linalg.norm(direction)
        rays=np.concatenate((origins,np.broadcast_to(direction,origins.shape)),-1).astype(np.float32)
        hits=self.scene.cast_rays(o3d.core.Tensor(rays),nthreads=2)
        known=np.isfinite(hits['t_hit'].numpy());normal=hits['primitive_normals'].numpy()
        axis=rotation[2]/np.linalg.norm(rotation[2]);brightness=.3+.7*np.clip(abs(normal@axis),0,1)
        image=np.empty((height,width,3),np.uint8);image[:]=[23,32,44]
        image[known]=np.uint8(np.clip(brightness[known,None]*np.array([90,190,225]),0,255))
        return image
