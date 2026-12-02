"""Procedural shape tests; no CAD template enters reconstruction or training.

GT silhouettes isolate geometry, not automatic segmentation performance. Simulated
depth includes transparent pass-through/holes and sparse stable surface patches.
"""
import copy
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d
from transparent3d.geometry import orbit_pose,workspace_roi
from transparent3d.scene import write_json,load_scene
from transparent3d.config import FitConfig
from transparent3d.reconstruction import reconstruct
from transparent3d.evaluation import surface_metrics
from transparent3d.synthetic import glass_appearance


def lathe(profile,sides=64):
    vertices=[];layers=[];triangles=[]
    for radius,z in profile:
        angles=np.arange(sides)*2*np.pi/sides if radius else [0.]
        ids=[]
        for a in angles:ids.append(len(vertices));vertices.append([radius*np.cos(a),radius*np.sin(a),z])
        layers.append(ids)
    for a,b in zip(layers,layers[1:]):
        for j in range(sides):
            k=(j+1)%sides
            if len(a)==1:triangles.append([a[0],b[k],b[j]])
            elif len(b)==1:triangles.append([a[j],a[k],b[0]])
            else:triangles.extend([[a[j],b[k],b[j]],[a[j],a[k],b[k]]])
    mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(triangles))
    mesh.compute_vertex_normals();return mesh


def shape_bank():
    bottle=lathe([(0,0),(.027,0),(.03,.01),(.03,.12),(.025,.14),(.012,.158),(.012,.19),(0,.19)])
    bowl=lathe([(0,0),(.025,0),(.05,.03),(.065,.07),(.059,.07),(.044,.033),(.021,.006),(0,.006)])
    ring=o3d.geometry.TriangleMesh.create_torus(.035,.007,64,16)
    ring.rotate(ring.get_rotation_matrix_from_xyz((np.pi/2,0,0)),center=(0,0,0));ring.translate((0,0,.042))
    polygon=np.array([[0,0],[.12,0],[.12,.035],[.035,.035],[.035,.10],[0,.10]])
    v=np.r_[np.c_[polygon,np.zeros(6)],np.c_[polygon,np.full(6,.06)]];v[:,:2]-=[.06,.05]
    bottom=np.array([[0,1,2],[0,2,3],[0,3,5],[3,4,5]])
    faces=[*bottom[:,::-1],*(bottom+6)]
    for i in range(6):
        j=(i+1)%6;faces.extend([[i,j,j+6],[i,j+6,i+6]])
    bracket=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v),o3d.utility.Vector3iVector(faces));bracket.compute_vertex_normals()
    multiple=copy.deepcopy(bottle).translate((-.055,0,0))+copy.deepcopy(bowl).translate((.065,0,0))
    return {'bottle':bottle,'bowl':bowl,'ring':ring,'asymmetric':bracket,'multiple':multiple}


def create_case(directory,reference,views=20,depth_mode='partial'):
    directory=Path(directory)
    for name in ['color','depth_raw','ground_truth_masks','roi','initialization']:(directory/name).mkdir(parents=True,exist_ok=True)
    h,w=360,480;K=np.array([[360.,0,w/2],[0,360.,h/2],[0,0,1.]])
    caster=o3d.t.geometry.RaycastingScene(nthreads=2);caster.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(reference))
    y,x=np.indices((h,w));camera=np.stack(((x-w/2)/360,(y-h/2)/360,np.ones_like(x)),-1)
    records=[]
    for i,angle in enumerate(np.linspace(0,2*np.pi,views,endpoint=False)):
        pose=orbit_pose(angle,.5,.32+.16*(i%3)/2,.07)
        origin=-pose[:3,:3].T@pose[:3,3];directions=camera@pose[:3,:3]
        rays=np.concatenate((np.broadcast_to(origin,directions.shape),directions),axis=2).astype(np.float32)
        distance=caster.cast_rays(o3d.core.Tensor(rays),nthreads=2)['t_hit'].numpy();mask=np.isfinite(distance)
        floor=-origin[2]/np.minimum(directions[:,:,2],-1e-6);world=origin+directions*floor[:,:,None]
        texture=np.clip(120+35*np.sin(world[:,:,0]*65)+30*np.cos(world[:,:,1]*55),0,255).astype(np.uint8)
        background=np.repeat(texture[:,:,None],3,axis=2);image=glass_appearance(background,np.uint8(mask)*255,17+i)
        raw=floor.copy()
        if depth_mode=='surface':raw[mask]=distance[mask]
        elif depth_mode=='partial':
            surface=origin+directions*np.where(mask,distance,0)[:,:,None]
            patch=mask&(surface[:,:,2]>.025)&(surface[:,:,2]<.095)&(surface[:,:,0]>0)
            raw[patch]=distance[patch]
            raw[mask&~patch&((x+y)%3==0)]=0
        elif depth_mode!='through':raise ValueError('depth_mode không hợp lệ')
        name=f'{i:04d}';cv2.imwrite(str(directory/'color'/f'{name}.png'),image)
        cv2.imwrite(str(directory/'depth_raw'/f'{name}.png'),np.uint16(np.clip(raw*1000,0,65535)))
        cv2.imwrite(str(directory/'ground_truth_masks'/f'{name}.png'),np.uint8(mask)*255)
        cv2.imwrite(str(directory/'roi'/f'{name}.png'),workspace_roi((h,w),pose,K,.15,.3))
        records.append({'stem':name,'pose_valid':True,'pose_source':'synthetic_ground_truth','T_cam_from_world':pose.tolist()})
        if i==0:
            cv2.imwrite(str(directory/'initialization/empty_table_color.png'),background)
            cv2.imwrite(str(directory/'initialization/empty_table_depth.png'),np.uint16(np.clip(floor*1000,0,65535)))
            write_json(directory/'initialization/frame.json',{'T_cam_from_world':pose.tolist()})
    write_json(directory/'frames.json',records)
    write_json(directory/'intrinsics.json',{'width':w,'height':h,'fx':360.,'fy':360.,'cx':w/2,'cy':h/2,'coeffs':[0.]*5,'depth_scale':.001})
    write_json(directory/'workspace.json',{'radius_m':.15,'height_m':.3})
    o3d.io.write_triangle_mesh(str(directory/'reference.ply'),reference)
    write_json(directory/'simulation.json',{'depth_mode':depth_mode,'physically_accurate_optical_simulation':False,
        'surface_patches':'stable simulated returns; remaining glass pixels see floor or no depth',
        'ground_truth_mesh_used_by_reconstruction':False})
    return directory


def run_benchmark(directory,config,device,iterations=600,grid=32,image_size=160,views=20,names=None,progress=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    shapes=shape_bank();names=list(shapes) if names is None else names
    if set(names)-set(shapes):raise ValueError('Tên vật không có trong bộ kiểm chứng.')
    options=dict(config['reconstruction']);options.update(iterations=iterations,grid_resolution=grid,image_size=image_size,
        fine_grid_resolution=0,fine_image_size=0,auto_bounds=True,depth_weight=.05,rgb_rim_constraints=False)
    results={}
    for name in names:
        if progress:progress(name,0,iterations)
        path=create_case(directory/name/'input',shapes[name],views)
        # Load metric depth even if the caller's YAML had RGB-only depth_weight=0.
        local=copy.deepcopy(config);local.setdefault('reconstruction',{})['depth_weight']=.05
        scene=load_scene(path,local,masks_dir=path/'ground_truth_masks',device=device)
        mesh,report=reconstruct(scene,FitConfig.from_dict(options),device,directory/name/'reconstruction',
            progress=lambda i,n,score:progress(name,i,n) if progress and i%100==0 else None)
        metrics=surface_metrics(mesh,shapes[name]);write_json(directory/name/'surface_evaluation.json',metrics)
        results[name]={'surface':metrics,'heldout_iou':report['heldout_mean_iou'],'object_count':report['object_count'],
                       'watertight':report['watertight'],'self_intersecting':report['self_intersecting'],
                       'trusted_depth_points':report['depth_evidence'].get('accepted_points',0),
                       'quality':report['quality'],'reference_objects':2 if name=='multiple' else 1,
                       'reference_euler_characteristic':shapes[name].euler_poincare_characteristic(),
                       'mesh_euler_characteristic':mesh.euler_poincare_characteristic(),
                       'project_surface_check_passed':metrics['symmetric_mean_mm']<=2 and metrics['p95_mm']<=5}
        write_json(directory/'benchmark.json',{'protocol':'GT masks and poses; simulated corrupted/partial RGB-D; geometry only',
                   'unseen_real_object_generalization_verified':False,'iterations':iterations,'grid':grid,'results':results})
    return results
