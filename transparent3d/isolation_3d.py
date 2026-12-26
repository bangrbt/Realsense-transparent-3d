"""Canister mask/SDF isolation. Reference surfaces are read only in the score stage."""
import argparse
from pathlib import Path
from unittest.mock import patch
import shutil
import cv2
import numpy as np
import open3d as o3d
from scipy.ndimage import gaussian_filter

from transparent3d.real_protocol import CAN,ORIGINAL,sha
from transparent3d.eval_real_edges import captured
from transparent3d.segmentation import LearnedSegmenter
from transparent3d.scene import Scene,View,read_json,write_json,write_image,intrinsics_matrix
from transparent3d.config import FitConfig
from transparent3d.reconstruction import reconstruct
from transparent3d.contour_field import consensus,stabilize_round_sections,extract_surface
from transparent3d.quality import geometry_view_split
from transparent3d.mesh_check import is_watertight

CONFIG=dict(grid_resolution=32,fine_grid_resolution=48,image_size=96,fine_image_size=128,
 iterations=600,hull_initialization_steps=200,batch_views=2,workspace_bounds=True,auto_bounds=False,
 support_plane_weight=.1,learning_rate_end_ratio=.2,gradient_clip_norm=1.,holdout_stride=5,
 refine_calibrated_contours=False,depth_weight=0.,predicted_normal_weight=0.,optimise_estimated_poses=False)


def prepare(root):
    folder=root/'geometry'
    folder.mkdir(parents=True,exist_ok=False)
    net=LearnedSegmenter(ORIGINAL,'cpu',tta_mode='hflip')
    provenance=dict(poses_sha256=sha(CAN/'frames.json'),intrinsics_sha256=sha(CAN/'intrinsics.json'),
                    workspace_sha256=sha(CAN/'workspace.json'),original_sha256=sha(ORIGINAL),
                    B_sha256=sha(Path('outputs/experiments/real_edges/B/transparent3d_real.pt')),
                    configuration=CONFIG,learned_masks={},diagnostic_GT_masks={})
    for r in captured(CAN,True):
        roi=r.get('roi',np.full(r['image'].shape[:2],255,np.uint8))
        mask,_=net.segment(r['image'],roi,geometric=r['mixed'])
        write_image(folder/'original_hflip_masks'/(r['name']+'.png'),mask)
        source=Path('outputs/experiments/real_edges/evaluation/canister/B_raw')/(r['name']+'.png')
        (folder/'run_B_masks').mkdir(exist_ok=True);shutil.copy2(source,folder/'run_B_masks'/source.name)
        provenance['learned_masks'][r['name']]={k:sha(folder/(k+'_masks')/(r['name']+'.png'))
                 for k in ['original_hflip','run_B']}
        print('sensor prediction',r['name'],flush=True)
    # Explicit requested ceiling, isolated from learned branches.
    for row in read_json(CAN/'frames.json'):
        source=CAN/'labels'/(row['stem']+'.png')
        (folder/'GT_diagnostic_masks').mkdir(exist_ok=True)
        shutil.copy2(source,folder/'GT_diagnostic_masks'/source.name)
        provenance['diagnostic_GT_masks'][row['stem']]=sha(source)
    write_json(folder/'protocol.json',provenance)


def scene(root,branch):
    folder=root/'geometry';p=read_json(folder/'protocol.json')
    for name,key in [('frames','poses'),('intrinsics','intrinsics'),('workspace','workspace')]:
        if sha(CAN/(name+'.json'))!=p[key+'_sha256']:raise ValueError('Immutable sensor inputs changed')
    volume=read_json(CAN/'workspace.json');K=intrinsics_matrix(read_json(CAN/'intrinsics.json'));views=[]
    for i,row in enumerate(read_json(CAN/'frames.json')):
        name=row['stem'];path=folder/(branch+'_masks')/(name+'.png')
        expected=p['diagnostic_GT_masks'][name] if branch=='GT_diagnostic' else p['learned_masks'][name][branch]
        if sha(path)!=expected:raise ValueError('Mask changed')
        mask=cv2.imread(str(path),0)
        views.append(View(name,cv2.imread(str(CAN/'color'/(name+'.png'))),mask,np.asarray(row['T_cam_from_world']),{},
                          pose_source='calibrated',sequence_index=i,geometry_holdout=i%5==4))
    return Scene(K,views,volume['radius_m'],volume['height_m'])


def fit(root,device):
    folder=root/'geometry'
    for branch in ['original_hflip','run_B','GT_diagnostic']:
        data=scene(root,branch);out=folder/branch
        if out.exists():raise ValueError('Use a fresh destination')
        # No publisher surface read may occur during any fitted reconstruction.
        with patch('open3d.io.read_triangle_mesh',side_effect=AssertionError('Reference in fitting')):
            reconstruct(data,FitConfig.from_dict(CONFIG),device,out,
                progress=lambda i,n,phase:print(branch,i,n,phase,flush=True) if i%100==0 else None)
    post(root)


def post(root):
    folder=root/'geometry'
    data=scene(root,'GT_diagnostic');train,_=geometry_view_split(data.views,CONFIG['holdout_stride'])
    # A post-export contour check on the same fitted GT SDF, never on predictions.
    # Infer a padded search box from a coarse observed hull within the fixed
    # workspace. The low-resolution SDF can omit a spout and must not clip it.
    workspace=read_json(CAN/'workspace.json')
    r=workspace['radius_m']*1.4;h=workspace['height_m']
    coarse_axes=[np.arange(-r,r,.003,dtype='f'),np.arange(-r,r,.003,dtype='f'),
                 np.arange(-.03,h*1.2,.003,dtype='f')]
    coarse=consensus(coarse_axes,[data.views[i] for i in train],data.K)
    coarse=np.maximum(coarse,-coarse_axes[2]-.001)
    inside=np.argwhere(np.isfinite(coarse)&(coarse<0))
    if not len(inside):raise ValueError('No observed diagnostic hull')
    xyz=np.column_stack([axis[inside[:,i]] for i,axis in enumerate(coarse_axes)])
    step=.0008;low=xyz.min(0)-.012;high=xyz.max(0)+.012
    axes=[np.arange(a,b,step,dtype='f') for a,b in zip(low,high)]
    field=consensus(axes,[data.views[i] for i in train],data.K)
    if not np.isfinite(field).all():raise ValueError('Post-field contains unobserved nodes')
    field=gaussian_filter(field,1.)
    smooth,count=stabilize_round_sections(field,axes)
    for name,values in [('GT_contour_off',field),('GT_contour_on',smooth)]:
        values=np.maximum(values,-axes[2]-.001)
        if any(np.take(values,[0,-1],axis=i).min()<=0 for i in range(3)):
            raise ValueError('Post-field crosses its search boundary')
        mesh,cleanup=extract_surface(values,axes)
        out=folder/name;out.mkdir()
        o3d.io.write_triangle_mesh(str(out/'mesh.ply'),mesh)
        write_json(out/'post.json',dict(step_mm=step*1000,nodes=list(map(len,axes)),
              stabilization=name.endswith('on'),eligible_slices=count if name.endswith('on') else 0,
              historically_reported_slices=130,actual_eligibility_inferred_from_masks=True,
              field_boundary_closed=True,search_bounds_source='coarse mask hull within fixed workspace',
              source_SDF_sha256=sha(folder/'GT_diagnostic/transparent3d_scene_sdf.pt'),
              no_reference_mesh_used=True,cleanup=cleanup))


def directed(first,second,samples):
    caster=o3d.t.geometry.RaycastingScene(nthreads=2)
    caster.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(second))
    points=np.asarray(first.sample_points_uniformly(samples).points).astype('f')
    return caster.compute_distance(o3d.core.Tensor(points)).numpy()*1000,points[:,2]*1000


def distances(mesh,ref,samples=60000):
    o3d.utility.random.seed(17)
    a,za=directed(mesh,ref,samples);b,zb=directed(ref,mesh,samples)
    def stats(x):
        return dict(mean_mm=float(x.mean()),median_mm=float(np.median(x)),p95_mm=float(np.percentile(x,95)),
                    n=int(len(x))) if len(x) else None
    full=np.r_[a,b]
    regions=dict(all=stats(full))
    for key,low,high in [('body20_90',20,90),('bottom_lt20',-np.inf,20)]:
        regions[key]=stats(np.r_[a[(za>=low)&(za<high)],b[(zb>=low)&(zb<high)]])
    f={}
    for mm in [1,2,5]:
        precision=float((a<=mm).mean());recall=float((b<=mm).mean())
        f[str(mm)]=dict(precision=precision,recall=recall,fscore=2*precision*recall/max(1e-12,precision+recall))
    return dict(regions=regions,fscore_mm=f,watertight=is_watertight(mesh),
        self_intersection_pairs=int(len(mesh.get_self_intersecting_triangles())),
        nonmanifold_edges=int(len(mesh.get_non_manifold_edges(allow_boundary_edges=False))),
        connected_components=len(mesh.cluster_connected_triangles()[1]),
        sample_count_per_direction=samples,seed=17,alignment='none',rescaling=False)


def render(mesh,side=False,title=''):
    w,h=300,480
    yy,xx=np.indices((h,w),dtype='f')
    horizontal=(xx/w-.5)*.18;z=.23-yy/h*.25
    origins=np.stack((np.full_like(z,.4) if side else horizontal,
                      horizontal if side else np.full_like(z,-.4),z),-1)
    direction=np.float32([-1,0,0] if side else [0,1,0])
    rays=np.concatenate((origins,np.broadcast_to(direction,origins.shape)),-1).astype('f')
    caster=o3d.t.geometry.RaycastingScene(nthreads=2)
    caster.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    hit=caster.cast_rays(o3d.core.Tensor(rays))
    valid=np.isfinite(hit['t_hit'].numpy());normals=hit['primitive_normals'].numpy()
    shade=.35+.65*np.abs(normals@np.float32([.4,-.55,.73]))
    out=np.full((h,w,3),245,np.uint8)
    out[valid]=np.uint8(np.clip(shade[valid,None]*np.array([190,130,50]),0,255))
    out=cv2.copyMakeBorder(out,65,0,0,0,cv2.BORDER_CONSTANT,value=(28,28,28))
    cv2.putText(out,title,(8,23),0,.5,(255,255,255),1)
    cv2.putText(out,'SIDE' if side else 'FRONT',(8,48),0,.55,(255,255,255),1)
    return out


def score(root):
    folder=root/'geometry'
    # Only evaluation reads the independent publisher surface.
    reference=o3d.io.read_triangle_mesh(str(CAN/'reference.ply'))
    report={};meshes={'Publisher reference':reference}
    for name in ['original_hflip','run_B','GT_diagnostic','GT_contour_off','GT_contour_on']:
        mesh=o3d.io.read_triangle_mesh(str(folder/name/'mesh.ply'))
        report[name]=distances(mesh,reference);meshes[name]=mesh
    write_json(folder/'surface_scores.json',report)
    for side in (False,True):
        write_image(folder/('side_comparison.png' if side else 'front_comparison.png'),
                    np.hstack([render(mesh,side,name) for name,mesh in meshes.items()]))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('action',choices=['prepare','fit','post','score'])
    p.add_argument('--device',default='cuda');a=p.parse_args()
    cv2.setNumThreads(1)
    if a.action=='prepare':prepare(a.root)
    elif a.action=='fit':fit(a.root,a.device)
    elif a.action=='post':post(a.root)
    else:score(a.root)
