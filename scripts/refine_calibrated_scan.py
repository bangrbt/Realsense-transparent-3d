"""Re-evaluate contour refinement from a frozen prepared SDF, without refitting."""
from pathlib import Path
import argparse
import shutil
import sys

import numpy as np
import open3d as o3d
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transparent3d.annotations import prediction_bundle_files, prediction_index
from transparent3d.contour_field import refine
from transparent3d.contour_support import digest
from transparent3d.evaluation import raycast_silhouettes, split_mesh, component_diagnostics
from transparent3d.evidence import surface_evidence
from transparent3d.quality import geometry_view_split, reconstruction_quality
from transparent3d.scene import load_scene, read_json, write_json
from transparent3d.reconstruction import mesh_from_checkpoint
from transparent3d.mesh_check import topology


def reexport(source, destination):
    prepared=read_json(source/'prepared_run.json')
    config=prepared['config']
    old=source/'reconstruction'
    report=read_json(old/'report.json')
    checkpoint=old/'transparent3d_scene_sdf.pt'
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if (prepared['files']!=prediction_bundle_files(source) or prepared['GT_used_for_inference']
        or (source/'labels.json').exists() or state.get('refined_surface') is not None
        or digest(source/read_json(source/'segmentation_model.json')['checkpoint'])!=prepared['checkpoint_sha256']
        or not report['settings'].get('refine_calibrated_contours')
        or state['settings']!=report['settings'] or report['contains_estimated_poses']
        or report['depth_evidence'].get('accepted_points',0)):
        raise ValueError('Cần bản SDF gốc cùng bộ mask đã kiểm tra và pose đã hiệu chuẩn.')
    prior=o3d.io.read_triangle_mesh(str(old/'mesh.ply'))
    replay=mesh_from_checkpoint(checkpoint)
    np.testing.assert_allclose(np.asarray(prior.vertices),np.asarray(replay.vertices),atol=1e-8,rtol=0)
    np.testing.assert_array_equal(np.asarray(prior.triangles),np.asarray(replay.triangles))
    destination.mkdir(parents=True,exist_ok=False)
    for name in ('color','roi','depth_raw','predictions','segmentation_model','contour_support'):
        shutil.copytree(source/name,destination/name)
    for name in ('intrinsics','frames','frames_source_original','workspace','predictions','segmentation_model',
                 'adaptation_provenance','source_provenance','prepared_run','prediction_report','run_config'):
        shutil.copy2(source/(name+'.json'),destination)
    if prediction_bundle_files(destination)!=prepared['files']:
        raise ValueError('Bản sao không khớp dữ liệu đã khóa.')
    folder=destination/'reconstruction'
    folder.mkdir()
    # Use the same immutable inputs, without using the prior as a QC filter.
    # The parent has already completed preflight and no view may change split.
    scene=load_scene(destination,config,masks_dir=destination/'predictions',
                     mask_metadata=prediction_index(destination),artifacts=folder)
    training,held=geometry_view_split(scene.views,report['settings']['holdout_stride'])
    if ([scene.views[i].name for i in training]!=report['training_views']
        or [scene.views[i].name for i in held]!=report['independent_test_views']
        or any(v.provenance['mask_sha256']!=report['per_view'][v.name]['segmentation']['mask_sha256']
               for v in scene.views)):
        raise ValueError('Mask hoặc tập góc khác lượt huấn luyện SDF.')
    center=np.asarray(state['center_m'])
    scale=np.asarray(state['scale_m'])
    mesh,detail=refine(prior,scene,training,center,scale,state['support_plane_clip_m'] is not None,
                       state['rgb_rim_ceiling_m'])
    print(detail,flush=True)
    if not detail['accepted']:
        raise ValueError('Tinh chỉnh không qua kiểm tra, giữ mesh cũ.')
    detail['prior_cleanup']=report['mesh_cleanup']
    vertices=np.asarray(mesh.vertices)
    surface=dict(vertices_m=torch.from_numpy(vertices.copy()),faces=torch.from_numpy(np.asarray(mesh.triangles).copy()))
    state.update(refined_surface=surface,contour_refinement=detail,mesh_cleanup=detail['cleanup'])
    torch.save(state,folder/checkpoint.name)
    for name in ('iou.csv','loss.csv','optimization.png'):
        shutil.copy2(old/name,folder/name)
    for ext in ('ply','obj'):
        if not o3d.io.write_triangle_mesh(str(folder/('mesh.'+ext)),mesh):
            raise OSError('Không ghi được mesh.')
    o3d.utility.random.seed(17)
    def save_points(path,part,n):
        if not o3d.io.write_point_cloud(str(path),part.sample_points_uniformly(n)):
            raise OSError(str(path))
    save_points(folder/'points.ply',mesh,20000)
    objects=split_mesh(mesh)
    (folder/'objects').mkdir()
    for i,part in enumerate(objects,1):
        if not o3d.io.write_triangle_mesh(str(folder/f'objects/object_{i:02}.ply'),part):
            raise OSError('Không ghi được vật.')
        save_points(folder/f'objects/object_{i:02}_points.ply',part,10000)
    evidence,stats=surface_evidence(mesh,scene)
    if not o3d.io.write_triangle_mesh(str(folder/'surface_evidence.ply'),evidence):
        raise OSError('Không ghi được bản đồ bằng chứng.')
    shapes=[(v.mask.shape,v.pose) for v in scene.views]
    for v,hit in zip(scene.views,raycast_silhouettes(mesh,shapes,scene.K)):
        mask=v.mask>0
        report['per_view'][v.name]['iou']=float((mask&hit).sum()/max(1,(mask|hit).sum()))
    scores=[report['per_view'][v.name]['iou'] for v in scene.views]
    train=np.array(scores)[training]
    test=np.array(scores)[held]
    edges=bool(np.any(np.abs((vertices-center)/scale)>.98))
    bounds=[float(op(vertices[:,2])*1000) for op in (np.min,np.max)]
    report.update(contour_refinement=detail,mesh_cleanup=detail['cleanup'],surface_evidence=stats,
                  extent_mm=(np.ptp(vertices,axis=0)*1000).tolist(),surface_z_bounds_mm=bounds,
                  workspace_edge_touched=edges,components=component_diagnostics(objects),object_count=len(objects),
                  **dict(zip(('watertight','self_intersecting'),topology(mesh))),
                  median_iou=float(np.median(train)),mean_iou=float(np.mean(train)),
                  heldout_mean_iou=float(np.mean(test)),heldout_median_iou=float(np.median(test)),
                  parent_run=str(source),parent_checkpoint_sha256=digest(checkpoint),
                  parent_mesh_sha256=digest(old/'mesh.ply'),mesh_sha256=digest(folder/'mesh.ply'),
                  elapsed_scope='parent SDF fit only, separate contour re-export')
    report['quality']=reconstruction_quality(report['per_view'],edges,False,report['watertight'],
        report['self_intersecting'],bounds,capture_information=report['capture_quality'])
    if stats['prior_only_area_fraction']>.35 or report['volume_estimation'].get('search_boundary_touched'):
        report['quality']['status']='needs_review'
        report['quality']['reasons'].append('Kiểm tra độ phủ bề mặt và biên vùng tìm kiếm.')
    write_json(folder/'report.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    reexport(args.source,args.destination)
