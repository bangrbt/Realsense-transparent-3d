"""Mesh/point metrics in known world coordinates; never use glass raw depth as GT."""
import numpy as np
import open3d as o3d


def height_metrics(mesh, measured_height_mm):
    """Independent scalar check in the table's world +z; never rescale geometry."""
    measured=float(measured_height_mm)
    vertices=np.asarray(mesh.vertices)
    if not np.isfinite(measured) or measured<=0 or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError('Cần mesh hữu hạn và chiều cao đo thật dương, theo mm.')
    height=float(np.ptp(vertices[:,2])*1000)
    error=height-measured
    return {'measured_height_mm':measured,'mesh_height_world_z_mm':height,
            'signed_height_error_mm':error,'absolute_height_error_mm':abs(error),
            'relative_height_error_percent':100*abs(error)/measured,
            'geometry_rescaled':False,'registration':'none_table_world_z_required',
            'scope':'One physical dimension only; does not validate diameter, detailed surface or hidden cavities.'}


def make_mesh(vertices, faces):
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(vertices, np.float64)),
                                    o3d.utility.Vector3iVector(np.asarray(faces, np.int32)))
    mesh.remove_degenerate_triangles(); mesh.remove_duplicated_triangles(); mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def clean_surface(mesh):
    """Weld numerical seams ≤0.05 mm; preserve all resolved components.

    This does not smooth the shape or repair macroscopic intersections. If a
    valid candidate is unavailable, return the original and retain its flags.
    A disconnected island smaller than 0.05 mm in every direction, with both
    negligible relative area and sub-tolerance area, is a numerical artifact.
    """
    info={'weld_tolerance_m':0.,'triangles_before':len(mesh.triangles),
          'triangles_after':len(mesh.triangles),'maximum_allowed_weld_mm':.05,
          'removed_numerical_components':[]}
    working=o3d.geometry.TriangleMesh(mesh);labels,counts,areas=mesh.cluster_connected_triangles()
    labels=np.asarray(labels);areas=np.asarray(areas);vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.triangles)
    removed=[];drop=np.zeros(len(faces),bool)
    for i in range(len(counts)):
        if areas[i]>=min(5e-5**2,float(areas.max())*1e-6):continue
        extent=np.ptp(vertices[np.unique(faces[labels==i])],axis=0)
        if extent.max()<=5e-5:
            drop|=labels==i;removed.append({'component':i,'extent_mm':(extent*1000).tolist(),
                'surface_area_mm2':float(areas[i]*1e6),'triangles':int(counts[i])})
    if drop.any() and not drop.all():
        working.remove_triangles_by_mask(drop);working.remove_unreferenced_vertices()
    else:removed=[]
    if working.is_watertight() and not working.is_self_intersecting():
        info.update(triangles_after=len(working.triangles),removed_numerical_components=removed)
        return working,info
    component_count=len(working.cluster_connected_triangles()[1])
    for tolerance in (1e-6,5e-6,1e-5,2e-5,5e-5):
        candidate=o3d.geometry.TriangleMesh(working)
        candidate.merge_close_vertices(tolerance)
        candidate.remove_degenerate_triangles();candidate.remove_duplicated_triangles();candidate.remove_unreferenced_vertices()
        if (candidate.is_watertight() and not candidate.is_self_intersecting() and
                len(candidate.cluster_connected_triangles()[1])==component_count):
            candidate.compute_vertex_normals()
            info.update(weld_tolerance_m=tolerance,triangles_after=len(candidate.triangles),removed_numerical_components=removed)
            return candidate,info
    return mesh,info


def split_mesh(mesh):
    labels, counts, _ = mesh.cluster_connected_triangles()
    components = []
    for label in np.argsort(counts)[::-1]:
        component = o3d.geometry.TriangleMesh(mesh)
        component.remove_triangles_by_mask(np.asarray(labels) != label)
        component.remove_unreferenced_vertices(); component.compute_vertex_normals()
        components.append(component)
    return components


def component_diagnostics(components):
    areas = [part.get_surface_area() for part in components]
    largest = max(areas,default=0.)
    return [{'component':i+1, 'triangles':len(part.triangles), 'surface_area_mm2':areas[i]*1e6,
             'extent_mm':(np.ptp(np.asarray(part.vertices),axis=0)*1000).tolist(),
             'small_relative_area':bool(areas[i]<.01*largest)} for i,part in enumerate(components)]


def surface_metrics(prediction, reference, samples=15000, seed=17,thresholds_mm=(1,2,5)):
    if not prediction.has_triangles() or not reference.has_triangles():
        raise ValueError('Cần hai mesh có tam giác, cùng hệ tọa độ và đơn vị mét.')
    o3d.utility.random.seed(seed)
    if samples<16 or len(thresholds_mm)==0 or any(not np.isfinite(v) or v<=0 for v in thresholds_mm):
        raise ValueError('Cần ≥16 mẫu và ngưỡng F-score dương hữu hạn theo mm.')
    def distance(first, second):
        scene = o3d.t.geometry.RaycastingScene(nthreads=2)
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(second))
        cloud=first.sample_points_uniformly(samples,use_triangle_normal=True)
        points = np.asarray(cloud.points).astype(np.float32)
        normals=np.asarray(cloud.normals)
        closest=scene.compute_closest_points(o3d.core.Tensor(points))
        target_normals=closest['primitive_normals'].numpy()
        valid=(np.linalg.norm(normals,axis=1)>.5)&(np.linalg.norm(target_normals,axis=1)>.5)
        dot=np.clip((normals[valid]*target_normals[valid]).sum(1),-1,1)
        angles=np.degrees(np.arccos(dot));unoriented=np.degrees(np.arccos(abs(dot)))
        return scene.compute_distance(o3d.core.Tensor(points)).numpy(),angles,unoriented
    forward,fa,fu = distance(prediction, reference); backward,ba,bu = distance(reference, prediction)
    both = np.concatenate((forward, backward))*1000
    thresholds = {}
    for mm in thresholds_mm:
        precision = float(np.mean(forward <= mm/1000)); recall = float(np.mean(backward <= mm/1000))
        thresholds[f'{mm:g}'] = {'precision': precision, 'recall': recall,
                               'fscore': 2*precision*recall/max(precision+recall, 1e-12)}
    return {'symmetric_mean_mm': float(both.mean()), 'median_mm': float(np.median(both)),
            'chamfer_l1_mm':float(both.mean()),
            'chamfer_l2_mm2':float(.5*(np.mean(forward**2)+np.mean(backward**2))*1e6),
            'normal_angular_error_mean_deg':float(np.concatenate((fa,ba)).mean()) if len(fa)+len(ba) else None,
            'normal_angular_error_unoriented_mean_deg':float(np.concatenate((fu,bu)).mean()) if len(fu)+len(bu) else None,
            'p95_mm': float(np.percentile(both, 95)), 'thresholds_mm': thresholds,
            'registration': 'none_same_metric_coordinate_system_required'}


def align_meshes(prediction,reference,table_planes=None,max_distance_m=.03):
    """Rigid metric registration only. Never fit scale to the ground truth."""
    import copy
    from scipy.spatial.transform import Rotation
    source=copy.deepcopy(prediction);source.compute_vertex_normals();reference.compute_vertex_normals()
    planes=table_planes or {'prediction':[0,0,1,0],'reference':[0,0,1,0]}
    def plane(values):
        values=np.asarray(values,float);length=np.linalg.norm(values[:3])
        if values.shape!=(4,) or length<1e-8:raise ValueError('Mặt bàn cần [nx,ny,nz,d], theo mét.')
        return values[:3]/length,values[3]/length
    a,da=plane(planes['prediction']);b,db=plane(planes['reference'])
    rotation=Rotation.align_vectors(b[None],a[None])[0].as_matrix()
    delta=reference.get_center()-rotation@source.get_center()
    translation=-db*b-rotation@(-da*a)+(np.eye(3)-np.outer(b,b))@delta
    initial=np.eye(4);initial[:3,:3]=rotation;initial[:3,3]=translation
    first=source.sample_points_uniformly(5000);second=reference.sample_points_uniformly(5000)
    result=o3d.pipelines.registration.registration_icp(first,second,max_distance_m,initial,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100))
    if result.fitness<.25 or not np.isfinite(result.transformation).all():raise ValueError('ICP không đủ overlap; không chấm điểm trên căn chỉnh lỗi.')
    transform=result.transformation
    # ICP must not quietly invalidate the supplied table constraint.
    if np.degrees(np.arccos(np.clip((transform[:3,:3]@a)@b,-1,1)))>5:
        raise ValueError('ICP làm lệch pháp tuyến mặt bàn quá 5°.')
    source.transform(transform)
    report=dict(method='table_plane_then_rigid_ICP',T_reference_from_prediction=transform.tolist(),
        scale=1.,geometry_rescaled=False,fitness=result.fitness,inlier_rmse_m=result.inlier_rmse,
        table_planes_supplied=table_planes is not None,
        warning='Rigid registration can conceal pose offsets; inspect unaligned metrics too.')
    return source,report


def region_mesh(mesh,spec):
    result=o3d.geometry.TriangleMesh(mesh);triangles=np.asarray(mesh.triangles)
    if 'face_ids' in spec:
        ids=np.asarray(spec['face_ids'],int)
        if len(ids) and (ids.min()<0 or ids.max()>=len(triangles)):raise ValueError('Region face_ids ngoài mesh.')
        selected=np.zeros(len(triangles),bool);selected[ids]=True
    else:
        centers=np.asarray(mesh.vertices)[triangles].mean(1)
        lower=np.asarray(spec['min'],float);upper=np.asarray(spec['max'],float)
        if lower.shape!=(3,) or upper.shape!=(3,) or np.any(upper<=lower):raise ValueError('Region bounds không hợp lệ.')
        selected=((centers>=lower)&(centers<=upper)).all(1)
    result.remove_triangles_by_mask(~selected);result.remove_unreferenced_vertices();result.compute_vertex_normals()
    return result


def evaluate_geometry(prediction,reference,align=False,thresholds_mm=(1,2,5),regions=None,table_planes=None,samples=15000):
    raw=surface_metrics(prediction,reference,samples=samples,thresholds_mm=thresholds_mm)
    working=prediction;registration={'method':'none','scale':1.,'geometry_rescaled':False}
    if align:working,registration=align_meshes(prediction,reference,table_planes)
    result=dict(raw=raw,aligned=surface_metrics(working,reference,samples=samples,thresholds_mm=thresholds_mm) if align else raw,
                registration=registration,regions={},ground_truth_used_for_training=False)
    # Preserve the legacy top-level metric keys for existing CLI consumers.
    result.update({k:v for k,v in result['aligned'].items() if k!='registration'})
    result['registration_details']=registration
    if not align:result['registration']=raw['registration']
    for name,spec in (regions or {}).items():
        first,second=region_mesh(working,spec['prediction']),region_mesh(reference,spec['reference'])
        if not first.has_triangles() or not second.has_triangles():
            result['regions'][name]={'status':'unavailable_empty_region'};continue
        metrics=surface_metrics(first,second,samples=samples,thresholds_mm=thresholds_mm)
        metrics.update(prediction_area_fraction=first.get_surface_area()/working.get_surface_area(),
                       reference_area_fraction=second.get_surface_area()/reference.get_surface_area())
        result['regions'][name]=metrics
    return result


def raycast_silhouettes(mesh, shapes_poses, K):
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    for (h, w), pose in shapes_poses:
        y, x = np.indices((h, w), dtype=np.float32)
        camera = np.stack(((x-K[0, 2])/K[0, 0], (y-K[1, 2])/K[1, 1], np.ones_like(x)), -1)
        directions = camera@pose[:3, :3]
        origin = -pose[:3, :3].T@pose[:3, 3]
        rays = np.concatenate((np.broadcast_to(origin, directions.shape), directions), -1).astype(np.float32)
        depth = scene.cast_rays(o3d.core.Tensor(rays), nthreads=2)['t_hit'].numpy()
        yield np.isfinite(depth)
