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


def surface_metrics(prediction, reference, samples=15000, seed=17):
    if not prediction.has_triangles() or not reference.has_triangles():
        raise ValueError('Cần hai mesh có tam giác, cùng hệ tọa độ và đơn vị mét.')
    o3d.utility.random.seed(seed)
    def distance(first, second):
        scene = o3d.t.geometry.RaycastingScene(nthreads=2)
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(second))
        points = np.asarray(first.sample_points_uniformly(samples).points).astype(np.float32)
        return scene.compute_distance(o3d.core.Tensor(points)).numpy()
    forward = distance(prediction, reference); backward = distance(reference, prediction)
    both = np.concatenate((forward, backward))*1000
    thresholds = {}
    for mm in (1, 2, 5):
        precision = float(np.mean(forward <= mm/1000)); recall = float(np.mean(backward <= mm/1000))
        thresholds[str(mm)] = {'precision': precision, 'recall': recall,
                               'fscore': 2*precision*recall/max(precision+recall, 1e-12)}
    return {'symmetric_mean_mm': float(both.mean()), 'median_mm': float(np.median(both)),
            'p95_mm': float(np.percentile(both, 95)), 'thresholds_mm': thresholds,
            'registration': 'none_same_metric_coordinate_system_required'}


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
