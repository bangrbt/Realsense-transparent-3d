"""Mesh/point metrics in known world coordinates; never use glass raw depth as GT."""
import numpy as np
import open3d as o3d


def make_mesh(vertices, faces):
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(vertices, np.float64)),
                                    o3d.utility.Vector3iVector(np.asarray(faces, np.int32)))
    mesh.remove_degenerate_triangles(); mesh.remove_duplicated_triangles(); mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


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
