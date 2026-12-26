"""Height of an object seen only from above: what silhouettes prove, and what they do not.

A visual hull seen from above keeps a false cap over a flat opening. The cap
is about R*tan(elevation) tall, because no silhouette looks along the rim.

World frame: metres, z up, support plane z=0. Every foreground pixel needs
matter somewhere on its ray. Inside the hull that ray reaches no lower than
z_min, so the object must reach at least z_min. The largest z_min of a view is
its lower bound h_i on the object top. No physical size is used.

* flat top: the far rim stays visible, so h_i is the same at every elevation;
* rounded top of radius R: the silhouette slides down it, h_i falls by about
  R*(cos(e_low)-cos(e_high)) as the camera climbs.

Only the flat case is clipped; a doubtful one also needs the circular rim seen
in RGB (rim_constraints) at the same height. Otherwise the interval [h, hull top] is reported
and geometry is left alone. Assumes correct masks and mutually consistent poses.
"""
import numpy as np
import open3d as o3d

MIN_VIEWS = 12              # enough for separate low and high camera groups
MIN_COVERAGE = .85          # synthetic: reached at about 3 mm of random pose error
MIN_EXCESS_M = .004         # the bound itself reads 1-3 mm low on narrow necks
MIN_ROUND_DROP_M = .004     # a rounded top must be distinguishable from noise
FLAT_RATIO = .5             # midpoint between flat (0) and hemispherical (1)
CLEARLY_FLAT_RATIO = .25    # above this a shallow dome looks alike: the RGB rim must confirm
RIM_AGREEMENT_M = .005
TOP_PIXEL_FRACTION = .0025  # ignore isolated pixels on the silhouette edge


def view_bounds(mesh, views, K):
    """Per view: (h_i in metres, elevation to that height in degrees, mask coverage)."""
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    vertices = np.asarray(mesh.vertices)
    middle = (vertices.min(0)+vertices.max(0))/2
    size = float(np.linalg.norm(np.ptp(vertices, axis=0)))

    def first_hit(origins, directions):
        rays = np.concatenate((origins, directions), 1).astype(np.float32)
        return scene.cast_rays(o3d.core.Tensor(rays), nthreads=2)['t_hit'].numpy()

    rows = []
    for v in views:
        known = v.mask > 0 if v.valid_mask is None else (v.mask > 0) & (v.valid_mask > 0)
        y, x = np.nonzero(known)
        if len(x) < 50:
            continue
        origin = -v.pose[:3, :3].T@v.pose[:3, 3]
        rays = np.column_stack(((x-K[0, 2])/K[0, 0], (y-K[1, 2])/K[1, 1], np.ones(len(x))))@v.pose[:3, :3]
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        length = float(np.linalg.norm(middle-origin))+size
        near = first_hit(np.broadcast_to(origin, rays.shape), rays)
        # The same ray cast backwards gives its last exit from the hull.
        far = length-first_hit(origin+length*rays, -rays)
        hit = np.isfinite(near) & np.isfinite(far)
        if hit.sum() < 50:
            rows.append((np.nan, np.nan, float(hit.mean())))
            continue
        lowest = np.sort(origin[2]+np.minimum(near[hit]*rays[hit, 2], far[hit]*rays[hit, 2]))
        height = float(lowest[-max(1, int(TOP_PIXEL_FRACTION*len(lowest)))])
        elevation = float(np.degrees(np.arctan2(origin[2]-height, np.linalg.norm((origin-middle)[:2]))))
        rows.append((height, elevation, float(hit.mean())))
    return np.array(rows, float).reshape(-1, 3)


def section_radius(mesh, z):
    """Equivalent radius of the hull section at height z (area from the divergence theorem)."""
    points = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)]
    side = points[:, :, 2]-z
    area = 0.
    for triangle, d in zip(points, side):
        above = d > 0
        if above.all() or not above.any():
            continue
        cut = []
        for i in range(3):
            j = (i+1) % 3
            if above[i] != above[j]:
                cut.append(triangle[i]+(triangle[j]-triangle[i])*d[i]/(d[i]-d[j]))
        a, b = cut
        normal = np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])
        # Orient each segment by the outward surface normal.
        if (b[1]-a[1])*normal[0]-(b[0]-a[0])*normal[1] < 0:
            a, b = b, a
        area += .5*(a[0]*b[1]-b[0]*a[1])
    return float(np.sqrt(max(area, 0.)/np.pi))


def estimate_top(mesh, views, K, rim=None):
    """Interval for the object top, and a ceiling only when a flat top is supported."""
    hull_top = float(np.asarray(mesh.vertices)[:, 2].max())
    report = dict(method='silhouette_ray_lower_bound', applied=False, ceiling_m=None, shape='undetermined',
                  hull_top_m=hull_top, training_views=len(views), manual_dimensions_used=False,
                  heldout_views_used=False, frame='table z=0, z up, metres',
                  assumption='Correct masks and consistent poses; a flat top is horizontal.')
    rows = view_bounds(mesh, views, K)
    coverage = float(np.median(rows[:, 2])) if len(rows) else 0.
    report['median_mask_coverage'] = coverage
    rows = rows[np.isfinite(rows[:, 0])]
    if len(rows) < MIN_VIEWS:
        return dict(report, reason='too_few_views')
    if coverage < MIN_COVERAGE:
        # Conflicting poses carved the hull away; its rays bound nothing.
        return dict(report, reason='hull_does_not_cover_masks')
    rows = rows[np.argsort(rows[:, 1])]
    count = max(5, len(rows)//4)
    low, high = rows[:count], rows[-count:]
    height, top_height = float(np.median(low[:, 0])), float(np.median(high[:, 0]))
    e_low, e_high = float(np.median(low[:, 1])), float(np.median(high[:, 1]))
    radius = section_radius(mesh, .9*height)
    round_drop = radius*float(np.cos(np.radians(e_low))-np.cos(np.radians(e_high)))
    drop = height-top_height
    report.update(lower_bound_m=height, interval_m=[min(height, hull_top), hull_top],
                  ambiguity_mm=1000*max(0., hull_top-height),
                  low_view_spread_mm=1000*float(np.median(np.abs(low[:, 0]-height))),
                  elevation_low_high_deg=[e_low, e_high], section_radius_mm=1000*radius,
                  observed_drop_mm=1000*drop, drop_if_rounded_mm=1000*round_drop)
    confirmed = False
    if rim is not None and rim.get('accepted'):
        difference = rim['height_m']-height
        # A lower circle is a shoulder, label or liquid line, not the top.
        confirmed = abs(difference) <= RIM_AGREEMENT_M
        report.update(rgb_rim_difference_mm=1000*difference, rgb_rim_confirms=confirmed)
        if difference > RIM_AGREEMENT_M:
            return dict(report, reason='rgb_rim_above_silhouette_bound')
    if round_drop >= MIN_ROUND_DROP_M:
        report['roundness_ratio'] = drop/round_drop
        if abs(drop) > FLAT_RATIO*round_drop:
            return dict(report, shape='not_flat', reason='top_is_not_flat')
        if abs(drop) > CLEARLY_FLAT_RATIO*round_drop and not confirmed:
            return dict(report, reason='flat_or_shallow_dome_without_rgb_rim')
    elif not confirmed:
        return dict(report, reason='elevation_range_cannot_separate_flat_from_rounded')
    report['shape'] = 'flat'
    if hull_top-height < MIN_EXCESS_M:
        return dict(report, reason='excess_within_bound_uncertainty')
    return dict(report, applied=True, ceiling_m=height, reason='flat_top_supported')


def rim_is_top(rim, estimate):
    """An RGB circle may cap the object only if silhouettes need nothing far above it."""
    bound = estimate.get('lower_bound_m')
    return bound is None or rim['height_m'] >= bound-RIM_AGREEMENT_M


def message(report):
    """Vietnamese warning when the height stays ambiguous; None when it is settled."""
    if not report or report.get('applied') or report.get('reason') in ('excess_within_bound_uncertainty', 'disabled'):
        return None
    if 'interval_m' not in report:
        return ('Chưa kiểm được chiều cao đỉnh vật: mesh không phủ đủ mask (pose hoặc mask chưa khớp nhau) '
                'hoặc quá ít góc nhìn.')
    low, high = (1000*v for v in report['interval_m'])
    if high-low < 1000*MIN_EXCESS_M:
        return None
    return (f'Chiều cao đỉnh vật chỉ xác định được trong khoảng {low:.0f}–{high:.0f} mm. '
            'Chụp thêm vài góc thấp, ngang tầm miệng vật.')
