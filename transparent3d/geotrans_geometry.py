"""RGB-only soft carving and independent 3D->2D feedback in world metres.

The held-out image never contributes to its own volume. Donors are immutable
initial predictions: a later round cannot indirectly reintroduce that image.
Unknown pixels abstain, including pixels outside the search ROI.
"""
from dataclasses import dataclass
import cv2
import numpy as np

from transparent3d.geometry import validate_pose


@dataclass
class Observation:
    name: str
    probability: np.ndarray
    observed: np.ndarray
    pose: np.ndarray
    weight: float = 1.
    holdout: bool = False


def direction(pose, center):
    camera = -pose[:3, :3].T @ pose[:3, 3]
    vector = camera - center
    return vector / max(np.linalg.norm(vector), 1e-9)


def camera_pixels(camera, K, distortion=None, distortion_model='brown_conrady'):
    model = distortion_model.removeprefix('distortion.')
    if distortion is None or not np.any(distortion):
        uv = camera @ K.T
        return uv[:, :2]/np.maximum(camera[:, 2:], 1e-8)
    if model == 'brown_conrady':
        return cv2.projectPoints(camera, np.zeros(3), np.zeros(3), K, distortion)[0].reshape(-1, 2)
    if model == 'inverse_brown_conrady':
        # Match librealsense rs2_project_point_to_pixel, including the radial
        # coordinates used by its inverse-Brown tangential terms. Inverting
        # OpenCV's forward-Brown polynomial is not the SDK mapping.
        xy=camera[:,:2]/np.maximum(camera[:,2:],1e-8)
        radius2=np.sum(xy*xy,axis=1);k1,k2,p1,p2,k3=np.asarray(distortion).ravel()
        radial=1+radius2*(k1+radius2*(k2+radius2*k3));x,y=(xy*radial[:,None]).T
        native=np.c_[x+2*p1*x*y+p2*(radius2+2*x*x),y+2*p2*x*y+p1*(radius2+2*y*y)]
        return native*np.array([K[0,0],K[1,1]])+np.array([K[0,2],K[1,2]])
    raise ValueError(f'GeoTrans chưa hỗ trợ distortion_model={distortion_model}.')


def camera_rays(pixels, K, distortion=None, distortion_model='brown_conrady'):
    model = distortion_model.removeprefix('distortion.')
    if distortion is None or not np.any(distortion) or model == 'brown_conrady':
        return cv2.undistortPoints(pixels, K, distortion).reshape(-1, 2)
    if model == 'inverse_brown_conrady':
        native=cv2.undistortPoints(pixels,K,None).reshape(-1,2)
        xy=native.copy();k1,k2,p1,p2,k3=np.asarray(distortion).ravel()
        # SDK uses ten fixed-point iterations; validated against its installed
        # deprojection primitive, not only against our own round trip.
        for _ in range(10):
            radius2=np.sum(xy*xy,axis=1)
            radial=1+radius2*(k1+radius2*(k2+radius2*k3));x,y=(xy*radial[:,None]).T
            tangent=np.c_[2*p1*x*y+p2*(radius2+2*x*x),2*p2*x*y+p1*(radius2+2*y*y)]
            xy=(native-tangent)/radial[:,None]
        return xy
    raise ValueError(f'GeoTrans chưa hỗ trợ distortion_model={distortion_model}.')


def project_samples(points, observation, K, distortion=None, distortion_model='brown_conrady'):
    """Bilinear probabilities; observation validity requires all four pixels."""
    camera = points @ observation.pose[:3, :3].T + observation.pose[:3, 3]
    uv = camera_pixels(camera, K, distortion, distortion_model)
    h, w = observation.probability.shape
    valid = (camera[:, 2] > .02) & np.isfinite(uv).all(1)
    valid &= (uv[:, 0] >= 0) & (uv[:, 0] < w-1) & (uv[:, 1] >= 0) & (uv[:, 1] < h-1)
    xy = np.where(valid[:, None], uv, -10).astype(np.float32)
    # Explicit bilinear sampling avoids OpenCV remap's SHRT_MAX destination
    # limit for >32767 lattice points. Unknown corners always abstain.
    x = np.clip(xy[:, 0], 0, w-1.0001)
    y = np.clip(xy[:, 1], 0, h-1.0001)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    dx, dy = x-x0, y-y0
    plane = observation.probability
    p = ((1-dx)*(1-dy)*plane[y0,x0]+dx*(1-dy)*plane[y0,x0+1]
         +(1-dx)*dy*plane[y0+1,x0]+dx*dy*plane[y0+1,x0+1])
    known = observation.observed
    valid &= known[y0,x0] & known[y0,x0+1] & known[y0+1,x0] & known[y0+1,x0+1]
    return p.astype(np.float32), valid


def soft_carve(points, donors, K, distortion=None, min_donors=3, distortion_model='brown_conrady'):
    """Equation 6, with a nonzero floor on the *heuristic* pixel confidence.

    Return occupancy, independent-view support count and confidence. These are
    geometric agreement measures, never calibrated probabilities of correctness.
    """
    total = np.zeros(len(points), np.float32)
    weighted = np.zeros_like(total)
    squared = np.zeros_like(total)
    count = np.zeros(len(points), np.uint16)
    for donor in donors:
        if donor.weight <= 0:continue
        p, known = project_samples(points, donor, K, distortion, distortion_model)
        weight = float(donor.weight) * (.25 + .75*np.abs(2*p-1)) * known
        weighted += weight*p
        squared += weight*p*p
        total += weight
        count += known.astype(np.uint16)
    occupancy = np.divide(weighted, total, out=np.zeros_like(total), where=total > 0)
    second = np.divide(squared, total, out=np.zeros_like(total), where=total > 0)
    disagreement = np.maximum(second-occupancy*occupancy, 0)
    # View count alone is not geometric confidence: mutually contradicting
    # silhouettes must abstain even when there are many of them.
    consistency = np.clip(1-4*disagreement, 0, 1)
    confidence = np.where(count >= min_donors, count/max(len(donors), 1)*consistency, 0).astype(np.float32)
    return occupancy, count, confidence


def select_donors(target, observations, center, min_angle_deg=8., max_donors=8):
    """Exclude self, held-out images and near-duplicate viewing directions."""
    reference = direction(target.pose, center)
    threshold = np.cos(np.radians(min_angle_deg))
    candidates = [v for v in observations if v.name != target.name and not v.holdout
                  and v.weight > 0 and direction(v.pose, center) @ reference < threshold]
    # Strongest first, then greedily add directions farthest from the selected set.
    candidates.sort(key=lambda v: (-v.weight, v.name))
    chosen = []
    while candidates and len(chosen) < max_donors:
        if chosen:
            distances = [min(1-direction(v.pose, center) @ direction(c.pose, center) for c in chosen)
                         for v in candidates]
            index = int(np.argmax(distances))
            if distances[index] < 1-threshold:
                break
        else:
            index = 0
        chosen.append(candidates.pop(index))
    return chosen


def lovo_feedback(target, observations, K, bounds, options, distortion=None, cancelled=None, distortion_model='brown_conrady'):
    """Ray-march an implicit soft volume; no sparse point-splat holes are filled.

    The raster is bounded for CPU cost; pixel centres are mapped back to the
    native raster before unprojection. Feedback outside the metric AABB is unknown.
    """
    low, high = np.asarray(bounds, np.float64)
    center = (low+high)*.5
    donors = select_donors(target, observations, center, options.min_angle_deg, options.max_donors)
    h, w = target.probability.shape
    empty = np.zeros((h, w), np.float32)
    info = {'donors': [v.name for v in donors], 'self_excluded': True,
            'heldout_donors_used': False, 'donor_state': 'immutable_initial_predictions',
            'status': 'insufficient_independent_views'}
    if len(donors) < options.min_donors:
        return empty.copy(), empty.copy(), info
    factor = min(1., options.feedback_size/max(h, w))
    rh, rw = max(2, round(h*factor)), max(2, round(w*factor))
    yy, xx = np.mgrid[:rh, :rw]
    pixels = np.stack(((xx+.5)*w/rw-.5, (yy+.5)*h/rh-.5), -1).reshape(-1, 1, 2).astype(np.float64)
    rays2 = camera_rays(pixels, K, distortion, distortion_model)
    rays = np.column_stack((rays2, np.ones(len(rays2)))) @ target.pose[:3, :3]
    origin = -target.pose[:3, :3].T @ target.pose[:3, 3]
    parallel = np.abs(rays) <= 1e-12
    inverse = np.divide(1., rays, out=np.zeros_like(rays), where=~parallel)
    near, far = (low-origin)*inverse, (high-origin)*inverse
    lower = np.where(parallel, -np.inf, np.minimum(near, far))
    upper = np.where(parallel, np.inf, np.maximum(near, far))
    outside = (parallel & ((origin < low) | (origin > high))).any(1)
    start = np.maximum(lower.max(1), .02)
    end = upper.min(1)
    intersects = ~outside & np.isfinite(start) & np.isfinite(end) & (end > start)
    geometry = np.zeros(len(rays), np.float32)
    confidence = np.zeros_like(geometry)
    ids = np.flatnonzero(intersects)
    # At most chunk_rays * ray_samples points are materialized at once.
    for offset in range(0, len(ids), 512):
        if cancelled and cancelled():
            raise InterruptedError('Đã dừng phản hồi hình học GeoTrans.')
        selected = ids[offset:offset+512]
        t = start[selected, None] + (end-start)[selected, None]*np.linspace(0, 1, options.ray_samples)
        points = (origin+rays[selected, None]*t[:, :, None]).reshape(-1, 3)
        p, _, c = soft_carve(points, donors, K, distortion, options.min_donors, distortion_model)
        p, c = p.reshape(t.shape), c.reshape(t.shape)
        supported = c > 0
        # Soft silhouette = maximum occupied evidence along a ray. A ray with
        # no independently supported samples abstains rather than voting BG.
        scores = np.where(supported, p, -1)
        best = scores.argmax(1)
        geometry[selected] = np.maximum(scores[np.arange(len(selected)), best], 0)
        confidence[selected] = c[np.arange(len(selected)), best]
    coarse = geometry.reshape(rh, rw)
    confidence = confidence.reshape(rh, rw)
    # A low-resolution feedback pixel spans several native boundary pixels.
    # Its silhouette location is unresolved: never mark that band confident.
    binary = np.uint8(coarse >= options.occupancy_threshold)
    edge_band = cv2.dilate(binary, np.ones((5, 5), np.uint8)) != cv2.erode(binary, np.ones((5, 5), np.uint8))
    confidence[edge_band] = 0
    geometry = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_LINEAR)
    # Nearest confidence avoids inventing support on an unobserved neighbouring ray.
    confidence = cv2.resize(confidence, (w, h), interpolation=cv2.INTER_NEAREST)
    confidence *= target.observed
    info.update(status='available', raster_shape=[rh, rw], ray_samples=options.ray_samples,
                supported_fraction=float(np.mean(confidence > 0)), fusion='weighted_probability_mean',
                confidence_uses_donor_disagreement=True, unresolved_boundary_radius_native_px=2*max(w/rw,h/rh))
    return geometry, confidence, info


def validated_observation(name, probability, observed, pose, weight=1., holdout=False):
    p = np.asarray(probability, np.float32)
    if p.ndim != 2 or min(p.shape) < 2 or p.shape != np.shape(observed) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('GeoTrans cần xác suất hữu hạn [0,1] và vùng quan sát cùng raster.')
    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError('Trọng số góc nhìn GeoTrans phải thuộc [0,1].')
    return Observation(str(name), p.copy(), np.asarray(observed, bool).copy(), validate_pose(pose), float(weight), bool(holdout))
