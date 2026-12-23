"""Capture guidance derived from observed pose; no object model or glass depth."""
import cv2
import numpy as np
from transparent3d.geometry import validate_pose
from transparent3d.scene import intrinsics_matrix

BOX_EDGES=((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7))


def live_capture_options(config):
    """Live handheld defaults; standalone legacy CapturePolicy defaults stay intact."""
    options=dict(config.get('capture',{}));live=config.get('live_scan',{})
    profile=live.get('capture_profile','handheld')
    if profile not in ('strict','handheld'):raise ValueError('Unknown live capture profile')
    if profile=='handheld':
        options.update(max_speed_m_s=.18,max_angular_speed_deg_s=20.,stationary_dwell_s=.08,
                       interval_s=.45,reset_stability_after_save=False)
    options.update(live.get('capture_overrides',{}))
    return options


def workspace_vertices(radius,height):
    if not np.isfinite([radius,height]).all() or min(radius,height)<=0:raise ValueError('Invalid workspace box')
    ring=np.array([[-radius,-radius],[radius,-radius],[radius,radius],[-radius,radius]])
    return np.vstack([np.column_stack((ring,np.full(4,z))) for z in (0.,height)])


def workspace_box(pose,intr,radius,height):
    """Configured metric volume; it is not an inferred tight object bounding box."""
    if pose is None:return None
    T=validate_pose(pose)
    vertices=workspace_vertices(radius,height)
    camera=vertices@T[:3,:3].T+T[:3,3]
    if np.any(camera[:,2]<=.05):return None
    uv=cv2.projectPoints(vertices,cv2.Rodrigues(T[:3,:3])[0],T[:3,3],intrinsics_matrix(intr),
        np.asarray(intr.get('coeffs',[0.]*5),float))[0].reshape(-1,2)
    if not np.isfinite(uv).all():return None
    return uv
