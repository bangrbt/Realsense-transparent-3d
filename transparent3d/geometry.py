"""Camera geometry in meters: world/table z up, OpenCV camera z forward."""
import numpy as np


def validate_pose(pose):
    pose = np.asarray(pose, dtype=np.float64)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(pose[:3, :3].T@pose[:3, :3], np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-3)):
        raise ValueError('Pose phải là SE(3) 4×4: T_cam_from_world, đơn vị mét.')
    return pose


def project(points, pose, K):
    camera = np.asarray(points)@pose[:3, :3].T+pose[:3, 3]
    return camera[:, :2]/np.maximum(camera[:, 2:], 1e-8) @ K[:2, :2].T+K[:2, 2], camera[:, 2]


def orbit_pose(angle, radius=.4, elevation=.18, target_z=.05):
    origin = np.array([radius*np.cos(angle), radius*np.sin(angle), elevation])
    forward = np.array([0., 0., target_z])-origin
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.]); right /= np.linalg.norm(right)
    result = np.eye(4)
    result[:3, :3] = [right, np.cross(forward, right), forward]
    result[:3, 3] = -result[:3, :3]@origin
    return result


def workspace_roi(shape, pose, K, radius, height):
    import cv2
    angle = np.linspace(0, 2*np.pi, 48, endpoint=False)
    ring = np.column_stack((radius*np.cos(angle), radius*np.sin(angle), np.zeros_like(angle)))
    points = np.concatenate((ring+[0, 0, .002], ring+[0, 0, height]))
    uv, z = project(points, pose, K)
    if (z <= .01).any():
        raise ValueError('Thể tích quét nằm sau hoặc sát camera.')
    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(uv).astype(np.int32)), 255)
    return mask
