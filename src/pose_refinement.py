"""Refine a saved camera orbit against rigid RGB-D correspondences.

The first camera fixes the scan's coordinate system. Only valid raw surface
measurements form constraints, including opaque labels/caps on a static object;
the solver cannot improve a bottle's appearance by reshaping it.
Raw poses are returned unchanged when independent validation does not improve.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


@dataclass
class PoseRefinement:
    poses: list
    accepted: bool = False
    constraints: int = 0
    before_mm: float = 0.0
    after_mm: float = 0.0


def refine_background_poses(colors, depths, masks, poses, K, dist_coeffs=None,
                            workspace_radius_m=None, workspace_height_m=None):
    result = PoseRefinement([T.copy() for T in poses])
    n = len(poses)
    if n < 4:
        return result
    distortion = np.zeros(5) if dist_coeffs is None else np.asarray(dist_coeffs, np.float64)
    orb = cv2.ORB_create(nfeatures=3000, fastThreshold=10)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    features = []
    for color, depth, mask, pose in zip(colors, depths, masks, poses):
        valid = np.isfinite(depth) & (depth > .25) & (depth < 2.5)
        measured_object = np.zeros(depth.shape, bool)
        T_wc = np.linalg.inv(pose)
        if workspace_radius_m is not None and workspace_height_m is not None:
            # Opaque labels/caps are rigid scene features when their *raw* depth
            # puts them above the table, away from depth holes/discontinuities.
            u, v = np.meshgrid(np.arange(depth.shape[1]), np.arange(depth.shape[0]))
            camera_grid = np.stack([(u - K[0, 2]) / K[0, 0] * depth,
                                    (v - K[1, 2]) / K[1, 1] * depth, depth], axis=-1)
            world_grid = camera_grid @ T_wc[:3, :3].T + T_wc[:3, 3]
            measured_object = (valid & (world_grid[:, :, 2] > .05)
                               & (world_grid[:, :, 2] < workspace_height_m)
                               & (np.sum(world_grid[:, :, :2] ** 2, axis=2) < (1.7 * workspace_radius_m) ** 2))
            local_range = cv2.dilate(depth, np.ones((3, 3), np.uint8)) - cv2.erode(depth, np.ones((3, 3), np.uint8))
            measured_object &= local_range < .015
        if mask is not None:
            valid &= (cv2.dilate(mask, np.ones((25, 25), np.uint8)) == 0) | measured_object
        eligible = cv2.erode(valid.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
        keypoints, descriptors = orb.detectAndCompute(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), eligible)
        uv = np.array([key.pt for key in keypoints], np.float64).reshape(-1, 2)
        if descriptors is None:
            features.append((None, np.empty((0, 3)), np.empty(0, bool)))
            continue
        xy = np.rint(uv).astype(int)
        z = cv2.medianBlur(depth.astype(np.float32), 3)[xy[:, 1], xy[:, 0]]
        rays = cv2.undistortPoints(uv.reshape(-1, 1, 2), K, distortion).reshape(-1, 2)
        camera = np.column_stack([rays * z[:, None], z])
        world = camera @ T_wc[:3, :3].T + T_wc[:3, 3]
        features.append((descriptors, world, measured_object[xy[:, 1], xy[:, 0]]))

    source_indices, target_indices, source_points, target_points, weights = [], [], [], [], []
    rng = np.random.default_rng(17)
    for i in range(n):
        desc_i, world_i, object_i = features[i]
        if desc_i is None:
            continue
        for j in range(i + 1, n):
            desc_j, world_j, object_j = features[j]
            if desc_j is None:
                continue
            # Metric agreement rejects repeated floor-tile patterns and remote views.
            matches = matcher.knnMatch(desc_i, desc_j, k=2)
            pairs = [(a.queryIdx, a.trainIdx) for pair in matches if len(pair) == 2
                     for a, b in [pair] if a.distance < .70 * b.distance]
            if len(pairs) < 15:
                continue
            pairs = np.asarray(pairs)
            left, right = world_i[pairs[:, 0]], world_j[pairs[:, 1]]
            measured_pair = object_i[pairs[:, 0]] & object_j[pairs[:, 1]]
            distance = np.linalg.norm(left - right, axis=1)
            keep = np.flatnonzero(distance < .08)
            if len(keep) < 15 or np.median(distance[keep]) > .05:
                continue
            # Uniformly limit each pair so a single textured wall cannot dominate.
            keep = rng.choice(keep, min(60, len(keep)), replace=False)
            source_indices.extend([i] * len(keep))
            target_indices.extend([j] * len(keep))
            source_points.extend(left[keep])
            target_points.extend(right[keep])
            weights.extend(np.where(measured_pair[keep], 3., 1.))
    if len(source_indices) < max(100, n * 10):
        return result
    ii, jj = np.array(source_indices), np.array(target_indices)
    left, right = np.array(source_points), np.array(target_points)
    weights = np.array(weights)
    # Every fifth constraint is held out of optimization.
    validation = np.arange(len(ii)) % 5 == 0
    train = ~validation
    result.constraints = int(np.count_nonzero(train))
    m = result.constraints
    sparsity = lil_matrix((3 * m + 6 * (n - 1), 6 * (n - 1)), dtype=int)
    for row, (i, j) in enumerate(zip(ii[train], jj[train])):
        for node in (i, j):
            if node:
                sparsity[3 * row:3 * row + 3, 6 * (node - 1):6 * node] = 1
    sparsity[3 * m:, :] = np.eye(6 * (n - 1), dtype=int)

    def corrections(x):
        parameters = np.vstack([np.zeros((1, 6)), x.reshape(-1, 6)])
        rotations = np.array([cv2.Rodrigues(p[:3])[0] for p in parameters])
        return rotations, parameters[:, 3:]

    def differences(x, subset):
        rotation, translation = corrections(x)
        a, b = ii[subset], jj[subset]
        return (np.einsum('nij,nj->ni', rotation[a], left[subset]) + translation[a]
                - np.einsum('nij,nj->ni', rotation[b], right[subset]) - translation[b])

    def residual(x):
        prior = (x.reshape(-1, 6) * [.04, .04, .04, .12, .12, .12]).ravel()
        return np.r_[(differences(x, train) * weights[train, None]).ravel(), prior]

    start = np.zeros(6 * (n - 1))
    optimized = least_squares(residual, start, jac_sparsity=sparsity.tocsr(),
                              loss='soft_l1', f_scale=.004, max_nfev=45,
                              ftol=1e-5, xtol=1e-5, gtol=1e-5)
    before = float(np.median(np.linalg.norm(differences(start, validation), axis=1)))
    after = float(np.median(np.linalg.norm(differences(optimized.x, validation), axis=1)))
    result.before_mm, result.after_mm = 1000 * before, 1000 * after
    # Do not replace already good poses for negligible or unverified gains.
    if not np.isfinite(after) or after >= .9 * before:
        return result
    rotations, translations = corrections(optimized.x)
    candidate = []
    for original, rotation, translation in zip(poses, rotations, translations):
        correction = np.eye(4)
        correction[:3, :3], correction[:3, 3] = rotation, translation
        updated = original @ np.linalg.inv(correction)
        shift = np.linalg.norm(np.linalg.inv(updated)[:3, 3] - np.linalg.inv(original)[:3, 3])
        if shift > .12 or np.linalg.norm(cv2.Rodrigues(rotation)[0]) > np.radians(12):
            return result
        candidate.append(updated)
    result.poses, result.accepted = candidate, True
    return result
