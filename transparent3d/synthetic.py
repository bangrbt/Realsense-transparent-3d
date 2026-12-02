"""Procedural training data and calibrated geometry tests authored in this project.

The image warp/tint is a simple illustration of transparency, not a physical
refraction simulator or evidence of real-glass segmentation accuracy.
"""
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d

from transparent3d.geometry import orbit_pose
from transparent3d.evaluation import raycast_silhouettes
from transparent3d.scene import write_json


def background_image(seed, size):
    rng = np.random.default_rng(seed)
    y, x = np.indices((size, size), dtype=np.float32)
    colors = rng.uniform(70, 190, 3)
    base = colors+20*np.sin(x[..., None]/rng.uniform(2, 25)+np.arange(3))
    base = base+15*np.cos(y[..., None]/rng.uniform(2, 25))
    return np.clip(base+rng.normal(0, 2, (size, size, 3)), 0, 255).astype(np.uint8)


def glass_appearance(background, mask, seed):
    rng = np.random.default_rng(seed)
    h, w = mask.shape
    y, x = np.indices((h, w), dtype=np.float32)
    dx = rng.uniform(2, 5)*np.sin(y/rng.uniform(7, 15))
    dy = rng.uniform(1, 3)*np.cos(x/rng.uniform(7, 15))
    warped = cv2.remap(background, x+dx, y+dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    result = background.copy()
    foreground = mask > 0
    tint = rng.uniform(110, 200, 3)
    result[foreground] = np.clip(.80*warped[foreground]+.20*tint+12, 0, 255).astype(np.uint8)
    contours, _ = cv2.findContours(np.uint8(foreground), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, tuple(map(int, rng.uniform(210, 250, 3))), 1, cv2.LINE_AA)
    return result


def segmentation_example(seed, size=96, with_background=False):
    rng = np.random.default_rng(seed)
    output_size = size
    size = size*int(rng.integers(1, 4))  # Match weak subpixel rims after camera-image downsampling.
    mask = np.zeros((size, size), np.uint8)
    for _ in range(int(rng.integers(1, 3))):
        x = int(rng.integers(size//6, size//2)); y = int(rng.integers(size//6, size//2))
        w = int(rng.integers(size//9, size//3)); h = int(rng.integers(size//3, 2*size//3))
        choice = int(rng.integers(0, 3))
        if choice == 0:
            cv2.ellipse(mask, (x+w//2, y+h//2), (w//2, h//2), 0, 0, 360, 255, -1)
        elif choice == 1:
            polygon = np.array([[x, y+h], [x+2, y+h//4], [x+w//3, y+h//6],
                                [x+w//3, y], [x+2*w//3, y], [x+2*w//3, y+h//6],
                                [x+w-2, y+h//4], [x+w, y+h]], np.int32)
            cv2.fillPoly(mask, [polygon], 255)
        else:
            cv2.rectangle(mask, (x, y), (x+w, y+h), 255, -1)
            # A cup handle with a real hole, not a transparent wall dropout.
            cv2.ellipse(mask, (x+w, y+h//2), (w//2, h//3), 0, 0, 360, 255, -1)
            cv2.ellipse(mask, (x+w+2, y+h//2), (max(2, w//4), max(2, h//5)), 0, 0, 360, 0, -1)
    background = background_image(seed+1000, size)
    image = glass_appearance(background, mask, seed+2000)
    image = cv2.resize(image, (output_size, output_size), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (output_size, output_size), interpolation=cv2.INTER_NEAREST)
    background = cv2.resize(background, (output_size, output_size), interpolation=cv2.INTER_AREA)
    return (image, mask, background) if with_background else (image, mask)


def create_scene(directory, views=12, seed=17):
    directory = Path(directory)
    for folder in ('color', 'depth_raw', 'ground_truth_masks'):
        (directory/folder).mkdir(parents=True, exist_ok=True)
    first = o3d.geometry.TriangleMesh.create_box(.035, .035, .09).translate((-.055, -.0175, 0))
    second = o3d.geometry.TriangleMesh.create_box(.035, .035, .09).translate((.020, -.0175, 0))
    reference = first+second
    K = np.array([[640., 0., 640.], [0., 640., 360.], [0., 0., 1.]])
    poses = [orbit_pose(angle) for angle in np.linspace(0, 2*np.pi, views, endpoint=False)]
    shapes = [(720, 1280)]*views
    masks = list(raycast_silhouettes(reference, zip(shapes, poses), K))
    background = cv2.resize(background_image(seed, 1280), (1280, 720))
    cv2.imwrite(str(directory/'background.png'), background)
    records = []; labels = {}
    for i, (pose, mask) in enumerate(zip(poses, masks)):
        name = f'{i:04d}'
        cv2.imwrite(str(directory/'color'/f'{name}.png'), glass_appearance(background, mask, seed+i))
        cv2.imwrite(str(directory/'depth_raw'/f'{name}.png'), np.zeros((720, 1280), np.uint16))
        cv2.imwrite(str(directory/'ground_truth_masks'/f'{name}.png'), np.uint8(mask)*255)
        records.append({'stem': name, 'pose_valid': True, 'pose_source': 'synthetic_ground_truth',
                        'T_cam_from_world': pose.tolist()})
        labels[name] = {'source': 'synthetic_ground_truth', 'path': f'ground_truth_masks/{name}.png'}
    write_json(directory/'frames.json', records)
    write_json(directory/'labels.json', labels)
    write_json(directory/'intrinsics.json', {'width': 1280, 'height': 720, 'fx': 640., 'fy': 640.,
                                             'cx': 640., 'cy': 360., 'coeffs': [0.]*5, 'depth_scale': .001})
    write_json(directory/'workspace.json', {'radius_m': .085, 'height_m': .14})
    o3d.io.write_triangle_mesh(str(directory/'reference.ply'), reference)
    return directory
