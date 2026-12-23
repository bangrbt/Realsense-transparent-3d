#!/usr/bin/env python3
"""Generate tiny self-rendered adapter smoke data. No external images/models.

The supplied boxes are synthetic GT prompts for this functional check only.
Its metrics must not register an adapter for real-world inference.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def generate(out):
    import cv2
    import numpy as np
    import open3d as o3d
    from transparent3d.geometry import orbit_pose
    from transparent3d.evaluation import raycast_silhouettes
    from transparent3d.synthetic import background_image, glass_appearance
    from transparent3d.scene import write_image, write_json
    out = Path(out)
    if out.exists():raise ValueError('Use a fresh synthetic dataset directory.')
    K = np.array([[230., 0., 128.], [0., 230., 128.], [0., 0., 1.]])
    objects = [
        ('train', 'synthetic_cuboid', o3d.geometry.TriangleMesh.create_box(.055,.04,.1).translate((-.0275,-.02,0))),
        ('train', 'synthetic_sphere', o3d.geometry.TriangleMesh.create_sphere(.04).translate((0,0,.04))),
        ('validation', 'synthetic_cone', o3d.geometry.TriangleMesh.create_cone(.04,.1)),
        ('validation', 'synthetic_torus', o3d.geometry.TriangleMesh.create_torus(.035,.012).translate((0,0,.055)))]
    items = []
    for index, (split, identity, mesh) in enumerate(objects):
        pose = orbit_pose(index*.65, radius=.3, elevation=.14, target_z=.05)
        mask = list(raycast_silhouettes(mesh, [((256,256),pose)], K))[0]
        background = background_image(400+index, 256)
        image = glass_appearance(background, mask, 500+index)
        write_image(out/(identity+'.png'), image)
        write_image(out/(identity+'_mask.png'), np.uint8(mask)*255)
        yy,xx = np.where(mask)
        box = [int(xx.min()-4),int(yy.min()-4),int(xx.max()+5),int(yy.max()+5)]
        items.append(dict(split=split, object_id=identity, image=identity+'.png', mask=identity+'_mask.png',
            label_role='synthetic_ground_truth', boxes=[box], prompt_source='synthetic_ground_truth_box_for_smoke_only'))
    write_json(out/'manifest.json', dict(format='transparent3d-geotrans-training-v1',
        scope='synthetic_functional_smoke_not_real_validation', items=items))
    return out/'manifest.json'


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    print(generate(parser.parse_args().out))
