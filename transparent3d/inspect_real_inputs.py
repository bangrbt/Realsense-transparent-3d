"""Compare equivalent RGB inputs without loading labels or learning parameters."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from transparent3d.diagnose_edges import channel_stats
from transparent3d.edge_data import sessions, sensor
from transparent3d.edge_model import features
from transparent3d.real_masks import SIZE, TILE, inputs
from transparent3d.real_protocol import files, ROLES, BASE
from transparent3d.scene import write_json


def images(name):
    if name=='synthetic_train':
        for session in sessions(BASE/'data','train'):
            for path in session:
                row = sensor(path)
                yield row['image'],row['maps']
    else:
        for _,path,_ in files(name):
            image = cv2.imread(str(path))
            yield image,np.zeros((7,*image.shape[:2]),np.float32)


def inspect(name):
    summary = []
    for image,maps in images(name):
        h,w = image.shape[:2]
        # Deterministic native center tiles. No annotation-dependent coordinates.
        y,x = (h-TILE)//2,(w-TILE)//2
        crop = np.s_[y:y+TILE,x:x+TILE]
        values = []
        for size,im,m in [(96,image,maps),(SIZE,image,maps),(None,image[crop],maps[:,y:y+TILE,x:x+TILE])]:
            old = features(im,m,size)
            new = inputs(im,size)
            np.testing.assert_array_equal(old[:4],new[:4])
            if np.any(new[4:]) or not np.isfinite(new).all():
                raise ValueError('Auxiliary channel leakage')
            values.append(channel_stats(old))
        summary.append(values)
    return dict(views=len(summary),max_rgb_grad_error=0,auxiliary_nonzero=0,
                stats_96_192_native=np.mean(summary,axis=0).tolist())


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    cv2.setNumThreads(1)
    root = parser.parse_args().root
    write_json(root/'normalization.json',{name:inspect(name)
               for name in ['synthetic_train',*ROLES['train'],*ROLES['val']]})
