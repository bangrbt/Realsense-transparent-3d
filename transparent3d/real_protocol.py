"""Fixed local data partition. Only training labels are supervised targets."""
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np

from transparent3d.scene import read_json, write_json
from transparent3d.mask_benchmark import opaque_sample

BASE = Path('outputs/experiments/mask_edges')
ORIGINAL = Path('models/transparent3d_mask_multitask.pt')
PUBLIC = Path('data/public/transcg_completion_20261219')
CAN = Path('outputs/experiments/btoge_single_canister_20261220/session')
CUP = Path('outputs/experiments/cleargrasp_single_cup_20261219')
BOTTLE = Path('data/public/keypose_bottle0_sample_20261219/keypose/data/bottle_0/texture_5_pose_0')
ROOTS = {f'scene{i}':PUBLIC/f'scene{i}' for i in (1,2,3,5)}
ROOTS['scene4'] = Path('data/public/transcg_new_scene4_20261219')
ROLES = dict(train=['scene1','scene3','scene4'],val=['scene2'],test=['bottle','cup'],
             regression=['scene5','canister'])
REGRESSION = ('scene4','scene5','canister')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files(name):
    if name=='cup':
        return [('cup',CUP/'input_rgb.png',CUP/'publisher_gt_mask.png')]
    if name=='bottle':
        return [(p.stem[:-2],p,p.with_name(p.stem[:-2]+'_mask.png')) for p in sorted(BOTTLE.glob('*_L.png'))]
    if name=='canister':
        return [(p.stem,p,CAN/'labels'/p.name) for p in sorted((CAN/'color').glob('*.png'))]
    folder = ROOTS[name]/'transcg'/name
    return [(name+'_'+p.parent.name,p,p.parent/'depth1-gt-mask.png')
            for p in sorted(folder.glob('*/rgb1.png'),key=lambda x:int(x.parent.name))]


def validate(data):
    if data['roles']!=ROLES:
        raise ValueError('Invalid training or evaluation assignments')
    seen,frames = set(),set()
    for group in ROLES.values():
        for name in group:
            ids = set(data['sets'][name]['ids'])
            images = set(data['sets'][name]['images'].values())
            if not ids or not images or ids & seen or images & frames:
                raise ValueError('Object ID or image overlap')
            seen.update(ids)
            frames.update(images)


def protocol():
    sets = {}
    for role,group in ROLES.items():
        for name in group:
            if name in ROOTS:
                meta = read_json(ROOTS[name]/'transcg'/name/'metadata.json')
                if role in ('train','val') and meta['split']!='train':
                    raise ValueError('Test data in development set')
                ids = ['TransCG/'+str(i) for i in sorted(meta['model_list'])]
            else:
                ids = [dict(cup='ClearGrasp/130/cup',bottle='KeyPose/bottle_0',
                            canister='BTOGE/Canister')[name]]
            sets[name] = dict(ids=ids,images={k:sha(p) for k,p,_ in files(name)})
    spec = dict(roles=ROLES,sets=sets,original=sha(ORIGINAL),synthetic_split=sha(BASE/'data/split.json'))
    validate(spec)
    return spec


def check(path, roles):
    spec = read_json(path)
    validate(spec)
    for role in roles:
        for name in ROLES[role]:
            saved = spec['sets'][name]
            if name in ROOTS:
                meta = read_json(ROOTS[name]/'transcg'/name/'metadata.json')
                if saved['ids']!=['TransCG/'+str(i) for i in sorted(meta['model_list'])]:
                    raise ValueError('Object identities changed')
            if saved['images']!={k:sha(p) for k,p,_ in files(name)}:
                raise ValueError('Input frames changed')
    return sha(path)


# Sparse RGB inspection points on the yellow toy and patterned shoe at 240 x 135.
# Scoring only. Canister has no labeled opaque distractor.
TOY = [(114,30),(45,66),(54,105),(48,80),(48,98),
       (49,105),(53,54),(215,29),(59,48),(62,107),
       (45,84),(50,85),(52,105),(73,36),(206,28),
       (47,63),(47,88),(52,110),(85,37),(207,32)]
SHOE = [(90,79),(110,15),(165,18),(155,16),(119,16),
        (111,17),(156,23),(116,17),(107,21),(120,18),
        (122,15),(99,24),(126,17),(145,23),(119,20),
        (90,28),(141,21),(114,23),(104,22),(123,21),
        (155,19),(103,23),(105,19),(203,22),(135,20),
        (88,34),(135,21),(206,37),(161,20),(93,25)]


def opaque(key,shape):
    scene = key.split('_')[0]
    if scene in ('scene2','scene4'):
        names = [k for k,_,_ in files(scene)]
        x,y = (SHOE if scene=='scene4' else TOY)[names.index(key)]
        mask = np.zeros(shape,np.uint8)
        cv2.circle(mask,(round(x*shape[1]/240),round(y*shape[0]/135)),round(6*shape[1]/240),1,-1)
        return mask
    return opaque_sample(key,shape)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('destination',type=Path)
    path = parser.parse_args().destination
    path.mkdir(parents=True,exist_ok=False)
    write_json(path/'split.json',protocol())
