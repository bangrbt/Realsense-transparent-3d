"""Local-only inventory, with no split changes or downloads."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from transparent3d.scene import read_json,write_json
from transparent3d.real_protocol import ROOTS,ROLES,files,BOTTLE,CUP,CAN,sha


def audit(out):
    report=dict(public={},local_scans={},new_training_ids_added=[],extra_RGBD_ready_ids=[])
    roles={name:role for role,names in ROLES.items() for name in names}
    for name,root in ROOTS.items():
        meta=read_json(root/'transcg'/name/'metadata.json')
        frames=files(name);valid=0;depth=0
        for _,p,_ in frames:
            im=cv2.imread(str(p));z=cv2.imread(str(p.parent/'depth1.png'),-1)
            valid+=im is not None and im.ndim==3
            depth+=z is not None and im is not None and z.shape==im.shape[:2]
        report['public'][name]=dict(object_ids=meta['model_list'],RGB=int(valid),RGBD=int(depth),
                role=roles[name],unused=False)
    report['public']['Canister']=dict(RGB=len(files('canister')),RGBD=len(files('canister')),
        object_ids=['Canister'],role='regression',unused=False)
    report['public']['KeyPose bottle_0']=dict(RGB=len(files('bottle')),RGBD=0,
        object_ids=['bottle_0'],role='test',unused=False,reason='No Dt depth image in local subset')
    report['public']['ClearGrasp cup']=dict(RGB=1,RGBD=1,role='test',unused=False,
        depth=str(CUP/'input_raw_depth_m.npy'))
    dog=Path('data/public/neto_dog_completion_20261219/dog')
    pairs=list((dog/'image').glob('*.png'))
    duplicate=sum(np.array_equal(cv2.imread(str(p),0),cv2.imread(str(dog/'mask'/p.name),0)) for p in pairs)
    report['public']['NeTO dog']=dict(files=len(pairs),image_equals_mask=int(duplicate),
        valid_RGB=False,excluded=True)
    observations={
        'scene_20261202_165314_333018':'Known bottle, 50 confirmed labels used by original checkpoint',
        'scene_20261202_224853_465842':'Visible cup, 17 unlabeled RGB-D views; no declared physical ID. Alleged empty reference still contains cup',
        'scan_20261126_223319_787909':'Visible labeled-brand bottle; no confirmed physical ID or independent mask labels',
        'scene_20261219_181208_227203':'Visible bottle on foam box; no confirmed physical ID or independent mask labels'}
    for root in sorted(Path('data/scans').iterdir()):
        if not root.is_dir():continue
        frames=sorted((root/'color').glob('*.png'));valid=0;fractions=[]
        for p in frames:
            im=cv2.imread(str(p));z=cv2.imread(str(root/'depth_raw'/p.name),-1)
            if im is not None and z is not None and im.ndim==3 and z.shape==im.shape[:2]:
                valid+=1;fractions.append(float((z>0).mean()))
        labels=read_json(root/'labels.json') if (root/'labels.json').exists() else {}
        empty=root/'initialization/empty_table_color.png'
        report['local_scans'][root.name]=dict(RGB=len(frames),RGBD=valid,
            median_raw_depth_valid_fraction=float(np.median(fractions)) if fractions else None,
            human_reviewed=sum(bool(r.get('human_reviewed')) for r in labels.values()),
            physical_id_declared=(root/'capture_manifest.json').exists(),
            empty_reference=str(empty) if empty.exists() else None,
            status=observations.get(root.name,'Identity unverified'),
            candidate_unused=root.name!='scene_20261202_165314_333018',
            not_automatically_added=True)
    report['recommendation']=dict(
        dataset='KeyPose full object RGB + transparent Dt depth + segmentation masks only',
        train=['bottle_1','bottle_2','cup_0','mug_1','mug_2','mug_3','heart_0','tree_0'],
        val=['cup_1','mug_4'],new_blind=['ball_0','mug_0','mug_5','mug_6'],
        legacy_test=['bottle_0','existing ClearGrasp cup','Canister','scene5'],
        sequences='All 10 textures x 4 poses per object; object-level disjoint partition',
        no_download_performed=True,no_weights=True,
        source='https://raw.githubusercontent.com/google-research/google-research/master/keypose/README.md')
    write_json(out,report)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    cv2.setNumThreads(1);audit(p.parse_args().out)
