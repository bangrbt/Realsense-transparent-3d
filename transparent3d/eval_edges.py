"""Run sensor-only predictions first. Scoring is a separate command."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from transparent3d.edge_consensus import Hull, combine, snap, view_info, instances
from transparent3d.edge_data import sessions, sensor, targets, lock
from transparent3d.edge_model import coarse, refine
from transparent3d.mask_benchmark import metrics, opaque_sample, overlay, public_views, summarize
from transparent3d.scene import read_json, write_json, write_image, intrinsics_matrix
from transparent3d.segmentation import LearnedSegmenter
from transparent3d.zero_label import session_features, pose_confidence


def captured(root, frozen=False):
    records = read_json(root/'frames.json')
    intr = read_json(root/'intrinsics.json')
    for i,r in enumerate(records):
        if not r.get('pose_valid'):
            continue
        name = r['stem']
        image = cv2.imread(str(root/'color'/f'{name}.png'))
        roi = cv2.imread(str(root/'roi'/f'{name}.png'),0)
        held = r.get('geometry_holdout',len(records)>=10 and r.get('sequence_index',i)%5==4)
        if not frozen:
            maps,_ = session_features(root,r,records)
        mixed,_ = session_features(root,r,records,geometric_schema='rgbd_reprojection_v1')
        yield dict(name=name,image=image,roi=roi,K=intrinsics_matrix(intr),D=intr.get('coeffs'),
                   pose=np.asarray(r['T_cam_from_world']),maps=mixed if frozen else maps,mixed=mixed,
                   qc=0. if held else pose_confidence(r.get('pose_quality',{})))


def groups(source,root,frozen=False):
    if source=='session':
        volume = read_json(root/'workspace.json')
        r,h = volume['radius_m'],volume['height_m']
        yield captured(root,frozen),[[-r,-r,0],[r,r,h]]
    elif source=='public':
        yield public_views(root),None
    else:
        for group in sessions(root,source):
            yield (sensor(p) for p in group),[[-.13,-.13,0],[.13,.13,.2]]


def infer(source,root,out,checkpoint,baseline):
    model = LearnedSegmenter(checkpoint,'cpu')
    old = LearnedSegmenter(baseline,'cpu')
    frozen = model.frozen_weight is not None
    if not model.multiview or old.multiview:
        raise ValueError('Expected a two-stage candidate and single-stage baseline')
    if source in ('blind','val') and lock(root)[1]!=model.split_sha256:
        raise ValueError('Wrong locked split')
    out.mkdir(parents=True,exist_ok=False)
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = dict(checkpoint=digest(checkpoint),baseline=digest(baseline),split=model.split_sha256,
                    source=source,root=str(root.resolve()),groups=[],views={})
    for stream,bounds in groups(source,root,frozen):
        with TemporaryDirectory(dir=out) as cache:
            views,clouds = [],[]
            for row in stream:
                image, maps, name = row['image'],row['maps'],row['name']
                if Path(name).name!=name or name in ('.','..') or name in manifest['views']:
                    raise ValueError('Invalid or duplicate frame')
                roi = row.get('roi')
                if roi is None:
                    roi = np.full(image.shape[:2],255,np.uint8)
                previous,_ = old.segment(image,roi,geometric=row.get('mixed',maps))
                write_image(out/'before'/f'{name}.png',previous)
                if frozen:
                    from transparent3d.frozen_edges import ensemble
                    outmaps = ensemble(model,image,row['mixed'],roi,model.frozen_weight)
                    p = outmaps[0].copy()
                    np.savez(Path(cache)/f'{name}.npz',image=image,boundary=outmaps[1],roi=roi)
                else:
                    p = coarse(model.model,image,maps,roi,model.size)
                    np.savez(Path(cache)/f'{name}.npz',image=image,maps=maps[4:],roi=roi)
                views.append(view_info(name,image,p,row['K'],row['pose'],row.get('qc',1.),row.get('D')))
                if row.get('cloud') is not None:
                    clouds.append(row['cloud'])
                manifest['views'][name] = dict(weight=views[-1]['weight'])
            if bounds is None:
                lo,hi = np.percentile(np.concatenate(clouds),[2,98],axis=0)
                bounds = [lo-.08,hi+.08]
            hull = Hull(views,bounds)
            manifest['groups'].append(dict(donors=hull.donors,centers=hull.centers.tolist(),
                                           bounds=np.asarray(bounds).tolist()))
            for view in views:
                name = view['name']
                with np.load(Path(cache)/f'{name}.npz') as data:
                    image,roi = data['image'],data['roi']
                    centers,support = hull.query(view)
                    if frozen:
                        pred,crops = (view['p'],data['boundary']),[]
                    else:
                        maps = np.zeros((7,*roi.shape),np.float32)
                        maps[4:] = data['maps']
                        pred,crops = refine(model.native,image,maps,roi,view['p'],centers)
                raw = pred[0]>=.5
                result = combine(snap(image,pred[0],pred[1]),support,pred[0],pred[1]) & (roi>0)
                manifest['views'][name].update(crops=crops,changed=int((raw!=result).sum()),
                                               consensus=support is not None)
                write_image(out/'instances'/f'{name}.png',instances(result,centers))
                for key,mask in [('raw',raw),('post',result)]:
                    write_image(out/key/f'{name}.png',np.uint8(mask)*255)
                print(name,len(crops),flush=True)
    write_json(out/'predictions.json',manifest)


def score(out):
    manifest = read_json(out/'predictions.json')
    root,source = Path(manifest['root']),manifest['source']
    rows = {k:{} for k in ('before','raw','post')}
    if source in ('blind','val'):
        if lock(root)[1]!=manifest['split']:
            raise ValueError('Split changed')
        paths = {p.parent.name+'_'+p.stem:p for group in sessions(root,source) for p in group}
        if paths.keys()!=manifest['views'].keys():
            raise ValueError('Incomplete prediction set')
    for name in manifest['views']:
        if source=='session':
            image = cv2.imread(str(root/'color'/f'{name}.png'))
            truth = cv2.imread(str(root/'labels'/f'{name}.png'),0)
            opaque = None
        elif source=='public':
            scene,frame = name.split('_')
            folder = root/'transcg'/scene/frame
            image = cv2.imread(str(folder/'rgb1.png'))
            truth = cv2.imread(str(folder/'depth1-gt-mask.png'),0)
            opaque = opaque_sample(name,truth.shape)
        else:
            target = targets(paths[name])
            truth,opaque = target['truth'],target['opaque']
            image = sensor(paths[name])['image']
        tiles = []
        for key in rows:
            mask = cv2.imread(str(out/key/f'{name}.png'),0)
            rows[key][name] = metrics(mask,truth,opaque)
            tiles.append(overlay(image,mask,truth))
        write_image(out/'overlays'/f'{name}.jpg',np.hstack(tiles))
    summary = {key:summarize(list(d.values())) for key,d in rows.items()}
    write_json(out/'scores.json',dict(mean=summary,per_view=rows))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='action',required=True)
    run = sub.add_parser('infer')
    run.add_argument('--source',choices=('val','blind','session','public'),required=True)
    for key in ('root','out','checkpoint','baseline'):
        run.add_argument('--'+key,type=Path,required=True)
    sub.add_parser('score').add_argument('--out',type=Path,required=True)
    args = vars(parser.parse_args())
    (infer if args.pop('action')=='infer' else score)(**args)
