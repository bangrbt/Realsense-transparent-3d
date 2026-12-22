"""Reproduce December ablation at native resolution without optimizing any weights."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from transparent3d.edge_consensus import Hull, combine, snap, view_info
from transparent3d.edge_model import features, coarse
from transparent3d.eval_edges import captured
from transparent3d.frozen_edges import ensemble
from transparent3d.mask_benchmark import public_views, metrics, summarize
from transparent3d.mask_inference import run_mask_model
from transparent3d.mask_features import prepare_mask_features
from transparent3d.real_protocol import BASE, ORIGINAL, CAN, ROOTS, REGRESSION, files, opaque, sha
from transparent3d.scene import read_json, write_json
from transparent3d.segmentation import LearnedSegmenter, roi_bounds


def original_heads(net, image, mixed, roi, mode):
    x,y,u,v = roi_bounds(roi)
    values = prepare_mask_features(image,mixed,net.size,(x,y,u,v),net.preprocessing)
    if mode=='rgb':
        values[4:] = 0
    probability, out = run_mask_model(net.model,torch.from_numpy(values[None]),
                                      net.inference_fusion if mode=='original' else 'single')
    maps = np.zeros((2,*roi.shape),np.float32)
    for i,a in enumerate((probability,out['boundary'].sigmoid())):
        maps[i,y:v,x:u] = cv2.resize(a[0,0].numpy(),(u-x,v-y))
    maps[:,roi==0] = 0
    return maps


def channel_stats(a):
    return np.stack([a.mean((1,2)),a.std((1,2)),(a!=0).mean((1,2))])


def truth_map(name):
    return {k:t for k,_,t in files(name)}


@torch.inference_mode()
def diagnose(name, dest):
    original = LearnedSegmenter(ORIGINAL,'cpu')
    scratch = LearnedSegmenter(BASE/'train/transparent3d_edges.pt','cpu')
    previous = BASE/('frozen_'+name)
    archive = read_json(previous/'predictions.json')
    old = read_json(BASE/name/'predictions.json')
    if sha(ORIGINAL)!=archive['baseline'] or sha(BASE/'train/transparent3d_edges.pt')!=old['checkpoint']:
        raise ValueError('Inconsistent December weights')
    stream = captured(CAN) if name=='canister' else public_views(ROOTS[name])
    bounds = archive['groups'][0]['bounds']
    dest.mkdir(parents=True,exist_ok=False)
    scores,stage,channels = {},{},[]
    targets = truth_map(name)
    with TemporaryDirectory(dir=dest) as tmp:
        views = [[],[]]
        for row in stream:
            im,k = row['image'],row['name']
            roi = row.get('roi',np.full(im.shape[:2],255,np.uint8))
            a,b = original_heads(original,im,row['mixed'],roi,'original')
            p,q = ensemble(original,im,row['mixed'],roi,.5)[:2].copy()
            gradient = original_heads(original,im,row['mixed'],roi,'rgb')[0]
            for dest_views,prob in zip(views,(a,p)):
                dest_views.append(view_info(k,im,prob,row['K'],row['pose'],row.get('qc',1.),row.get('D')))
            first = coarse(scratch.model,im,row['maps'],roi,scratch.size)
            channels.append(channel_stats(features(im,row['maps'],scratch.size)))
            np.savez(Path(tmp)/(k+'.npz'),image=im,b=b,q=q,roi=roi,first=first>=.42,rgb=gradient>=.5)
            print('inputs',k,flush=True)
        hulls = [Hull(group,bounds) for group in views]
        changes = {}
        for left,right in zip(*views):
            k = left['name']
            with np.load(Path(tmp)/(k+'.npz')) as data:
                im,b,q,roi,first,rgb = [data[key] for key in ('image','b','q','roi','first','rgb')]
            pred = dict(rgb_gradient=rgb)
            for branch,v,bd,hull in zip(('original','tta'),(left,right),(b,q),hulls):
                prob = v['p']
                support = hull.query(v)[1]
                raw = prob>=.5
                snapped = snap(im,prob,bd)
                pred[branch] = raw
                pred[branch+'_snap'] = snapped & (roi>0)
                pred[branch+'_vote'] = combine(raw,support,prob,bd)&(roi>0)
                pred[branch+'_both'] = combine(snapped,support,prob,bd)&(roi>0)
            for label,folder in [('original','before'),('tta','raw'),('tta_both','post')]:
                saved = cv2.imread(str(previous/folder/(k+'.png')),0)
                if not np.array_equal(pred[label],saved>0):
                    raise ValueError(f'December replay mismatch {k} {label}')
            # Read labels only after predicting. Use archived sensor-only crop coordinates.
            t = cv2.imread(str(targets[k]),0)>0
            sample = opaque(k,t.shape)
            for branch,m in pred.items():
                scores.setdefault(branch,{})[k] = metrics(m,t,sample)
            coverage = np.zeros_like(t)
            for x,y,u,v in old['views'][k]['crops']:
                if min(u-x,v-y)>=4:
                    coverage[y:v,x:u] = True
            fine = cv2.imread(str(BASE/name/'raw'/(k+'.png')),0)>0
            covered = coverage&t
            stage[k] = dict(coarse_recall=float(first[t].mean()),box_recall=float(coverage[t].mean()),
                            missed_outside=float((~coverage)[t].mean()),missed_inside=float((coverage&~fine)[t].mean()),
                            fine_recall_given_box=float(fine[covered].mean()) if covered.any() else None,
                            fine_precision=float(t[fine].mean()) if fine.any() else 0.)
            changes[k] = {}
            for start,end in [('original','tta'),('tta','tta_snap'),('tta_snap','tta_both')]:
                changes[k][end] = dict(removed_glass=int((pred[start]&~pred[end]&t).sum()),
                                       added_glass=int((~pred[start]&pred[end]&t).sum()))
            print('scored',k,flush=True)
    write_json(dest/'diagnosis.json',dict(data=name,original=sha(ORIGINAL),archive_replayed=True,
        mean={k:summarize(list(v.values())) for k,v in scores.items()},views=scores,
        stages={k:float(np.mean([r[k] for r in stage.values() if r[k] is not None]))
                for k in next(iter(stage.values()))},per_view_stages=stage,changes=changes,
        channels_mean_sd_nonzero=np.mean(channels,axis=0).tolist()))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scene',choices=REGRESSION)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    diagnose(args.scene,args.out/args.scene)
