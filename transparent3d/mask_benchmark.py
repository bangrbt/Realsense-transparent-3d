"""Sensor-only inputs and scoring utilities. Pixel tolerances refer to the scoring raster."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from transparent3d.geometric_features import feature_maps
from transparent3d.mask_inference import run_mask_model
from transparent3d.mask_features import prepare_mask_features
from transparent3d.material_features import material_feature_maps
from transparent3d.material_training import public_inputs
from transparent3d.segmentation import LearnedSegmenter


def edge(mask):
    m = np.uint8(mask)
    return (m - cv2.erode(m, np.ones((3, 3), np.uint8), borderValue=0)) > 0


def metrics(pred, truth, opaque=None, valid=None):
    if pred is None or truth is None:raise ValueError('Missing prediction/reference raster in score step')
    p, t = pred > 0, truth > 0
    if p.shape != t.shape:
        raise ValueError('Score in the same pixel coordinates')
    domain=np.ones_like(t) if valid is None else np.asarray(valid,dtype=bool)
    if domain.shape!=t.shape or not domain.any():raise ValueError('Empty or invalid scoring domain')
    domain &= np.asarray(truth)>=0
    if not domain.any():raise ValueError('No known scoring pixels')
    original_p,original_t=p.copy(),t.copy()
    p,t=p&domain,t&domain
    def rate(a, b):
        return float(a[b].mean()) if b.any() else None
    result = dict(iou=float((p & t).sum() / max(1, (p | t).sum())) if (p | t).any() else 1.,
                  precision=rate(t,p),recall=rate(p,t),
                  glass_fn=rate(~p, t), background_fp=rate(p, ~t & domain),
                  background_fp_pct=None if not (~t&domain).any() else 100*rate(p,~t&domain),
                  opaque_fp=None if opaque is None else rate(p, (opaque > 0) & ~t & domain))
    result['dice']=float(2*(p&t).sum()/max(1,p.sum()+t.sum())) if (p|t).any() else 1.
    result['unknown_coverage']=float((~domain).mean())
    a,b=edge(original_p),edge(original_t)
    if valid is not None or np.any(~domain):
        supported=cv2.erode(np.uint8(domain),np.ones((9,9),np.uint8),borderValue=1)>0
        a,b=a&supported,b&supported
    def distance(x):
        return cv2.distanceTransform(np.uint8(~x), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    da, db = distance(a), distance(b)
    for tol in (2, 4):
        precision, recall = rate(db <= tol, a) or 0., rate(da <= tol, b) or 0.
        result[f'bf{tol}'] = (2 * precision * recall / max(1e-9, precision + recall)
                              if a.any() or b.any() else (1. if valid is None else None))
    # Top/bottom fifth per connected target, pooled by area within this view.
    top, bottom = np.zeros_like(t), np.zeros_like(t)
    base_region=np.zeros_like(t)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(t))
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        band = int(np.ceil(.2 * h))
        # Reference-defined scoring region only. Include background beside and
        # just below the base so dilation/blooming is penalised, never rewarded.
        margin=max(2,int(np.ceil(.1*max(w,h))))
        base_region[max(0,y+h-band):min(t.shape[0],y+h+margin),max(0,x-margin):min(t.shape[1],x+w+margin)]=True
        for out, start in ((top, y), (bottom, y + h - band)):
            region = np.s_[start:start+band, x:x+w]
            out[region] |= labels[region] == i
    return dict(result, top=rate(p, top), bottom=rate(p, bottom),
        bottom_fn=rate(~p,bottom),base_fp=rate(p,base_region&~t&domain),
        base_fp_pixels=int((p&base_region&~t&domain).sum()),bottom_fn_pixels=int((~p&bottom).sum()))


def summarize(rows):
    values = {}
    for key in rows[0]:
        valid = [r[key] for r in rows if r[key] is not None]
        values[key] = float(np.mean(valid)) if valid else None
    iou = sorted(r['iou'] for r in rows)
    return dict(values, worst5=float(np.mean(iou[:int(np.ceil(len(rows)*.05))])), views=len(rows))


def overlay(image, mask, truth):
    out = image.copy()
    out[edge(truth > 0)] = (0, 255, 0)
    out[edge(mask > 0)] = (0, 70, 255)
    return out


# Manually marked opaque toy interiors in scene5 RGB thumbnails (320 x 180).
# Scoring only. Sparse sample FPR, never a claim of dense opaque annotations.
_OPAQUE = {
    0: [(157,78),(188,85)], 12: [(117,85),(152,152)], 25: [(106,119),(160,157)],
    37: [(104,114),(156,157)], 50: [(132,82),(156,147)], 62: [(101,136),(165,164)],
    75: [(150,75),(154,143)], 88: [(102,132),(164,161)], 100: [(106,104),(154,155)],
    113: [(104,108),(156,157)], 125: [(94,128),(161,161)], 138: [(158,74),(155,143)],
    150: [(103,145),(167,167)], 163: [(145,82),(153,151)], 176: [(101,128),(162,161)],
    188: [(101,125),(155,156)], 201: [(122,93),(156,153)], 213: [(101,144),(166,165)],
    226: [(174,74),(155,143)], 239: [(109,151),(172,167)]
}


def opaque_sample(name, shape):
    if not name.startswith('scene5_'):
        return None
    dots = _OPAQUE.get(int(name.split('_')[1]))
    if not dots:
        return None
    mask = np.zeros(shape, np.uint8)
    for x,y in dots:
        cv2.circle(mask, (round(x*shape[1]/320), round(y*shape[0]/180)), round(6*shape[1]/320), 1, -1)
    return mask


def public_views(root, limit=None):
    scene, _, folders, K, poses, images, depths, plane = public_inputs(root, 'evaluation')
    for folder in folders:
        name = folder.name
        image = images[name]
        h, w = image.shape[:2]
        scale = min(1., limit / max(h, w)) if limit else 1.
        size = round(w*scale), round(h*scale)
        intr = K.copy()
        intr[:2] *= scale
        pose = poses.get(name)
        donors = []
        if pose is not None:
            center = -pose[:3,:3].T @ pose[:3,3]
            for other, P in poses.items():
                d = np.linalg.norm(-P[:3,:3].T @ P[:3,3] - center)
                if .01 <= d <= .35:
                    donors.append(dict(image=images[other], depth_m=depths[other], pose=P, K=K, d=d))
            donors = sorted(donors, key=lambda x:x['d'])[:4]
            mixed, _ = material_feature_maps(image, depths[name], K, pose, donors, plane_available=plane)
        else:
            mixed = np.zeros((7,h,w), np.float32)
            mixed[5] = depths[name] <= 0
        def shrink(im):
            return cv2.resize(im, size, interpolation=cv2.INTER_AREA)
        small = shrink(image)
        mixed = np.stack([shrink(c) for c in mixed])
        physical = mixed.copy()
        physical[4] = 0
        if plane and pose is not None:
            local = [dict(v, image=shrink(v['image']), K=intr) for v in donors]
            physical[4] = feature_maps(small, cv2.resize(depths[name],size,interpolation=cv2.INTER_NEAREST),
                                       intr, pose, local)[0][4]
        cloud = None
        if pose is not None:
            yy,xx = np.mgrid[:h:20,:w:20]
            z = depths[name][yy,xx]
            ok = (z>.12)&(z<1.5)
            rays = np.stack((xx,yy,np.ones_like(xx)),-1)[ok]@np.linalg.inv(K).T
            cloud = (rays*z[ok,None]-pose[:3,3])@pose[:3,:3]
        yield dict(name=scene.name+'_'+name, image=small, K=intr, pose=pose, cloud=cloud,
                   maps=physical, mixed=mixed, truth_path=folder/'depth1-gt-mask.png')


@torch.inference_mode()
def ablate(root, checkpoint, out):
    net = LearnedSegmenter(checkpoint, 'cpu')
    arms = {'rgb':[0,1,2], 'gradient':[0,1,2,3], 'depth':[0,1,2,5,6], 'H':[0,1,2,4],
            'gradient_depth':[0,1,2,3,5,6], 'gradient_H':[0,1,2,3,4],
            'gradient_mixed':[0,1,2,3,4], 'full':list(range(7)), 'deployed':list(range(7))}
    scores = {key:{} for key in arms}
    results = []
    for view in public_views(root, 640):
        image, name = view['image'], view['name']
        size = image.shape[1::-1]
        vals = prepare_mask_features(image, view['mixed'], net.size, version=net.preprocessing)
        H = prepare_mask_features(image, view['maps'], net.size, version=net.preprocessing)[4]
        predictions = {}
        for key, keep in arms.items():
            x = vals.copy()
            if key in ('H', 'gradient_H'):
                x[4] = H
            x[list(set(range(7))-set(keep))] = 0
            prob, _ = run_mask_model(net.model, torch.from_numpy(x[None]),
                                     net.inference_fusion if key == 'deployed' else 'single')
            predictions[key] = cv2.resize(prob[0,0].numpy(), size) >= net.probability_threshold
        truth = cv2.resize(cv2.imread(str(view['truth_path']),0), size, interpolation=cv2.INTER_NEAREST)
        for key, pred in predictions.items():
            scores[key][name] = metrics(pred, truth, opaque_sample(name, truth.shape))
        results.append((scores['deployed'][name]['iou'], name, image, predictions, truth))
    out.mkdir(parents=True,exist_ok=True)
    for rank, (_, name, im, preds, t) in enumerate(sorted(results)[:10], 1):
        tiles = []
        for key, p in preds.items():
            tile = overlay(im,p,t)
            cv2.putText(tile, f"{key} {scores[key][name]['iou']:.3f}",(8,24),0,.65,(255,150,10),2)
            tiles.append(tile)
        cv2.imwrite(str(out/f'{rank:02}_{name}.jpg'), np.vstack([np.hstack(tiles[i:i+3]) for i in (0,3,6)]))
    report = dict(sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(), source=str(root),
                  threshold=net.probability_threshold, fusion=net.inference_fusion,
                  resolution=size, opaque_scope='scene5 sparse toy interiors only', channels=arms, per_view=scores,
                  mean={key:summarize(list(rows.values())) for key,rows in scores.items()})
    (out/'scores.json').write_text(json.dumps(report,indent=2))
    print(report['mean'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('root','checkpoint','out'):
        parser.add_argument('--'+key, type=Path, required=True)
    cv2.setNumThreads(1)
    ablate(**vars(parser.parse_args()))
