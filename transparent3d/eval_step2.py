"""Run identical native-pixel scoring on original and real RGB-only candidates."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np
import torch

from transparent3d.diagnose_edges import original_heads
from transparent3d.edge_consensus import Hull, view_info
from transparent3d.eval_edges import captured
from transparent3d.frozen_edges import ensemble
from transparent3d.mask_benchmark import public_views, metrics, summarize, overlay
from transparent3d.material_training import public_inputs
from transparent3d.scene import intrinsics_matrix
from transparent3d.zero_label import pose_confidence
from transparent3d.real_masks import proposal, native, safe_vote, SCHEMA
from transparent3d.real_protocol import CAN, ORIGINAL, ROOTS, ROLES, REGRESSION, check, files as old_files, opaque, sha
from transparent3d.scene import read_json, write_image, write_json
from transparent3d.segmentation import LearnedSegmenter


def files(name):
    if name!='dog':return old_files(name)
    raise ValueError('Downloaded NeTO images equal masks; no RGB inference allowed')


def rgb_stream(name):
    """Depth is used only to bound the voting grid, never as a model input."""
    if name=='canister':
        intr = read_json(CAN/'intrinsics.json')
        records = read_json(CAN/'frames.json')
        for i,row in enumerate(records):
            if not row.get('pose_valid'):
                continue
            k = row['stem']
            held = row.get('geometry_holdout',len(records)>=10 and row.get('sequence_index',i)%5==4)
            yield dict(name=k,image=cv2.imread(str(CAN/'color'/f'{k}.png')),
                roi=cv2.imread(str(CAN/'roi'/f'{k}.png'),0),pose=np.asarray(row['T_cam_from_world']),
                K=intrinsics_matrix(intr),D=intr.get('coeffs'),
                qc=0. if held else pose_confidence(row.get('pose_quality',{})))
    elif name in ROOTS:
        _,_,folders,K,poses,images,depths,_ = public_inputs(ROOTS[name],'evaluation')
        for folder in folders:
            k = folder.name
            P = poses.get(k)
            cloud = None
            if P is not None:
                h,w = depths[k].shape
                yy,xx = np.mgrid[:h:20,:w:20]
                z = depths[k][yy,xx]
                ok = (z>.12)&(z<1.5)
                rays = np.stack((xx,yy,np.ones_like(xx)),-1)[ok]@np.linalg.inv(K).T
                cloud = (rays*z[ok,None]-P[:3,3])@P[:3,:3]
            yield dict(name=name+'_'+k,image=images[k],pose=P,K=K,cloud=cloud)
    else:
        yield from stream(name)


def stream(name):
    if name=='canister':
        yield from captured(CAN,frozen=True)
    elif name in ROOTS:
        yield from public_views(ROOTS[name])
    else:
        for key,path,_ in files(name):
            image = cv2.imread(str(path))
            yield dict(name=key,image=image,pose=None,K=None,mixed=np.zeros((7,*image.shape[:2]),'f'))


def workspace(name,clouds):
    if name=='canister':
        w = read_json(CAN/'workspace.json')
        r = w['radius_m']
        return [[-r,-r,0],[r,r,w['height_m']]]
    if not clouds:
        return None
    lo,hi = np.percentile(np.concatenate(clouds),[2,98],axis=0)
    return [lo-.08,hi+.08]


def load_models(root,device):
    sig = check(root/'split.json',('train','val','test','regression'))
    if sha(ORIGINAL)!=read_json(root/'split.json')['original']:
        raise ValueError('Default checkpoint changed')
    extra=read_json(root/'extra_test.json')
    if any(sha(Path(p))!=v for p,v in extra['files'].items()):
        raise ValueError('Additional test changed')
    models = {}
    for label in ('B','S25','S40'):
        model = LearnedSegmenter((Path('outputs/experiments/real_edges/B/transparent3d_real.pt') if label=='B' else root/label/'transparent3d_real.pt'),device)
        if model.native_policy not in (SCHEMA,'rgb_gradient_global_context_v2') or model.split_sha256!=sig:
            raise ValueError('Checkpoint split or schema mismatch')
        models[label] = model
    return models


@torch.inference_mode()
def infer(name,root,models):
    out = root/('evaluation' if models else 'reference')/name
    out.mkdir(parents=True,exist_ok=False)
    original = None if models else LearnedSegmenter(ORIGINAL,'cpu')
    groups = {key:[] for key in models} if models else {'original':[]}
    if not models and name in REGRESSION:
        groups['tta'] = []
    meta = dict(split=sha(root/'split.json'),checkpoints={k:sha(Path(v.checkpoint))
                for k,v in (models or dict(original=original)).items()},groups={},views={})
    clouds = []
    with TemporaryDirectory(dir=out) as cache:
        for row in (rgb_stream(name) if models else stream(name)):
            im,k = row['image'],row['name']
            roi = row.get('roi',np.full(im.shape[:2],255,np.uint8))
            arrays = dict(im=im,roi=roi)
            probs = {}
            if not models:
                base = original_heads(original,im,row['mixed'],roi,'original')
                arrays['original'] = base[1]
                probs['original'] = base[0].copy()
            if 'tta' in groups:
                aug = ensemble(original,im,row['mixed'],roi,.5)
                probs['tta'] = aug[0].copy()
                arrays['tta'] = aug[1]
            for key,net in models.items():
                probs[key] = proposal(net.model,im,roi,net.size)
            for key,p in probs.items():
                groups[key].append(view_info(k,im,p,row['K'],row['pose'],row.get('qc',1.),row.get('D')))
            if row.get('cloud') is not None:
                clouds.append(row['cloud'])
            np.savez(Path(cache)/f'{k}.npz',**arrays)
            print(name,'inputs',k,flush=True)
        bounds = workspace(name,clouds)
        for key,views in groups.items():
            hull = Hull(views,bounds) if bounds is not None else None
            meta['groups'][key] = [] if hull is None else hull.donors
            for v in views:
                k = v['name']
                centers,support = hull.query(v) if hull is not None else ((),None)
                with np.load(Path(cache)/f'{k}.npz') as data:
                    roi = data['roi']
                    if key in models:
                        result,_ = native(models[key].native,data['im'],roi,v['p'],centers)
                        p,boundary = result[:2]
                    else:
                        p,boundary = v['p'],data[key]
                raw = (p>=.5)&(roi>0)
                post = safe_vote(raw,p,boundary,support)&(roi>0)
                from transparent3d.edge_model import boxes
                cov=np.zeros(roi.shape,np.uint8)
                for x,y,u,z in boxes(v['p'],centers):cov[y:z,x:u]=255
                write_image(out/(key+'_stage1')/(k+'.png'),np.uint8(v['p']>=.42)*255)
                write_image(out/(key+'_coverage')/(k+'.png'),cov)
                if np.any(raw & ~post):
                    raise RuntimeError('Vote removed foreground')
                for label,mask in [('raw',raw),('post',post)]:
                    write_image(out/(key+'_'+label)/(k+'.png'),np.uint8(mask)*255)
                meta['views'].setdefault(k,{})[key] = dict(added=int((post&~raw).sum()),
                                                          supported=support is not None)
            print(name,key,'complete',flush=True)
    write_json(out/'predictions.json',meta)


def score(name,root):
    out = root/'evaluation'/name
    manifests = [read_json(root/folder/name/'predictions.json') for folder in ('reference','evaluation')]
    for meta in manifests:
        if meta['split']!=sha(root/'split.json') or set(meta['views'])!={k for k,_,_ in files(name)}:
            raise ValueError('Incomplete evaluation')
    groups = {k:root/folder/name for m,folder in zip(manifests,('reference','evaluation')) for k in m['groups']}
    rows = {}
    for i,(k,path,target) in enumerate(files(name)):
        truth = cv2.imread(str(target),0)
        sample = opaque(k,truth.shape)
        tiles = []
        for key in groups:
            if key=='tta' and name not in REGRESSION:
                continue
            before = None
            for label in ('raw','post'):
                arm = key+'_'+label
                mask = cv2.imread(str(groups[key]/arm/(k+'.png')),0)
                if label=='raw':
                    before = mask
                    stat = metrics(mask,truth,sample)
                    p1=cv2.imread(str(groups[key]/(key+'_stage1')/(k+'.png')),0)>0
                    cov=cv2.imread(str(groups[key]/(key+'_coverage')/(k+'.png')),0)>0
                    t=truth>0
                    stat.update(stage1_recall=float(p1[t].mean()) if t.any() else None,
                                box_recall=float(cov[t].mean()) if t.any() else None,
                                stage2_loss_inside=float((mask[cov&t]==0).mean()) if (cov&t).any() else None)
                elif not np.array_equal(before,mask):
                    updated=metrics(mask,truth,sample)
                    stat=dict(stat,**updated)
                rows.setdefault(arm,{})[k] = stat
            if (i%10==0 or name=='bottle') and key!='tta':
                image=overlay(cv2.imread(str(path)),mask,truth)
                cv2.rectangle(image,(0,0),(image.shape[1],72),(25,25,25),-1)
                cv2.putText(image,dict(original='Original',B='Run B 1200',S25='Step 2 syn 25%',S40='Step 2 syn 40%')[key],
                            (10,32),0,.8,(255,255,255),2)
                cv2.putText(image,'GT green / prediction red',(10,60),0,.55,(255,255,255),1)
                tiles.append(image)
        if tiles:
            write_image(out/'overlays'/(k+'.jpg'),np.hstack(tiles))
    mean = {k:summarize(list(v.values())) for k,v in rows.items()}
    write_json(out/'scores.json',dict(mean=mean,per_view=rows))
    print(name,mean,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('action',choices=['reference','infer','score'])
    parser.add_argument('scenes',nargs='+',choices=['scene2',*ROLES['test'],*REGRESSION])
    parser.add_argument('--device',default='cuda')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.action!='score':
        if sha(ORIGINAL)!=read_json(args.root/'split.json')['original']:
            raise ValueError('Unexpected reference')
        models = load_models(args.root,args.device) if args.action=='infer' else {}
        for name in args.scenes:
            infer(name,args.root,models)
    else:
        for name in args.scenes:
            score(name,args.root)
