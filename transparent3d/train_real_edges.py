"""Matched RGB + Sobel experiments on fixed real train and validation sessions."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch

from transparent3d.edge_data import sessions, sensor, targets
from transparent3d.edge_model import supervision, loss
from transparent3d.mask_benchmark import metrics, summarize
from transparent3d.mask_features import CANONICAL
from transparent3d.networks import Transparent3DMaskNet
from transparent3d.real_masks import SIZE, TILE, SCHEMA, inputs, correct, native, proposal
from transparent3d.real_protocol import ROLES, BASE, files, check, sha
from transparent3d.scene import read_json, write_json


def dataset(split):
    if split not in ('train','val'):
        raise ValueError('Test and regression targets cannot enter training')
    return [(cv2.imread(str(im)),np.uint8(cv2.imread(str(t),0)>0))
            for group in ROLES[split] for _,im,t in files(group)]


def example(pair,rng):
    image,mask = pair
    h,w = mask.shape
    # Random crops independent of target locations. Keep some full frames.
    scale = rng.uniform(.53,1) if rng.random()<.45 else 1.
    height,width = max(TILE,int(h*scale)),max(TILE,int(w*scale))
    y,x = rng.integers(h-height+1),rng.integers(w-width+1)
    image = image[y:y+height,x:x+width]
    mask = mask[y:y+height,x:x+width]
    if rng.random()<.5:
        image,mask = cv2.flip(image,1),cv2.flip(mask,1)
    gains = rng.uniform(.85,1.15,3)
    bias = rng.uniform(-15,15)
    lut = np.uint8(np.clip(np.arange(256)[:,None]*gains+bias,0,255))
    image = cv2.LUT(image,lut.reshape(256,1,3))
    if rng.random()<.2:
        image = cv2.GaussianBlur(image,(3,3),rng.uniform(.4,1.2))
    return image,mask


def target(mask):
    values=supervision(np.uint8(mask>0),np.zeros((3,*mask.shape),'f'))
    values[-1]=mask>=0
    return values


def patch(image,mask,p,rng):
    h,w = mask.shape
    # Choose a native training tile using only the detector's predictions.
    yy,xx = np.where(p>.35)
    if len(xx) and rng.random()<.8:
        idx = rng.integers(len(xx))
        x = int(np.clip((xx[idx]+.5)*w/SIZE-rng.uniform(.1,.9)*TILE,0,w-TILE))
        y = int(np.clip((yy[idx]+.5)*h/SIZE-rng.uniform(.1,.9)*TILE,0,h-TILE))
    else:
        x,y = rng.integers(w-TILE+1),rng.integers(h-TILE+1)
    region = np.s_[y:y+TILE,x:x+TILE]
    prior = cv2.resize(p,(w,h))[region].copy()
    return inputs(image[region]),target(mask[region]),prior[None]


def validate(first,second,validation):
    first.eval()
    second.eval()
    rows = []
    for image,truth in validation:
        roi = np.full(image.shape[:2],255,np.uint8)
        p = proposal(first,image,roi,SIZE)
        out,_ = native(second,image,roi,p)
        valid=truth>=0
        # Exclude unknown pixels in numerator, denominator and boundary scoring.
        # These remain pseudo-label agreement metrics, not independent accuracy.
        rows.append(metrics(out[0]>=.5,truth>0,valid=valid) if not valid.all() else metrics(out[0]>=.5,truth>0))
    mean = summarize(rows)
    worst = min(r['iou'] for r in rows)
    score = .25*((mean['bf2'] or 0.)+(mean['bf4'] or 0.))+.5*worst
    return dict(mean,score=score,worst=worst)


def train(root,run,steps,device,dataset_manifest=None,ablation='none',tta_mode='hflip'):
    if dataset_manifest is not None:root.mkdir(parents=True,exist_ok=True)
    spec = root/'split.json'
    if dataset_manifest is None:
        signature=check(spec,('train','val'))
    else:
        signature=sha(dataset_manifest)
    folder = root/run
    folder.mkdir(exist_ok=False)
    if dataset_manifest is None:
        train_data=dataset('train');validation=dataset('val')
    else:
        from transparent3d.table_dataset import load_samples
        train_data=load_samples(dataset_manifest,'train')
        validation=load_samples(dataset_manifest,'val')
        if not train_data or not validation:raise ValueError('Empty capture partition')
    synthetic = []
    if run=='B':
        if dataset_manifest is None and read_json(spec)['synthetic_split']!=sha(BASE/'data/split.json'):
            raise ValueError('Synthetic split changed')
        synthetic = [(sensor(p)['image'],np.uint8(targets(p)['truth']))
                     for group in sessions(BASE/'data','train') for p in group]
    seed = 1023
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    first,second = [Transparent3DMaskNet(7,True,True,True).to(device) for _ in range(2)]
    for net in (first,second):net.tta_mode=tta_mode
    second.residual_bound=0. if ablation=='disable_native_residual' else 1.5
    opt = torch.optim.AdamW(list(first.parameters())+list(second.parameters()),lr=.00125)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00008)
    def tensor(xs):
        return torch.from_numpy(np.stack(xs)).to(device)
    def state(net):
        return dict(format=net.format_name,state_dict=net.state_dict(),pretrained_weights_used=False)
    best,history = -1,[]
    for step in range(1,steps+1):
        first.train()
        second.train()
        batch = []
        for slot in range(4):
            rng = np.random.default_rng([seed,step,slot])
            source = synthetic if slot==3 and run=='B' else train_data
            batch.append(example(source[rng.integers(len(source))],rng))
        small = tensor([inputs(im,SIZE) for im,_ in batch])
        labels = tensor([target(cv2.resize(m,(SIZE,SIZE),interpolation=cv2.INTER_NEAREST)) for _,m in batch])
        out = first(small)
        p = out['mask'].detach().sigmoid()[:,0].cpu().numpy()
        tiles = [patch(im,m,p[i],np.random.default_rng([seed,step,i,1])) for i,(im,m) in enumerate(batch)]
        rgb,masks,prior = [tensor(a) for a in zip(*tiles)]
        high = second(rgb)
        high['mask'] = (torch.logit(prior,eps=.001)+high['mask']*0 if ablation=='disable_native_residual' else correct(high['mask'],prior))
        value = loss(out,labels)+.65*loss(high,masks)
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(opt.param_groups[0]['params'],5,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step%50==0:
            print(step,float(value.detach()),flush=True)
        if step%200 and step!=steps:
            continue
        row = validate(first,second,validation)
        print(step,row,flush=True)
        history.append(dict(row,step=step,loss=float(value.detach())))
        if row['score']>best:
            best = row['score']
            torch.save(dict(**state(first),native_stage=state(second),image_size=SIZE,preprocessing=CANONICAL,
                geometric_schema='rgb_only_v1',native_policy=SCHEMA,tta_mode=tta_mode,ablation=ablation,normal_supervision_available=False,
                dataset_manifest=str(dataset_manifest.resolve()) if dataset_manifest is not None else None,
                split_sha256=signature,data_origin=('TransCG RGB train' if dataset_manifest is None else 'D455 empty-table pseudo-label train')+(' + analytic 25%' if synthetic else ''),
                synthetic_fraction=.25 if synthetic else 0.,trained_from_random_init=True,selected_step=step,
                test_used_for_model_selection=False,real_glass_generalization_verified=False),
                folder/'transparent3d_real.pt')
        write_json(folder/'validation.json',dict(run=run,split_sha256=signature,steps=steps,seed=seed,
                  device=device,dataset_manifest=str(dataset_manifest) if dataset_manifest else None,ablation=ablation,tta_mode=tta_mode,validation='scene2' if dataset_manifest is None else 'capture_val_pseudo_labels',history=history,best=best))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--run',choices=['A','B','both'],default='both')
    parser.add_argument('--steps',type=int,default=1200)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--dataset-manifest',type=Path)
    parser.add_argument('--ablation',choices=['none','disable_native_residual'],default='none')
    parser.add_argument('--tta-mode',choices=['hflip','legacy_multiscale'],default='hflip')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    for run in (['A','B'] if args.run=='both' else [args.run]):
        train(args.root,run,args.steps,args.device,args.dataset_manifest,args.ablation,args.tta_mode)
