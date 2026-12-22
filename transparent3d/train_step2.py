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
from transparent3d.real_masks import TILE, inputs, native, proposal
from transparent3d.step2_masks import SCHEMA, patch, correction as correct, synthetic as upgrade
SIZE=320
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
    return supervision(mask,np.zeros((3,*mask.shape),'f'))


def validate(first,second,validation):
    first.eval()
    second.eval()
    rows = []
    for image,truth in validation:
        roi = np.full(image.shape[:2],255,np.uint8)
        p = proposal(first,image,roi,SIZE)
        out,_ = native(second,image,roi,p)
        rows.append(metrics(out[0]>=.5,truth))
    mean = summarize(rows)
    worst = min(r['iou'] for r in rows)
    score = .25*(mean['bf2']+mean['bf4'])+.5*mean['worst5']
    return dict(mean,score=score,worst=worst)


def train(root,run,steps,device):
    spec = root/'split.json'
    signature = check(spec,('train','val'))
    folder = root/run
    folder.mkdir(exist_ok=False)
    train_data = dataset('train')
    validation = dataset('val')
    synthetic = []
    if run in ('S25','S40'):
        if read_json(spec)['synthetic_split']!=sha(BASE/'data/split.json'):
            raise ValueError('Synthetic split changed')
        synthetic = [(sensor(p)['image'],np.uint8(targets(p)['truth']))
                     for group in sessions(BASE/'data','train') for p in group]
    seed = 1023
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    first,second = [Transparent3DMaskNet(7,True,True,True).to(device) for _ in range(2)]
    second.global_context=True
    second.residual_bound=4.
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
            is_syn = slot==3 if run=='S25' else (slot==3 or (slot==2 and step%5<3))
            source = synthetic if is_syn else train_data
            pair=source[rng.integers(len(source))]
            if is_syn:pair=upgrade(pair,rng)
            batch.append(example(pair,rng))
        small = tensor([inputs(im,SIZE) for im,_ in batch])
        labels = tensor([target(cv2.resize(m,(SIZE,SIZE),interpolation=cv2.INTER_NEAREST)) for _,m in batch])
        out = first(small)
        p = out['mask'].detach().sigmoid()[:,0].cpu().numpy()
        tiles = [patch(im,m,p[i],np.random.default_rng([seed,step,i,1])) for i,(im,m) in enumerate(batch)]
        rgb,masks,prior = [tensor(a) for a in zip(*tiles)]
        high = second(rgb)
        high['mask'] = correct(high['mask'],prior)
        focal = torch.nn.functional.binary_cross_entropy_with_logits(out['mask'],labels[:,:1],reduction='none')
        prob=out['mask'].sigmoid()
        focal=(focal*(1-(prob*labels[:,:1]+(1-prob)*(1-labels[:,:1])))**2*(1+2*labels[:,:1])).mean()
        value = loss(out,labels)+focal+.65*loss(high,masks)
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(opt.param_groups[0]['params'],5,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step%50==0:
            print(step,float(value.detach()),flush=True)
        if step%300 and step!=steps:
            continue
        row = validate(first,second,validation)
        print(step,row,flush=True)
        history.append(dict(row,step=step,loss=float(value.detach())))
        if row['score']>best:
            best = row['score']
            torch.save(dict(**state(first),native_stage=state(second),image_size=SIZE,preprocessing=CANONICAL,
                geometric_schema='rgb_only_v1',native_policy=SCHEMA,normal_supervision_available=False,
                split_sha256=signature,data_origin='TransCG RGB train + upgraded analytic renders',residual_bound=4.,
                synthetic_fraction=.25 if run=='S25' else .4,trained_from_random_init=True,selected_step=step,
                test_used_for_model_selection=False,real_glass_generalization_verified=False),
                folder/'transparent3d_real.pt')
        write_json(folder/'validation.json',dict(run=run,split_sha256=signature,steps=steps,seed=seed,
                  device=device,validation='scene2',history=history,best=best))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--run',choices=['S25','S40','both'],default='both')
    parser.add_argument('--steps',type=int,default=3000)
    parser.add_argument('--device',default='cuda')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    for run in (['S25','S40'] if args.run=='both' else [args.run]):
        train(args.root,run,args.steps,args.device)
