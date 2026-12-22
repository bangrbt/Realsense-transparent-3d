"""Both networks start randomly. Only procedural train targets enter the losses."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from transparent3d.edge_data import lock, sessions, sensor, targets
from transparent3d.edge_model import features, supervision, loss, boxes, coarse, refine
from transparent3d.mask_benchmark import metrics, summarize
from transparent3d.mask_features import CANONICAL
from transparent3d.networks import Transparent3DMaskNet


def augment(row,rng):
    image = row['image'].astype('f')*rng.uniform(.74,1.25,3)+rng.uniform(-20,20)
    h,w = image.shape[:2]
    if rng.random()<.45:
        cv2.line(image,(int(rng.integers(w)),0),(int(rng.integers(w)),h),
                 (255,255,255),int(rng.integers(1,4)))
    if rng.random()<.35:
        k = np.ones((1,int(rng.choice([3,5]))),np.float32)
        image = cv2.filter2D(image,-1,k/k.size if rng.random()<.5 else k.T/k.size)
    maps = row['maps'].copy()
    if rng.random()<.4:
        maps[4] = 0
    if rng.random()<.4:
        maps[5:] = 0
    image = np.uint8(np.clip(image,0,255))
    return image,maps


def padded(batch):
    h,w = np.max([a.shape[-2:] for a in batch],axis=0)
    return np.stack([np.pad(a,((0,0),(0,h-a.shape[1]),(0,w-a.shape[2]))) for a in batch])


def train(data,out,steps=800,device='cpu'):
    spec,signature = lock(data)
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(71)
    rng = np.random.default_rng(71)
    def load(split):
        return [(sensor(p),targets(p)) for group in sessions(data,split) for p in group]
    train_set,val = load('train'),load('val')
    first,second = [Transparent3DMaskNet(7,True,True,True).to(device) for _ in range(2)]
    optim = torch.optim.AdamW(list(first.parameters())+list(second.parameters()),lr=.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim,steps,eta_min=.00012)
    size = 96
    best, history = -1,[]
    def tensor(a):
        return torch.as_tensor(np.array(a),device=device)
    for step in range(1,steps+1):
        first.train()
        second.train()
        batch = [train_set[i] for i in rng.integers(len(train_set),size=4)]
        inputs = [augment(r,rng) for r,_ in batch]
        small = first(tensor([features(im,m,size) for im,m in inputs]))
        low, high, labels = [],[],[]
        for (image,maps),(_,t),prob in zip(inputs,batch,small['mask'].detach().sigmoid().cpu().numpy()):
            mask = np.uint8(t['truth'])
            normal = t['normal']
            low.append(supervision(cv2.resize(mask,(size,size),interpolation=cv2.INTER_NEAREST),
                                   np.stack([cv2.resize(c,(size,size)) for c in normal])))
            crops = boxes(cv2.resize(prob[0],mask.shape[::-1]))
            x,y,u,v = crops[0] if crops else (0,0,mask.shape[1],mask.shape[0])
            if min(u-x,v-y)<8:
                x,y,u,v = 0,0,mask.shape[1],mask.shape[0]
            high.append(features(image[y:v,x:u],maps[:,y:v,x:u]))
            labels.append(supervision(mask,normal)[:,y:v,x:u])
        fine = second(tensor(padded(high)))
        value = loss(small,tensor(low))+loss(fine,tensor(padded(labels)))
        optim.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(optim.param_groups[0]['params'],5,error_if_nonfinite=True)
        optim.step()
        schedule.step()
        if step%25==0:
            print(step,float(value.detach()),flush=True)
        if step%100 and step!=steps:
            continue
        first.eval()
        second.eval()
        rows = []
        for row,t in val:
            im,maps = row['image'],row['maps']
            roi = np.ones(im.shape[:2],np.uint8)
            p = coarse(first,im,maps,roi,size)
            outmaps,_ = refine(second,im,maps,roi,p)
            rows.append(metrics(outmaps[0]>=.5,t['truth'],t['opaque']))
        avg = summarize(rows)
        worst = min(r['iou'] for r in rows)
        score = .25*(avg['bf2']+avg['bf4'])+.5*worst
        history.append(dict(step=step,score=score,worst=worst,**avg))
        print(history[-1],flush=True)
        if score>best:
            best = score
            def stage(net):
                return dict(format=net.format_name,state_dict=net.state_dict(),pretrained_weights_used=False)
            torch.save(dict(**stage(first),native_stage=stage(second),image_size=size,preprocessing=CANONICAL,
                            geometric_schema='table_homography_v1',data_origin=spec['source'],split_sha256=signature,
                            selected_step=step,normal_supervision_available=True,
                            real_glass_generalization_verified=False),out/'transparent3d_edges.pt')
        (out/'validation.json').write_text(json.dumps(history,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ('data','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--steps',type=int,default=800)
    parser.add_argument('--device',default='cpu')
    cv2.setNumThreads(1)
    train(**vars(parser.parse_args()))
