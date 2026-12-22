"""Clean Run B on a complete cohort. Refuse partial KeyPose before making a model."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from transparent3d.multi_id_data import Cohort,validate
from transparent3d.scene import read_json,write_json
from transparent3d.real_protocol import sha,BASE,ORIGINAL
from transparent3d.real_masks import inputs,proposal,native,correct,SIZE,SCHEMA
from transparent3d.train_real_edges import target,patch
from transparent3d.edge_model import loss
from transparent3d.edge_data import sessions,sensor,targets
from transparent3d.mask_benchmark import metrics,summarize
from transparent3d.networks import Transparent3DMaskNet
from transparent3d.mask_features import CANONICAL


def crop_window(image,mask,rng,window):
    if not window:return image,mask
    h,w=mask.shape
    x=int(rng.integers(max(1,w-window+1)));y=int(rng.integers(max(1,h-window+1)))
    return image[y:y+window,x:x+window],mask[y:y+window,x:x+window]


def validation(first,second,ds):
    groups={}
    first.eval();second.eval()
    for i,row in enumerate(ds.rows):
        im,truth=ds[i];roi=np.full(truth.shape,255,np.uint8)
        p=proposal(first,im,roi,SIZE);out,_=native(second,im,roi,p)
        known=truth>=0
        groups.setdefault(row['group'],[]).append(metrics(out[0]>=.5,truth,valid=known if not known.all() else None))
    return aggregate_validation(groups,ds.spec['validation_groups'])


def aggregate_validation(groups,expected):
    if set(groups)!=set(expected):raise ValueError('Validation groups changed')
    summaries={g:summarize(r) for g,r in groups.items()}
    scores={g:((r['bf2'] or 0.)+(r['bf4'] or 0.)+r['worst5'])/3 for g,r in summaries.items()}
    return dict(groups=summaries,equal_group_score=float(np.mean(list(scores.values()))),
                group_scores=scores,scene2_is_union_group='TransCG/scene2' in expected,
                unavailable_boundary_metrics=[g for g,r in summaries.items() if r['bf2'] is None or r['bf4'] is None],
                undefined_boundary_score_policy='zero contribution; never claim independent accuracy')


def train(manifest,out,steps=1200,device='cuda',coarse_window=512,background_bars=False,base_mat_clutter=False):
    if steps<1 or (coarse_window and coarse_window<144):raise ValueError('Invalid step count or input window')
    spec=read_json(manifest)
    if spec.get('format')=='transparent3d-real-captures-v1':
        from transparent3d.table_dataset import validate_capture,CaptureCohort
        validate_capture(spec);cohort=CaptureCohort
    else:validate(spec);cohort=Cohort
    if sha(ORIGINAL)!='697316946b45f40a41f32b2eecd800b8621189e2c29acde488c6c6dd7e92a19c':
        raise ValueError('Default checkpoint changed')
    train_set,val=cohort(manifest,'train'),cohort(manifest,'val')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(1023);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    first,second=[Transparent3DMaskNet(7,True,True,True).to(device) for _ in range(2)]
    first.coarse_window=coarse_window
    for net in (first,second):net.tta_mode='hflip'
    synthetic=[(sensor(p)['image'],np.uint8(targets(p)['truth'])) for group in sessions(BASE/'data','train') for p in group]
    opt=torch.optim.AdamW(list(first.parameters())+list(second.parameters()),lr=.00125)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00008)
    rng=np.random.default_rng(1023);groups=sorted(train_set.groups);history=[];best=-1
    def tensor(items):return torch.from_numpy(np.stack(items)).to(device)
    def state(net):return dict(format=net.format_name,state_dict=net.state_dict(),pretrained_weights_used=False)
    for step in range(1,steps+1):
        first.train();second.train();batch=[]
        for slot in range(4):
            if slot==3:
                from transparent3d.training_distractors import distractors
                im,m=distractors(*synthetic[int(rng.integers(len(synthetic)))],rng,background_bars,base_mat_clutter)
            else:
                group=groups[int(rng.integers(len(groups)))]
                idx=train_set.groups[group];im,m=train_set[idx[int(rng.integers(len(idx)))]]
            im,m=crop_window(im,m,rng,coarse_window)
            # For renders smaller than a tile, preserve native pixels with padding.
            h,w=m.shape
            if min(h,w)<144:
                im=cv2.copyMakeBorder(im,0,max(0,144-h),0,max(0,144-w),cv2.BORDER_REFLECT)
                m=np.pad(m,((0,max(0,144-h)),(0,max(0,144-w))),constant_values=-1 if np.any(m<0) else 0)
            if rng.random()<.5:im,m=cv2.flip(im,1),cv2.flip(m,1)
            gains=rng.uniform(.85,1.15,3);bias=rng.uniform(-15,15)
            lut=np.uint8(np.clip(np.arange(256)[:,None]*gains+bias,0,255))
            im=cv2.LUT(im,lut.reshape(256,1,3))
            if rng.random()<.2:im=cv2.GaussianBlur(im,(3,3),rng.uniform(.4,1.2))
            batch.append((im,m))
        pred=first(tensor([inputs(im,SIZE) for im,_ in batch]))
        labels=tensor([target(cv2.resize(m,(SIZE,SIZE),interpolation=cv2.INTER_NEAREST)) for _,m in batch])
        p=pred['mask'].detach().sigmoid()[:,0].cpu().numpy()
        patches=[patch(im,m,p[i],rng) for i,(im,m) in enumerate(batch)]
        x,y,prior=[tensor(k) for k in zip(*patches)]
        fine=second(x);fine['mask']=correct(fine['mask'],prior)
        value=loss(pred,labels)+.65*loss(fine,y)
        opt.zero_grad(set_to_none=True);value.backward()
        torch.nn.utils.clip_grad_norm_(opt.param_groups[0]['params'],5,error_if_nonfinite=True)
        opt.step();schedule.step()
        if step%200 and step!=steps:continue
        entry=dict(step=step,loss=float(value.detach()),**validation(first,second,val));history.append(entry)
        if entry['equal_group_score']>best:
            best=entry['equal_group_score']
            torch.save(dict(**state(first),native_stage=state(second),image_size=SIZE,preprocessing=CANONICAL,
                geometric_schema='rgb_only_v1',native_policy=SCHEMA,normal_supervision_available=False,
                data_origin='locked multi-ID real cohort + 25% procedural train',
                manifest=str(Path(manifest).resolve()),manifest_sha256=sha(manifest),coarse_window=coarse_window,
                synthetic_split_sha256=sha(BASE/'data/split.json'),synthetic_fraction=.25,
                synthetic_distractors=dict(background_bars=background_bars,base_mat_clutter=base_mat_clutter),
                label_manifest_format=spec['format'],independent_ground_truth=spec.get('independent_ground_truth',True),
                tta_mode='hflip',selected_step=step,trained_from_random_init=True,
                real_glass_generalization_verified=False),out/'transparent3d_multi_id.pt')
        write_json(out/'validation.json',dict(history=history,best=best,coarse_window=coarse_window,
            fixed_window_is_only_input_sampling_change=True,selection='equal declared validation groups'))
        print(entry,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=1200)
    p.add_argument('--device',default='cuda');p.add_argument('--coarse-window',type=int,default=512)
    p.add_argument('--background-bars',action='store_true');p.add_argument('--base-mat-clutter',action='store_true')
    cv2.setNumThreads(1);train(**vars(p.parse_args()))
