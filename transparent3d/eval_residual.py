"""Two-run comparison plus a fixed-weight inference residual isolation."""
import argparse
import copy
from pathlib import Path
import cv2
import numpy as np
from transparent3d.eval_step2 import infer
from transparent3d.real_protocol import files,opaque,sha,check
from transparent3d.mask_benchmark import metrics,summarize,overlay
from transparent3d.segmentation import LearnedSegmenter
from transparent3d.scene import read_json,write_json,write_image


def models(root,device):
    sig=check(root/'split.json',('train','val','test','regression'))
    out={}
    for k in ('control','disabled'):
        net=LearnedSegmenter(root/k/'B/transparent3d_real.pt',device,tta_mode='legacy_multiscale')
        if net.split_sha256!=sig:raise ValueError('Split changed')
        out[k]=net
    noedit=copy.deepcopy(out['control'])
    noedit.native.residual_bound=0.
    out['control_no_edit']=noedit
    return out


def score(root,name):
    folder=root/'evaluation'/name;meta=read_json(folder/'predictions.json');rows={}
    if set(meta['views'])!={k for k,_,_ in files(name)}:raise ValueError('Missing views')
    for i,(key,path,target) in enumerate(files(name)):
        truth=cv2.imread(str(target),0);im=cv2.imread(str(path));panels=[]
        for model in meta['groups']:
            raw=None
            for variant in ('raw','post'):
                mask=cv2.imread(str(folder/(model+'_'+variant)/(key+'.png')),0)
                if raw is None or not np.array_equal(raw,mask):values=metrics(mask,truth,opaque(key,truth.shape))
                rows.setdefault(model+'_'+variant,{})[key]=values
                if variant=='raw':raw=mask
            if i%10==0 or name=='bottle':
                panel=overlay(im,mask,truth)
                cv2.rectangle(panel,(0,0),(panel.shape[1],65),(25,25,25),-1)
                cv2.putText(panel,model,(10,25),0,.8,(255,255,255),2)
                cv2.putText(panel,'GT green / prediction red',(10,52),0,.55,(255,255,255),1)
                panels.append(panel)
        if panels:write_image(folder/'overlays'/(key+'.jpg'),np.hstack(panels))
    write_json(folder/'scores.json',dict(mean={k:summarize(list(v.values())) for k,v in rows.items()},per_view=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('action',choices=['infer','score'])
    p.add_argument('--device',default='cuda');a=p.parse_args();cv2.setNumThreads(1)
    nets=models(a.root,a.device) if a.action=='infer' else None
    for name in ('scene2','scene4','scene5','canister','bottle','cup'):
        if a.action=='infer':infer(name,a.root,nets)
        else:score(a.root,name)
