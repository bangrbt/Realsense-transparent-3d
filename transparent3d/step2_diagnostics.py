"""Transform isolation without weight updates."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from transparent3d.eval_real_edges import stream
from transparent3d.real_protocol import ORIGINAL, files, opaque
from transparent3d.mask_features import prepare_mask_features
from transparent3d.mask_benchmark import metrics,summarize,overlay
from transparent3d.segmentation import LearnedSegmenter,roi_bounds
from transparent3d.scene import write_json,write_image
from transparent3d.real_masks import proposal
from transparent3d.edge_model import boxes


@torch.inference_mode()
def run(out):
    out.mkdir(parents=True,exist_ok=False)
    net=LearnedSegmenter(ORIGINAL,'cuda')
    for scene in ('scene4','scene5','canister'):
        rows={}
        truth={k:t for k,_,t in files(scene)}
        for r in stream(scene):
            im,k=r['image'],r['name']
            roi=r.get('roi',np.full(im.shape[:2],255,np.uint8))
            x,y,u,v=roi_bounds(roi)
            a=prepare_mask_features(im,r['mixed'],net.size,(x,y,u,v),net.preprocessing)
            arms={}
            for mode in ('plain','hflip','scale','both'):
                results=[]
                for size in ([net.size] if mode in ('plain','hflip') else [net.size,round(net.size*1.25)]):
                    t=torch.from_numpy(a[None]).cuda()
                    t=F.interpolate(t,size=(size,size),mode='bilinear',align_corners=False)
                    if mode in ('hflip','both'):
                        t=torch.cat((t,t.flip(-1)))
                    rgb=t.clone();rgb[:,4:]=0
                    pred=net.model(torch.cat((t,rgb)))['mask'].sigmoid()
                    pred=(pred[:len(t)]+pred[len(t):])*.5
                    if len(t)==2:pred=(pred[:1]+pred[1:].flip(-1))*.5
                    results.append(F.interpolate(pred,size=(net.size,net.size),mode='bilinear',align_corners=False))
                p=torch.stack(results).mean(0)[0,0].cpu().numpy()
                m=np.zeros(roi.shape,np.uint8)
                m[y:v,x:u]=np.uint8(cv2.resize(p,(u-x,v-y))>=.5)*255
                arms[mode]=m & roi
            gt=cv2.imread(str(truth[k]),0)
            for mode,m in arms.items():rows.setdefault(mode,[]).append(metrics(m,gt,opaque(k,gt.shape)))
            print(scene,k,flush=True)
        write_json(out/(scene+'.json'),{k:summarize(v) for k,v in rows.items()})
    old=LearnedSegmenter('outputs/experiments/real_edges/B/transparent3d_real.pt','cuda')
    rows=[]
    for key,path,target in files('bottle'):
        im=cv2.imread(str(path));roi=np.full(im.shape[:2],255,np.uint8)
        p=proposal(old.model,im,roi,old.size)
        b=boxes(p);coverage=np.zeros(roi.shape,bool)
        for x,y,u,v in b:coverage[y:v,x:u]=1
        m,_=old.segment(im,roi)
        original,_=net.segment(im,roi,geometric=np.zeros((7,*roi.shape),'f'))
        gt=cv2.imread(str(target),0)
        x,y,w,h=cv2.boundingRect(gt)
        rows.append(dict(frame=key,gt_bbox=[x,y,w,h],model_bbox_pixels=[w*192/im.shape[1],h*192/im.shape[0]],
                         bbox_recall=float(coverage[gt>0].mean()),stage1_recall=float((p[gt>0]>=.42).mean()),
                         stage2_loss_inside=float((coverage & (m==0))[gt>0].mean()),
                         gray_mean=float(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).mean())))
        tiles=[]
        for title,mask in [('Original',original),('Run B 1200',m)]:
            tile=overlay(im,mask,gt)
            cv2.putText(tile,title,(20,40),0,1,(255,180,20),2)
            tiles.append(tile)
        write_image(out/(key+'.jpg'),np.hstack(tiles))
    write_json(out/'keypose.json',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path)
    cv2.setNumThreads(1);run(p.parse_args().out)
