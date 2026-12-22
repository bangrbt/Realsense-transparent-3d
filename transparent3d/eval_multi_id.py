"""Blind targets are read only in the separate score command after inference."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from transparent3d.multi_id_data import validate,sha
from transparent3d.real_protocol import ORIGINAL,files
from transparent3d.scene import read_json,write_json,write_image
from transparent3d.segmentation import LearnedSegmenter
from transparent3d.mask_benchmark import metrics,summarize,overlay
from transparent3d.eval_real_edges import stream


def validated_spec(manifest):
    spec=read_json(manifest)
    if spec.get('format')=='transparent3d-real-captures-v1':
        from transparent3d.table_dataset import validate_capture
        validate_capture(spec)
    else:validate(spec)
    return spec


def infer(manifest,checkpoint,out,device='cuda'):
    spec=validated_spec(manifest)
    if sha(ORIGINAL)!='697316946b45f40a41f32b2eecd800b8621189e2c29acde488c6c6dd7e92a19c':
        raise ValueError('Default checkpoint changed')
    candidate=LearnedSegmenter(checkpoint,device)
    if candidate.split_sha256 is not None:raise ValueError('Expected multi-ID candidate')
    import torch
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if state.get('manifest_sha256')!=sha(manifest):raise ValueError('Candidate cohort changed')
    base=LearnedSegmenter(ORIGINAL,device,tta_mode='hflip')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    records={}
    # Sensor-only blind iteration. Never opens a blind mask or depth target.
    for key in spec['split']['blind']:
        row=spec['samples'][key]
        path=row['paths']['rgb'] if 'paths' in row else row['image']
        expected=row['hashes']['rgb'] if 'hashes' in row else row['image_sha256']
        if sha(path)!=expected:raise ValueError('Blind RGB changed')
        im=cv2.imread(path)
        if im is None:raise ValueError('Unreadable blind RGB')
        roi=np.full(im.shape[:2],255,np.uint8)
        maps=np.zeros((7,*roi.shape),'f')
        for name,net in [('original',base),('candidate',candidate)]:
            mask,_=net.segment(im,roi,geometric=maps);write_image(out/name/(key+'.png'),mask)
        records[key]=dict(manifest_key=key,group=row.get('group',row.get('object_id')))
    for scene in ['scene5','canister','bottle','cup']:
        for r in stream(scene):
            key=scene+'__'+r['name'];im=r['image']
            roi=r.get('roi',np.full(im.shape[:2],255,np.uint8))
            for name,net in [('original',base),('candidate',candidate)]:
                mask,_=net.segment(im,roi,geometric=r['mixed'] if name=='original' else None)
                write_image(out/name/(key+'.png'),mask)
            records[key]=dict(regression=scene,frame=r['name'],group='regression/'+scene)
    write_json(out/'predictions.json',dict(manifest_sha256=sha(manifest),checkpoint_sha256=sha(checkpoint),records=records))


def score(manifest,out):
    spec=validated_spec(manifest);out=Path(out)
    index=read_json(out/'predictions.json')
    if index['manifest_sha256']!=sha(manifest):raise ValueError('Manifest changed')
    if not set(spec['split']['blind']).issubset(index['records']):raise ValueError('Incomplete blind predictions')
    grouped={};rows={}
    for key,r in index['records'].items():
        valid=None
        if 'manifest_key' in r:
            data=spec['samples'][r['manifest_key']]
            if r['manifest_key'] not in spec['split']['blind']:raise ValueError('Invalid blind sample')
            path=data['paths']['mask'] if 'paths' in data else data['mask']
            expected=data['hashes']['mask'] if 'hashes' in data else data['mask_sha256']
            if sha(path)!=expected:raise ValueError('Blind reference changed')
            target=cv2.imread(path,0);image=cv2.imread(data['paths']['rgb'] if 'paths' in data else data['image'])
            if 'confidence' in data:
                if sha(data['confidence'])!=data['confidence_sha256']:raise ValueError('Blind confidence changed')
                with np.load(data['confidence'],allow_pickle=False) as d:valid=d['confidence']>=.6
        else:
            frame={k:(image,mask) for k,image,mask in files(r['regression'])}[r['frame']]
            image=cv2.imread(str(frame[0]));target=cv2.imread(str(frame[1]),0)
        tiles=[]
        for name in ('original','candidate'):
            mask=cv2.imread(str(out/name/(key+'.png')),0)
            m=metrics(mask,target,valid=valid)
            grouped.setdefault(name,{}).setdefault(r['group'],[]).append(m)
            rows.setdefault(name,{})[key]=m
            tile=overlay(image,mask,target);cv2.putText(tile,name,(10,30),0,.8,(255,255,255),2);tiles.append(tile)
        write_image(out/'overlays'/(key+'.jpg'),np.hstack(tiles))
    write_json(out/'scores.json',dict(groups={name:{g:summarize(v) for g,v in groups.items()} for name,groups in grouped.items()},
        per_view=rows,checkpoint_selected_on_blind=False,independent_ground_truth=spec.get('independent_ground_truth',True)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['infer','score'])
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--device',default='cuda')
    a=vars(p.parse_args());action=a.pop('action');cv2.setNumThreads(1)
    if action=='infer':
        if a['checkpoint'] is None:p.error('--checkpoint required for inference')
        infer(**a)
    else:
        a.pop('checkpoint');a.pop('device');score(**a)
