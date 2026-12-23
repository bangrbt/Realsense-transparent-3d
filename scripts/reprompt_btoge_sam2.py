#!/usr/bin/env python3
"""One pass of training-mesh-guided SAM2 prompting; never reads reference data.

This is NOT strict LOVO: training-view prompts can depend on the initial mask
through the first SDF. Geometry heldout masks never enter that SDF. Keep this
scope explicit rather than claiming independent multi-round geometric feedback.
"""
import sys,argparse,hashlib,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,torch
from torch.nn import functional as F
from transparent3d.scene import read_json,write_json,write_image
from transparent3d.foundation_segmentation import FoundationSegmenter,file_digest,stability,mask_overlay
from transparent3d.geotrans_crop import crop_bounds
from transparent3d.evaluation import raycast_silhouettes
from scripts.test_btoge_geotrans import scene_for
PARENT=ROOT/'outputs/experiments/btoge_geotrans_20261223'
OUT=ROOT/'outputs/experiments/btoge_geotrans_prompted_20261223'
POLICY=dict(version='train_mesh_guided_sam2_single_pass_v1',trigger_iou=.8,min_geometry_iou=.65,
    min_predicted_iou=.5,min_stability=.8,min_area_ratio=.6,max_area_ratio=1.5,
    candidate_score='0.65 geometry_iou + 0.25 SAM_predicted_iou + 0.10 stability',
    strict_LOVO=False,geometry_heldout_masks_used=False,reference_used=False)


def iou(a,b):return float((a&b).sum()/max(1,(a|b).sum()))


def prepare(out,parent):
    import open3d as o3d
    if out.exists():raise ValueError('Use a new guided-prompt experiment.')
    out.mkdir(parents=True);(out/'session').symlink_to(parent/'session',target_is_directory=True)
    protocol=read_json(parent/'protocol.json');protocol['parent_run']=str(parent);protocol['guided_prompt_policy']=POLICY
    meshpath=parent/'mesh_final.ply';protocol['guide_mesh']=str(meshpath);protocol['guide_mesh_sha256']=file_digest(meshpath)
    write_json(out/'protocol.json',protocol)
    scene=scene_for(parent);K=scene.K.copy();K[:2]*=.25;mesh=o3d.io.read_triangle_mesh(str(meshpath))
    folder=out/'guides';folder.mkdir();rows=[]
    for v,mask in zip(scene.views,raycast_silhouettes(mesh,[((180,320),v.pose) for v in scene.views],K)):
        guide=cv2.resize(np.uint8(mask),(1280,720),interpolation=cv2.INTER_NEAREST)>0
        write_image(folder/(v.name+'.png'),np.uint8(guide)*255)
        rows.append(dict(name=v.name,initial_mask_guide_iou=iou(v.mask>0,guide)))
    write_json(out/'guides/report.json',dict(rows=rows,mesh_sha256=protocol['guide_mesh_sha256'],policy=POLICY))
    print('Guides',len(rows),'triggered',sum(r['initial_mask_guide_iou']<POLICY['trigger_iou'] for r in rows),flush=True)


def run(out,parent,device,start,stop):
    protocol=read_json(out/'protocol.json');base=FoundationSegmenter(protocol['configuration']['segmentation']['foundation'],device);base.load();base.activate('segmenter')
    if file_digest(protocol['guide_mesh'])!=protocol['guide_mesh_sha256']:raise ValueError('Guide changed.')
    parents=read_json(parent/'segmentation/predictions.json');rows=read_json(out/'session/frames.json');target=out/'segmentation';target.mkdir(exist_ok=True)
    index=read_json(target/'predictions.json') if (target/'predictions.json').exists() else {}
    for i,row in enumerate(rows):
        if i<start or (stop is not None and i>=stop):continue
        name=row['stem']
        if name in index:continue
        image=cv2.imread(str(out/'session/color'/(name+'.png')));roi=cv2.imread(str(out/'session/roi'/(name+'.png')),0)
        old=cv2.imread(str(parent/'segmentation/masks'/(name+'.png')),0)>0
        guide=cv2.imread(str(out/'guides'/(name+'.png')),0)>0;before=iou(old,guide)
        info=dict(triggered=before<POLICY['trigger_iou'],accepted=False,before_iou=before,policy=POLICY,
            guide_mesh_sha256=protocol['guide_mesh_sha256'])
        mask=np.uint8(old)*255;meta=copy.deepcopy(parents[name])
        if info['triggered'] and guide.any():
            yy,xx=np.where(guide);box=list(map(int,[max(0,xx.min()-4),max(0,yy.min()-4),min(1280,xx.max()+5),min(720,yy.max()+5)]))
            x0,y0,x1,y1=crop_bounds(box,guide.shape,.3);crop=image[y0:y1,x0:x1];local=np.asarray(box)-[x0,y0,x0,y0]
            distance=cv2.distanceTransform(np.uint8(guide),cv2.DIST_L2,5);points=[]
            for fraction in (.25,.5,.75):
                y=int(round(yy.min()+fraction*(yy.max()-yy.min())))
                x=int(np.argmax(distance[y]));points.append([x-x0,y-y0])
            values=base.sam_processor(images=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB),input_boxes=[[local.tolist()]],
                input_points=[[points]],input_labels=[[[1]*len(points)]],return_tensors='pt')
            values.pop('original_sizes',None);values={k:v.to(device) if torch.is_tensor(v) else v for k,v in values.items()}
            with torch.inference_mode():output=base.sam(**values,multimask_output=True)
            planes=F.interpolate(output.pred_masks[0,0,:,None].float(),size=crop.shape[:2],mode='bilinear',align_corners=False)[:,0].cpu().numpy()
            scores=output.iou_scores[0,0].float().cpu().numpy();candidates=[]
            for j,(plane,quality) in enumerate(zip(planes,scores)):
                native=np.full(guide.shape,-20.,np.float32);native[y0:y1,x0:x1]=plane;native[roi==0]=-20
                pred=native>0;agreement=iou(pred,guide);ratio=float(pred.sum()/max(1,guide.sum()));stable=stability(plane)
                valid=(quality>=POLICY['min_predicted_iou'] and stable>=POLICY['min_stability'] and agreement>=POLICY['min_geometry_iou'] and POLICY['min_area_ratio']<=ratio<=POLICY['max_area_ratio'])
                candidates.append(dict(candidate=j,predicted_iou=float(quality),stability=stable,geometry_iou=agreement,area_ratio=ratio,valid=bool(valid),score=.65*agreement+.25*float(quality)+.1*stable))
            good=[c for c in candidates if c['valid']];info['candidates']=candidates;info['box']=box;info['positive_points_crop']=points
            if good:
                chosen=max(good,key=lambda c:c['score'])
                if chosen['geometry_iou']>before+.02:
                    j=chosen['candidate'];z=np.full(guide.shape,-20.,np.float32);z[y0:y1,x0:x1]=planes[j]
                    probability=1/(1+np.exp(-np.clip(z,-20,20)));probability[roi==0]=0;mask=np.uint8(probability>.5)*255
                    aux=target/'auxiliary'/(name+'.npz');aux.parent.mkdir(exist_ok=True)
                    boundary=(mask>0)&(cv2.erode(mask,np.ones((3,3),np.uint8))==0)
                    np.savez_compressed(aux,probability=probability,boundary=np.float32(boundary),confidence=np.abs(2*probability-1),instances=np.uint16(mask>0))
                    meta.update(method='sam2_training_mesh_guided_reprompt',auxiliary_path=str(aux.resolve()),auxiliary_sha256=file_digest(aux),base_instances=parents[name].get('instances'),
                        instances=[dict(instance_id=1,box_xyxy=box,label='geometry_guided_object',predicted_iou=chosen['predicted_iou'],stability=chosen['stability'],candidate_index=j)])
                    info.update(accepted=True,after_iou=chosen['geometry_iou'],chosen=chosen)
        path=target/'masks'/(name+'.png');write_image(path,mask);write_image(target/'overlays'/(name+'.jpg'),mask_overlay(image,mask))
        meta.update(geometry_prompt=info,mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),mask_file_sha256=file_digest(path))
        index[name]=meta;write_json(target/'predictions.json',index)
        print('GUIDED',i+1,name,'accepted',info['accepted'],'before',round(before,3),'after',round(info.get('after_iou',before),3),flush=True)
    write_json(target/'status.json',dict(completed=len(index),expected=104,failed={},accepted=sum(m['geometry_prompt']['accepted'] for m in index.values())))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','segment']);p.add_argument('--out',type=Path,default=OUT);p.add_argument('--parent',type=Path,default=PARENT)
    p.add_argument('--device',default='cuda');p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int)
    a=p.parse_args();a.out=a.out.resolve();a.parent=a.parent.resolve();cv2.setNumThreads(2);torch.set_num_threads(2)
    if a.stage=='prepare':prepare(a.out,a.parent)
    else:run(a.out,a.parent,a.device,a.start,a.stop)


if __name__=='__main__':main()
