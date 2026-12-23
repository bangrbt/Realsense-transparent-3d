"""Scene-specific segmentation from reviewed masks; no external/pretrained weights.

Held-out views validate adaptation to this scene, not unseen-object generalisation.
"""
import hashlib
from pathlib import Path
import cv2
import numpy as np
import torch
from transparent3d.config import select_device
from transparent3d.networks import Transparent3DMaskNet
from transparent3d.scene import read_json,write_json
from transparent3d.segmentation import feature_tensor,roi_bounds,clean_scene_mask
from transparent3d.training import segmentation_loss


def reviewed_examples(directory):
    directory=Path(directory);labels=read_json(directory/'labels.json') if (directory/'labels.json').is_file() else {}
    examples=[];seen={}
    for name,entry in sorted(labels.items()):
        if entry.get('source')!='manual' or entry.get('human_reviewed') is not True: continue
        if Path(name).name!=name: raise ValueError('Tên ảnh không hợp lệ.')
        image=cv2.imread(str(directory/'color'/f'{name}.png'));mask=cv2.imread(str(directory/entry['path']),0)
        roi=cv2.imread(str(directory/'roi'/f'{name}.png'),0)
        if image is None or mask is None or mask.shape!=image.shape[:2] or np.count_nonzero(mask)<20:
            raise ValueError(f'Ảnh/nhãn đã kiểm tra không hợp lệ: {name}')
        if roi is None: roi=np.uint8(mask>0)*255
        if roi.shape!=mask.shape: raise ValueError(f'ROI không khớp ảnh {name}.')
        # Crop encloses the reviewed object even if the original workspace was tight.
        x0,y0,x1,y1=roi_bounds(np.uint8((roi>0)|(mask>0))*255)
        image_hash=hashlib.sha256(image.tobytes()).hexdigest();label_hash=hashlib.sha256(mask.tobytes()).hexdigest()
        if image_hash in seen:
            if seen[image_hash]!=label_hash: raise ValueError('Có ảnh RGB trùng nhưng nhãn mâu thuẫn.')
            continue
        seen[image_hash]=label_hash
        examples.append({'name':name,'image':image,'mask':mask,'bounds':(x0,y0,x1,y1),
                         'image_sha256':image_hash,'label_sha256':label_hash,
                         'annotation_assistance':entry.get('annotation_assistance'),
                         'annotation_pretrained_assistance':bool(entry.get('pretrained_weights_used',False))})
    return examples


def augmented_example(example,size,rng,background_only=False):
    image,mask=example['image'],example['mask'];h,w=mask.shape
    x0,y0,x1,y1=example['bounds']
    if background_only:
        cw,ch=min(w,x1-x0),min(h,y1-y0)
        for _ in range(30):
            x=int(rng.integers(0,max(1,w-cw+1)));y=int(rng.integers(0,max(1,h-ch+1)))
            if not mask[y:y+ch,x:x+cw].any(): x0,y0,x1,y1=x,y,x+cw,y+ch;break
        else: background_only=False
    if not background_only:
        dx,dy=int((x1-x0)*.10),int((y1-y0)*.10)
        x0=max(0,x0+int(rng.integers(-dx,dx+1)));y0=max(0,y0+int(rng.integers(-dy,dy+1)))
        x1=min(w,x1+int(rng.integers(-dx,dx+1)));y1=min(h,y1+int(rng.integers(-dy,dy+1)))
    image=cv2.resize(image[y0:y1,x0:x1],(size,size));label=cv2.resize(mask[y0:y1,x0:x1],(size,size),interpolation=cv2.INTER_NEAREST)
    if background_only: label[:]=0
    affine=cv2.getRotationMatrix2D((size/2,size/2),float(rng.uniform(-35,35)),float(rng.uniform(.85,1.12)))
    affine[:,2]+=rng.uniform(-.06,.06,2)*size
    image=cv2.warpAffine(image,affine,(size,size),borderMode=cv2.BORDER_REFLECT_101)
    label=cv2.warpAffine(label,affine,(size,size),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
    if rng.random()<.5: image=image[:,::-1].copy();label=label[:,::-1].copy()
    image=np.clip(image.astype(np.float32)*rng.uniform(.75,1.25)*rng.uniform(.92,1.08,(1,1,3))+rng.normal(0,rng.uniform(0,3),image.shape),0,255).astype(np.uint8)
    return feature_tensor(image,size),np.float32(label>0)[None]


def infer_topology_prior(examples):
    for example in examples:
        mask=np.uint8(example['mask']>0)*255;area=np.count_nonzero(mask)
        count,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
        if np.count_nonzero(stats[1:,cv2.CC_STAT_AREA]>max(16,.01*area))!=1: return 'preserve_all'
        contours,hierarchy=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is not None and any(hierarchy[0,i,3]>=0 and cv2.contourArea(c)>max(12,.001*area) for i,c in enumerate(contours)):
            return 'preserve_all'
    return 'single_solid'


def validate_model(model,examples,size,device,threshold=.5):
    rows=[];model.eval()
    with torch.inference_mode():
        for example in examples:
            x0,y0,x1,y1=example['bounds'];image=example['image'][y0:y1,x0:x1]
            prediction=model(torch.tensor(feature_tensor(image,size)[None],device=device)).sigmoid()[0,0].cpu().numpy()
            prediction=cv2.resize(prediction,(x1-x0,y1-y0))>=threshold
            prediction=clean_scene_mask(prediction,getattr(model,'topology_prior','preserve_all'))>0
            truth=example['mask'][y0:y1,x0:x1]>0
            hit=int((prediction&truth).sum());area=int(prediction.sum());total=int(truth.sum())
            rows.append({'name':example['name'],'iou':hit/max(1,area+total-hit),
                         'precision':hit/max(1,area),'recall':hit/max(1,total)})
    return rows


def calibrate_model(model,examples,size,device):
    sweep=[];best=None
    for threshold in (.25,.3,.35,.4,.45,.5,.55,.6,.65):
        rows=validate_model(model,examples,size,device,threshold)
        metrics={key:float(np.mean([row[key] for row in rows])) for key in ('iou','precision','recall')}
        sweep.append(dict(threshold=threshold,**metrics))
        if (metrics['precision']>=.9 or threshold==.5) and (best is None or metrics['iou']>best[1]):
            best=(threshold,metrics['iou'],rows)
    return best[0],best[2],sweep


def train_scene_mask(directory,device_name='cuda',steps=800,image_size=192,batch_size=8,seed=17,progress=None,cancelled=None):
    if not 50<=steps<=10000 or not 64<=image_size<=384 or not 2<=batch_size<=16:
        raise ValueError('Cần 50–10000 bước, ảnh 64–384, batch 2–16.')
    directory=Path(directory);examples=reviewed_examples(directory)
    if len(examples)<6: raise ValueError('Cần ít nhất 6 nhãn đã sửa và xác nhận; chỉ nhãn manual được dùng huấn luyện.')
    # Separate views; no validation mask participates in gradient updates.
    validation=examples[::4];names={e['name'] for e in validation};training=[e for e in examples if e['name'] not in names]
    device=select_device(device_name);rng=np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type=='cuda' else []):
        torch.manual_seed(seed);model=Transparent3DMaskNet().to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    model.topology_prior=infer_topology_prior(training)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00005)
    folder=directory/'segmentation_model';folder.mkdir(exist_ok=True)
    best=-1.;best_state=None;history=[]
    for step in range(1,steps+1):
        if cancelled and cancelled(): raise InterruptedError('Đã dừng huấn luyện; model đang dùng được giữ nguyên.')
        model.train();batch=[];targets=[]
        for index in range(batch_size):
            example=training[int(rng.integers(len(training)))]
            image,label=augmented_example(example,image_size,rng,background_only=index==0)
            batch.append(image);targets.append(label)
        image=torch.tensor(np.stack(batch),device=device);target=torch.tensor(np.stack(targets),device=device)
        optimizer.zero_grad(set_to_none=True);loss=segmentation_loss(model(image),target)
        if not bool(torch.isfinite(loss)): raise ValueError('Loss huấn luyện không hữu hạn.')
        loss.backward();optimizer.step();schedule.step()
        if step%25==0 or step==steps:
            rows=validate_model(model,validation,image_size,device);score=float(np.mean([r['iou'] for r in rows]))
            history.append({'step':step,'loss':float(loss.detach()),'validation_iou':score})
            if score>best:
                best=score;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};best_rows=rows
            if progress: progress(step,steps,score)
    model.load_state_dict(best_state)
    threshold,best_rows,sweep=calibrate_model(model,validation,image_size,device)
    raw_best=best;best=float(np.mean([r['iou'] for r in best_rows]))
    checkpoint=folder/'transparent3d_mask_scene.pt';pending=folder/'transparent3d_mask_scene.pending.pt'
    report={'model':'own_Transparent3DMaskNet','pretrained_weights_used':False,'trained_from_random_init':True,
            'scope':'scene_specific_adaptation_not_unseen_object_generalization','device':str(device),
            'training_views':[e['name'] for e in training],'validation_views':[e['name'] for e in validation],
            'validation_iou':best,'validation_precision':float(np.mean([r['precision'] for r in best_rows])),
            'validation_iou_at_0_5':raw_best,'probability_threshold':threshold,'threshold_selected_on_validation':True,
            'validation_threshold_sweep':sweep,
            'validation_recall':float(np.mean([r['recall'] for r in best_rows])),'per_view_validation':best_rows,
            'steps':steps,'image_size':image_size,'batch_size':batch_size,'seed':seed,'history':history,
            'topology_prior':model.topology_prior,
            'annotation_pretrained_assistance':any(e.get('annotation_pretrained_assistance',False) for e in examples),
            'sources':[{k:e[k] for k in ('name','image_sha256','label_sha256','annotation_assistance','annotation_pretrained_assistance')} for e in examples]}
    accepted=best>=.80 and report['validation_precision']>=.90 and report['validation_recall']>=.85
    report['registered']=accepted
    torch.save({'format':Transparent3DMaskNet.format_name,'state_dict':best_state,'image_size':image_size,
                'probability_threshold':threshold,
                'topology_prior':model.topology_prior,
                'pretrained_weights_used':False,'trained_from_random_init':True,'data_origin':report['scope'],
                'input_features':['red','green','blue','canny','background_difference'],
                'scene_training':{k:v for k,v in report.items() if k!='history'}},pending)
    # Rejecting a candidate must not replace the active model.
    if accepted:
        pending.replace(checkpoint)
        write_json(directory/'segmentation_model.json',{'format':'transparent3d-scene-mask-v1',
                   'checkpoint':'segmentation_model/transparent3d_mask_scene.pt','sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                   'scope':report['scope'],'validation_iou':best})
    else: pending.replace(folder/'transparent3d_mask_candidate.pt')
    write_json(folder/'training_report.json',report)
    return report
