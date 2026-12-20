"""Reproducible local-data refinement, independent of external test labels.

Uses existing confirmed D455 labels, procedural appearance randomization and
optional project-authored synthetic geometry normals. Never downloads assets.
"""
from pathlib import Path
import hashlib
import time
import cv2
import numpy as np
import torch
from transparent3d.geometric_features import depth_anomaly,ncc_residual,local_rgb_gradient
from transparent3d.mask_features import CANONICAL,prepare_mask_features
from transparent3d.networks import Transparent3DMaskNet,mask_model_from_state
from transparent3d.scene import read_json,write_json,intrinsics_matrix
from transparent3d.zero_label import boundary_target,multitask_loss


def real_examples(directory,max_side=640,pose_file=None,native_features=False,geometric_schema='table_homography_v1'):
    root=Path(directory);labels=read_json(root/'labels.json');ordered=read_json(pose_file or root/'frames.json');records={r['stem']:r for r in ordered}
    intr=read_json(root/'intrinsics.json');K=intrinsics_matrix(intr);result=[]
    volume=read_json(root/'workspace.json') if (root/'workspace.json').exists() else None
    for name,label in sorted(labels.items()):
        if label.get('source')!='manual' or label.get('human_reviewed') is not True:continue
        paths=[root/'color'/f'{name}.png',root/label['path']]
        image=cv2.imread(str(paths[0]));mask=cv2.imread(str(paths[1]),0)
        if image is None or mask is None or image.shape[:2]!=mask.shape:raise ValueError('Nhãn D455 đã xác nhận không khớp RGB.')
        raw_path=root/'depth_raw'/f'{name}.png';raw=cv2.imread(str(raw_path),-1) if raw_path.exists() else None
        h,w=mask.shape;ratio=min(1.,max_side/max(h,w));shape=(round(w*ratio),round(h*ratio))
        image=cv2.resize(image,shape,interpolation=cv2.INTER_AREA);mask=cv2.resize(mask,shape,interpolation=cv2.INTER_NEAREST)
        localK=K.copy();localK[0]*=shape[0]/w;localK[1]*=shape[1]/h
        maps=np.zeros((7,*mask.shape),np.float32)
        rgb,gradient=local_rgb_gradient(image);maps[:3]=rgb.transpose(2,0,1);maps[3]=gradient
        record=records.get(name,{})
        if raw is not None and record.get('pose_valid'):
            depth=cv2.resize(raw,shape,interpolation=cv2.INTER_NEAREST).astype(np.float32)*intr['depth_scale']
            cues=depth_anomaly(depth,localK,np.asarray(record['T_cam_from_world']),intr.get('coeffs'))
            maps[5]=cues['hole_flag'];maps[6]=cues['signed_plane_diff']
        if native_features:
            from transparent3d.zero_label import session_features
            native,_=session_features(root,record,ordered,geometric_schema=geometric_schema)
            maps=np.stack([cv2.resize(c,shape,interpolation=cv2.INTER_AREA) for c in native])
        roi_path=root/'roi'/f'{name}.png';roi=cv2.imread(str(roi_path),0) if roi_path.exists() else None
        if pose_file is not None:
            if volume is None:raise ValueError('Cần workspace.json khi tinh chỉnh theo pose hiệu chỉnh.')
            from transparent3d.mask_regions import corrected_search_roi
            roi=corrected_search_roi((h,w),np.asarray(record['T_cam_from_world']),K,volume['radius_m'],volume['height_m'],roi)
        roi=cv2.resize(roi,shape,interpolation=cv2.INTER_NEAREST) if roi is not None else np.full(mask.shape,255,np.uint8)
        result.append(dict(name=name,image=image,mask=mask,geometric=maps,roi=roi,
            image_sha256=hashlib.sha256(paths[0].read_bytes()).hexdigest(),
            mask_sha256=hashlib.sha256(paths[1].read_bytes()).hexdigest(),
            source_paths=[str(p) for p in paths]))
    if len(result)<30:raise ValueError('Cần ≥30 ảnh có nhãn đã xác nhận cho chia góc train/validation/test.')
    return result


def geometry_examples(directory):
    if directory is None:return []
    root=Path(directory);manifest=read_json(root/'dataset.json');rows=[]
    for name in manifest['split']['train']:
        entry=manifest['samples'][name]
        if entry.get('source')!='synthetic_geometry':continue
        scene_id=int(entry['scene_id']);stem=name.split('_',1)[1]
        image=cv2.imread(str(root/f'scenes/{scene_id:04d}/color/{stem}.png'))
        if image is None:raise ValueError('Thiếu RGB tổng hợp của dự án.')
        with np.load(root/entry['path'],allow_pickle=False) as sample:
            rows.append(dict(image=image,mask=np.uint8(sample['mask']>0)*255,geometric=sample['features'].copy(),
                             normal=sample['normal'].copy(),normal_valid=sample['normal_valid'].copy()))
    return rows


def split_real(examples):
    # Freeze contiguous capture-order blocks BEFORE training. These are new
    # views of one physical scene, never called independent-object test data.
    n=len(examples);test=set(range(n//5,2*n//5));validation=set(range(3*n//5,4*n//5))
    return {part:[row for i,row in enumerate(examples) if (i in test if part=='test' else i in validation if part=='validation' else i not in test|validation)]
            for part in ('train','validation','test')}


def crop_bounds(row,rng=None,training=False):
    h,w=row['mask'].shape
    if training:
        yy,xx=np.nonzero(row['mask']);center=np.array([xx.mean(),yy.mean()]);extent=np.array([np.ptp(xx)+1,np.ptp(yy)+1],float)
        factor=float(rng.uniform(1.15,3.0));extent=np.maximum(extent*factor,48)
        center+=rng.uniform(-.12,.12,2)*extent
        lower=np.floor(center-extent/2).astype(int);upper=np.ceil(center+extent/2).astype(int)
        lower=np.minimum(lower,[xx.min()-4,yy.min()-4]);upper=np.maximum(upper,[xx.max()+5,yy.max()+5])
        return (*np.maximum(lower,[0,0]),*np.minimum(upper,[w,h]))
    yy,xx=np.nonzero(row['roi'])
    if not len(xx):raise ValueError('Thiếu ROI capture độc lập với nhãn để đánh giá.')
    margin=max(3,int(.08*max(np.ptp(xx)+1,np.ptp(yy)+1)))
    return max(0,int(xx.min())-margin),max(0,int(yy.min())-margin),min(w,int(xx.max())+margin+1),min(h,int(yy.max())+margin+1)


def texture(rng,size):
    y,x=np.indices((size,size),dtype=np.float32);color=rng.uniform(35,220,3)
    kind=int(rng.integers(4));noise=rng.normal(0,rng.uniform(1,12),(size,size,3))
    if kind==0:pattern=12*np.sin(x/rng.uniform(2,12)+2*np.sin(y/25))
    elif kind==1:pattern=18*np.sin(x/rng.uniform(1,4))*np.sin(y/rng.uniform(1,4))
    elif kind==2:pattern=20*np.sin((x+y)/rng.uniform(10,35))
    else:pattern=np.zeros((size,size),np.float32)
    image=np.uint8(np.clip(color+pattern[...,None]+noise,0,255))
    for _ in range(int(rng.integers(0,6))):
        start=tuple(map(int,rng.integers(0,size,2)));end=tuple(map(int,rng.integers(0,size,2)))
        c=tuple(map(int,rng.uniform(20,240,3)));cv2.line(image,start,end,c,int(rng.integers(1,4)),cv2.LINE_AA)
    return image


def synthetic_example(seed,size):
    rng=np.random.default_rng(seed);render_size=size*2;mask=np.zeros((render_size,render_size),np.uint8)
    x,y=int(render_size*.28),int(render_size*.14);w,h=int(render_size*.35),int(render_size*.7)
    kind=int(rng.integers(5))
    if kind==0:
        polygon=np.array([[x,y+h],[x,y+int(.3*h)],[x+int(.3*w),y+int(.16*h)],
            [x+int(.3*w),y],[x+int(.7*w),y],[x+int(.7*w),y+int(.16*h)],
            [x+w,y+int(.3*h)],[x+w,y+h]],np.int32)
        cv2.fillPoly(mask,[polygon],255)
    elif kind in (1,2):
        polygon=np.array([[x,y],[x+w,y],[x+int(.85*w),y+h],[x+int(.15*w),y+h]],np.int32)
        cv2.fillPoly(mask,[polygon],255)
        if kind==2:
            cv2.ellipse(mask,(x+w,y+h//2),(w//3,h//3),0,0,360,255,-1)
            cv2.ellipse(mask,(x+w+1,y+h//2),(max(2,w//6),h//5),0,0,360,0,-1)
    elif kind==3:cv2.ellipse(mask,(render_size//2,render_size//2),(w//2,h//3),0,0,360,255,-1)
    else:cv2.rectangle(mask,(x,y),(x+w,y+h),255,-1)
    affine=cv2.getRotationMatrix2D((render_size/2,render_size/2),float(rng.uniform(-180,180)),float(rng.uniform(.5,1.1)))
    affine[:,2]+=rng.uniform(-.07,.07,2)*render_size
    mask=cv2.warpAffine(mask,affine,(render_size,render_size),flags=cv2.INTER_NEAREST)
    background=texture(rng,render_size);image=background.copy();yy,xx=np.indices(mask.shape,dtype=np.float32)
    cx,cy=render_size/2,render_size/2;magnification=float(rng.uniform(.80,1.22))
    mx=cx+(xx-cx)*magnification+rng.uniform(1,10)*np.sin(yy/rng.uniform(10,50))
    my=cy+(yy-cy)*rng.uniform(.9,1.1)+rng.uniform(0,5)*np.cos(xx/rng.uniform(10,50))
    warped=cv2.remap(background,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    alpha=float(rng.uniform(.015,.12));tint=rng.uniform(100,230,3)
    selected=mask>0;image[selected]=np.uint8(np.clip(warped[selected]*(1-alpha)+tint*alpha+rng.uniform(-8,8),0,255))
    contours=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
    rim=np.zeros_like(mask);cv2.drawContours(rim,contours,-1,255,int(rng.integers(1,4)),cv2.LINE_AA)
    rim_color=rng.uniform(0,55) if rng.random()<.3 else rng.uniform(180,255)
    amount=float(rng.uniform(.15,.8));edge=rim>0
    image[edge]=np.uint8(image[edge]*(1-amount)+rim_color*amount)
    if rng.random()<.8:
        stripe=np.exp(-((xx-rng.uniform(.3,.7)*render_size)/rng.uniform(2,12))**2)*rng.uniform(20,150)
        image[selected]=np.uint8(np.clip(image[selected].astype(float)+stripe[selected,None],0,255))
    if rng.random()<.16: # explicit negative scenes including opaque shape distractors
        image=background.copy()
        if rng.random()<.5:image[selected]=rng.uniform(25,220,3).astype(np.uint8)
        mask[:]=0;selected=mask>0
    hole_noise=cv2.GaussianBlur(rng.random(mask.shape).astype(np.float32),(0,0),float(rng.uniform(1,6)))
    holes=(hole_noise>np.quantile(hole_noise,rng.uniform(.2,.9)))&selected
    holes|=(rng.random(mask.shape)<.01)&~selected
    if rng.random()<.2:holes[:]=False
    difference=np.zeros(mask.shape,np.float32)
    if rng.random()<.7:difference[selected&~holes]=rng.uniform(-.18,-.005)
    residual,confidence=ncc_residual(image,background)
    geometric=np.zeros((7,*mask.shape),np.float32);geometric[4]=residual*confidence
    geometric[5]=holes;geometric[6]=difference
    return dict(image=image,mask=mask,geometric=geometric,
                normal=np.zeros((3,*mask.shape),np.float32),normal_valid=np.zeros(mask.shape,np.float32))


def augmented(row,size,rng,real=False):
    x0,y0,x1,y1=crop_bounds(row,rng,True) if real else (0,0,row['mask'].shape[1],row['mask'].shape[0])
    image=cv2.resize(row['image'][y0:y1,x0:x1],(size,size),interpolation=cv2.INTER_AREA)
    mask=cv2.resize(row['mask'][y0:y1,x0:x1],(size,size),interpolation=cv2.INTER_NEAREST)
    geo=np.stack([cv2.resize(c[y0:y1,x0:x1],(size,size),interpolation=cv2.INTER_AREA) for c in row['geometric']])
    normal=np.stack([cv2.resize(c[y0:y1,x0:x1],(size,size)) for c in row.get('normal',np.zeros((3,*row['mask'].shape),np.float32))])
    normal_valid=cv2.resize(row.get('normal_valid',np.zeros(row['mask'].shape,np.float32))[y0:y1,x0:x1],(size,size),interpolation=cv2.INTER_NEAREST)
    angle=float(rng.uniform(-180,180));affine=cv2.getRotationMatrix2D((size/2,size/2),angle,1.)
    image=cv2.warpAffine(image,affine,(size,size),borderMode=cv2.BORDER_REFLECT_101)
    mask=cv2.warpAffine(mask,affine,(size,size),flags=cv2.INTER_NEAREST)
    geo=np.stack([cv2.warpAffine(c,affine,(size,size)) for c in geo])
    normal=np.stack([cv2.warpAffine(c,affine,(size,size)) for c in normal])
    normal[:2]=np.einsum('ij,jhw->ihw',affine[:,:2],normal[:2])
    normal_valid=cv2.warpAffine(normal_valid,affine,(size,size),flags=cv2.INTER_NEAREST)
    norm=np.linalg.norm(normal,axis=0);normal/=np.maximum(norm[None],1e-8);normal_valid*=norm>.5
    image=np.uint8(np.clip(image.astype(float)*rng.uniform(.6,1.4)*rng.uniform(.85,1.15,(1,1,3))+rng.uniform(-15,15),0,255))
    if rng.random()<.3:
        kernel=np.zeros((5,5),np.float32);kernel[2]=.2;image=cv2.filter2D(image,-1,kernel)
    if rng.random()<.2:image=cv2.GaussianBlur(image,(3,3),float(rng.uniform(.3,1.1)))
    if rng.random()<.55:geo[4:]=0 # independent RGB learning is mandatory
    else:
        if rng.random()<.5:geo[4]=0
        if rng.random()<.3:geo[5:]=0
    values=prepare_mask_features(image,geo,size)
    target=dict(mask=np.float32(mask>0)[None],boundary=boundary_target(mask)[None],normal=normal,
                normal_valid=normal_valid[None],mask_valid=np.ones((1,size,size),np.float32))
    return values,target


@torch.inference_mode()
def evaluate_real(model,examples,size,device,rgb_only=False,fusion='single'):
    model.eval();rows=[]
    for row in examples:
        bounds=crop_bounds(row);values=prepare_mask_features(row['image'],row['geometric'],size,bounds)
        if rgb_only:values[4:]=0
        from transparent3d.mask_inference import run_mask_model
        probability=run_mask_model(model,torch.tensor(values[None],device=device),fusion)[0][0,0].cpu().numpy()
        x0,y0,x1,y1=bounds;prediction=cv2.resize(probability,(x1-x0,y1-y0))>=.5;truth=row['mask'][y0:y1,x0:x1]>0
        intersection=int((prediction&truth).sum());union=int((prediction|truth).sum())
        rows.append(dict(name=row['name'],iou=intersection/max(1,union),recall=intersection/max(1,int(truth.sum())),
                         precision=intersection/max(1,int(prediction.sum()))))
    return dict(mean_iou=float(np.mean([r['iou'] for r in rows])),per_view=rows,
                scope='held_out_capture_block_same_physical_bottle_and_room',rgb_only=rgb_only)


def train_refined(scene,output,steps=1200,size=128,batch_size=8,device_name='cuda',seed=73,initialization=None,geometry_dataset=None,
                  pose_file=None,native_features=False,real_per_batch=None,fusion='single'):
    from transparent3d.config import select_device
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    if not output.name.startswith('transparent3d_'):raise ValueError('Checkpoint mới cần tiền tố transparent3d_.')
    if steps<1 or batch_size<2 or not 64<=size<=256:raise ValueError('Cần steps dương, batch≥2, ảnh 64–256.')
    real_per_batch=real_per_batch if real_per_batch is not None else max(1,batch_size//3)
    if not 1<=real_per_batch<batch_size:raise ValueError('Số ảnh thật mỗi batch cần từ 1 đến batch_size-1.')
    examples=real_examples(scene,pose_file=pose_file,native_features=native_features);split=split_real(examples);geometry=geometry_examples(geometry_dataset)
    device=select_device(device_name);rng=np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type=='cuda' else []):
        torch.manual_seed(seed);model=Transparent3DMaskNet(7,True,context=True).to(device)
    initial=None
    if initialization:
        state=torch.load(initialization,map_location='cpu',weights_only=True);source=mask_model_from_state(state)
        missing=model.load_state_dict(source.state_dict(),strict=False)
        if missing.unexpected_keys or any(not key.startswith(('context.','context_scale')) for key in missing.missing_keys):
            raise ValueError('Checkpoint khởi tạo không tương thích model context.')
        initial=dict(path=str(initialization),sha256=hashlib.sha256(Path(initialization).read_bytes()).hexdigest())
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00004)
    history=[];best=-1.;started=time.perf_counter()
    write_json(output.with_suffix('.data.json'),dict(real_scene=str(scene),
        split={k:[r['name'] for r in rows] for k,rows in split.items()},
        source_hashes=[{k:r[k] for k in ('name','image_sha256','mask_sha256','source_paths')} for r in examples],
        pose_file=str(pose_file) if pose_file else None,native_features=native_features,
        feature_neighbors='unlabeled RGB of same capture, including held-out views; transductive same-scene evaluation' if native_features else 'no multiview residual',
        geometry_dataset=str(geometry_dataset) if geometry_dataset else None,
        public_evaluation_data_used_for_training=False,synthetic_rendering='own_2D_refractive_appearance_approximation_not_optical_GT',
        no_new_manual_labels=True,real_labels_source='existing_confirmed_D455_labels',seed=seed))
    for step in range(1,steps+1):
        model.train();inputs=[];targets=[]
        for index in range(batch_size):
            real=index<real_per_batch
            row=split['train'][int(rng.integers(len(split['train'])))] if real else synthetic_example(seed*1_000_000+step*batch_size+index,size)
            if not real and geometry and index==batch_size-1:row=geometry[int(rng.integers(len(geometry)))]
            values,target=augmented(row,size,rng,real)
            inputs.append(values);targets.append(target)
        x=torch.tensor(np.stack(inputs),device=device)
        target={k:torch.tensor(np.stack([t[k] for t in targets]),device=device) for k in targets[0]}
        optimizer.zero_grad(set_to_none=True);losses=multitask_loss(model(x),target)
        # A second RGB-only pass prevents an easy depth-hole shortcut.
        missing=x.clone();missing[:,4:]=0
        rgb_loss=multitask_loss(model(missing),target)['mask']
        loss=losses['total']+.5*rgb_loss
        if not bool(torch.isfinite(loss)):raise ValueError('Loss model tinh chỉnh không hữu hạn.')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step();scheduler.step()
        if step%100==0 or step==1 or step==steps:
            validation=evaluate_real(model,split['validation'],size,device,fusion=fusion)
            rgb_validation=evaluate_real(model,split['validation'],size,device,True,fusion)
            score=.5*(validation['mean_iou']+rgb_validation['mean_iou'])
            history.append(dict(step=step,loss=float(loss.detach()),real_validation_iou=validation['mean_iou'],
                real_validation_rgb_iou=rgb_validation['mean_iou'],selection_score=score,seconds=round(time.perf_counter()-started,2)))
            print(history[-1],flush=True)
            if score>best:
                best=score
                state=dict(format=model.format_name,state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                    image_size=size,preprocessing=CANONICAL,pretrained_weights_used=False,trained_from_random_init=not bool(initialization),
                    inference_fusion=fusion,
                    initialization=initial,data_origin='own_confirmed_D455_training_blocks_and_procedural_appearance',
                    probability_threshold=.5,topology_prior='preserve_all',real_glass_generalization_verified=False,
                    validation_iou=score,real_validation_iou=validation['mean_iou'],real_validation_rgb_iou=rgb_validation['mean_iou'],
                    training_steps=step,selection_uses_external_test=False)
                state['normal_supervision_available']=bool(geometry)
                pending=output.with_suffix('.pending.pt');torch.save(state,pending);pending.replace(output)
            write_json(output.with_suffix('.progress.json'),dict(history=history,best_validation_iou=best))
    state=torch.load(output,map_location='cpu',weights_only=True);model=mask_model_from_state(state).to(device)
    report=dict(model='Transparent3DMaskNet',format=state['format'],preprocessing=CANONICAL,
        checkpoint=str(output),checkpoint_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        best_validation_iou=best,real_validation_iou=state['real_validation_iou'],real_validation_rgb_iou=state['real_validation_rgb_iou'],
        selected_step=state['training_steps'],history=history,steps=steps,image_size=size,batch_size=batch_size,seed=seed,
        inference_fusion=fusion,real_per_batch=real_per_batch,pose_file=str(pose_file) if pose_file else None,native_features=native_features,
        initialization=initial,real_training_views=[r['name'] for r in split['train']],
        normal_supervision_samples=len(geometry),geometry_dataset=str(geometry_dataset) if geometry_dataset else None,
        real_validation=evaluate_real(model,split['validation'],size,device,fusion=fusion),
        real_test=evaluate_real(model,split['test'],size,device,fusion=fusion),real_test_rgb_only=evaluate_real(model,split['test'],size,device,True,fusion),
        external_test_used_for_model_selection=False,pretrained_external_weights_used=False,
        no_new_manual_labels=True,real_glass_generalization_verified=False,
        scope='same-object held-out capture blocks; external known diagnostic samples evaluated separately',
        elapsed_seconds=round(time.perf_counter()-started,3))
    write_json(output.with_suffix('.json'),report);return report
