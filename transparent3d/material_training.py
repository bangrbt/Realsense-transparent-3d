"""Own MaskNet trained on disjoint public objects plus local/procedural data.

GT is supervision for declared train scenes only. Test images are not loaded
until the caller explicitly evaluates the selected, fixed checkpoint.
"""
from pathlib import Path
import hashlib
import json
import time
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from transparent3d.scene import read_json,write_json
from transparent3d.dataset_import import _transcg_relative,_transcg_support_plane
from transparent3d.geometric_features import local_rgb_gradient
from transparent3d.material_features import material_feature_maps,SCHEMA
from transparent3d.mask_features import prepare_mask_features,CANONICAL
from transparent3d.mask_inference import run_mask_model
from transparent3d.mask_refinement import real_examples,split_real,geometry_examples,synthetic_example,augmented
from transparent3d.networks import mask_model_from_state
from transparent3d.segmentation import roi_bounds
from transparent3d.zero_label import multitask_loss


def source_metadata(root):
    root=Path(root);folders=list((root/'transcg').glob('scene*'))
    if len(folders)!=1:raise ValueError('Mỗi nguồn phải chứa đúng một scene TransCG.')
    return folders[0],read_json(folders[0]/'metadata.json')


def check_split_sources(training,validation,testing):
    groups={};objects={}
    for role,roots in [('train',training),('validation',validation),('test',testing)]:
        rows=[source_metadata(root)[1] for root in roots]
        if role=='train' and any(row['split']!='train' for row in rows):raise ValueError('Không đưa official test vào gradient.')
        groups[role]=list(map(str,roots));objects[role]={int(x) for row in rows for x in row['model_list']}
    if objects['train']&objects['validation'] or objects['train']&objects['test'] or objects['validation']&objects['test']:
        raise ValueError('Các nhóm train/validation/test bị trùng object ID.')
    return dict(sources=groups,object_ids={k:sorted(v) for k,v in objects.items()},split_unit='scene_and_physical_object')


def public_inputs(root,role):
    """Only sensor data and camera motion. No labels or object geometry."""
    scene,metadata=source_metadata(root)
    if role=='train' and metadata['split']!='train':raise ValueError('Không train official test.')
    folders=sorted([p for p in scene.iterdir() if p.is_dir() and p.name.isdigit() and (p/'rgb1.png').is_file()],key=lambda p:int(p.name))
    K=np.load(Path(root)/'transcg/camera_intrinsics/1-camIntrinsics-D435.npy',allow_pickle=False).astype(float)
    candidates=[]
    # A bad first annotation must not invalidate every camera. Choose the
    # reference with the most rigid-motion agreements, without reading masks.
    for anchor in folders:
        first={i:np.load(anchor/f'corrected_pose/{i}.npy',allow_pickle=False) for i in metadata['model_list']}
        poses={}
        for folder in folders:
            try:poses[folder.name]=_transcg_relative(folder,first,metadata['model_list'])[0]
            except ValueError:pass
        candidates.append((len(poses),anchor,first,poses))
    _,anchor,first,poses=max(candidates,key=lambda row:row[0]);ordered=[anchor]+[p for p in folders if p!=anchor]
    base=np.eye(4);plane_available=False
    try:
        plane=_transcg_support_plane(ordered,first,metadata['model_list'],K);n=np.array(plane['normal_camera'])
        right=np.array([1.,0,0])-n*n[0];right/=np.linalg.norm(right)
        base[:3,:3]=np.column_stack((right,np.cross(n,right),n));base[:3,3]=-plane['camera_height_m']*n;plane_available=True
    except ValueError:pass # 2D classification remains valid without a table observation.
    poses={name:matrix@base for name,matrix in poses.items()}
    images={p.name:cv2.imread(str(p/'rgb1.png')) for p in folders}
    depths={p.name:cv2.imread(str(p/'depth1.png'),-1).astype(np.float32)*.001 for p in folders}
    return scene,metadata,folders,K,poses,images,depths,plane_available


def public_rows(root,role,cache):
    scene,metadata,folders,K,poses,images,depths,plane_available=public_inputs(root,role)
    rows=[];cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    pose_signature=json.dumps({k:v.tolist() for k,v in poses.items()},sort_keys=True)
    for folder in folders:
        paths=[folder/'rgb1.png',folder/'depth1.png',folder/'depth1-gt-mask.png']
        hashes=[hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
        key=hashlib.sha256((SCHEMA+'640'+pose_signature+''.join(hashes)).encode()).hexdigest()
        saved=cache/f'{key}.npz'
        if saved.exists():
            with np.load(saved,allow_pickle=False) as data:image,mask,maps=[data[k].copy() for k in ('image','mask','geometric')]
        else:
            image=images[folder.name];truth=cv2.imread(str(paths[2]),0)
            neighbors=[]
            if folder.name in poses:
                pose=poses[folder.name];center=-pose[:3,:3].T@pose[:3,3]
                ranked=sorted([(np.linalg.norm(-p[:3,:3].T@p[:3,3]-center),name,p) for name,p in poses.items() if name!=folder.name],key=lambda x:x[0])
                for dist,name,p in ranked:
                    if .01<=dist<=.35:neighbors.append(dict(image=images[name],depth_m=depths[name],pose=p,K=K))
                    if len(neighbors)==4:break
                maps,_=material_feature_maps(image,depths[folder.name],K,pose,neighbors,plane_available=plane_available)
            else:
                rgb,grad=local_rgb_gradient(image);maps=np.zeros((7,*image.shape[:2]),np.float32)
                maps[:3]=rgb.transpose(2,0,1);maps[3]=grad;maps[5]=depths[folder.name]<=0
            h,w=image.shape[:2];size=(round(w*min(1.,640/max(h,w))),round(h*min(1.,640/max(h,w))))
            image=cv2.resize(image,size,interpolation=cv2.INTER_AREA);mask=cv2.resize(truth,size,interpolation=cv2.INTER_NEAREST)
            maps=np.stack([cv2.resize(c,size,interpolation=cv2.INTER_AREA) for c in maps])
            np.savez_compressed(saved,image=image,mask=mask,geometric=maps)
        rows.append(dict(name=f'{scene.name}_{folder.name}',image=image,mask=mask,geometric=maps,
            roi=np.full(mask.shape,255,np.uint8),source_paths=list(map(str,paths)),source_sha256=hashes,
            source_scene=scene.name,role=role,object_ids=metadata['model_list'],pose_available=folder.name in poses,plane_available=plane_available))
    print('LOADED',role,scene.name,len(rows),'calibrated',len(poses),'plane',plane_available,flush=True)
    return rows


def sliced(row,bounds):
    x0,y0,x1,y1=map(int,bounds)
    return dict(image=row['image'][y0:y1,x0:x1],mask=row['mask'][y0:y1,x0:x1],geometric=row['geometric'][:,y0:y1,x0:x1])


def negative_crop(row,rng):
    h,w=row['mask'].shape
    for _ in range(40):
        side=int(rng.integers(max(24,min(h,w)//6),max(25,min(h,w)//2)))
        x=int(rng.integers(0,w-side+1));y=int(rng.integers(0,h-side+1))
        patch=sliced(row,(x,y,x+side,y+side))
        if not patch['mask'].any() and float(patch['image'].std())>15:return patch
    return None


def public_augmentation(row,size,rng,full_scene_probability=0.):
    if full_scene_probability>0 and rng.random()<full_scene_probability:return augmented(row,size,rng)
    if rng.random()<.25:
        negative=negative_crop(row,rng)
        if negative is not None:return augmented(negative,size,rng)
    if rng.random()<.55:
        count,labels,stats,centers=cv2.connectedComponentsWithStats(np.uint8(row['mask']>0),8)
        choices=[i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>40]
        if choices:
            index=int(rng.choice(choices));x,y,w,h=stats[index,:4];factor=float(rng.uniform(1.3,2.7));cx,cy=centers[index]
            x0=max(0,int(cx-w*factor/2));x1=min(row['mask'].shape[1],int(cx+w*factor/2)+1)
            y0=max(0,int(cy-h*factor/2));y1=min(row['mask'].shape[0],int(cy+h*factor/2)+1)
            return augmented(sliced(row,(x0,y0,x1,y1)),size,rng)
    if rng.random()<.3:return augmented(row,size,rng)
    return augmented(row,size,rng,real=True)


def clutter_example(seed,size):
    row=synthetic_example(seed,size);rng=np.random.default_rng(seed+9127);h,w=row['mask'].shape
    for _ in range(int(rng.integers(1,6))):
        region=np.zeros((h,w),np.uint8);cx,cy=map(int,rng.integers(0,min(h,w),2));a,b=map(int,rng.integers(max(3,w//15),max(4,w//4),2))
        cv2.ellipse(region,(cx,cy),(a,b),float(rng.uniform(0,180)),0,360,255,-1)
        color=rng.uniform(20,240,3);yy,xx=np.indices((h,w));pattern=(15*np.sin(xx/rng.uniform(1,5))*np.sin(yy/rng.uniform(1,5)))[:,:,None]
        texture=np.uint8(np.clip(color+pattern,0,255));inside=region>0
        row['image'][inside]=texture[inside];row['mask'][inside]=0
        row['geometric'][4,inside]=rng.uniform(0,.08) # static opaque depth explains correspondence
        row['geometric'][5,inside]=np.float32(rng.random(inside.sum())<.01)
        row['geometric'][6,inside]=rng.uniform(-.15,-.01)
    return row


def hard_negative_loss(logits,target):
    negative=(target['mask']<.5)&(target['mask_valid']>.5)
    if not bool(negative.any()):return logits.sum()*0
    losses=F.softplus(logits[negative]);count=max(1,int(len(losses)*.1))
    return losses.topk(count).values.mean()


@torch.inference_mode()
def evaluate(model,rows,size,device):
    model.eval();scores=[]
    for row in rows:
        bounds=roi_bounds(row['roi']);values=prepare_mask_features(row['image'],row['geometric'],size,bounds)
        probability=run_mask_model(model,torch.tensor(values[None],device=device),'mean_rgb_rgbd')[0][0,0].cpu().numpy()
        x0,y0,x1,y1=bounds;mask=np.zeros(row['mask'].shape,bool)
        mask[y0:y1,x0:x1]=cv2.resize(probability,(x1-x0,y1-y0))>=.5;mask&=row['roi']>0
        truth=row['mask']>0;hit=int((mask&truth).sum())
        scores.append(dict(name=row['name'],iou=hit/max(1,int((mask|truth).sum())),precision=hit/max(1,int(mask.sum())),recall=hit/max(1,int(truth.sum()))))
    return dict(mean_iou=float(np.mean([r['iou'] for r in scores])),per_view=scores)


def train_material(train_sources,val_sources,test_sources,d455,initial,geometry,output,steps=2600,size=192,device_name='cuda',seed=149,pose_file=None,public_per_batch=4,learning_rate=.00035,full_scene_probability=0.):
    from transparent3d.config import select_device
    protocol=check_split_sources(train_sources,val_sources,test_sources);device=select_device(device_name)
    if not 1<=public_per_batch<=6 or not 0<=full_scene_probability<=1 or learning_rate<=0:raise ValueError('Cấu hình batch/augmentation/learning rate không hợp lệ.')
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True);cache=Path('outputs/.cache/material_features_v1')
    if steps<1 or not 64<=size<=256 or not out.name.startswith('transparent3d_'):raise ValueError('Cần steps dương, ảnh 64–256 và checkpoint tiền tố transparent3d_.')
    if out.resolve()==Path(initial).resolve():raise ValueError('Lưu sang checkpoint mới để giữ nguyên nguồn khởi tạo.')
    training=[r for source in train_sources for r in public_rows(source,'train',cache)]
    validation=[r for source in val_sources for r in public_rows(source,'validation',cache)]
    own=split_real(real_examples(d455,pose_file=pose_file,native_features=True,geometric_schema=SCHEMA));normals=geometry_examples(geometry)
    manifest=dict(protocol=protocol,geometric_schema=SCHEMA,test_pixels_loaded_during_training=False,
        public_train=[{k:r[k] for k in ('name','source_paths','source_sha256','object_ids')} for r in training],
        public_validation=[{k:r[k] for k in ('name','source_paths','source_sha256','object_ids')} for r in validation],
        own_split={k:[r['name'] for r in rows] for k,rows in own.items()},
        own_sources=[{k:r[k] for k in ('name','source_paths','image_sha256','mask_sha256')} for rows in own.values() for r in rows],
        initialization=dict(path=str(initial),sha256=hashlib.sha256(Path(initial).read_bytes()).hexdigest()),
        no_external_pretrained_weights=True,seed=seed,
        training_settings=dict(steps=steps,size=size,public_per_batch=public_per_batch,learning_rate=learning_rate,full_scene_probability=full_scene_probability))
    write_json(out.with_suffix('.data.json'),manifest)
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    state=torch.load(initial,map_location='cpu',weights_only=True);model=mask_model_from_state(state).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=min(.000025,learning_rate*.1))
    best=-1.;history=[];started=time.perf_counter()
    for step in range(1,steps+1):
        model.train();xs=[];ys=[]
        for index in range(8):
            if index<public_per_batch:x,y=public_augmentation(training[int(rng.integers(len(training)))],size,rng,full_scene_probability)
            elif index==public_per_batch:x,y=augmented(own['train'][int(rng.integers(len(own['train'])))],size,rng,real=True)
            elif index==7 and normals:
                row=dict(normals[int(rng.integers(len(normals)))]);row['geometric']=row['geometric'].copy();row['geometric'][4]=0
                x,y=augmented(row,size,rng)
            else:x,y=augmented(clutter_example(seed*1_000_000+step*8+index,size),size,rng)
            xs.append(x);ys.append(y)
        inputs=torch.tensor(np.stack(xs),device=device);target={k:torch.tensor(np.stack([y[k] for y in ys]),device=device) for k in ys[0]}
        optimizer.zero_grad(set_to_none=True);full=model(inputs)
        rgb=inputs.clone();rgb[:,4:]=0;rgb_output=model(rgb)
        losses=multitask_loss(full,target);rgb_loss=multitask_loss(rgb_output,target)['mask']
        loss=losses['total']+.5*rgb_loss+.25*hard_negative_loss(full['mask'],target)+.125*hard_negative_loss(rgb_output['mask'],target)
        if not bool(torch.isfinite(loss)):raise ValueError('Loss material không hữu hạn.')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step();schedule.step()
        if step==1 or step%200==0 or step==steps:
            public_score=evaluate(model,validation,size,device);own_score=evaluate(model,own['validation'],size,device)
            score=.8*public_score['mean_iou']+.2*own_score['mean_iou']
            entry=dict(step=step,loss=float(loss.detach()),public_validation_iou=public_score['mean_iou'],own_validation_iou=own_score['mean_iou'],selection_score=score,seconds=round(time.perf_counter()-started,2))
            history.append(entry);print(entry,flush=True)
            if score>best:
                best=score
                checkpoint=dict(format=model.format_name,state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                    image_size=size,preprocessing=CANONICAL,geometric_schema=SCHEMA,inference_fusion='mean_rgb_rgbd',
                    pretrained_weights_used=False,trained_from_random_init=False,initialization=manifest['initialization'],
                    data_origin='own_architecture_public_train_scenes_confirmed_D455_and_procedural_clutter',
                    probability_threshold=.5,topology_prior='preserve_all',normal_supervision_available=bool(normals),
                    real_glass_generalization_verified=False,selection_uses_external_test=False,training_steps=step,
                    validation_iou=score,public_validation_iou=public_score['mean_iou'],own_validation_iou=own_score['mean_iou'])
                pending=out.with_suffix('.pending.pt');torch.save(checkpoint,pending);pending.replace(out)
            write_json(out.with_suffix('.progress.json'),dict(history=history,best_validation_iou=best))
    chosen=torch.load(out,map_location='cpu',weights_only=True);model=mask_model_from_state(chosen).to(device)
    result=dict(model='Transparent3DMaskNet',format=chosen['format'],checkpoint=str(out),checkpoint_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
        geometric_schema=SCHEMA,image_size=size,best_validation_iou=best,public_validation_iou=chosen['public_validation_iou'],
        own_validation_iou=chosen['own_validation_iou'],selection_score_definition='.8 disjoint-public validation + .2 own same-scene validation',
        selected_step=chosen['training_steps'],history=history,protocol=protocol,test_used_for_model_selection=False,
        pretrained_weights_used=False,automatically_registered=False,manual_labels_used=True,
        real_glass_generalization_verified=False,elapsed_seconds=time.perf_counter()-started)
    write_json(out.with_suffix('.json'),result);return result
