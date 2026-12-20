"""Explicit publisher-supervised scene adaptation, never an unseen-object test.

Keeps original annotations untouched. Test azimuth sectors cannot enter model
gradients, checkpoint selection or SDF fitting in the derived Studio session.
Only the project's own checkpoint is used for initialization.
"""
from pathlib import Path
import hashlib
import shutil
import time
import cv2
import numpy as np
import torch
from transparent3d.scene import read_json,write_json
from transparent3d.segmentation import roi_bounds
from transparent3d.mask_features import prepare_mask_features,CANONICAL
from transparent3d.networks import mask_model_from_state
from transparent3d.zero_label import boundary_target,multitask_loss


def angular_split(records):
    parts={'train':[],'validation':[],'test':[]};bins={}
    for row in records:
        pose=np.asarray(row['T_cam_from_world']);center=-pose[:3,:3].T@pose[:3,3]
        sector=int(np.floor((np.degrees(np.arctan2(center[1],center[0]))%360)/360*26))
        role='test' if 5<=sector<=9 else 'validation' if 17<=sector<=20 else 'train'
        parts[role].append(row['stem']);bins[row['stem']]=sector
    if any(len(rows)<6 for rows in parts.values()):raise ValueError('Cần đủ góc độc lập trong ba nhóm phương vị.')
    return parts,bins


def load_examples(source,names,labels):
    root=Path(source);result=[]
    for name in names:
        entry=labels[name]
        if entry.get('source')!='dataset_ground_truth' or entry.get('dataset_id')!='btoge' or entry.get('human_reviewed') is not False:
            raise ValueError('Chỉ dùng GT công khai đã khai báo; không tự xác nhận nhãn dự đoán hoặc nhãn tay.')
        image=cv2.imread(str(root/'color'/f'{name}.png'));mask=cv2.imread(str(root/entry['path']),0)
        roi=cv2.imread(str(root/'roi'/f'{name}.png'),0)
        if image is None or mask is None or roi is None or mask.shape!=image.shape[:2] or roi.shape!=mask.shape:raise ValueError('RGB/mask/ROI không khớp.')
        bounds=roi_bounds(roi);x0,y0,x1,y1=bounds
        if np.any((mask>0)&(roi==0)):raise ValueError('GT vượt ROI đã chọn; dừng, không tự nới theo nhãn.')
        result.append(dict(name=name,image=image[y0:y1,x0:x1].copy(),mask=mask[y0:y1,x0:x1].copy(),roi=roi[y0:y1,x0:x1].copy()))
    return result


def rgb_features(image,size):
    return prepare_mask_features(image,np.zeros((7,*image.shape[:2]),np.float32),size)


def augment(row,size,rng,negative=False,detail=False):
    image=row['image'];mask=row['mask'];h,w=mask.shape
    if negative:
        for _ in range(30):
            side=int(rng.integers(max(16,min(h,w)//6),max(17,min(h,w)//2)))
            x=int(rng.integers(0,w-side+1));y=int(rng.integers(0,h-side+1))
            if not mask[y:y+side,x:x+side].any():
                image=image[y:y+side,x:x+side];mask=mask[y:y+side,x:x+side];break
    image=cv2.resize(image,(size,size),interpolation=cv2.INTER_AREA)
    if detail:
        # Match RGB pixel centres. Nearest-neighbour downsampling shifts thin rims.
        coverage=cv2.resize(np.float32(mask>0),(size,size),interpolation=cv2.INTER_AREA)
        if rng.random()<.5:
            image=image[:,::-1].copy()
            coverage=coverage[:,::-1].copy()
        hard=np.uint8(coverage>=.5)*255
        return rgb_features(image,size),dict(mask=coverage[None],boundary=boundary_target(hard)[None])
    mask=cv2.resize(mask,(size,size),interpolation=cv2.INTER_NEAREST)
    M=cv2.getRotationMatrix2D((size/2,size/2),float(rng.uniform(-18,18)),float(rng.uniform(.88,1.10)))
    M[:,2]+=rng.uniform(-.045,.045,2)*size
    image=cv2.warpAffine(image,M,(size,size),borderMode=cv2.BORDER_REFLECT_101)
    mask=cv2.warpAffine(mask,M,(size,size),flags=cv2.INTER_NEAREST)
    if rng.random()<.5:image=image[:,::-1].copy();mask=mask[:,::-1].copy()
    image=np.uint8(np.clip(image.astype(np.float32)*rng.uniform(.8,1.2)*rng.uniform(.94,1.06,(1,1,3))+rng.normal(0,1.5,image.shape),0,255))
    target=dict(mask=np.float32(mask>0)[None],boundary=boundary_target(mask)[None],normal=np.zeros((3,size,size),np.float32),
                normal_valid=np.zeros((1,size,size),np.float32),mask_valid=np.ones((1,size,size),np.float32))
    return rgb_features(image,size),target


@torch.inference_mode()
def evaluate(model,rows,size,device):
    model.eval();scores=[]
    for row in rows:
        prob=model(torch.tensor(rgb_features(row['image'],size)[None],device=device))['mask'].sigmoid()[0,0].cpu().numpy()
        pred=(cv2.resize(prob,(row['mask'].shape[1],row['mask'].shape[0]))>=.5)&(row['roi']>0);truth=row['mask']>0
        hit=int((pred&truth).sum());scores.append(dict(name=row['name'],iou=hit/max(1,int((pred|truth).sum())),
            precision=hit/max(1,int(pred.sum())),recall=hit/max(1,int(truth.sum()))))
    return dict(mean_iou=float(np.mean([s['iou'] for s in scores])),per_view=scores)


def contour_loss(output,target):
    # Symmetric weights on both sides avoid the outward bias of positive-only BCE.
    import torch.nn.functional as F
    mask=target['mask']
    band=F.max_pool2d(target['boundary'],7,1,3)
    weights=1+12*band
    error=F.binary_cross_entropy_with_logits(output['mask'],mask,reduction='none')
    boundary=F.binary_cross_entropy_with_logits(output['boundary'],target['boundary'],
                                                pos_weight=mask.new_tensor(10.))
    return (weights*error).sum()/weights.sum()+.15*boundary


def adapt(source,initial,output,steps=500,size=128,batch_size=4,seed=211,device='cpu',detail=False):
    source=Path(source);initial=Path(initial);output=Path(output)
    if output.exists():raise ValueError('Chọn thư mục thí nghiệm mới, giữ nguyên baseline.')
    if not 50<=steps<=5000 or not 64<=size<=256 or not 2<=batch_size<=8:raise ValueError('Cấu hình huấn luyện ngoài giới hạn.')
    if read_json(source/'dataset_provenance.json').get('dataset_id')!='btoge':raise ValueError('Phải khai báo nguồn nhãn B-TOGE.')
    records=read_json(source/'frames.json');parts,bins=angular_split(records);labels=read_json(source/'labels.json')
    output.mkdir(parents=True);hashes={}
    for name in [r['stem'] for r in records]:
        for path in [source/'color'/f'{name}.png',source/labels[name]['path'],source/'roi'/f'{name}.png']:
            hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    initial_hash=hashlib.sha256(initial.read_bytes()).hexdigest()
    protocol=dict(scope='scene_specific_publisher_supervised_adaptation_not_unseen_object_generalization',
        former_test_scene_now_development=True,previous_test_views_already_examined=True,
        labels_origin='publisher scanned CAD projections; never human-reviewed labels',
        split=parts,azimuth_bins=bins,split_unit='azimuth sectors grouped across all camera heights',
        train_sectors='all except validation/test',validation_sectors=[17,18,19,20],test_sectors=[5,6,7,8,9],
        probability_threshold=.5,test_used_for_selection=False,source_sha256=hashes,
        initialization=dict(path=str(initial),sha256=initial_hash),steps=steps,size=size,batch_size=batch_size,seed=seed,
        contour_refinement=detail,geometric_schema='rgb_only_v1',new_normal_supervision_available=False,no_external_pretrained_weights=True)
    write_json(output/'protocol.json',protocol)
    training=load_examples(source,parts['train'],labels);validation=load_examples(source,parts['validation'],labels)
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    state=torch.load(initial,map_location='cpu',weights_only=True);model=mask_model_from_state(state).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0001 if detail else .0002,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.000015)
    best=-1.;history=[];started=time.perf_counter();checkpoint=output/'transparent3d_mask_public_scene.pt'
    for step in range(1,steps+1):
        model.train();xs=[];ys=[]
        for i in range(batch_size):
            x,y=augment(training[int(rng.integers(len(training)))],size,rng,negative=not detail and i==0 and rng.random()<.5,detail=detail);xs.append(x);ys.append(y)
        inputs=torch.tensor(np.stack(xs),device=device);target={k:torch.tensor(np.stack([y[k] for y in ys]),device=device) for k in ys[0]}
        optimizer.zero_grad(set_to_none=True)
        prediction=model(inputs)
        loss=contour_loss(prediction,target) if detail else multitask_loss(prediction,target)['total']
        if not bool(torch.isfinite(loss)):raise ValueError('Loss không hữu hạn.')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step();scheduler.step()
        if step==1 or step%50==0 or step==steps:
            score=evaluate(model,validation,size,device)
            row=dict(step=step,loss=float(loss.detach()),validation_iou=score['mean_iou'],seconds=round(time.perf_counter()-started,2))
            history.append(row);print(row,flush=True)
            if score['mean_iou']>best:
                best=score['mean_iou'];chosen=step
                saved=dict(format=model.format_name,state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                    image_size=size,preprocessing=CANONICAL,geometric_schema='rgb_only_v1',inference_fusion='single',
                    probability_threshold=.5,topology_prior='preserve_all',pretrained_weights_used=False,
                    trained_from_random_init=False,initialization=protocol['initialization'],data_origin=protocol['scope'],
                    real_glass_generalization_verified=False,normal_supervision_available=False,validation_iou=best,training_steps=chosen)
                torch.save(saved,checkpoint)
            write_json(output/'progress.json',dict(history=history,selected_step=chosen,validation_iou=best))
    model=mask_model_from_state(torch.load(checkpoint,map_location='cpu',weights_only=True)).to(device)
    # Test pixel/label loading starts only after checkpoint selection ends.
    test=evaluate(model,load_examples(source,parts['test'],labels),size,device)
    result=dict(protocol=protocol,history=history,selected_step=chosen,validation=evaluate(model,validation,size,device),test=test,
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),source_inputs_unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items()),
        elapsed_seconds=time.perf_counter()-started)
    if not result['source_inputs_unchanged'] or initial_hash!=hashlib.sha256(initial.read_bytes()).hexdigest():raise ValueError('Nguồn đã thay đổi khi huấn luyện.')
    write_json(output/'training_report.json',result)
    derived=output/'studio_session';derived.mkdir()
    for name in ['color','depth_raw','roi']:
        shutil.copytree(source/name,derived/name)
    for name in ['intrinsics.json','workspace.json','source_provenance.json']:shutil.copy2(source/name,derived/name)
    shutil.copy2(source/'frames.json',derived/'frames_source_original.json')
    for row in records:row['geometry_holdout']=row['stem'] in set(parts['test'])
    write_json(derived/'frames.json',records)
    models=derived/'segmentation_model';models.mkdir();shutil.copy2(checkpoint,models/checkpoint.name)
    accepted=best>=.85
    if accepted:write_json(derived/'segmentation_model.json',dict(format='transparent3d-scene-mask-v1',checkpoint='segmentation_model/'+checkpoint.name,
        sha256=result['checkpoint_sha256'],scope=protocol['scope'],validation_iou=best,default_for_session=True,
        public_supervised=True,normal_supervision_available=False))
    write_json(derived/'adaptation_provenance.json',dict(training_report=str(output/'training_report.json'),source=str(source),
        source_labels_copied=False,model_trained_on_this_physical_object=True,reference_masks_used_for_inference=False,
        test_azimuth_views_excluded_from_SDF=True,checkpoint_sha256=result['checkpoint_sha256'],registered=accepted))
    return result
