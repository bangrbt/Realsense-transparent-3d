"""Native-object SAM2 adaptation: explicit crops, real supervision and split audit.

The D455 scene-adaptation protocol intentionally separates camera blocks of one
physical object. It is not an unseen-object benchmark. Test targets never enter
the feature caches/training/selection. TORM transfer receives no reference masks.
"""
import hashlib
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F

from transparent3d.scene import read_json,write_json,write_image
from transparent3d.geotrans_adapter import GeoTransAdapter,prepare_rgb,frozen_fpn,FORMAT
from transparent3d.foundation_segmentation import FoundationSegmenter,choose_mask
from transparent3d.geotrans_training import masked_losses,binary_metrics

VERSION='geotrans-native-crop-adaptation-v1'


def feature_directory(out):
    out=Path(out);protocol=read_json(out/'protocol.json')
    return Path(protocol.get('feature_cache',out/'features'))


def crop_bounds(box,shape,padding=.30):
    h,w=shape;box=np.asarray(box,np.float64)
    if box.shape!=(4,) or not np.isfinite(box).all() or np.any(box[2:]<=box[:2]):
        raise ValueError('Crop requires a finite XYXY box with positive dimensions.')
    margin=padding*(box[2:]-box[:2])
    low=np.maximum(np.floor(box[:2]-margin).astype(int),0)
    high=np.minimum(np.ceil(box[2:]+margin).astype(int),(w,h))
    if np.any(high-low<8):raise ValueError('Object crop is too small.')
    return tuple(map(int,(*low,*high)))


def base_embeddings(sam,fpn):
    return [sam.mask_decoder.conv_s0(fpn[0]),sam.mask_decoder.conv_s1(fpn[1]),
            fpn[2]+sam.no_memory_embedding.reshape(1,-1,1,1)]


def encode_crop(base,image,box,size=384):
    """No reference label is used for prompt, crop or SAM candidate selection."""
    x0,y0,x1,y1=crop_bounds(box,image.shape[:2]);crop=image[y0:y1,x0:x1]
    local=np.asarray(box,np.float32)-np.array([x0,y0,x0,y0],np.float32)
    rgb_np=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)
    values=base.sam_processor(images=rgb_np,input_boxes=[[local.tolist()]],return_tensors='pt')
    base.activate('segmenter')
    device_values={k:v.to(base.device) if torch.is_tensor(v) else v for k,v in values.items()}
    with torch.no_grad():
        fpn=frozen_fpn(base.sam,device_values)
        result=base.sam(image_embeddings=base_embeddings(base.sam,fpn),input_boxes=device_values['input_boxes'],multimask_output=True)
        low=result.pred_masks[0,0].float()
        native=F.interpolate(low[:,None],size=crop.shape[:2],mode='bilinear',align_corners=False)[:,0].cpu().numpy()
        selected=choose_mask(native,result.iou_scores[0,0].float().cpu().numpy(),minimum_pixels=8)
        if selected is None:raise ValueError('No valid SAM crop mask.')
        _,quality=selected;candidate=quality['candidate_index']
    return {'fpn':tuple(x.cpu() for x in fpn),'input_boxes':values['input_boxes'].cpu(),
            'candidate':int(candidate),'rgb':F.interpolate(prepare_rgb(crop,'cpu'),size=(size,size),mode='bilinear',align_corners=False),
            'baseline_logits':low[candidate].cpu(),'bounds':[x0,y0,x1,y1],
            'native_shape':list(crop.shape[:2]),'quality':quality}


def native_probability(logits,bounds,shape):
    x0,y0,x1,y1=map(int,bounds)
    z=torch.as_tensor(logits,dtype=torch.float32)
    while z.ndim<4:z=z.unsqueeze(0)
    local=F.interpolate(z,size=(y1-y0,x1-x0),mode='bilinear',align_corners=False).sigmoid()[0,0].cpu().numpy()
    p=np.zeros(shape,np.float32);p[y0:y1,x0:x1]=local
    return p


def prepare_protocol(source,baseline,out,size=384):
    source,baseline,out=Path(source).resolve(),Path(baseline).resolve(),Path(out).resolve()
    if out.exists():raise ValueError('Use a fresh adaptation protocol directory.')
    records=read_json(source/'frames.json');labels=read_json(source/'labels.json')
    entries=read_json(baseline/'session/predictions.json')
    rows=[]
    for index,record in enumerate(records):
        name=record['stem'];entry=labels.get(name,{})
        if entry.get('source')!='manual' or entry.get('human_reviewed') is not True:
            raise ValueError('Real adaptation requires confirmed manual labels.')
        proposals=entries[name].get('base_instances',entries[name].get('instances',[]))
        proposals=[p for p in proposals if 'box_xyxy' in p]
        if not proposals:raise ValueError('Baseline detector proposal missing: '+name)
        # Single-object task is declared explicitly, not inferred from GT area.
        proposal=max(proposals,key=lambda p:p.get('detector_score',0))
        fold=(index//5)%5;split='validation' if fold==2 else 'test' if fold==3 else 'train'
        row=dict(name=name,object_id=source.name,split=split,box=proposal['box_xyxy'],
            image=str(source/'color'/(name+'.png')),label=str(source/entry['path']),
            roi=str(source/'roi'/(name+'.png')),label_role='manual_human_reviewed',
            image_sha256=hashlib.sha256((source/'color'/(name+'.png')).read_bytes()).hexdigest())
        rows.append(row)
    from transparent3d.config import ROOT
    cache=ROOT/'outputs/.cache/geotrans_native_features'/hashlib.sha256(str(out).encode()).hexdigest()[:20]
    out.mkdir(parents=True);cache.mkdir(parents=True,exist_ok=False)
    protocol={'format':VERSION,'source':str(source),'baseline':str(baseline),'rows':rows,'size':size,
        'scope':'scene_adaptation_blocked_views_not_unseen_object_not_blind_development',
        'split_rule':'(capture_index//5)%5: 2 validation, 3 test, others train',
        'single_object_task':True,'prompt_source':'top_scoring_preexisting_RGB_detector_box_no_GT',
        'test_labels_loaded_for_training':False,'previously_inspected_development_scene':True,
        'feature_cache':str(cache),
        'source_frames_sha256':hashlib.sha256((source/'frames.json').read_bytes()).hexdigest(),
        'labels_index_sha256':hashlib.sha256((source/'labels.json').read_bytes()).hexdigest()}
    write_json(out/'protocol.json',protocol)
    return protocol


def prepare_features(out,config,device='cuda',start=0,stop=None):
    out=Path(out);protocol=read_json(out/'protocol.json')
    base=FoundationSegmenter(config['segmentation']['foundation'],device);base.load()
    base.sam.requires_grad_(False);base.detector.requires_grad_(False)
    rows=protocol['rows'];stop=len(rows) if stop is None else stop
    for index in range(start,min(stop,len(rows))):
        row=rows[index];name=row['name'];target=feature_directory(out)/(name+'.pt')
        if row['split']=='test':
            print(f'FEATURE {index+1}/{len(rows)} {name} test_not_loaded',flush=True)
            continue
        if target.exists():continue
        image=cv2.imread(row['image'])
        if image is None or hashlib.sha256(Path(row['image']).read_bytes()).hexdigest()!=row['image_sha256']:
            raise ValueError('Source RGB missing/changed.')
        pack=encode_crop(base,image,row['box'],protocol['size'])
        pack.update(name=name,split=row['split'],image_sha256=row['image_sha256'],base_signature=base.key,
                    full_shape=list(image.shape[:2]),label=None,label_full=None)
        # Test labels are not even loaded into the cache.
        if row['split']!='test':
            mask=cv2.imread(row['label'],0)
            if mask is None or mask.shape!=image.shape[:2]:raise ValueError('Reviewed mask mismatch.')
            x0,y0,x1,y1=pack['bounds']
            pack['label']=torch.from_numpy(cv2.resize(np.float32(mask[y0:y1,x0:x1]>0),
                (protocol['size'],protocol['size']),interpolation=cv2.INTER_NEAREST))[None,None]
            pack['label_full']=torch.from_numpy(np.uint8(mask>0))
            pack['label_sha256']=hashlib.sha256(Path(row['label']).read_bytes()).hexdigest()
        torch.save(pack,target)
        print(f'FEATURE {index+1}/{len(rows)} {name} {row["split"]}',flush=True)
    protocol['base_signature']=base.key;write_json(out/'protocol.json',protocol)


def load_pack(out,name,device):
    p=torch.load(feature_directory(out)/(name+'.pt'),map_location='cpu',weights_only=True)
    return p,tuple(x.to(device) for x in p['fpn'])


def train_crops(out,config,device='cuda',steps=400,chunk=100):
    """Restartable optimizer chunks; only validation selects the artifact."""
    out=Path(out);protocol=read_json(out/'protocol.json')
    source=Path(protocol['source'])
    if hashlib.sha256((source/'labels.json').read_bytes()).hexdigest()!=protocol['labels_index_sha256']:
        raise ValueError('Reviewed label index changed.')
    base=FoundationSegmenter(config['segmentation']['foundation'],device);base.load()
    if base.key!=protocol['base_signature']:raise ValueError('SAM base changed.')
    base.sam.requires_grad_(False);base.detector.requires_grad_(False);base.activate('segmenter')
    torch.manual_seed(17);rng=np.random.default_rng(17)
    adapter=GeoTransAdapter(width=8,cue_size=protocol['size'],abr_tile_size=protocol['size'],
        max_logit_residual=6.,boundary_active=True,boundary_radius=5).to(device)
    optimizer=torch.optim.AdamW(adapter.parameters(),lr=.0003,weight_decay=.0001)
    train=[r for r in protocol['rows'] if r['split']=='train'];val=[r for r in protocol['rows'] if r['split']=='validation']
    resume=out/'optimizer.pt';begin=0;history=[];best=-1.;best_step=0;baseline=None;best_metrics=None
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        adapter.load_state_dict(state['adapter']);optimizer.load_state_dict(state['optimizer'])
        begin=state['step'];rng.bit_generator.state=__import__('json').loads(state['rng'])
        history=read_json(out/'history.json');best=state['best'];best_step=state['best_step'];baseline=state['baseline'];best_metrics=state['best_metrics']
    def evaluate():
        adapter.eval();before=[];after=[]
        with torch.no_grad():
            for row in val:
                pack,fpn=load_pack(out,row['name'],device)
                if pack['label_full'] is None:raise ValueError('Validation mask missing.')
                values={'input_boxes':pack['input_boxes'].to(device),'_candidate_indices':[pack['candidate']]}
                z,_=adapter.decode(base.sam,values,pack['rgb'].to(device),fpn,(protocol['size'],)*2,training=True)
                p=native_probability(z,pack['bounds'],pack['full_shape']);b=native_probability(pack['baseline_logits'],pack['bounds'],pack['full_shape'])
                roi=cv2.imread(row['roi'],0)>0;p[~roi]=0;b[~roi]=0;y=pack['label_full'].numpy()
                before.append(binary_metrics(b,y));after.append(binary_metrics(p,y))
        avg=lambda rows:{k:float(np.mean([r[k] for r in rows])) for k in ('iou','bf2')}
        return avg(before),avg(after)
    def save_candidate(step,score):
        state={'format':FORMAT,'state_dict':{k:v.detach().cpu() for k,v in adapter.state_dict().items()},
            'architecture':adapter.architecture,'base_signature':base.key,'trained_steps':step,
            'contains_external_backbone_weights':False,
            'validation':{'registered_for_inference':False,'scene_adaptation_validated':True,
                'baseline':baseline,'best':score,'scope':protocol['scope']},
            'protocol':{'scope':protocol['scope'],'supports_geometry_feedback':False,
                'input_mode':'native_object_crop','candidate_policy':'fixed_pretrained_model_quality_without_GT',
                'single_object_task':True,'source_rgb_signatures':sorted(r['image_sha256'] for r in protocol['rows']),
                'train_views':[r['name'] for r in train],'validation_views':[r['name'] for r in val],
                'test_views':[r['name'] for r in protocol['rows'] if r['split']=='test'],
                'test_used_for_selection':False,'geometry_training':'disabled'}}
        torch.save(state,out/'transparent3d_geotrans_crop_adapter.pt')
    if baseline is None:
        baseline,initial=evaluate();best=baseline['iou']+.25*baseline['bf2'];best_metrics=initial
        write_json(out/'baseline_validation.json',baseline)
    for step in range(begin,min(steps,begin+chunk)):
        row=train[int(rng.integers(len(train)))];pack,fpn=load_pack(out,row['name'],device)
        if pack['split']!='train' or pack['label'] is None:raise ValueError('Invalid supervision split.')
        if hashlib.sha256(Path(row['label']).read_bytes()).hexdigest()!=pack['label_sha256']:raise ValueError('Reviewed label changed.')
        adapter.train();values={'input_boxes':pack['input_boxes'].to(device),'_candidate_indices':[pack['candidate']]}
        rgb=pack['rgb'].to(device);y=pack['label'].to(device)
        z,cues=adapter.decode(base.sam,values,rgb,fpn,(protocol['size'],)*2,training=True)
        loss,terms=masked_losses(z,y,cues['boundary_logits_native'],cues['reflection_logits_native'],rgb,torch.ones_like(y))
        optimizer.zero_grad(set_to_none=True);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.,error_if_nonfinite=True);optimizer.step()
        item={'step':step+1,'view':row['name'],'loss':float(loss.detach()),'gradient_norm':float(norm)}
        if (step+1)%25==0 or step+1==steps:
            _,score=evaluate();item['validation']=score
            objective=score['iou']+.25*score['bf2']
            if objective>best:
                best=objective;best_metrics=score;best_step=step+1;save_candidate(best_step,score)
            write_json(out/'selection.json',{'step':step+1,'best_step':best_step,'baseline':baseline,'best':best_metrics,
                'test_used_for_selection':False,'scope':protocol['scope']})
        history.append(item)
        if (step+1)%10==0:print(f'TRAIN {step+1}/{steps} loss={item["loss"]:.5f} best_val={best_metrics}',flush=True)
        if (step+1)%25==0 or step+1==min(steps,begin+chunk):
            write_json(out/'history.json',history)
            torch.save({'adapter':adapter.state_dict(),'optimizer':optimizer.state_dict(),'step':step+1,
                'rng':__import__('json').dumps(rng.bit_generator.state),'best':best,'best_step':best_step,
                'baseline':baseline,'best_metrics':best_metrics},resume)
    return read_json(out/'selection.json')


def predict_crop_pack(base,adapter,pack,device):
    base.activate('segmenter')
    fpn=tuple(x.to(device) for x in pack['fpn'])
    values={'input_boxes':pack['input_boxes'].to(device),'_candidate_indices':[pack['candidate']]}
    with torch.inference_mode():
        z,_=adapter.decode(base.sam,values,pack['rgb'].to(device),fpn,(adapter.cue_size,)*2,training=False)
    return native_probability(z,pack['bounds'],pack['full_shape'])


def infer_native_crop_adapter(base,adapter,image,roi,instances,*,single_object=False):
    """Deploy at exactly the native-crop scale used for supervised selection."""
    proposals=[r for r in instances if 'box_xyxy' in r]
    if single_object and proposals:
        proposals=[max(proposals,key=lambda r:r.get('detector_score',0))]
    if not proposals:raise ValueError('No valid detector box for native-crop adapter.')
    p=np.zeros(roi.shape,np.float32);baseline=p.copy();details=[]
    for row in proposals:
        pack=encode_crop(base,image,row['box_xyxy'],adapter.cue_size)
        pack['full_shape']=list(roi.shape)
        p=np.maximum(p,predict_crop_pack(base,adapter,pack,base.device))
        baseline=np.maximum(baseline,native_probability(pack['baseline_logits'],pack['bounds'],roi.shape))
        details.append(dict(bounds=pack['bounds'],candidate=pack['candidate'],box=row['box_xyxy']))
    p[roi==0]=0;baseline[roi==0]=0
    return p,{'adapter_base_probability':baseline},dict(mode='native_object_crop',
        trained_raster=[adapter.cue_size]*2,output_raster=list(roi.shape),single_object_task=single_object,instances=details)
