"""Explicit real-scene ablations. Reviewed masks are evaluation-only at inference.

D455: scene adaptation on blocked camera views. TORM: unlabelled zero-shot
transfer, retaining all original object proposals (never bottle-only top-1).
"""
from pathlib import Path
import hashlib
import cv2
import numpy as np
import torch
from transparent3d.scene import read_json,write_json,write_image,Scene,View
from transparent3d.foundation_segmentation import FoundationSegmenter,file_digest
from transparent3d.geotrans_adapter import load_adapter
from transparent3d.geotrans_crop import encode_crop,native_probability,predict_crop_pack,feature_directory
from transparent3d.geotrans_training import binary_metrics
from transparent3d.config import ROOT,load_config

D455=ROOT/'outputs/experiments/geotrans_d455_50view_demo_20261223'
TORM=ROOT/'outputs/experiments/torm_foundation_reconstruction_20261223'
VARIANTS=('baseline','crop','improved')


def _models(out,config,device):
    base=FoundationSegmenter(config['segmentation']['foundation'],device);base.load()
    base.sam.requires_grad_(False);base.detector.requires_grad_(False)
    checkpoint=Path(out)/'adaptation/transparent3d_geotrans_crop_adapter.pt'
    adapter,info=load_adapter(checkpoint,base.key,device,allow_unvalidated=True)
    if info['protocol'].get('input_mode')!='native_object_crop':raise ValueError('Expected crop adapter.')
    return base,adapter,info


def _save_predictions(target,name,probabilities,metadata):
    for variant,p in probabilities.items():
        write_image(target/variant/(name+'.png'),np.uint8(p>.5)*255)
    (target/'probabilities').mkdir(parents=True,exist_ok=True)
    np.savez_compressed(target/'probabilities'/(name+'.npz'),**{k:np.float16(v) for k,v in probabilities.items()})
    write_json(target/'metadata'/(name+'.json'),dict(metadata,human_reviewed=False,source='automatic_prediction',
        mask_file_sha256={v:file_digest(target/v/(name+'.png')) for v in VARIANTS}))


def infer_d455(out,config,device='cuda',start=0,stop=None):
    out=Path(out);protocol=read_json(out/'adaptation/protocol.json');target=out/'d455/segmentation'
    base,adapter,info=_models(out,config,device)
    for i,row in enumerate(protocol['rows']):
        if i<start or (stop is not None and i>=stop):continue
        name=row['name'];meta=target/'metadata'/(name+'.json')
        if meta.exists():
            if read_json(meta)['adapter_sha256']!=info['sha256']:raise ValueError('Keep prior predictions; use fresh output for new checkpoint.')
            continue
        image=cv2.imread(row['image'])
        if file_digest(row['image'])!=row['image_sha256']:raise ValueError('Source RGB changed.')
        cache=feature_directory(out/'adaptation')/(name+'.pt')
        if row['split']=='test' and cache.exists():raise ValueError('Test features must not have entered training cache.')
        pack=torch.load(cache,map_location='cpu',weights_only=True) if cache.exists() else encode_crop(base,image,row['box'],adapter.cue_size)
        pack['full_shape']=list(image.shape[:2])
        p=predict_crop_pack(base,adapter,pack,device)
        b=native_probability(pack['baseline_logits'],pack['bounds'],image.shape[:2])
        old=cv2.imread(str(D455/'session/predictions'/(name+'.png')),0)
        if old is None:
            old=cv2.imread(str(D455/'segmentation/masks'/(name+'.png')),0)
        if old is None:raise ValueError('Missing original baseline mask '+name)
        roi=cv2.imread(row['roi'],0)>0;p[~roi]=0;b[~roi]=0
        _save_predictions(target,name,{'baseline':np.float32(old>0),'crop':b,'improved':p},
            dict(adapter_sha256=info['sha256'],image_sha256=row['image_sha256'],split=row['split'],
                box=row['box'],bounds=pack['bounds'],candidate=pack['candidate'],
                prompt_uses_reference=False,test_used_for_selection=False,scope=protocol['scope']))
        print('D455',i,name,row['split'],flush=True)
    if all((target/'metadata'/(r['name']+'.json')).exists() for r in protocol['rows']):
        # Checkpoint and every prediction were locked before test masks are read.
        rows=[]
        for row in protocol['rows']:
            y=cv2.imread(row['label'],0)>0;name=row['name']
            scores={v:binary_metrics(cv2.imread(str(target/v/(name+'.png')),0)/255.,y) for v in VARIANTS}
            rows.append(dict(name=name,split=row['split'],metrics=scores))
        summary={split:{v:{m:float(np.mean([r['metrics'][v][m] for r in rows if split=='all' or r['split']==split]))
            for m in ('iou','bf2')} for v in VARIANTS} for split in ('train','validation','test','all')}
        write_json(target/'evaluation.json',dict(summary=summary,per_view=rows,scope=protocol['scope'],
            test_used_for_selection=False,previously_inspected_development_scene=True,
            note='Same bottle; held camera blocks, not an unseen object or blind benchmark.',adapter=info))
        print(summary,flush=True)


def infer_torm(out,config,device='cuda',start=0,stop=None):
    out=Path(out);target=out/'torm/segmentation';source=ROOT/read_json(TORM/'protocol.json')['source']
    index=read_json(TORM/'segmentation/predictions.json');base,adapter,info=_models(out,config,device)
    stop=49 if stop is None else min(49,stop)
    for i in range(start,stop):
        name=f'exp_{i}';meta=target/'metadata'/(name+'.json')
        if meta.exists():
            if read_json(meta)['adapter_sha256']!=info['sha256']:raise ValueError('Checkpoint changed.')
            continue
        image=cv2.imread(str(source/(name+'.jpg')));proposals=index[name]['instances']
        p=np.zeros(image.shape[:2],np.float32);b=p.copy();instances=[]
        for instance in proposals:
            if 'box_xyxy' not in instance:continue
            pack=encode_crop(base,image,instance['box_xyxy'],adapter.cue_size);pack['full_shape']=list(image.shape[:2])
            learned=predict_crop_pack(base,adapter,pack,device)
            pretrained=native_probability(pack['baseline_logits'],pack['bounds'],image.shape[:2])
            p=np.maximum(p,learned);b=np.maximum(b,pretrained)
            instances.append(dict(box=instance['box_xyxy'],label=instance['label'],candidate=pack['candidate'],bounds=pack['bounds']))
            del pack
        if not instances:raise ValueError('No TORM object proposals.')
        old=cv2.imread(str(TORM/'segmentation'/(name+'.png')),0)
        _save_predictions(target,name,{'baseline':np.float32(old>0),'crop':b,'improved':p},
            dict(adapter_sha256=info['sha256'],image_sha256=file_digest(source/(name+'.jpg')),
                instances=instances,scope='unlabelled_zero_shot_transfer_from_D455_bottle',
                reference_available=False,quality_verified=False,camera_verified=False))
        print('TORM',i,len(instances),flush=True)
    if all((target/'metadata'/f'exp_{i}.json').exists() for i in range(49)):
        rows=[]
        for i in range(49):
            name=f'exp_{i}';a=cv2.imread(str(target/'baseline'/(name+'.png')),0)>0
            b=cv2.imread(str(target/'improved'/(name+'.png')),0)>0
            rows.append(dict(name=name,prediction_agreement_iou_not_accuracy=float((a&b).sum()/max(1,(a|b).sum())),
                changed_pixels=int((a!=b).sum()),changed_fraction_of_union=float((a!=b).sum()/max(1,(a|b).sum())),
                detected_proposals=len(read_json(target/'metadata'/(name+'.json'))['instances'])))
        write_json(target/'evaluation.json',dict(views=49,reference_available=False,quality_verified=False,
            scope='unlabelled_zero_shot_transfer_from_D455_bottle',adapter=info,
            per_view=rows,mean_changed_fraction_of_union=float(np.mean([r['changed_fraction_of_union'] for r in rows])),
            note='No mask GT or CAD; overlap against predictions is consistency only.'))


def comparison_scene(out,scene_name,variant):
    out=Path(out);masks=out/scene_name/'segmentation'/variant
    if scene_name=='d455':
        from transparent3d.scene import load_scene
        config=load_config(ROOT/'configs/geotrans.yaml');config['ignore_manual_labels']=True;config['allow_estimated_poses']=True
        config['auto_qc']={'enabled':False}
        scene=load_scene(D455/'session',config,masks_dir=masks,
            pose_file=D455/'reconstruction/pose_refinement/refined_frames.json')
        protocol=read_json(out/'adaptation/protocol.json');held={r['name'] for r in protocol['rows'] if r['split']=='test'}
        for view in scene.views:view.geometry_holdout=view.name in held
        return scene
    camera=read_json(TORM/'camera_estimate.json');source=ROOT/read_json(TORM/'protocol.json')['source'];views=[]
    for row in camera['records']:
        name=row['stem'];image=cv2.imread(str(source/(name+'.jpg')));mask=cv2.imread(str(masks/(name+'.png')),0)
        if image is None or mask is None:raise ValueError('Incomplete TORM predictions '+name)
        meta=read_json(out/'torm/segmentation/metadata'/(name+'.json'))
        if file_digest(masks/(name+'.png'))!=meta['mask_file_sha256'][variant]:raise ValueError('Prediction changed.')
        views.append(View(name,image,mask,np.asarray(row['T_cam_from_world']),meta,
            pose_source=row['pose_source'],sequence_index=row['sequence_index'],geometry_holdout=row['geometry_holdout']))
    return Scene(np.asarray(camera['K']),views,.24,.30)
