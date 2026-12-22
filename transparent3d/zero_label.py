"""Zero-hand-label data, training and diagnostics. No model/asset downloads.

Synthetic normals are geometry GT. Subtraction/SDF masks remain pseudo-labels;
they never become human-reviewed labels or independent evaluation ground truth.
"""
from pathlib import Path
import hashlib
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from transparent3d.scene import read_json,write_json,write_image,intrinsics_matrix
from transparent3d.geometry import orbit_pose,validate_pose
from transparent3d.geometric_features import feature_maps,FEATURE_NAMES,local_rgb_gradient
from transparent3d.networks import Transparent3DMaskNet,mask_model_from_state


def boundary_target(mask,radius=1):
    return cv2.morphologyEx(np.uint8(mask>0),cv2.MORPH_GRADIENT,np.ones((2*radius+1,)*2,np.uint8)).astype(np.float32)


def pose_confidence(quality):
    if quality.get('loop_consistency_ok') is False:return 0.
    error=float(quality.get('reprojection_rms_px',0))
    if not np.isfinite(error):return 0.
    confidence=float(np.clip(1-max(0.,error-1)/3,0,1))
    if quality.get('low_background_overlap_warning'):confidence*=.3
    return confidence


def session_features(directory,record,records=None,pose_file=None,holdout_stride=5,geometric_schema='table_homography_v1'):
    root=Path(directory);records=records if records is not None else read_json(pose_file or root/'frames.json')
    intr=read_json(root/'intrinsics.json');K=intrinsics_matrix(intr)
    image=cv2.imread(str(root/'color'/f"{record['stem']}.png"))
    if image is None:raise ValueError('Thiếu RGB để tính đặc trưng hình học.')
    if geometric_schema=='rgb_only_v1':
        rgb,gradient=local_rgb_gradient(image);h,w=image.shape[:2]
        features=np.zeros((7,h,w),np.float32);features[:3]=rgb.transpose(2,0,1);features[3]=gradient
        zero=np.zeros((h,w),np.float32)
        return features,dict(gradient=gradient,homography_residual=zero,hole_flag=zero,signed_plane_diff=zero,confidence=zero)
    path=root/'depth_raw'/f"{record['stem']}.png"
    depth=cv2.imread(str(path),-1) if path.exists() else np.zeros(image.shape[:2],np.uint16)
    if depth is None or depth.shape!=image.shape[:2]:raise ValueError('Depth/RGB không khớp.')
    pose=validate_pose(record['T_cam_from_world']);origin=-pose[:3,:3].T@pose[:3,3]
    ranked=[]
    for index,other in enumerate(records):
        if other['stem']==record['stem'] or not other.get('pose_valid',False):continue
        held=other.get('geometry_holdout')
        if held is None:held=len(records)>=10 and other.get('sequence_index',index)%max(holdout_stride,1)==holdout_stride-1
        if holdout_stride and held:continue
        p=validate_pose(other['T_cam_from_world']);distance=np.linalg.norm(-p[:3,:3].T@p[:3,3]-origin)
        if .01<=distance<=.35:ranked.append((distance,other,p))
    neighbors=[]
    for _,other,p in sorted(ranked,key=lambda row:row[0])[:4]:
        color=cv2.imread(str(root/'color'/f"{other['stem']}.png"))
        if color is not None:
            quality=other.get('pose_quality',{})
            confidence=pose_confidence(quality)
            neighbors.append(dict(image=color,pose=p,pose_confidence=confidence))
            if geometric_schema=='rgbd_reprojection_v1':
                neighbor_path=root/'depth_raw'/f"{other['stem']}.png"
                nz=cv2.imread(str(neighbor_path),-1) if neighbor_path.is_file() else None
                neighbors[-1]['depth_m']=None if nz is None else nz.astype(np.float32)*float(intr.get('depth_scale',.001))
    if geometric_schema=='rgbd_reprojection_v1':
        from transparent3d.material_features import material_feature_maps
        features,maps=material_feature_maps(image,depth.astype(np.float32)*float(intr.get('depth_scale',.001)) if path.is_file() else None,
            K,pose,neighbors,intr.get('coeffs',[0.]*5),plane_available=intr.get('support_plane_available',True))
        confidence=pose_confidence(record.get('pose_quality',{}));features[4]*=confidence;maps['confidence']*=confidence
        return features,maps
    if geometric_schema!='table_homography_v1':raise ValueError('Không nhận dạng schema đặc trưng hình học của checkpoint.')
    features,maps=feature_maps(image,depth.astype(np.float32)*float(intr.get('depth_scale',.001)),K,pose,
                             neighbors,intr.get('coeffs',[0.]*5))
    confidence=pose_confidence(record.get('pose_quality',{}))
    features[4]*=confidence;maps['confidence']*=confidence
    if not intr.get('support_plane_available',True):
        features[[4,6]]=0
        maps['confidence'].fill(0)
    if not path.is_file():
        features[5:]=0
    return features,maps


def export_features(directory,output,pose_file=None):
    output=Path(output);records=read_json(pose_file or Path(directory)/'frames.json');rows={}
    for record in records:
        if not record.get('pose_valid',False):continue
        features,maps=session_features(directory,record,records)
        name=record['stem'];folder=output/name;folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'features.npz',features=features,**maps)
        for key in ('hole_flag','gradient','homography_residual','confidence'):
            write_image(folder/f'{key}.png',np.uint8(np.clip(maps[key],0,1)*255))
        signed=np.uint8(np.clip((maps['signed_plane_diff']+.3)/.6,0,1)*255)
        write_image(folder/'signed_plane_diff.png',cv2.applyColorMap(signed,cv2.COLORMAP_TURBO))
        rows[name]={'mean_confidence':float(maps['confidence'].mean())}
    report=dict(method='plane_homography_local_NCC_median',features=list(FEATURE_NAMES),views=rows,
                depth_anomaly_is_surface_geometry=False,source_images_modified=False)
    write_json(output/'report.json',report);return report


def save_sample(root,name,features,mask,normal=None,normal_valid=None,source='synthetic_geometry',mask_valid=None,**metadata):
    root=Path(root);(root/'samples').mkdir(parents=True,exist_ok=True)
    mask=np.float32(mask>0);normal=np.zeros((3,*mask.shape),np.float32) if normal is None else normal.astype(np.float32)
    valid=np.zeros_like(mask) if normal_valid is None else np.float32(normal_valid)
    np.savez_compressed(root/'samples'/f'{name}.npz',features=features.astype(np.float32),mask=mask,
                        boundary=boundary_target(mask),normal=normal,normal_valid=valid,
                        mask_valid=np.ones_like(mask) if mask_valid is None else np.float32(mask_valid))
    return dict(path=f'samples/{name}.npz',source=source,human_reviewed=False,**metadata)


def generate_dataset(output,scenes=8,views=8,size=96,seed=17):
    """Metric hollow geometry + approximate image formation, NOT optical GT."""
    import open3d as o3d
    from transparent3d.benchmark import lathe
    from transparent3d.synthetic import glass_appearance
    if scenes<2 or views<3 or not 32<=size<=512:raise ValueError('Cần ≥2 cảnh, ≥3 góc và ảnh 32–512 pixel.')
    root=Path(output)
    if (root/'dataset.json').exists():raise ValueError('Dataset đã tồn tại; chọn output mới.')
    root.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(seed)
    samples={};split={'train':[],'validation':[]};objects=[]
    K=np.array([[size*1.25,0,size/2],[0,size*1.25,size/2],[0,0,1.]])
    yy,xx=np.indices((size,size));rays=np.stack(((xx-size/2)/K[0,0],(yy-size/2)/K[1,1],np.ones((size,size))),-1)
    for scene_id in range(scenes):
        radius=float(rng.uniform(.027,.055));height=float(rng.uniform(.07,.15));wall=float(rng.uniform(.002,.006))
        kind=('cup','bowl','jar','bottle')[scene_id%4]
        top=radius*(.7 if kind=='jar' else .45 if kind=='bottle' else 1.25 if kind=='bowl' else 1)
        profile=[(0,0),(radius*.8,0),(radius,.012),(radius,height*.7),(top,height),
                 (max(wall,top-wall),height),(max(wall,radius-wall),height*.68),(radius*.7,wall),(0,wall)]
        mesh=lathe(profile,48);caster=o3d.t.geometry.RaycastingScene(nthreads=2)
        caster.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        scene_root=root/f'scenes/{scene_id:04d}';scene_root.mkdir(parents=True,exist_ok=True)
        o3d.io.write_triangle_mesh(str(scene_root/'reference.ply'),mesh)
        poses=[orbit_pose(a,.40,float(.15+.38*(i%3)/2),height*.45) for i,a in enumerate(np.linspace(0,2*np.pi,views,endpoint=False))]
        images=[];depths=[];masks=[];normals=[];records=[]
        phase=rng.uniform(0,2*np.pi,3);frequency=rng.uniform(25,100,3);color=rng.uniform(80,175,3)
        ior=float(rng.uniform(1.40,1.55))
        for i,pose in enumerate(poses):
            origin=-pose[:3,:3].T@pose[:3,3];directions=rays@pose[:3,:3]
            result=caster.cast_rays(o3d.core.Tensor(np.concatenate((np.broadcast_to(origin,directions.shape),directions),-1).astype(np.float32)),nthreads=2)
            hit=result['t_hit'].numpy();mask=np.isfinite(hit)
            floor=np.divide(-origin[2],directions[:,:,2],out=np.zeros((size,size)),where=directions[:,:,2]<-1e-5)
            world=origin+directions*floor[...,None]
            background=np.uint8(np.clip(color+35*np.sin(world[:,:,:1]*frequency+phase)+25*np.cos(world[:,:,1:2]*frequency),0,255))
            image=glass_appearance(background,mask,seed+scene_id*views+i)
            # Lightweight refraction varies with IOR; it is a domain-randomized
            # illustration, not a Fresnel/Snell path tracer.
            strength=.65+.35*(ior-1.4)/.15
            image=image.astype(float)*strength+background.astype(float)*(1-strength)
            image=np.uint8(np.clip(image*rng.uniform(.8,1.2)+rng.normal(0,1.5,image.shape),0,255))
            depth=floor.astype(np.float32);depth[mask&(rng.random(mask.shape)<.55)]=0
            depth+=np.where(depth>0,rng.normal(0,.001,depth.shape),0).astype(np.float32)
            normal=result['primitive_normals'].numpy()@pose[:3,:3].T
            normal[~mask]=0
            images.append(image);depths.append(depth);masks.append(mask);normals.append(normal.transpose(2,0,1))
            name=f'{i:04d}';records.append(dict(stem=name,pose_valid=True,pose_source='synthetic_ground_truth',T_cam_from_world=pose.tolist(),sequence_index=i))
            write_image(scene_root/'color'/f'{name}.png',image)
            write_image(scene_root/'depth_raw'/f'{name}.png',np.uint16(np.clip(depth*1000,0,65535)))
        for i,record in enumerate(records):
            neighbors=[dict(image=images[j],pose=poses[j]) for j in range(views) if j!=i]
            features,_=feature_maps(images[i],depths[i],K,poses[i],neighbors)
            name=f'{scene_id:04d}_{i:04d}';part='validation' if scene_id%4==0 else 'train'
            split[part].append(name)
            samples[name]=save_sample(root,name,features,masks[i],normals[i],masks[i],scene_id=scene_id,
                shape=kind,ior=ior,wall_thickness_m=wall)
        intr=dict(width=size,height=size,fx=float(K[0,0]),fy=float(K[1,1]),cx=float(K[0,2]),cy=float(K[1,2]),depth_scale=.001,coeffs=[0.]*5)
        write_json(scene_root/'frames.json',records);write_json(scene_root/'intrinsics.json',intr)
        write_json(scene_root/'workspace.json',dict(radius_m=.12,height_m=.2))
        objects.append(dict(scene=scene_id,shape=kind,reference=f'scenes/{scene_id:04d}/reference.ply'))
    report=dict(format='transparent3d-zero-label-data-v1',seed=seed,split=split,samples=samples,objects=objects,
        input_features=list(FEATURE_NAMES),normal_frame='OpenCV_camera',units='meters',
        physically_accurate_optical_simulation=False,manual_labels_used=False,
        note='Analytic geometry GT; approximate glass appearance. Validate independently on real scenes.')
    write_json(root/'dataset.json',report);return report


def multitask_loss(output,target):
    mask=target['mask'];prob=output['mask'].sigmoid();known=target.get('mask_valid',torch.ones_like(mask))
    dice=1-(2*(prob*mask*known).sum((1,2,3))+1)/((prob*known).sum((1,2,3))+(mask*known).sum((1,2,3))+1)
    foreground=(mask*known).sum().clamp_min(1)
    foreground_weight=((known.sum()-foreground)/foreground).clamp(1,8).detach()
    mask_loss=(F.binary_cross_entropy_with_logits(output['mask'],mask,reduction='none',pos_weight=foreground_weight)*known).sum()/known.sum().clamp_min(1)+dice.mean()
    boundary=target['boundary'];positive=(boundary*known).sum().clamp_min(1)
    weight=((known.sum()-positive)/positive).clamp(1,20).detach()
    boundary_loss=(F.binary_cross_entropy_with_logits(output['boundary'],boundary,pos_weight=weight,reduction='none')*known).sum()/known.sum().clamp_min(1)
    valid=target['normal_valid']*mask*known
    cosine=(1-(output['normal']*target['normal']).sum(1,keepdim=True).clamp(-1,1))
    normal_loss=(cosine*valid).sum()/valid.sum().clamp_min(1)
    return dict(total=mask_loss+.3*boundary_loss+.2*normal_loss,mask=mask_loss,boundary=boundary_loss,normal=normal_loss)


def augment_features(features,rng):
    x=features.copy();h,w=x.shape[1:]
    x[:3]=np.clip(x[:3]*rng.uniform(.8,1.2,(3,1,1))+rng.uniform(-.08,.08),0,1)
    if rng.random()<.4:
        yy,xx=np.indices((h,w));cx,cy=rng.uniform(0,w),rng.uniform(0,h)
        glare=np.exp(-((xx-cx)**2+(yy-cy)**2)/(2*rng.uniform(2,10)**2))*rng.uniform(.1,.5)
        x[:3]=np.clip(x[:3]+glare,0,1)
    if rng.random()<.3:
        kernel=np.zeros((5,5),np.float32);kernel[2]=.2
        for c in range(4):x[c]=cv2.filter2D(x[c],-1,kernel)
    for channels in ((4,),(5,6)):
        if rng.random()<.25:x[list(channels)]=0
    if rng.random()<.3:
        H=np.float32([[1,0,rng.normal(0,1)],[0,1,rng.normal(0,1)]])
        for c in (4,5,6):x[c]=cv2.warpAffine(x[c],H,(w,h))
    return x.astype(np.float32)


def train_multitask(dataset,output,epochs=10,batch_size=8,device_name='cpu',seed=17,init_checkpoint=None,image_size=None):
    from transparent3d.config import select_device
    root=Path(dataset);manifest=read_json(root/'dataset.json');split=manifest['split']
    if epochs<1 or batch_size<1 or not split['train'] or not split['validation']:raise ValueError('Cần train/validation và epochs/batch dương.')
    if set(split['train'])&set(split['validation']):raise ValueError('Train/validation bị trùng.')
    groups={part:{manifest['samples'][name].get('scene_id',name) for name in names} for part,names in split.items()}
    if groups['train']&groups['validation']:raise ValueError('Các góc của một cảnh không được chia qua train/validation.')
    if not Path(output).name.startswith('transparent3d_'):raise ValueError('Checkpoint mới cần tiền tố transparent3d_.')
    with np.load(root/manifest['samples'][split['train'][0]]['path'],allow_pickle=False) as first:
        size=int(image_size or min(512,first['features'].shape[-1]))
    if not 32<=size<=512:raise ValueError('image_size huấn luyện đa nhiệm cần 32–512.')
    device=select_device(device_name);rng=np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type=='cuda' else []):
        torch.manual_seed(seed);model=Transparent3DMaskNet(7,True).to(device)
    initialization=None
    if init_checkpoint:
        initial_state=torch.load(init_checkpoint,map_location='cpu',weights_only=True)
        if initial_state.get('preprocessing','native_features_v1')!='native_features_v1':
            raise ValueError('Checkpoint dùng tiền xử lý RGB theo pixel model; dùng scripts/refine_masknet.py để giữ đúng schema, không fine-tune trên features cũ.')
        model=mask_model_from_state(initial_state).to(device)
        if not model.multitask or model.input_channels!=7:
            raise ValueError('Fine-tuning cần checkpoint Transparent3DMaskNet đa nhiệm 7 kênh của dự án.')
        initialization=dict(checkpoint=str(init_checkpoint),sha256=hashlib.sha256(Path(init_checkpoint).read_bytes()).hexdigest())
    optimizer=torch.optim.Adam(model.parameters(),lr=.001);history=[];best=-1.;output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    def batch(names,augment=False):
        rows=[]
        for name in names:
            with np.load(root/manifest['samples'][name]['path'],allow_pickle=False) as sample:
                row={key:sample[key].copy() for key in ('features','mask','boundary','normal','normal_valid')}
                row['mask_valid']=sample['mask_valid'].copy() if 'mask_valid' in sample else np.ones_like(row['mask'])
                if row['features'].shape[0]!=7 or row['normal'].shape[0]!=3:
                    raise ValueError('Dataset đa nhiệm cần 7 kênh đặc trưng và normal camera 3 kênh.')
                for key in ('features','normal'):
                    row[key]=np.stack([cv2.resize(c,(size,size),interpolation=cv2.INTER_LINEAR) for c in row[key]])
                row['normal']/=np.maximum(np.linalg.norm(row['normal'],axis=0,keepdims=True),1e-8)
                for key in ('mask','normal_valid','mask_valid'):
                    row[key]=cv2.resize(row[key].astype(np.float32),(size,size),interpolation=cv2.INTER_NEAREST)
                row['boundary']=boundary_target(row['mask'])
                if any(not np.isfinite(array).all() for array in row.values()):
                    raise ValueError('Mẫu dataset chứa NaN/Inf.')
                rows.append(row)
        x=np.stack([augment_features(r['features'],rng) if augment else r['features'] for r in rows])
        target={key:torch.tensor(np.stack([r[key] if key=='normal' else r[key][None] for r in rows]),device=device) for key in ('mask','boundary','normal','normal_valid','mask_valid')}
        return torch.tensor(x,device=device),target
    for epoch in range(epochs):
        model.train();losses=[];names=rng.permutation(split['train'])
        for start in range(0,len(names),batch_size):
            x,target=batch(names[start:start+batch_size],True);loss=multitask_loss(model(x),target)['total']
            if not bool(torch.isfinite(loss)):raise ValueError('Loss đa nhiệm không hữu hạn.')
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();losses.append(float(loss.detach()))
        model.eval();scores=[]
        with torch.inference_mode():
            for name in split['validation']:
                x,target=batch([name]);pred=model(x)['mask'].sigmoid()>.5;truth=target['mask']>.5
                known=target['mask_valid']>.5
                scores.append(float((pred&truth&known).sum()/((pred|truth)&known).sum().clamp_min(1)))
        score=float(np.mean(scores));history.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),validation_iou=score))
        if score>best:
            best=score
            state=dict(format=model.format_name,state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                       image_size=size,input_features=list(FEATURE_NAMES),pretrained_weights_used=False,
                       trained_from_random_init=not bool(init_checkpoint),initialization=initialization,
                       data_origin='own_zero_label_dataset',validation_iou=score,
                       dataset_manifest_sha256=hashlib.sha256((root/'dataset.json').read_bytes()).hexdigest())
            pending=output.with_suffix('.pending.pt');torch.save(state,pending);pending.replace(output)
    report=dict(history=history,best_validation_iou=best,checkpoint=str(output),
        checkpoint_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        automatically_registered=False,real_glass_generalization_verified=False,manual_labels_used=False,
        initialization=initialization,training_samples=len(split['train']),validation_samples=len(split['validation']),
        image_size=size,
        partition_scope='explicit_scene_split_not_independent_real_glass_test')
    write_json(output.with_suffix('.json'),report);return report


def reference_mask(image,reference,roi,handheld=False):
    """SSIM + gradient subtraction with an explicit planar confidence mask."""
    confidence=np.ones(image.shape[:2],np.float32);H=np.eye(3);matches=0
    if handheld:
        orb=cv2.ORB_create(nfeatures=3000)
        outside=cv2.erode(np.uint8(roi==0)*255,np.ones((31,31),np.uint8))
        a,da=orb.detectAndCompute(cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY),None)
        b,db=orb.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),outside)
        if da is None or db is None:raise ValueError('Thiếu ORB nền cho căn chỉnh ảnh bàn trống.')
        pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da,db,k=2)
        pairs=[p[0] for p in pairs if len(p)==2 and p[0].distance<.7*p[1].distance]
        if len(pairs)<24:raise ValueError('Thiếu matching nền; không tạo nhãn giả chắc chắn.')
        source=np.float32([a[p.queryIdx].pt for p in pairs]);target=np.float32([b[p.trainIdx].pt for p in pairs])
        H,inliers=cv2.findHomography(source,target,cv2.RANSAC,2.)
        if H is None or inliers.sum()<20:raise ValueError('Homography nền không đáng tin.')
        xy = target[inliers.ravel()>0]
        if cv2.contourArea(cv2.convexHull(xy)) < .03*roi.size or not np.isfinite(H).all():
            raise ValueError('Insufficient spatial support for background homography')
        matches=int(inliers.sum());reference=cv2.warpPerspective(reference,H,(image.shape[1],image.shape[0]))
        confidence=cv2.warpPerspective(np.ones(image.shape[:2],np.float32),H,(image.shape[1],image.shape[0]))
    a=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    b=cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    box=lambda v:cv2.GaussianBlur(v,(7,7),1.5)
    ma,mb=box(a),box(b);va=np.maximum(box(a*a)-ma*ma,0);vb=np.maximum(box(b*b)-mb*mb,0)
    cov=box(a*b)-ma*mb
    ssim=((2*ma*mb+.01**2)*(2*cov+.03**2))/((ma*ma+mb*mb+.01**2)*(va+vb+.03**2))
    _,ga=local_rgb_gradient(image);_,gb=local_rgb_gradient(reference)
    residual=np.maximum((1-np.clip(ssim,-1,1))/2,np.abs(ga-gb))
    if handheld:
        # Vertical-background parallax/poor alignment cannot be trusted as labels.
        outside=roi==0;bad=(residual>.2)&outside
        confidence[cv2.dilate(np.uint8(bad),np.ones((15,15),np.uint8))>0]=0
        confidence*=np.clip(float(inliers.mean()),0,1)
    mask=np.uint8((residual>.12)&(roi>0)&(confidence>.5))*255
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    mask[(roi==0)|(confidence<=.5)]=0
    return mask,confidence,dict(method='ORB_planar_SSIM_gradient' if handheld else 'fixed_SSIM_gradient',
        matches=matches,homography=H.tolist(),planar_background_only=handheld,independent_ground_truth=False)


def live_mask_provider(directory,config,intrinsics,checkpoint=None,device='cpu'):
    from transparent3d.segmentation import resolve_mask_checkpoint,LearnedSegmenter
    from transparent3d.geometry import workspace_roi
    checkpoint=resolve_mask_checkpoint(directory,checkpoint,config['segmentation'])
    if not checkpoint:return None
    predictor=LearnedSegmenter(checkpoint,device);K=intrinsics_matrix(intrinsics);neighbors=[]
    def predict(image,depth,pose):
        # Live cues use a bounded image size. Full-resolution feature export and
        # offline inference run in workers; do not warp four HD frames per tick.
        h,w=image.shape[:2];limit=max(64,int(config.get('pose_refinement',{}).get('masknet_live_max_size',320)))
        scale=min(1.,limit/max(h,w));size=(max(1,round(w*scale)),max(1,round(h*scale)))
        small=cv2.resize(image,size,interpolation=cv2.INTER_AREA)
        z=cv2.resize(depth,size,interpolation=cv2.INTER_NEAREST)
        localK=K.copy();sx,sy=size[0]/w,size[1]/h
        localK[0]*=sx;localK[1]*=sy;localK[0,2]+=.5*sx-.5;localK[1,2]+=.5*sy-.5
        volume=config['workspace'];roi=workspace_roi(small.shape[:2],pose,localK,volume['radius_m']*1.2,volume['height_m']*1.1)
        geometric=None
        if predictor.model.input_channels==7:
            if predictor.geometric_schema=='rgb_only_v1':geometric=np.zeros((7,*small.shape[:2]),np.float32)
            elif predictor.geometric_schema=='rgbd_reprojection_v1':
                from transparent3d.material_features import material_feature_maps
                geometric,_=material_feature_maps(small,z.astype(np.float32)*intrinsics['depth_scale'],localK,pose,neighbors,intrinsics.get('coeffs'))
            else:geometric,_=feature_maps(small,z.astype(np.float32)*intrinsics['depth_scale'],localK,pose,neighbors,intrinsics.get('coeffs'))
        mask,_=predictor.segment(small,roi,geometric=geometric)
        if not neighbors or np.linalg.norm(pose[:3,3]-neighbors[-1]['pose'][:3,3])>.01:
            neighbors.append(dict(image=small.copy(),pose=pose.copy(),depth_m=z.astype(np.float32)*intrinsics['depth_scale'],pose_confidence=.5));neighbors[:]=neighbors[-4:]
        return cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST)
    return predict


def import_blender_dataset(render,output):
    render=Path(render);output=Path(output);source=read_json(render/'blender_manifest.json')
    if (output/'dataset.json').exists():raise ValueError('Dataset đích đã tồn tại.')
    manifest=dict(format='transparent3d-zero-label-data-v1',samples={},split={'train':[],'validation':[]},
        manual_labels_used=False,render_source='own_Blender_Cycles',normal_frame='OpenCV_camera')
    for item in source['scenes']:
        folder=render/item['path'];records=read_json(folder/'frames.json');K=intrinsics_matrix(read_json(folder/'intrinsics.json'))
        images={r['stem']:cv2.imread(str(folder/'color'/f"{r['stem']}.png")) for r in records}
        for record in records:
            stem=record['stem'];image=images[stem]
            if image is None:raise ValueError('Thiếu RGB render Blender.')
            pose=validate_pose(record['T_cam_from_world'])
            with np.load(folder/'targets'/f'{stem}.npz',allow_pickle=False) as targets:
                neighbors=[dict(image=images[r['stem']],pose=np.asarray(r['T_cam_from_world'])) for r in records if r['stem']!=stem]
                features,_=feature_maps(image,targets['depth_measured_m'],K,pose,neighbors)
                name=f"{item['scene_id']:04d}_{stem}";part='validation' if item['scene_id']%5==0 else 'train'
                manifest['samples'][name]=save_sample(output,name,features,targets['mask'],targets['normal'],targets['normal_valid'],
                    scene_id=item['scene_id'],source='own_Blender_Cycles_geometry',ior=item['ior'],shape=item['shape'])
                manifest['split'][part].append(name)
    if not manifest['split']['train'] or not manifest['split']['validation']:raise ValueError('Render cần ít nhất hai cảnh cho train/validation.')
    write_json(output/'dataset.json',manifest)
    return dict(output=str(output),samples=len(manifest['samples']),manual_labels_used=False)
