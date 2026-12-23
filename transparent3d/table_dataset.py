"""Empty-table session subtraction and disjoint capture datasets. No model is loaded."""
import argparse
import hashlib
import shutil
from pathlib import Path
import cv2
import numpy as np
from transparent3d.scene import read_json,write_json,write_image,intrinsics_matrix


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def box_mask(shape,box):
    h,w=shape
    if box is None:return np.full(shape,255,np.uint8)
    x,y,bw,bh=map(int,box)
    if min(x,y)<0 or min(bw,bh)<1 or x+bw>w or y+bh>h:raise ValueError('Box outside image')
    mask=np.zeros(shape,np.uint8);mask[y:y+bh,x:x+bw]=255
    return mask


def table_light_candidates(image,reference,roi):
    """Smooth multiplicative illumination with preserved chroma AND structure.

    Uniform white material replacing textured table fails structure agreement.
    Saturation/textureless ambiguity is deliberately not called table light.
    """
    a=image.astype('f')/255;b=reference.astype('f')/255
    gray=lambda x:cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
    blur=lambda x:cv2.GaussianBlur(x,(0,0),4.)
    x,y=gray(a),gray(b);mx,my=blur(x),blur(y)
    vx=np.maximum(blur(x*x)-mx*mx,0);vy=np.maximum(blur(y*y)-my*my,0)
    corr=(blur(x*y)-mx*my)/np.sqrt(np.maximum(vx*vy,1e-8))
    gain=mx/np.maximum(my,.03)
    chroma=lambda z:z/np.maximum(z.sum(-1,keepdims=True),.08)
    color=np.linalg.norm(chroma(a)-chroma(b),axis=-1)
    grad=lambda z:cv2.magnitude(cv2.Sobel(z,cv2.CV_32F,1,0)/8,cv2.Sobel(z,cv2.CV_32F,0,1)/8)
    structure=np.abs(grad(x)-gain*grad(y))
    # NCC permits the subpixel registration error already bounded by session QC.
    return ((roi>0)&((gain<.95)|(gain>1.05))&(corr>.90)&(vy>.0005)&(color<.045)&
            (structure<.015+.1*grad(y))&(grad(gain)<.025))


def evidence(image,reference,roi,table,handheld=True,suppress_table_light=False,return_maps=False):
    """Inputs are pinhole rasters. Fit H only from unoccupied tabletop."""
    if image.shape!=reference.shape or roi.shape!=image.shape[:2]:raise ValueError('Image coordinates differ')
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    refgray=cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY)
    outside=(roi==0)&(table>0)
    exclusion=cv2.dilate(np.uint8(roi>0),np.ones((21,21),np.uint8))>0
    target=np.uint8((table>0)&~exclusion)*255
    orb=cv2.ORB_create(nfeatures=3500)
    H=np.eye(3);ratio=1.;rms=0.;inlier_count=0
    spatial=np.ones(roi.shape,np.uint8)
    if handheld:
        kp,a=orb.detectAndCompute(refgray,table)
        kq,b=orb.detectAndCompute(gray,target)
        if a is None or b is None:raise ValueError('No tabletop ORB descriptors')
        pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a,b,k=2)
        good=[p[0] for p in pairs if len(p)==2 and p[0].distance<.7*p[1].distance]
        reverse={m.queryIdx:m.trainIdx for m in cv2.BFMatcher(cv2.NORM_HAMMING).match(b,a)}
        good=[m for m in good if reverse.get(m.trainIdx)==m.queryIdx]
        if len(good)<24:raise ValueError('Fewer than 24 mutual tabletop matches')
        source=np.float32([kp[m.queryIdx].pt for m in good])
        dest=np.float32([kq[m.trainIdx].pt for m in good])
        H,keep=cv2.findHomography(source,dest,cv2.RANSAC,2.,maxIters=20000,confidence=.999)
        if H is None or not np.isfinite(H).all():raise ValueError('Invalid homography')
        keep=keep.ravel()>0;inlier_count=int(keep.sum());ratio=float(keep.mean())
        if inlier_count<30:raise ValueError('Insufficient homography inliers')
        predicted=cv2.perspectiveTransform(source[None],H)[0]
        rms=float(np.sqrt(np.mean(np.sum((predicted[keep]-dest[keep])**2,axis=1))))
        if rms>1.5:raise ValueError('Registration RMS exceeds 1.5 pixels')
        hull=cv2.convexHull(dest[keep])
        if cv2.contourArea(hull)<.04*roi.size:raise ValueError('Insufficient spatial support')
        spatial=np.zeros(roi.shape,np.uint8);cv2.fillConvexPoly(spatial,np.int32(hull),1)
    reference=cv2.warpPerspective(reference,H,roi.shape[::-1],flags=cv2.INTER_LINEAR)
    known=cv2.warpPerspective(np.ones(roi.shape,np.uint8),H,roi.shape[::-1],flags=cv2.INTER_NEAREST)
    known=cv2.erode(known,np.ones((9,9),np.uint8))>0
    known &= spatial>0
    valid=known&outside
    if valid.sum()<200:raise ValueError('Too little registered background')
    a=gray.astype('f')/255
    b=cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY).astype('f')/255
    shift=float(np.median((a-b)[valid]))
    if abs(shift)>.12:raise ValueError('Exposure drift exceeds 0.12; lock both passes')
    b=np.clip(b+shift,0,1)
    box=lambda x:cv2.GaussianBlur(x,(7,7),1.5)
    ma,mb=box(a),box(b)
    va=np.maximum(box(a*a)-ma*ma,0);vb=np.maximum(box(b*b)-mb*mb,0)
    cov=box(a*b)-ma*mb
    ssim=((2*ma*mb+.01**2)*(2*cov+.03**2))/((ma*ma+mb*mb+.01**2)*(va+vb+.03**2))
    grad=lambda x:cv2.magnitude(cv2.Sobel(x,cv2.CV_32F,1,0)/8,cv2.Sobel(x,cv2.CV_32F,0,1)/8)
    residual=np.maximum.reduce(((1-np.clip(ssim,-1,1))/2,np.abs(grad(a)-grad(b))*4,np.abs(a-b)))
    background=float(np.median(residual[valid]))
    background90=float(np.quantile(residual[valid],.9))
    if background>.10 or background90>.25:raise ValueError('Table parallax or poor photometric registration')
    blur=float(cv2.Laplacian(gray,cv2.CV_32F)[outside].var()) if outside.any() else 0.
    if blur<20:raise ValueError('Blur or texture insufficient')
    # Repeated patterns create many descriptor outliers. Dense photometric
    # verification above and spatially distributed inliers establish confidence.
    confidence=known.astype('f')*(min(1.,inlier_count/30) if handheld else 1.)*np.exp(-rms/3)*np.clip(1-background/.2,0,1)
    mask=np.uint8((residual>.12)&(roi>0)&(confidence>.5))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    light=table_light_candidates(image,reference,roi) if suppress_table_light else np.zeros(roi.shape,bool)
    mask[light]=0
    confidence[light]=np.minimum(confidence[light],.5) # unknown, never confident negatives
    mask[(roi==0)|~known]=0
    # Unchanged pixels inside the workspace may be see-through interiors.
    # Do not automatically teach them as negative glass examples.
    confidence[(roi>0)&(mask==0)]=0
    coverage=float(known[roi>0].mean()) if (roi>0).any() else 0.
    if coverage<.8:raise ValueError('Less than 80% workspace registration coverage')
    if mask.sum()<20:raise ValueError('No reliable changed object')
    if confidence[mask>0].mean()<.6:raise ValueError('Foreground confidence too low')
    confident=float((confidence>.6).mean())
    if mask.sum()>.9*np.count_nonzero(roi):raise ValueError('Change occupies almost all workspace')
    info=dict(registration_coverage=coverage,blur_variance=blur,registration_rms_px=rms,
              background_residual_median=background,background_residual_p90=background90,
              inliers=inlier_count,inlier_ratio=ratio,exposure_shift=shift,H_reference_to_object=H.tolist(),
              method='table_ORB_RANSAC_SSIM_gradient',independent_ground_truth=False,
              confident_pixel_fraction=confident,qc_accepted=True,unobserved_glass_interiors='ignored',planar_table_assumption=True)
    info.update(table_light_suppression=suppress_table_light,table_light_unknown_pixels=int(light.sum()))
    if return_maps:return mask*255,confidence,info,dict(registration_valid=known,shadow_caustic_suspect=light)
    return mask*255,confidence,info


def rectify(image,roi,table,intr):
    K=intrinsics_matrix(intr);D=np.asarray(intr.get('coeffs',[0.]*5))
    if not np.any(D):return image,roi,table
    return (cv2.undistort(image,K,D),cv2.undistort(roi,K,D),cv2.undistort(table,K,D))


def raw_maps(mask,confidence,intr):
    K=intrinsics_matrix(intr);D=np.asarray(intr.get('coeffs',[0.]*5))
    if not np.any(D):return mask,confidence
    yy,xx=np.indices(mask.shape,dtype='f')
    uv=cv2.undistortPoints(np.stack((xx,yy),-1).reshape(-1,1,2),K,D,P=K).reshape(*mask.shape,2)
    return (cv2.remap(mask,uv[:,:,0],uv[:,:,1],cv2.INTER_NEAREST),
            cv2.remap(confidence,uv[:,:,0],uv[:,:,1],cv2.INTER_LINEAR))


def session(source,reference,out,object_id,partition,table_box,box=None,fixed=False,max_references=12,suppress_table_light=False):
    source,reference,out=map(Path,(source,reference,out))
    if source.resolve()==out.resolve() or source.resolve() in out.resolve().parents:
        raise ValueError('Use a separate output, outside the scan')
    if not object_id.strip():raise ValueError('Declare a physical object ID')
    if partition not in ('train','val','blind') or max_references<1:
        raise ValueError('Declare a valid partition and reference count')
    intr=read_json(source/'intrinsics.json');other=read_json(reference/'intrinsics.json')
    if not np.allclose(intrinsics_matrix(intr),intrinsics_matrix(other)) or not np.allclose(intr.get('coeffs',[0.]*5),other.get('coeffs',[0.]*5)):
        raise ValueError('Empty and object passes need identical intrinsics')
    refs=read_json(reference/'frames.json');records=read_json(source/'frames.json')
    if not refs or not records:raise ValueError('Empty session')
    meta=source/'capture_manifest.json'
    if meta.exists() and read_json(meta).get('object_id')!=object_id:
        raise ValueError('Capture object ID does not match export')
    refmeta=reference/'capture_manifest.json'
    if refmeta.exists() and read_json(refmeta).get('phase')!='empty':
        raise ValueError('Reference must be an empty-table pass')
    for key in ('color_exposure_sdk_value','white_balance_kelvin','color_gain_sdk_value'):
        a=intr.get('capture_controls',{}).get(key);b=other.get('capture_controls',{}).get(key)
        if a is not None and b is not None and not np.isclose(a,b,rtol=.01,atol=.01):
            raise ValueError('Recorded camera controls differ across passes')
    # No comparison of camera poses from independently initialized scans.
    indices=np.linspace(0,len(refs)-1,min(len(refs),max_references)).astype(int)
    refs=[refs[i] for i in indices]
    out.mkdir(parents=True,exist_ok=False)
    accepted={};failures={};labels={};predictions={};donors={}
    if (source/'workspace.json').is_file():write_json(out/'workspace.json',read_json(source/'workspace.json'))
    for ref in refs:
        p=reference/'color'/(ref['stem']+'.png')
        im=cv2.imread(str(p))
        if im is None:raise ValueError('Unreadable empty image')
        donors[ref['stem']]=(p,im)
    for row in records:
        name=row['stem']
        if Path(name).name!=name or name in ('.','..'):raise ValueError('Unsafe frame name')
        path=source/'color'/(name+'.png');image=cv2.imread(str(path))
        if image is None:raise ValueError('Missing RGB')
        roi=cv2.imread(str(source/'roi'/(name+'.png')),0) if box is None else box_mask(image.shape[:2],box)
        if roi is None or roi.shape!=image.shape[:2]:raise ValueError('Supply --box or saved ROI')
        write_image(out/'roi'/(name+'.png'),roi)
        table=box_mask(roi.shape,table_box);small,region,plane=rectify(image,roi,table,intr)
        best=None;errors=[]
        for stem,(rp,ref) in donors.items():
            if ref.shape!=image.shape:raise ValueError('Reference size differs')
            rect,_,_=rectify(ref,roi,table,intr)
            try:
                mask,conf,info,maps=evidence(small,rect,region,plane,not fixed,suppress_table_light,return_maps=True)
                score=info['background_residual_p90']+info['registration_rms_px']*.02
                if best is None or score<best[0]:best=(score,mask,conf,info,rp,maps)
            except ValueError as exc:errors.append(str(exc))
        if best is None:
            failures[name]=sorted(set(errors));continue
        _,mask,conf,info,rp,maps=best
        maps['confidence_known']=conf>=.6
        mask,conf=raw_maps(mask,conf,intr);mask[roi==0]=0
        info.update(reference=str(rp.resolve()),reference_sha256=digest(rp),coordinate_raster='original_RGB',
                    homography_coordinates='rectified_pinhole',mask_complete_silhouette_verified=False)
        for folder in ('color','depth_raw'):
            original=source/folder/(name+'.png')
            if original.is_file():
                (out/folder).mkdir(exist_ok=True)
                shutil.copy2(original,out/folder/original.name)
        write_image(out/'masks'/(name+'.png'),mask)
        maps={key:raw_maps(np.uint8(value),conf,intr)[0]>0 for key,value in maps.items()}
        conf[~maps.pop('confidence_known')|~maps['registration_valid']|maps['shadow_caustic_suspect']]=0
        known=(conf>=.6)&maps['registration_valid']&~maps['shadow_caustic_suspect']
        maps.update(foreground=known&(mask>0),background=known&(mask==0),unknown=~known)
        np.savez_compressed(out/(name+'_confidence.npz'),confidence=conf,**maps)
        for key,value in maps.items():write_image(out/key/(name+'.png'),np.uint8(value)*255)
        write_image(out/'confidence'/(name+'.png'),np.uint8(np.clip(conf,0,1)*255))
        overlay=image.copy();colored=cv2.applyColorMap(np.uint8(np.clip(conf,0,1)*255),cv2.COLORMAP_VIRIDIS)
        overlay=cv2.addWeighted(overlay,.6,colored,.4,0)
        cv2.drawContours(overlay,cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0],-1,(0,0,255),1)
        write_image(out/'overlays'/(name+'.jpg'),overlay)
        info.update(image=str(path.resolve()),image_sha256=digest(path),mask='masks/'+name+'.png',
                    confidence=name+'_confidence.npz',mask_sha256=digest(out/'masks'/(name+'.png')),
                    confidence_sha256=digest(out/(name+'_confidence.npz')))
        accepted[name]=info
        labels[name]=dict(source='empty_table_pseudo',human_reviewed=False,path=info['mask'],independent_ground_truth=False)
        predictions[name]=dict(source='automatic_prediction',path=info['mask'],overlay_path='overlays/'+name+'.jpg',
                context_sha256='empty-table-'+digest(path),image_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),needs_review_reasons=['Pseudo-label, not independent GT'])
        print(name,'accepted',flush=True)
    write_json(out/'labels.json',labels);write_json(out/'predictions.json',predictions)
    # Copy only metadata. Original images and raw depth remain in the source session.
    write_json(out/'source_frames.json',records)
    selected=[r for r in records if r['stem'] in accepted]
    write_json(out/'frames.json',selected);write_json(out/'intrinsics.json',intr)
    write_json(out/'session.json',dict(format='transparent3d-table-labels-v1',object_id=object_id,partition=partition,
        source=str(source.resolve()),empty=str(reference.resolve()),source_frames_sha256=digest(source/'frames.json'),
        independent_ground_truth=False,verified='registration_QC_only',studio_geometry_ready=len(selected)>=3 and all(r.get('pose_valid') for r in selected),accepted=accepted,failed=failures))
    return dict(accepted=len(accepted),failed=len(failures),output=str(out))


def export(sessions,out):
    groups={k:[] for k in ('train','val','blind')};seen={};samples={};images=set()
    for path in map(Path,sessions):
        data=read_json(path/'session.json');role=data['partition'];obj=data['object_id']
        if role not in groups:raise ValueError('Unknown partition')
        if obj in seen and seen[obj]!=role:raise ValueError('Same physical object in multiple partitions')
        seen[obj]=role
        if digest(Path(data['source'])/'frames.json')!=data['source_frames_sha256']:raise ValueError('Session changed')
        for stem,entry in data['accepted'].items():
            if entry['image_sha256'] in images:raise ValueError('Duplicate image across sessions')
            images.add(entry['image_sha256'])
            key=hashlib.sha256((str(path.resolve())+stem).encode()).hexdigest()[:20]
            row=dict(entry,object_id=obj,label_source='empty_table_pseudo',independent_ground_truth=False,
                     frame_stem=stem,source_session=str(Path(data['source']).resolve()))
            for name in ('mask','confidence'):row[name]=str((path/row[name]).resolve())
            for name in ('image','mask','confidence'):
                if digest(row[name])!=row[name+'_sha256']:raise ValueError('Artifact changed')
            samples[key]=row;groups[role].append(key)
    if not all(groups[k] for k in groups):raise ValueError('Declare nonempty train, val and blind captures')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    write_json(out/'dataset.json',dict(format='transparent3d-real-captures-v1',split=groups,samples=samples,
        object_roles=seen,independent_ground_truth=False,blind_scope='unseen object pseudo-label agreement only'))
    return dict(samples=len(samples),objects=len(seen))


def load_samples(dataset,role):
    if role not in ('train','val'):raise ValueError('Blind targets must not enter training or selection')
    data=read_json(dataset)
    validate_capture(data)
    if data['format']!='transparent3d-real-captures-v1':raise ValueError('Unknown capture dataset')
    seen={};assigned=set()
    for group,names in data['split'].items():
        for key in names:
            if key in assigned:raise ValueError('Sample crosses partitions')
            assigned.add(key);row=data['samples'][key];obj=row['object_id']
            if obj in seen and seen[obj]!=group:raise ValueError('Physical object crosses partitions')
            seen[obj]=group
    if assigned!=set(data['samples']):raise ValueError('Unassigned capture samples')
    if seen!=data['object_roles']:raise ValueError('Object role map changed')
    rows=[]
    for key in data['split'][role]:
        row=data['samples'][key]
        for name in ('image','mask','confidence'):
            if digest(row[name])!=row[name+'_sha256']:raise ValueError('Training input changed')
        im=cv2.imread(row['image']);mask=cv2.imread(row['mask'],0)
        with np.load(row['confidence']) as d:valid=d['confidence']>=.6
        if im is None or mask is None or mask.shape!=im.shape[:2] or valid.shape!=mask.shape:raise ValueError('Raster mismatch')
        mask=(mask>0).astype(np.int16);mask[~valid]=-1
        rows.append((im,mask))
    return rows


def validate_capture(data,verify_files=False):
    if data.get('format')!='transparent3d-real-captures-v1':raise ValueError('Unknown capture manifest')
    if set(data.get('split',{}))!={'train','val','blind'} or not all(data['split'].values()):raise ValueError('Nonempty train/val/blind required')
    assigned=set();objects={};hashes=set();pixels=set()
    forbidden=('bottle_0','scene5','canister','cleargrasp','neto','20261126_223319','20261219_181208','20261202_224853')
    for role,keys in data['split'].items():
        for key in keys:
            if key in assigned:raise ValueError('Capture sample crosses split')
            assigned.add(key);row=data['samples'][key];obj=row['object_id']
            if any(x in obj.lower() for x in forbidden):raise ValueError('Reserved/excluded physical ID')
            if any(x in str(row.get('source_session','')).lower() or x in row['image'].lower() for x in forbidden):
                raise ValueError('Reserved/excluded capture source')
            if obj in objects and objects[obj]!=role:raise ValueError('Capture object crosses split')
            objects[obj]=role
            if row['image_sha256'] in hashes:raise ValueError('Duplicate capture RGB')
            hashes.add(row['image_sha256'])
            if verify_files:
                for name in ('image','mask','confidence'):
                    if digest(row[name])!=row[name+'_sha256']:raise ValueError('Capture artifact hash changed')
                image=cv2.imread(row['image'])
                if image is None:raise ValueError('Unreadable capture RGB')
                identity=hashlib.sha256(image.tobytes()).hexdigest()
                if identity in pixels:raise ValueError('Duplicate decoded capture RGB')
                pixels.add(identity)
    if assigned!=set(data['samples']) or objects!=data['object_roles']:raise ValueError('Capture assignment changed')


class CaptureCohort:
    def __init__(self,manifest,role):
        if role not in ('train','val'):raise ValueError('Blind capture targets blocked')
        self.spec=read_json(manifest);validate_capture(self.spec)
        self.rows=[dict(self.spec['samples'][k],group=self.spec['samples'][k]['object_id']) for k in self.spec['split'][role]]
        self.groups={}
        for i,row in enumerate(self.rows):self.groups.setdefault(row['group'],[]).append(i)
        self.spec=dict(self.spec,validation_groups=sorted({self.spec['samples'][k]['object_id'] for k in self.spec['split']['val']}))
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i]
        for name in ('image','mask','confidence'):
            if digest(row[name])!=row[name+'_sha256']:raise ValueError('Capture artifact changed')
        image=cv2.imread(row['image']);mask=cv2.imread(row['mask'],0)
        with np.load(row['confidence'],allow_pickle=False) as d:confidence=d['confidence']
        if image is None or mask is None or mask.shape!=image.shape[:2] or confidence.shape!=mask.shape or not np.isfinite(confidence).all():
            raise ValueError('Capture raster/confidence invalid')
        target=(mask>0).astype('int16');target[confidence<.6]=-1
        if not (target>=0).any():raise ValueError('Capture has no known targets')
        return image,target


def apply_pseudo_confidence(scene,masks_dir,intrinsics):
    """Carry unknown subtraction pixels into geometry instead of carving them."""
    root=Path(masks_dir).parent;path=root/'session.json'
    if not path.exists():return
    metadata=read_json(path)
    if metadata.get('format')!='transparent3d-table-labels-v1':return
    K=intrinsics_matrix(intrinsics);D=np.asarray(intrinsics.get('coeffs',[0.]*5))
    for view in scene.views:
        row=metadata['accepted'][view.name];path=root/row['confidence']
        if digest(path)!=row['confidence_sha256']:raise ValueError('Pseudo confidence changed')
        with np.load(path,allow_pickle=False) as data:confidence=data['confidence']
        if confidence.shape!=view.mask.shape or not np.isfinite(confidence).all():raise ValueError('Pseudo confidence coordinates invalid')
        known=np.uint8(confidence>=.6)
        if np.any(D):
            a,b=cv2.initUndistortRectifyMap(K,D,None,K,known.shape[::-1],cv2.CV_32FC1)
            known=cv2.remap(known,a,b,cv2.INTER_NEAREST)
        view.valid_mask=known;view.provenance.update(independent_ground_truth=False,unknown_pixels_ignored=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('mask')
    for name in ('source','reference','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--object-id',required=True);p.add_argument('--partition',choices=['train','val','blind'],required=True)
    p.add_argument('--table-box',nargs=4,type=int,required=True);p.add_argument('--box',nargs=4,type=int)
    p.add_argument('--fixed',action='store_true');p.add_argument('--max-references',type=int,default=12)
    p.add_argument('--suppress-table-light',action='store_true')
    p=sub.add_parser('export');p.add_argument('--sessions',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=vars(parser.parse_args());action=args.pop('action')
    cv2.setNumThreads(1);print((session if action=='mask' else export)(**args))
