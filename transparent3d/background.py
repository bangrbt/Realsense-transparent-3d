"""Reproject an EMPTY opaque support surface; never reuse an unwarped view."""
from pathlib import Path
import json
import hashlib
import cv2
import numpy as np
from transparent3d.calibration import unproject

_CACHE={}


class OpaqueBackground:
    """Measured room/background surfels, with the target workspace excluded."""
    def __init__(self,points,colors,K,distortion):
        self.points=points;self.colors=colors;self.K=K;self.D=np.asarray(distortion,float)

    @classmethod
    def from_directory(cls,directory,K,intrinsics,records):
        root=Path(directory);initial=root/'initialization'
        if not (initial/'frame.json').is_file():return None
        from transparent3d.geometry import workspace_roi
        volume=json.loads((root/'workspace.json').read_text()) if (root/'workspace.json').exists() else None
        init=json.loads((initial/'frame.json').read_text())
        sources=[(initial/'empty_table_color.png',initial/'empty_table_depth.png',init['T_cam_from_world'],None)]
        if volume:
            for i in np.unique(np.linspace(0,max(0,len(records)-1),min(12,len(records))).astype(int)):
                r=records[i]
                if r.get('pose_valid'):sources.append((root/'color'/f"{r['stem']}.png",root/'depth_raw'/f"{r['stem']}.png",r['T_cam_from_world'],r))
        points=[];colors=[];D=intrinsics.get('coeffs',[0.]*5)
        for color_path,depth_path,pose,record in sources:
            image=cv2.imread(str(color_path));depth=cv2.imread(str(depth_path),-1)
            if image is None or depth is None:continue
            pose=np.asarray(pose);h,w=depth.shape;yy,xx=np.mgrid[0:h:2,0:w:2]
            z=depth.astype(np.float32)*intrinsics['depth_scale']
            spread=cv2.dilate(z,np.ones((3,3),np.uint8))-cv2.erode(z,np.ones((3,3),np.uint8))
            valid=(z[yy,xx]>.15)&(z[yy,xx]<3)&(spread[yy,xx]<.035)
            if record is not None:
                exclude=workspace_roi((h,w),pose,K,volume['radius_m']*1.2,volume['height_m']*1.1)
                stored=root/'roi'/f"{record['stem']}.png"
                if stored.exists():exclude|=cv2.imread(str(stored),0)
                valid&=exclude[yy,xx]==0
            pixels=np.c_[xx[valid],yy[valid]]
            camera=unproject(pixels,z[yy[valid],xx[valid]],K,D)
            points.append(((camera-pose[:3,3])@pose[:3,:3]).astype(np.float32))
            colors.append(image[yy[valid],xx[valid]])
        if not points:return None
        points=np.concatenate(points);colors=np.concatenate(colors)
        if len(points)<100:return None
        _,keep=np.unique(np.floor(points/.003).astype(np.int32),axis=0,return_index=True)
        return cls(points[keep],colors[keep],K,D)

    def project(self,image,pose,roi):
        pose=np.asarray(pose);camera=self.points@pose[:3,:3].T+pose[:3,3];h,w=image.shape[:2]
        visible=camera[:,2]>.05;ids=np.flatnonzero(visible);cam=camera[ids]
        if not len(ids):return image.copy(),np.zeros((h,w),bool)
        uv=cv2.projectPoints(cam.astype(np.float64),np.zeros(3),np.zeros(3),self.K,self.D)[0].reshape(-1,2)
        xy=np.rint(uv).astype(int);inside=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        ids=ids[inside];xy=xy[inside];z=camera[ids,2]
        # Quantized z-buffer chooses a real measured source point; holes in the
        # *background image* may interpolate locally, object depth never does.
        packed=np.full(h*w,np.iinfo(np.int64).max,np.int64)
        codes=np.rint(z*1000).astype(np.int64)*(len(self.points)+1)+ids
        np.minimum.at(packed,xy[:,1]*w+xy[:,0],codes)
        known=packed<np.iinfo(np.int64).max;reference=np.zeros((h*w,3),np.uint8)
        reference[known]=self.colors[packed[known]%(len(self.points)+1)]
        known=known.reshape(h,w);reference=reference.reshape(h,w,3)
        if not known.any():return image.copy(),known
        distance,labels=cv2.distanceTransformWithLabels(np.uint8(~known),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
        donors=np.flatnonzero(known);near=donors[np.maximum(labels-1,0)]
        reference=reference.reshape(-1,3)[near].reshape(h,w,3)
        valid=distance<=3
        outside=valid&(roi==0)
        if outside.sum()>100:
            offset=np.median(image[outside].astype(float)-reference[outside],axis=0)
            reference=np.clip(reference.astype(float)+offset,0,255).astype(np.uint8)
        reference[~valid]=image[~valid]
        return reference,valid


def build_background(directory,K,intrinsics,records,options):
    root=Path(directory);files=[root/'initialization'/n for n in ['frame.json','empty_table_color.png','empty_table_depth.png']]
    files+=[root/'workspace.json']
    files += [root/folder/f"{r['stem']}.png" for r in records for folder in ['color','depth_raw','roi']]
    stats=[(str(p),p.stat().st_mtime_ns,p.stat().st_size) for p in files if p.is_file()]
    key=hashlib.sha256(json.dumps([intrinsics,records,stats,options.get('background_model','rgbd')],sort_keys=True).encode()).hexdigest()
    if key in _CACHE:return _CACHE[key]
    model=OpaqueBackground.from_directory(root,K,intrinsics,records) if options.get('background_model','rgbd')=='rgbd' else None
    if model is None:model=PlanarBackground.from_directory(root,K,intrinsics,records)
    if len(_CACHE)>=2:_CACHE.pop(next(iter(_CACHE)))
    _CACHE[key]=model
    return model


class PlanarBackground:
    def __init__(self, image, depth, pose, K, distortion, depth_scale,exclude=None):
        self.image=image;self.K=np.asarray(K,float);self.D=np.asarray(distortion,float)
        self.pose=np.asarray(pose,float)
        h,w=image.shape[:2];yy,xx=np.indices((h,w))
        points=unproject(np.c_[xx.ravel(),yy.ravel()],depth.ravel()*depth_scale,self.K,self.D)
        world=(points-self.pose[:3,3])@self.pose[:3,:3]
        valid=(depth.ravel()>0)&(abs(world[:,2])<.006)
        valid=valid.reshape(h,w).astype(np.uint8)*255
        if exclude is not None:valid[exclude>0]=0
        self.reference=cv2.undistort(image,self.K,self.D)
        mx,my=cv2.initUndistortRectifyMap(self.K,self.D,None,self.K,(w,h),cv2.CV_32FC1)
        self.valid=cv2.remap(valid,mx,my,cv2.INTER_NEAREST)
        self.plane_projection=self.K@np.column_stack((self.pose[:3,:2],self.pose[:3,3]))
        self.alternatives=[]

    @classmethod
    def from_directory(cls,directory,K,intrinsics,records=None):
        root=Path(directory);directory=root/'initialization'
        if not (directory/'frame.json').is_file():return None
        record=json.loads((directory/'frame.json').read_text())
        image=cv2.imread(str(directory/'empty_table_color.png'))
        depth=cv2.imread(str(directory/'empty_table_depth.png'),-1)
        if image is None or depth is None:return None
        result=cls(image,depth,record['T_cam_from_world'],K,intrinsics.get('coeffs',[0.]*5),intrinsics['depth_scale'])
        # Other scans contribute ONLY opaque floor outside the entire workspace.
        # Target pixels, including glass seeing through to the floor, are excluded.
        records=records if records is not None else json.loads((root/'frames.json').read_text())
        from transparent3d.geometry import workspace_roi
        volume=json.loads((root/'workspace.json').read_text()) if (root/'workspace.json').exists() else None
        if volume:
            for index in np.unique(np.linspace(0,max(0,len(records)-1),min(8,len(records))).astype(int)):
                r=records[index]
                if not r.get('pose_valid'):continue
                color=cv2.imread(str(root/'color'/f"{r['stem']}.png"));z=cv2.imread(str(root/'depth_raw'/f"{r['stem']}.png"),-1)
                if color is None or z is None:continue
                exclude=workspace_roi(color.shape[:2],np.array(r['T_cam_from_world']),K,volume['radius_m']*1.2,volume['height_m']*1.1)
                roi_path=root/'roi'/f"{r['stem']}.png"
                if roi_path.exists():exclude|=cv2.imread(str(roi_path),0)
                result.alternatives.append(cls(color,z,r['T_cam_from_world'],K,intrinsics.get('coeffs',[0.]*5),intrinsics['depth_scale'],exclude))
        return result

    def project(self,image,pose,roi):
        h,w=image.shape[:2];pose=np.asarray(pose,float)
        projection=self.K@np.column_stack((pose[:3,:2],pose[:3,3]))
        # Current raw pixel -> current rectified pixel. Output stays in raw RGB
        # coordinates so annotation files and existing camera overlays align.
        yy,xx=np.indices((h,w),dtype=np.float32)
        pixels=np.stack((xx,yy),-1).reshape(-1,1,2)
        uv=cv2.undistortPoints(pixels,self.K,self.D,P=self.K).reshape(h,w,2)
        center=-pose[:3,:3].T@pose[:3,3]
        closest=sorted(self.alternatives,key=lambda s:np.linalg.norm(-s.pose[:3,:3].T@s.pose[:3,3]-center))[:2]
        reference=image.copy();valid=np.zeros((h,w),bool)
        for source in closest+[self]:
            H=projection@np.linalg.inv(source.plane_projection)
            ref=cv2.warpPerspective(source.reference,H,(w,h))
            known=cv2.warpPerspective(source.valid,H,(w,h),flags=cv2.INTER_NEAREST)
            ref=cv2.remap(ref,uv[:,:,0],uv[:,:,1],cv2.INTER_LINEAR)
            known=cv2.remap(known,uv[:,:,0],uv[:,:,1],cv2.INTER_NEAREST)
            known=cv2.erode(known,np.ones((5,5),np.uint8))>0
            outside=known&(roi==0)
            if outside.sum()>100:
                offset=np.median(image[outside].astype(float)-ref[outside],axis=0)
                ref=np.clip(ref.astype(float)+offset,0,255).astype(np.uint8)
            take=known&~valid;reference[take]=ref[take];valid|=known
        return reference,valid


def segment_reference(image,reference,valid,roi,options):
    """Refraction/appearance changes and unmatched contours, without shape class."""
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(gray,options.get('canny_low',35),options.get('canny_high',110))
    lab=cv2.cvtColor(image,cv2.COLOR_BGR2LAB).astype(np.float32)
    bg=cv2.cvtColor(reference,cv2.COLOR_BGR2LAB).astype(np.float32)
    delta=np.full(gray.shape,1e6,np.float32)
    # Tolerate small registration errors at background texture edges.
    for x in (-2,0,2):
        for y in (-2,0,2):
            moved=cv2.warpAffine(bg,np.float32([[1,0,x],[0,1,y]]),(gray.shape[1],gray.shape[0]),borderMode=cv2.BORDER_REFLECT)
            delta=np.minimum(delta,np.linalg.norm(lab-moved,axis=2))
    known=(roi>0)&valid
    threshold=float(options.get('difference_threshold',18))
    noise=delta[valid&(roi==0)]
    if options.get('adaptive_background_threshold',options.get('adaptive_threshold',True)) and len(noise)>100:
        median=float(np.median(noise));mad=float(np.median(abs(noise-median)))
        threshold=float(np.clip(median+3*1.4826*mad,6,30))
    reference_edges=cv2.Canny(cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY),35,110)
    unmatched=(edges>0)&(cv2.dilate(reference_edges,np.ones((5,5),np.uint8))==0)&known
    changed=(delta>threshold)&known
    evidence=np.uint8(changed|unmatched)*255
    closing=int(options.get('reference_closing_size',7))|1
    evidence=cv2.morphologyEx(evidence,cv2.MORPH_CLOSE,np.ones((closing,closing),np.uint8))
    contours,hierarchy=cv2.findContours(evidence,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    mask=np.zeros_like(gray);minimum=options.get('min_area',100);uncertain=[]
    if hierarchy is not None:
        for i,c in enumerate(contours):
            if hierarchy[0,i,3]<0 and cv2.contourArea(c)>=minimum:cv2.drawContours(mask,[c],-1,255,-1)
        for i,c in enumerate(contours):
            if hierarchy[0,i,3]>=0 and cv2.contourArea(c)>max(40,.08*np.count_nonzero(mask)):
                hole=np.zeros_like(mask);cv2.drawContours(hole,[c],-1,255,-1);region=hole>0
                covered=float(known[region].mean());agreement=float((delta[region]<5).mean())
                # Clear interiors can resemble background. Only retain a hole
                # when observed background agrees very strongly; record ambiguity.
                if covered>.95 and agreement>.98:cv2.drawContours(mask,[c],-1,0,-1)
                uncertain.append({'bbox_xywh':list(map(int,cv2.boundingRect(c))),
                                  'reference_coverage':covered,'background_agreement':agreement})
    mask[~known]=0
    return mask,{'method':'own_reprojected_background','pretrained_weights_used':False,
                 'reference_valid_fraction_in_roi':float(known.sum()/max(1,np.count_nonzero(roi))),
                 'ambiguous_interiors':uncertain,'holes_verified':False,
                 'appearance_threshold_lab':threshold,
                 'background_model':options.get('background_model','rgbd'),'shape_class_assumed':None}
