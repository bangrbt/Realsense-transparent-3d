"""Weighted visual hull of predictions in a measured workspace, never a CAD prior."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage


def quality(image, probability, qc=1.):
    if not np.isfinite(qc) or qc<.5:
        return 0.
    inside = probability>.45
    if inside.sum()<20:
        return 0.
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    glare = float((gray[inside]>=250).mean())
    sharp = float(cv2.Laplacian(gray,cv2.CV_32F)[inside].var())
    if sharp<12 or glare>.18:
        return 0.
    return float(qc*(1-glare)*min(1.,sharp/80)*probability[inside].mean())


def project(world,view):
    K,P = view['K'],view['pose']
    xyz = world@P[:3,:3].T+P[:3,3]
    d = view.get('D')
    if d is not None and np.any(d):
        uv = cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),K,np.asarray(d,float))[0].reshape(-1,2)
    else:
        uv = (xyz@K[:2].T)/np.maximum(.01,xyz[:,2:])
    return np.int32(np.rint(uv)),xyz[:,2]>.02


class Hull:
    """Unknown/out-of-frame pixels abstain. Never let one donor veto a voxel."""
    def __init__(self,views,bounds,resolution=100):
        self.points = self.centers = np.empty((0,3),np.float32)
        eligible = [v for v in views if v['pose'] is not None and v['weight']>0]
        self.donors = [v['name'] for v in eligible]
        if len(eligible)<4:
            return
        origins = np.array([-v['pose'][:3,:3].T@v['pose'][:3,3] for v in eligible])
        if np.max(np.ptp(origins,axis=0))<.02:
            return
        low, high = np.float32(bounds)
        self.step = float(max(high-low)/resolution)
        axes = [np.arange(a,b,self.step,dtype='f') for a,b in zip(low,high)]
        shape = tuple(map(len,axes))
        grid = np.stack(np.meshgrid(*axes,indexing='ij'),-1).reshape(-1,3)
        total, yes, count = np.zeros((3,len(grid)),np.float32)
        for view in eligible:
            p = view['p']
            h,w = p.shape
            uv,front = project(grid,view)
            x,y = uv.T
            idx = np.flatnonzero(front & (x>=0)&(x<w)&(y>=0)&(y<h))
            sample = p[y[idx],x[idx]]
            weight = view['weight']*(.35+.65*abs(2*sample-1))
            total[idx] += weight
            yes[idx] += weight*(sample>=.45)
            count[idx] += 1
        ratio = yes/np.maximum(total,1e-6)
        occupied = ((count>=max(3,len(eligible)*.5))&(ratio>=.75)).reshape(shape)
        labels,n = ndimage.label(occupied)
        sizes = np.bincount(labels.ravel())
        keep = np.flatnonzero(sizes>=max(12,.005*occupied.sum()))
        keep = keep[keep!=0]
        if not len(keep):
            return
        self.points = grid[np.isin(labels.ravel(),keep)]
        # Separate contacting shells at narrow connections in 3D before cropping.
        core = ndimage.binary_opening(occupied,iterations=2)
        labels,n = ndimage.label(core)
        sizes = np.bincount(labels.ravel())
        ids = [i for i in range(1,n+1) if sizes[i]>=max(16,.015*core.sum())]
        if ids:
            centers = ndimage.center_of_mass(core,labels,ids)
            self.centers = low+np.float32(centers)*self.step

    def query(self,view):
        if not len(self.points) or view['pose'] is None:
            return (),None
        centers = ()
        if len(self.centers):
            uv,ok = project(self.centers,view)
            centers = uv[ok].tolist()
        xy,front = project(self.points,view)
        h,w = view['p'].shape
        x,y = xy.T
        use = front & (x>=0)&(x<w)&(y>=0)&(y<h)
        if not use.any():
            return centers,None
        z = self.points[use]@view['pose'][2,:3]+view['pose'][2,3]
        radius = max(1,int(np.ceil(.65*self.step*view['K'][0,0]/np.median(z))))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)
        mask = np.zeros((h,w),np.uint8)
        mask[y[use],x[use]] = 1
        return centers,cv2.dilate(mask,kernel)>0


def snap(image, p, boundary):
    """Only outer contour pixels can move. Require a stronger local RGB edge
    and confident boundary predictions at both ends of a one-pixel move."""
    mask = np.uint8(p>=.5)
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    outline = np.zeros_like(mask)
    cv2.drawContours(outline,contours,-1,1,1)
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    g = cv2.magnitude(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1))
    active = (outline>0)&(boundary>=.8)
    exterior = ~ndimage.binary_fill_holes(mask)
    candidate = np.where((boundary>=.9)&exterior&(p>.45),g,0)
    kernel = np.ones((3,3),np.uint8)
    peaks = (candidate>35)&(candidate==cv2.dilate(candidate,kernel))
    start = active & (cv2.dilate(candidate,kernel)>1.2*g)
    mask[peaks & (cv2.dilate(np.uint8(start),kernel)>0)] = 1
    return mask>0


def combine(mask, support, p=None, boundary=None):
    """Add uncertain interior support and suppress isolated, unsupported noise.
    Preserve attached thin projections and confident openings."""
    result = mask>0
    if support is None or not support.any():
        return result
    support = support>0
    n,labels,stats,_ = cv2.connectedComponentsWithStats(np.uint8(result))
    overlap = np.bincount(labels[support],minlength=n)
    areas = stats[:,cv2.CC_STAT_AREA]
    discard = (overlap==0)&(areas<max(8,.01*support.sum()))
    discard[0] = False
    result = result & ~discard[labels]
    if p is None:
        # Historical binary bundles lack calibrated probabilities.
        holes = ndimage.binary_fill_holes(result)&~result
        return result | (support & (holes if result.any() else True))
    uncertain = (boundary<.55)&(p>.25)&(p<.75)
    filled = ndimage.binary_fill_holes(result)
    result |= uncertain & support & filled
    # Suppress broad weak leakage outside support, preserving narrow features
    # and confident foreground. Width scales with the observed object area.
    width = max(1,int(.012*np.sqrt(support.sum())))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*width+1,)*2)
    broad = cv2.morphologyEx(np.uint8(result & ~support),cv2.MORPH_OPEN,kernel)>0
    result &= ~(broad & uncertain & (p<.6))
    return result


def instances(mask, centers):
    """Keep touching detections distinct in the instance raster. Never cut a
    binary silhouette at a guessed depth boundary in a genuinely occluded view."""
    n,labels,stats,_ = cv2.connectedComponentsWithStats(np.uint8(mask))
    index = n
    for i in range(1,n):
        x,y,w,h,area = stats[i]
        seeds = [(u,v) for u,v in centers if x<=u<x+w and y<=v<y+h and labels[v,u]==i]
        if len(seeds)<2:
            continue
        yy,xx = np.where(labels==i)
        group = np.argmin([(xx-u)**2+(yy-v)**2 for u,v in seeds],axis=0)
        for j in range(1,len(seeds)):
            labels[yy[group==j],xx[group==j]] = index
            index += 1
    return labels.astype(np.uint16)


def view_info(name,image,p,K,pose,qc=1.,D=None):
    return dict(name=name,p=p,K=K,pose=pose,D=D,weight=quality(image,p,qc))


class SessionHull:
    """Cache per-session coarse proposals for Studio prediction and reconstruction."""
    def __init__(self,root,records,K,intr,volume,stride,model_digest):
        self.root = Path(root)
        self.records,self.K,self.intr,self.stride = records,K,intr,stride
        r,h = volume['radius_m'],volume['height_m']
        self.bounds = [[-r,-r,0],[r,r,h]]
        self.hull = None
        digest = hashlib.sha256(json.dumps([records,intr,volume,stride,model_digest,'weighted-v2'],
                                           sort_keys=True).encode())
        for row in records:
            for folder in ('color','depth_raw','roi'):
                path = self.root/folder/(row['stem']+'.png')
                digest.update(hashlib.sha256(path.read_bytes()).digest() if path.is_file() else b'missing')
        self.key = digest.hexdigest()

    def query(self,predictor,record,roi,cancelled=None):
        from transparent3d.zero_label import session_features,pose_confidence
        from transparent3d.edge_model import coarse
        from transparent3d.geometry import workspace_roi
        if self.hull is None:
            views = []
            for i,r in enumerate(self.records):
                if cancelled and cancelled():
                    raise InterruptedError('Cancelled coarse voting')
                held = r.get('geometry_holdout')
                if held is None:
                    held = len(self.records)>=10 and r.get('sequence_index',i)%max(1,self.stride)==self.stride-1
                if held or not r.get('pose_valid'):
                    continue
                name = r['stem']
                P = np.asarray(r['T_cam_from_world'])
                image = cv2.imread(str(self.root/'color'/(name+'.png')))
                path = self.root/'roi'/(name+'.png')
                mask = cv2.imread(str(path),0) if path.is_file() else workspace_roi(
                    image.shape[:2],P,self.K,self.bounds[1][0],self.bounds[1][2])
                if predictor.native_policy is not None:
                    from transparent3d.real_masks import proposal
                    p = proposal(predictor.model,image,mask,predictor.size)
                else:
                    maps,_ = session_features(self.root,r,self.records,holdout_stride=self.stride,
                                              geometric_schema=predictor.geometric_schema)
                    if predictor.native is None:
                        from transparent3d.frozen_edges import ensemble
                        p = ensemble(predictor,image,maps,mask,predictor.frozen_weight)[0].copy()
                    else:
                        p = coarse(predictor.model,image,maps,mask,predictor.size)
                views.append(view_info(name,image,p,self.K,P,pose_confidence(r.get('pose_quality',{})),
                                       self.intr.get('coeffs')))
            self.hull = Hull(views,self.bounds)
        if not record.get('pose_valid'):
            return (),None
        return self.hull.query(dict(p=roi,K=self.K,pose=np.asarray(record['T_cam_from_world']),D=self.intr.get('coeffs')))
