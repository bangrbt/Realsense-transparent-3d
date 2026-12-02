"""Optional observed circular-rim cue; never a cylindrical object template.

Detect a large closed ellipse near the foreground top, aligned with the table
horizon. Only diverse training cameras may establish a common horizontal 3D
circle. A supported top-rim hypothesis limits the visual hull's unobserved cone.
Noncircular/uncertain/multi-object cases keep their unconstrained geometry.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from transparent3d.calibration import unproject


def detect_rim(image,mask,pose,K):
    y,x=np.nonzero(mask)
    if len(x)<50:return None
    x0,y0=max(0,int(x.min())-8),max(0,int(y.min())-8)
    x1,y1=min(image.shape[1],int(x.max())+9),min(image.shape[0],int(y.max())+9)
    crop=image[y0:y1,x0:x1];gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    gray=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(gray)
    edges=cv2.Canny(cv2.GaussianBlur(gray,(3,3),0),20,60)
    contours=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]
    normal=pose[:3,2];horizon=K[:2,:2]@np.array([normal[1],-normal[0]])
    if np.linalg.norm(horizon)<1e-8:return None
    horizon/=np.linalg.norm(horizon);candidates=[]
    for contour in contours:
        if len(contour)<20:continue
        (cx,cy),(a,b),angle=cv2.fitEllipse(contour)
        if min(a,b)<6 or not .55*np.ptp(x)<max(a,b)<1.3*np.ptp(x):continue
        theta=np.radians(angle);v=np.array([np.cos(theta),np.sin(theta)])
        major=v if a>b else np.array([-v[1],v[0]])
        if abs(major@horizon)<np.cos(np.radians(32)) or cy>crop.shape[0]*.45:continue
        q=(contour[:,0]-[cx,cy])@np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        error=np.median(np.abs(np.linalg.norm(q/[a/2,b/2],axis=1)-1))
        coverage=len(np.unique(np.floor((np.arctan2(q[:,1]/b,q[:,0]/a)+np.pi)*18/np.pi).astype(int)))
        if error>.12 or coverage<24:continue
        score=coverage/(1+float(error)*10)+max(a,b)*.05
        candidates.append((score,((cx+x0,cy+y0),(a,b),angle)))
    if not candidates:return None
    score,ellipse=max(candidates,key=lambda v:v[0])
    return {'ellipse':ellipse,'score':float(score)}


def fit_circle(observations,K,radius,height):
    """Metric multi-camera ray/plane intersection, robust radial fitting."""
    origins=[];rays=[];names=[]
    for name,ellipse,pose in observations:
        (cx,cy),(a,b),angle=ellipse;t=np.arange(48)*2*np.pi/48;theta=np.radians(angle)
        pixels=np.c_[a/2*np.cos(t),b/2*np.sin(t)]@np.array([
            [np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])+[cx,cy]
        origins.append(-pose[:3,:3].T@pose[:3,3]);rays.append(unproject(pixels,np.ones(48),K)@pose[:3,:3]);names.append(name)
    if len(origins)<6:return {'accepted':False,'reason':'Fewer than six rim observations'}
    C=np.array(origins)[:,None];d=np.array(rays)
    if np.any(abs(d[:,:,2])<.05):return {'accepted':False,'reason':'Rim rays nearly parallel to table'}
    def residual(v,take=None):
        point=C+(v[2]-C[:,:,2:])/d[:,:,2:]*d
        r=np.linalg.norm(point[:,:,:2]-v[:2],axis=2)-v[3]
        return r.ravel() if take is None else r[take].ravel()
    bounds=([-radius,-radius,.008,.003],[radius,radius,height*1.1,radius])
    initial=[0.,0.,height*.5,min(radius*.35,.04)]
    fit=least_squares(residual,initial,loss='soft_l1',f_scale=.001,bounds=bounds)
    error=np.abs(residual(fit.x).reshape(-1,48)).mean(1);keep=error<.004
    if keep.sum()<6:return {'accepted':False,'reason':'Rim observations disagree in metric world frame'}
    fit=least_squares(lambda v:residual(v,keep),fit.x,loss='soft_l1',f_scale=.001,bounds=bounds)
    rms=float(np.sqrt(np.mean(residual(fit.x,keep)**2)))
    accepted_names=np.array(names)[keep].tolist();centers=C[keep,0,:2]-fit.x[:2]
    angles=np.sort(np.degrees(np.arctan2(centers[:,1],centers[:,0]))%360)
    gap=float(np.diff(np.r_[angles,angles[0]+360]).max())
    forward=(fit.x[2]-C[keep,:,2])/d[keep,:,2]
    accepted=bool(rms<=.004 and gap<=240 and fit.success and (forward>.05).all())
    return {'accepted':accepted,'method':'training_RGB_ellipses_and_multiview_horizontal_circle_fit',
        'center_xy_m':fit.x[:2].tolist(),'height_m':float(fit.x[2]),'diameter_m':float(fit.x[3]*2),
        'rms_mm':rms*1000,'source_views':accepted_names,'max_azimuth_gap_deg':gap,
        'manual_dimensions_used':False,'heldout_views_used':False,
        'assumption':'A closed circular edge near the top is a horizontal top rim; no body-shape template.',
        'wall_thickness_or_cavity_verified':False,'thresholds_are_project_heuristics':True}


def observed_rim(scene,training):
    # A single common plane must never truncate a second, taller object.
    multiple=0;observations=[];detected={}
    for i in training:
        v=scene.views[i];count,_,stats,_=cv2.connectedComponentsWithStats(np.uint8(v.mask>0),8)
        if count>1:
            large=stats[1:,cv2.CC_STAT_AREA]>=max(50,.1*stats[1:,cv2.CC_STAT_AREA].max())
            multiple+=int(large.sum()>1)
        result=detect_rim(v.image,v.mask,v.pose,scene.K)
        if result:
            detected[v.name]=result;observations.append((v.name,result['ellipse'],v.pose))
    if multiple>len(training)*.2:
        return {'accepted':False,'reason':'Multiple foreground objects; no shared top plane applied'}
    report=fit_circle(observations,scene.K,scene.radius,scene.height)
    report['image_observations']=detected
    return report
