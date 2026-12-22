"""Prediction-only descriptive mask/consensus diagnostics; no view selection."""
import argparse
from pathlib import Path
import csv
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes
from transparent3d.predicted_contours import predicted_scene
from transparent3d.contour_field import consensus,distance_map
from transparent3d.quality import geometry_view_split
from transparent3d.scene import write_json,write_image
from transparent3d.real_protocol import CAN
from transparent3d.control_sdf import sensors_only


def sample_votes(points,view,K):
    image=distance_map(view);P=np.float32(K@view.pose[:3])
    camera=np.float32(points)@P[:,:3].T+P[:,3]
    uv=camera[:,:2]/np.maximum(camera[:,2:],.01)
    value=cv2.remap(image,uv.reshape(-1,1,2),None,cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_CONSTANT,borderValue=float('nan')).ravel()
    return np.where(camera[:,2]>.05,value*camera[:,2]/np.sqrt(K[0,0]*K[1,1]),np.nan)


def mask_statistics(mask):
    binary=mask>0;area=int(binary.sum());yy,xx=np.where(binary)
    if not area:return dict(area_px=0,enclosed_holes_px=0,mid_convex_gap_fraction=None,bbox_xywh=None)
    hull=np.zeros_like(mask);points=np.column_stack((xx,yy)).astype('int32')
    cv2.fillConvexPoly(hull,cv2.convexHull(points),1)
    top,bottom=int(yy.min()),int(yy.max()+1);lo=top+int(.2*(bottom-top));hi=top+int(.8*(bottom-top))
    middle=np.zeros_like(binary);middle[lo:hi]=hull[lo:hi]>0
    return dict(area_px=area,enclosed_holes_px=int((binary_fill_holes(binary)&~binary).sum()),
        mid_convex_gap_fraction=float((middle&~binary).sum()/max(1,middle.sum())),
        bbox_xywh=[int(xx.min()),top,int(np.ptp(xx)+1),bottom-top])


def diagnose(out):
    out.mkdir(parents=True,exist_ok=False)
    with sensors_only():
        data,hashes=predicted_scene('control');train,held=geometry_view_split(data.views,5)
        # Fixed workspace centre-line and requested Z bands, solely descriptive.
        z=np.arange(.020,.090,.001,dtype='f');points=np.column_stack((z*0,z*0,z));rows=[];votes=[]
        for i,view in enumerate(data.views):
            values=sample_votes(points,view,data.K);known=np.isfinite(values)
            row=dict(name=view.name,role='donor' if i in train else 'heldout',**mask_statistics(view.mask),
                     axis_known=int(known.sum()),axis_background_fraction=float((values[known]>0).mean()) if known.any() else None,
                     axis_positive_z_mm=[round(float(v*1000),1) for v in z[known&(values>0)]])
            rows.append(row)
            if i in train:votes.append(values)
        votes=np.stack(votes,axis=-1);valid=np.isfinite(votes).sum(-1);ordered=np.sort(votes,axis=-1)
        rank=np.maximum(0,valid-1-np.rint(.04*(valid-1)).astype(int))
        ids=np.clip(rank[:,None]+np.arange(-1,2),0,np.maximum(0,valid-1)[:,None])
        axis_field=np.take_along_axis(ordered,ids,axis=-1).mean(-1)
        axis_field[valid<.75*len(train)]=np.nan
        positive=(votes>0).sum(-1)
        areas=np.array([r['area_px'] for r in rows])
        r=data.radius*1.4
        axes=[np.arange(-r,r,.003,dtype='f'),np.arange(-r,r,.003,dtype='f'),np.arange(-.03,data.height*1.2,.003,dtype='f')]
        field=consensus(axes,[data.views[i] for i in train],data.K);field=np.maximum(field,-axes[2]-.001)
        negative=np.sum(np.isfinite(field)&(field<0),axis=(0,1))
        with (out/'coarse_z_support.csv').open('w') as f:
            writer=csv.writer(f);writer.writerow(['world_z_mm','negative_nodes'])
            writer.writerows(zip((axes[2]*1000).tolist(),negative.tolist()))
        worst=sorted(rows,key=lambda row:(-(row['axis_background_fraction'] if row['axis_background_fraction'] is not None else -1),row['area_px']))[:8]
        tiles=[]
        for row in worst:
            view=next(v for v in data.views if v.name==row['name'])
            image=cv2.imread(str(CAN/'color'/(view.name+'.png')))
            contours=cv2.findContours(np.uint8(view.mask>0),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
            cv2.drawContours(image,contours,-1,(0,0,255),2)
            P=data.K@view.pose[:3];uvw=points@P[:,:3].T+P[:,3]
            uv=np.rint(uvw[:,:2]/uvw[:,2:]).astype(int)
            for x,y in uv:cv2.circle(image,(int(x),int(y)),2,(0,255,255),-1)
            image=cv2.resize(image,(400,300),interpolation=cv2.INTER_AREA)
            image=cv2.copyMakeBorder(image,70,0,0,0,cv2.BORDER_CONSTANT,value=(25,25,25))
            cv2.putText(image,f"{view.name} {row['role']} area={row['area_px']}",(8,21),0,.5,(255,255,255),1)
            cv2.putText(image,f"axis BG={row['axis_background_fraction']:.0%} / red=pred",(8,43),0,.5,(255,255,255),1)
            cv2.putText(image,'yellow=workspace axis, z20-90mm; NO GT',(8,62),0,.43,(255,255,255),1)
            tiles.append(image)
        write_image(out/'worst8.png',np.vstack([np.hstack(tiles[:4]),np.hstack(tiles[4:])]))
        donors=[row for row in rows if row['role']=='donor']
        info=dict(mask_area_px=dict(min=int(areas.min()),p5=float(np.percentile(areas,5)),p10=float(np.percentile(areas,10)),
            median=float(np.median(areas)),zero_count=int((areas==0).sum()),views=len(areas)),
            per_view=rows,masks_sha256=hashes,axis_probe=dict(world_z_mm=(z*1000).tolist(),valid_donors=valid.tolist(),
                positive_donors=positive.tolist(),field_mm=(axis_field*1000).tolist(),negative_z_count=int((axis_field<0).sum()),
                donors_missing_majority_axis=sum((row['axis_background_fraction'] or 0)>.5 for row in donors)),
            consensus=dict(method='mean of sorted signed-distance rank +/-1 around 96th percentile',donors=len(train),
                all_valid_zero_based_ranks=[79,80,81],not_hard_intersection=True,parameters_changed=False),
            worst8=[row['name'] for row in worst],
            caveats='Workspace axis and own convex-envelope gaps are descriptive probes, not GT labels or evidence of true material.',
            no_reference_or_GT=True,no_views_filtered=True)
        write_json(out/'diagnosis.json',info)
        print(info['mask_area_px']);print(info['axis_probe']['donors_missing_majority_axis'],'donors miss most axis points')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();cv2.setNumThreads(1);diagnose(a.out)
