"""Read-only support-plane audit of own saved D455 poses; no model or GT input."""
import argparse
from collections import Counter
import hashlib,json,sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from transparent3d.capture_feedback import workspace_box,BOX_EDGES
from transparent3d.scene import intrinsics_matrix,write_json
from transparent3d.tracking_guard import BackgroundMetricGuard,PoseVerificationError


def audit(session,out):
    session=Path(session).resolve();out=Path(out).resolve()
    if out==session or session in out.parents:raise ValueError('Audit output must be outside source scan')
    if out.exists():raise ValueError('Use a new audit output directory; previous reports are preserved')
    results=[];thumbnails=[];sources={}
    for phase,folder in [('empty',session/'empty'),('object',session)]:
        metadata=folder/'frames.json'
        if not metadata.exists():continue
        raw=metadata.read_bytes();records=json.loads(raw)
        intr=json.loads((folder/'intrinsics.json').read_text());volume=json.loads((folder/'workspace.json').read_text())
        origin=json.loads((folder/'initialization/frame.json').read_text())
        depth0=cv2.imread(str(folder/'initialization/empty_table_depth.png'),cv2.IMREAD_UNCHANGED)
        if depth0 is None:raise ValueError('Missing original empty-table depth: '+str(folder))
        r,h=volume['radius_m'],volume['height_m']
        guard=BackgroundMetricGuard(intrinsics_matrix(intr),intr.get('coeffs',[0.]*5),intr['depth_scale'],r,h)
        guard.initialise(depth0,np.asarray(origin['T_cam_from_world']))
        sources[phase]=dict(path=str(folder),frames_sha256=hashlib.sha256(raw).hexdigest(),support_samples=len(guard.support))
        for record in records:
            name=record['stem'];row=dict(phase=phase,name=name,
                reprojection_rms_px=record.get('pose_quality',{}).get('reprojection_rms_px'))
            depth=cv2.imread(str(folder/'depth_raw'/(name+'.png')),cv2.IMREAD_UNCHANGED)
            try:
                if depth is None:raise ValueError('Missing native aligned depth raster')
                pose=np.asarray(record['T_cam_from_world']);row.update(guard.verify_support(pose,depth),status='pass')
            except PoseVerificationError as exc:row.update(exc.metrics,status='reject',reason=str(exc))
            except ValueError as exc:row.update(status='unavailable',reason=str(exc))
            results.append(row)
            thumbnails.append((row,folder,record,intr,r,h))
    if not results:raise ValueError('No saved phase with estimated poses to audit')
    counts=dict(Counter(row['status'] for row in results));phase_counts={}
    for phase in sources:phase_counts[phase]=dict(Counter(row['status'] for row in results if row['phase']==phase))
    summary=dict(source=str(session),mode='read_only_cached_support_plane_check',
        not_ground_truth_pose_accuracy=True,not_a_live_tracking_benchmark=True,
        source_metadata=sources,counts=counts,phase_counts=phase_counts,views=results)
    out.mkdir(parents=True,exist_ok=False);write_json(out/'audit.json',summary)
    thumbnails.sort(key=lambda item:(item[0]['status']=='reject',item[0].get('support_plane_median_mm',-1)),reverse=True)
    sheet=np.full((2*314,4*480,3),245,'uint8')
    for i,(row,folder,record,intr,r,h) in enumerate(thumbnails[:8]):
        image=cv2.imread(str(folder/'color'/(record['stem']+'.png')))
        if image is None:continue
        box=workspace_box(np.asarray(record['T_cam_from_world']),intr,r,h)
        color=(50,180,50) if row['status']=='pass' else (40,40,220)
        if box is not None:
            box=np.rint(np.clip(box,-100000,100000)).astype(int);height,width=image.shape[:2]
            for a,b in BOX_EDGES:
                ok,p1,p2=cv2.clipLine((0,0,width,height),tuple(box[a]),tuple(box[b]))
                if ok:cv2.line(image,p1,p2,color,3,cv2.LINE_AA)
        image=cv2.resize(image,(480,270));y,x=(i//4)*314,(i%4)*480;sheet[y+44:y+314,x:x+480]=image
        median=row.get('support_plane_median_mm');text=f'{median:.1f} mm' if median is not None else 'unavailable'
        for j,line in enumerate((f"{row['phase']}/{row['name']} | {row['status']}",f"Support depth error {text} | cached pose")):
            cv2.putText(sheet,line,(x+6,y+18+j*19),cv2.FONT_HERSHEY_SIMPLEX,.45,(30,30,30),1,cv2.LINE_AA)
    if not cv2.imwrite(str(out/'worst8_cached_poses.png'),sheet):raise IOError('Cannot write audit image')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--session',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();cv2.setNumThreads(2)
    result=audit(args.session,args.out)
    print(json.dumps(dict(counts=result['counts'],phase_counts=result['phase_counts'],out=args.out),indent=2))


if __name__=='__main__':main()
