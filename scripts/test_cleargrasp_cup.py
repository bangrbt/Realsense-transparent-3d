#!/usr/bin/env python3
"""One real cup crop, publisher mask, raw D435 depth; evaluate fixed weights.

The original scene has multiple objects. A fixed RGB-selected rectangle isolates
one cup before reading masks. This is segmentation within a supplied ROI, not
an object detection or multi-view reconstruction benchmark.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import cv2
import numpy as np
import yaml
from transparent3d.calibration import unproject
from transparent3d.config import select_device
from transparent3d.geometric_features import feature_maps
from transparent3d.scene import read_json,write_json,write_image
from transparent3d.segmentation import LearnedSegmenter
from transparent3d.support_plane import fit_plane
from scripts.test_keypose_bottle import rgb_only_features,scores

REVISION='0688647e49380139e440bacbe8562132bb2afbd7'
FOLDER='data/sample_dataset/real-val/d435'
FRAME='000000130'
TARGET=(980,400,1270,610) # Chosen from RGB before reading the GT mask.
TABLE=(700,430,980,690)  # Opaque table patch, also chosen from RGB only.


def download_sample(output):
    output=Path(output)
    names=[FRAME+suffix for suffix in ('-transparent-rgb-img.jpg','-transparent-depth-img.exr','-mask.png')]+['camera_intrinsics.yaml']
    def fetch(name):
        path=f'{FOLDER}/{name}';url=f'https://raw.githubusercontent.com/Shreeyak/cleargrasp/{REVISION}/{path}'
        request=urllib.request.Request(url,headers={'User-Agent':'Transparent3D-single-cup-evaluation/1.0'})
        with urllib.request.urlopen(request,timeout=45) as response:data=response.read(8*1024**2+1)
        if len(data)>8*1024**2:raise ValueError('Oversized data file')
        target=output/path;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.read_bytes()!=data:raise ValueError('Existing source changed; no overwrite')
        if not target.exists():target.write_bytes(data)
        return dict(path=path,url=url,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    with ThreadPoolExecutor(max_workers=4) as pool:files=list(pool.map(fetch,names))
    manifest=dict(dataset='ClearGrasp official real-val D435 single-cup crop',source_url='https://sites.google.com/view/cleargrasp/data',
        revision=REVISION,files=files,downloaded_bytes=sum(r['bytes'] for r in files),role='evaluation_only_no_training',
        source_frame=FRAME,target_roi_xyxy=list(TARGET),opaque_table_patch_xyxy=list(TABLE),
        roi_selection='fixed box chosen visually from RGB, not segmentation GT',
        original_scene_contains_multiple_objects=True,derived_crop_contains_one_target=True,
        publisher_mask_ground_truth=True,raw_depth_available=True,verified_camera_poses_available=False,
        data_terms='See original release; do not infer data license solely from repository code license.',
        pretrained_weights_downloaded=False)
    write_json(output/'provenance.json',manifest);return manifest


def table_pose(depth,K):
    x0,y0,x1,y1=TABLE;yy,xx=np.mgrid[y0:y1:3,x0:x1:3]
    z=depth[yy,xx];valid=np.isfinite(z)&(z>.15)&(z<3)
    points=unproject(np.c_[xx[valid],yy[valid]],z[valid],K)
    plane=fit_plane(points,None);normal=np.asarray(plane['normal_camera'])
    right=np.array([1.,0,0])-normal*normal[0];right/=np.linalg.norm(right)
    pose=np.eye(4);pose[:3,:3]=np.column_stack((right,np.cross(normal,right),normal))
    pose[:3,3]=-plane['camera_height_m']*normal
    return pose,plane


def evaluate(data,checkpoint,output,device='cpu'):
    data=Path(data);checkpoint=Path(checkpoint);output=Path(output)
    if output.resolve()==data.resolve() or data.resolve() in output.resolve().parents:
        raise ValueError('Save diagnostics outside raw downloaded data.')
    manifest=read_json(data/'provenance.json')
    for row in manifest['files']:
        if hashlib.sha256((data/row['path']).read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError('Source file changed; do not evaluate altered data.')
    folder=data/FOLDER;image=cv2.imread(str(folder/f'{FRAME}-transparent-rgb-img.jpg'))
    raw=cv2.imread(str(folder/f'{FRAME}-transparent-depth-img.exr'),cv2.IMREAD_UNCHANGED)
    if image is None or raw is None:raise ValueError('Missing RGB or raw depth/EXR support.')
    depth=raw[:,:,2] if raw.ndim==3 else raw
    depth=np.nan_to_num(depth,nan=0,posinf=0,neginf=0).astype(np.float32)
    if depth.shape!=image.shape[:2]:raise ValueError('Raw depth and RGB are not aligned.')
    intr=yaml.safe_load((folder/'camera_intrinsics.yaml').read_text())
    K=np.array([[intr['fx'],0,intr['cx']],[0,intr['fy'],intr['cy']],[0,0,1.]],float)
    pose,plane=table_pose(depth,K)
    x0,y0,x1,y1=TARGET;crop=image[y0:y1,x0:x1].copy();z=depth[y0:y1,x0:x1].copy()
    localK=K.copy();localK[0,2]-=x0;localK[1,2]-=y0
    geometric,maps=feature_maps(crop,z,localK,pose)
    predictor=LearnedSegmenter(checkpoint,select_device(device));checkpoint_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    rows={};panels=[];roi=np.full(crop.shape[:2],255,np.uint8)
    for protocol,features in (('rgb_only',rgb_only_features(crop)),('rgbd_table_anomaly',geometric)):
        mask,origin=predictor.segment(crop,roi,geometric=features)
        # The publisher mask is only read after inference.
        full_truth=cv2.imread(str(folder/f'{FRAME}-mask.png'),0)
        if full_truth is None:raise ValueError('Missing official mask.')
        # The publisher mask combines all transparent objects. Select the
        # scoring instance at the center of the previously fixed RGB ROI.
        # This never changes inference, the ROI, or any predicted component.
        _,instances=cv2.connectedComponents(np.uint8(full_truth>0),8)
        target_id=instances[(y0+y1)//2,(x0+x1)//2]
        if target_id==0:raise ValueError('RGB-selected ROI center does not identify a GT instance.')
        truth=np.uint8(instances[y0:y1,x0:x1]==target_id)*255
        other_gt_pixels=int(np.count_nonzero((full_truth[y0:y1,x0:x1]>0)&(truth==0)))
        score=scores(mask,truth)
        count,labels,stats,_=cv2.connectedComponentsWithStats(np.uint8(truth>0),8)
        significant=int((stats[1:,cv2.CC_STAT_AREA]>=20).sum())
        if significant!=1:raise ValueError('The preselected ROI does not contain exactly one GT target component.')
        touches=any(np.any(edge) for edge in (truth[0],truth[-1],truth[:,0],truth[:,-1]))
        if touches:raise ValueError('Preselected target was clipped; no single-object score is reported.')
        score.update(provenance=origin,segmentation_gt_used_for_inference=False,significant_gt_components=significant,
                     evaluation_instance='publisher_GT_component_at_fixed_RGB_ROI_center',
                     other_GT_pixels_in_ROI=other_gt_pixels)
        rows[protocol]=score
        write_image(output/protocol/'prediction.png',mask)
        overlay=crop.copy();color=np.zeros_like(crop)
        color[(mask>0)&(truth>0)]=[0,210,0];color[(mask>0)&(truth==0)]=[0,0,255]
        color[(mask==0)&(truth>0)]=[255,210,0]
        selected=(mask>0)|(truth>0);overlay[selected]=np.uint8(.45*crop[selected]+.55*color[selected])
        write_image(output/protocol/'overlay.png',overlay)
        tiles=[cv2.resize(a,(360,280),interpolation=cv2.INTER_NEAREST if i==1 else cv2.INTER_LINEAR)
               for i,a in enumerate((crop,cv2.cvtColor(truth,cv2.COLOR_GRAY2BGR),overlay))]
        header=np.full((42,1080,3),245,np.uint8)
        cv2.putText(header,f'{protocol} | IoU {score["iou"]:.3f} | RGB / publisher GT / prediction errors',
            (10,27),cv2.FONT_HERSHEY_SIMPLEX,.65,(20,20,20),1,cv2.LINE_AA)
        panels.append(np.concatenate((header,np.concatenate(tiles,axis=1)),axis=0))
    write_image(output/'comparison.jpg',np.concatenate(panels,axis=0))
    write_image(output/'input_rgb.png',crop);write_image(output/'publisher_gt_mask.png',truth)
    np.save(output/'input_raw_depth_m.npy',z,allow_pickle=False)
    np.savez_compressed(output/'geometric_features.npz',features=geometric,**maps)
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==checkpoint_hash
    report=dict(dataset=manifest,checkpoint=str(checkpoint),checkpoint_sha256=checkpoint_hash,
        checkpoint_image_size=predictor.size,threshold=predictor.probability_threshold,
        protocols=rows,device=device,table_plane=plane,table_plane_source='raw depth on RGB-selected empty background patch',
        T_camera_from_local_table=pose.tolist(),camera_frame_note='Local plane coordinate gauge only; no temporal camera poses invented.',
        target_roi_xyxy=list(TARGET),opaque_table_patch_xyxy=list(TABLE),raw_depth_missing_fraction=float((z<=0).mean()),
        homography_residual_available=False,raw_depth_used_for_geometry_reconstruction=False,
        raw_depth_used_for_segmentation_features=True,opaque_ground_truth_depth_used=False,
        training_or_threshold_updates=False,external_pretrained_weights_used=False,
        scope='One real transparent cup in an independently RGB-selected ROI; single-image segmentation diagnostic, not fully automatic localization or 3D accuracy.',
        material_note='Transparent cup; material chemistry is not independently verified.')
    write_json(output/'report.json',report);return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data/public/cleargrasp_single_cup_20261219')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'models/transparent3d_mask_multitask.pt')
    parser.add_argument('--out',type=Path,default=ROOT/'outputs/experiments/cleargrasp_single_cup_20261219')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu');parser.add_argument('--download',action='store_true')
    args=parser.parse_args()
    if args.download:download_sample(args.data)
    report=evaluate(args.data,args.checkpoint,args.out,args.device)
    print(json.dumps({name:{k:row[k] for k in ('iou','dice','precision','recall')} for name,row in report['protocols'].items()},indent=2))


if __name__=='__main__':main()
