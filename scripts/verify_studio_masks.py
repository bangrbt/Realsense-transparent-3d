#!/usr/bin/env python3
"""Reproduce Studio's pose-refinement/segmentation worker, then score separately.

Use an unlabelled derived scene: reference labels are read only after inference.
Never changes source RGB/depth/frames or promotes predictions to manual labels.
"""
import argparse
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import torch
import cv2
import numpy as np
from transparent3d.scene import read_json,write_json,write_image


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('scene','reference-scene','checkpoint','before-predictions','manifest','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu');parser.add_argument('--rerun',action='store_true')
    args=parser.parse_args();scene=args.scene;args.out.mkdir(parents=True,exist_ok=True)
    if args.rerun:
        if (scene/'labels.json').exists():raise ValueError('Dùng phiên sao chép không có nhãn để kiểm tra suy luận tự động.')
        from PySide6.QtCore import QCoreApplication
        from transparent3d.studio import SegmentationThread
        from transparent3d.config import load_config
        application=QCoreApplication.instance() or QCoreApplication([])
        config=load_config()
        # Same explicit pose-source choice made when Studio opens a D455 scan.
        config['allow_estimated_poses']=any(r.get('pose_source') in ('rgbd_background_estimated','rgbd_background_pose_graph_estimated','silhouette_joint_estimated') for r in read_json(scene/'frames.json'))
        worker=SegmentationThread(scene,config,args.device,str(args.checkpoint.resolve()))
        failed=[];completed=[]
        worker.failed.connect(failed.append);worker.completed.connect(completed.append)
        worker.status.connect(lambda value,message:print(value,message,flush=True))
        worker.run()
        if failed:raise RuntimeError('; '.join(failed))
        if not completed:raise RuntimeError('Studio worker không hoàn thành.')
        if completed[0].get('failed') or completed[0].get('cancelled'):
            raise RuntimeError('Studio worker có ảnh lỗi hoặc bị dừng: '+json.dumps(completed[0],ensure_ascii=False))
        if completed[0].get('predicted')!=len(read_json(scene/'frames.json')):
            raise RuntimeError('Chưa dự đoán lại toàn bộ ảnh; không chấm lẫn mask cũ.')
        write_json(args.out/'worker_report.json',completed[0])
    # Reference scene/labels are deliberately unavailable to the worker above.
    labels=read_json(args.reference_scene/'labels.json');split=read_json(args.manifest)['split']
    records=read_json(scene/'frames.json');rows=[];panels=[]
    for index,record in enumerate(records):
        name=record['stem'];truth=cv2.imread(str(args.reference_scene/labels[name]['path']),0)>0
        before=cv2.imread(str(args.before_predictions/f'{name}.png'),0)
        after=cv2.imread(str(scene/'predictions'/f'{name}.png'),0)
        if before is None or after is None:raise ValueError(f'Thiếu mask trước/sau của {name}.')
        row=dict(name=name,partition=next(part for part,names in split.items() if name in names))
        for version,mask in (('before',before),('after',after)):
            pred=mask>0;hit=int((pred&truth).sum())
            row[version]=dict(iou=hit/max(1,int((pred|truth).sum())),precision=hit/max(1,int(pred.sum())),recall=hit/max(1,int(truth.sum())))
        rows.append(row)
        if index in (0,10,15,20,25,30,35,40,45,49):
            image=cv2.imread(str(scene/'color'/f'{name}.png'));yy,xx=np.nonzero(truth|(before>0)|(after>0))
            x0,x1=max(0,int(xx.min())-20),min(image.shape[1],int(xx.max())+21)
            y0,y1=max(0,int(yy.min())-20),min(image.shape[0],int(yy.max())+21)
            tiles=[image,cv2.cvtColor(np.uint8(truth)*255,cv2.COLOR_GRAY2BGR)]
            for mask in (before,after):
                pred=mask>0;overlay=image.copy();color=np.zeros_like(image)
                color[pred&truth]=[0,210,0];color[pred&~truth]=[0,0,255];color[~pred&truth]=[255,210,0]
                active=pred|truth;overlay[active]=np.uint8(.45*image[active]+.55*color[active]);tiles.append(overlay)
            strip=np.concatenate([cv2.resize(tile[y0:y1,x0:x1],(240,250)) for tile in tiles],axis=1)
            header=np.full((32,960,3),245,np.uint8)
            cv2.putText(header,f'{name} | RGB / GT / before / after | IoU {row["before"]["iou"]:.3f} -> {row["after"]["iou"]:.3f}',
                        (8,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,20,20),1,cv2.LINE_AA)
            panels.append(np.concatenate((header,strip),axis=0))
    summary={part:{version:float(np.mean([r[version]['iou'] for r in rows if part=='all' or r['partition']==part]))
                   for version in ('before','after')} for part in ('all','train','validation','test')}
    write_json(args.out/'report.json',dict(summary=summary,per_view=rows,scene=str(scene),checkpoint=str(args.checkpoint),
        inference_labels_used=False,selection='validation only; test labels were previously viewed diagnostic regressions',
        scope='same-object same-room capture; transductive multi-view features; not independent generalization'))
    write_image(args.out/'comparison.jpg',np.concatenate(panels,axis=0));print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
