"""Package two project RGB checkpoints sharing a supervised training split."""
import argparse
import hashlib
from pathlib import Path
import shutil
import sys

import torch
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transparent3d.scene import read_json, write_json
from transparent3d.segmentation import LearnedSegmenter, roi_bounds
from transparent3d.public_scene_adaptation import load_examples


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def combine(coarse, fine, output):
    reports = [read_json(path/'training_report.json') for path in (coarse, fine)]
    protocols = [r['protocol'] for r in reports]
    for key in ('split', 'source_sha256', 'scope'):
        if protocols[0][key] != protocols[1][key]:
            raise ValueError('Hai lượt phải cùng nguồn và cách chia tập.')
    paths = [p/'transparent3d_mask_public_scene.pt' for p in (coarse, fine)]
    if any(digest(path) != r['checkpoint_sha256'] for path,r in zip(paths,reports)):
        raise ValueError('Checkpoint khác báo cáo huấn luyện.')
    if protocols[1]['initialization']['sha256'] != digest(paths[0]):
        raise ValueError('Model chi tiết phải được học tiếp từ model gốc.')
    base, state = [torch.load(p, map_location='cpu', weights_only=True) for p in paths]
    state['coarse_rgb_checkpoint'] = base
    state.pop('validation_iou', None)
    output.mkdir(parents=True, exist_ok=False)
    root = fine/'studio_session'
    provenance = read_json(root/'adaptation_provenance.json')
    source = Path(provenance['source'])
    session = output/'studio_session'
    folder = session/'segmentation_model'
    folder.mkdir(parents=True)
    path = folder/'transparent3d_mask_contour.pt'
    torch.save(state, path)
    predictor = LearnedSegmenter(path, 'cpu')
    rows = load_examples(source, protocols[1]['split']['validation'], read_json(source/'labels.json'))
    scores = []
    for row in rows:
        # Restore the full ROI, so padding is applied only once by the predictor.
        name = row['name']+'.png'
        rgb = cv2.imread(str(source/'color'/name))
        roi = cv2.imread(str(source/'roi'/name), 0)
        mask, _ = predictor.segment(rgb, roi)
        x,y,u,v = roi_bounds(roi)
        pred = mask[y:v,x:u] > 0
        truth = row['mask'] > 0
        scores.append((pred & truth).sum()/max(1,(pred | truth).sum()))
    validation = float(np.mean(scores))
    if validation < max(r['validation']['mean_iou'] for r in reports):
        raise ValueError('Điểm validation giảm, giữ phiên cũ.')
    for name in ('color','depth_raw','roi'):
        shutil.copytree(root/name, session/name)
    for name in ('frames.json','frames_source_original.json','workspace.json','intrinsics.json','source_provenance.json'):
        shutil.copy2(root/name, session/name)
    manifest = read_json(root/'segmentation_model.json')
    manifest.update(sha256=digest(path), validation_iou=validation, checkpoint=str(path.relative_to(session)))
    provenance.update(checkpoint_sha256=digest(path), parents=[str(p) for p in paths],
                      parent_sha256=[digest(p) for p in paths], fusion='mean_two_scale_flip_rgb',
                      previously_examined_holdout=True, validation_iou=validation)
    write_json(session/'segmentation_model.json', manifest)
    write_json(session/'adaptation_provenance.json', provenance)
    print(validation, session)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('coarse','fine','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    combine(args.coarse,args.fine,args.output)
