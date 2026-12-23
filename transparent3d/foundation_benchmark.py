"""Read-only RGB regression comparison on local TORM and reviewed D455 images."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from transparent3d.config import ROOT, load_config, select_device
from transparent3d.foundation_segmentation import FoundationSegmenter, file_digest, mask_overlay
from transparent3d.mask_benchmark import metrics, summarize
from transparent3d.scene import read_json, write_json, write_image
from transparent3d.segmentation import LearnedSegmenter


def preview(image, text, width=426):
    resized = cv2.resize(image, (width, round(width*image.shape[0]/image.shape[1])))
    panel = cv2.copyMakeBorder(resized, 0, 28, 0, 0, cv2.BORDER_CONSTANT, value=(30, 24, 18))
    cv2.putText(panel, text, (5, panel.shape[0]-9), cv2.FONT_HERSHEY_SIMPLEX, .43, (245, 245, 245), 1, cv2.LINE_AA)
    return panel


def run(args):
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('Use a fresh benchmark output directory.')
    select_device(args.device); torch.set_num_threads(2); cv2.setNumThreads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    options = load_config(args.config)['segmentation']['foundation']
    foundation = FoundationSegmenter(options, args.device)
    own = LearnedSegmenter(args.checkpoint, args.device, tta_mode='hflip')
    cases = []
    if args.torm:
        for folder in sorted(args.torm.glob('RW*')):
            for index in args.torm_frames:
                cases.append({'name': f'{folder.name.split("_")[0]}_{index:02}',
                    'image': folder/f'exp_{index}.jpg', 'source': 'torm', 'roi': None, 'truth': None})
    if args.d455:
        labels = read_json(args.d455/'labels.json')
        for name in args.d455_frames:
            entry = labels.get(name, {})
            if entry.get('source') != 'manual' or entry.get('human_reviewed') is not True:
                raise ValueError(f'D455 label {name} has not been reviewed.')
            cases.append({'name': f'D455_{name}', 'source': 'd455',
                'image': args.d455/'color'/f'{name}.png', 'roi': args.d455/'roi'/f'{name}.png',
                'truth': args.d455/entry['path']})
    if not cases:
        raise ValueError('No local images selected.')
    raw_paths = {args.checkpoint}
    for case in cases:
        raw_paths.update(p for p in (case['image'], case['roi'], case['truth']) if p is not None)
    if args.d455:
        raw_paths.update(args.d455/p for p in ('frames.json', 'intrinsics.json', 'labels.json'))
    before = {str(p): file_digest(p) for p in sorted(raw_paths)}
    protocol = {'scope': 'development_regression_not_blind', 'reference_used_for_inference': False,
        'baseline': 'existing project checkpoint, canonical RGB/Sobel, sensor auxiliary channels explicitly zero',
        'foundation': 'Grounding DINO Tiny + SAM2.1 Large, automatic text, same per-image ROI',
        'options': options, 'model_signature': foundation.key,
        'own_checkpoint_sha256': before[str(args.checkpoint)], 'inputs_before': before,
        'torm_has_reference_masks': False, 'confidence_calibrated': False,
        'notes': ['D455 labels belong to a previously used development scene, not independent physical objects.',
                  'Failures are scored as empty predictions, included in D455 averages.']}
    write_json(args.out/'protocol.json', protocol)
    rows = []; sheets = {'d455': [], 'torm': []}
    for index, case in enumerate(cases, 1):
        image = cv2.imread(str(case['image']))
        if image is None:
            raise ValueError(f'Missing RGB {case["image"]}')
        roi = cv2.imread(str(case['roi']), 0) if case['roi'] else np.full(image.shape[:2], 255, np.uint8)
        if roi is None or roi.shape != image.shape[:2]:
            raise ValueError('ROI missing or incompatible.')
        start = time.monotonic()
        baseline, old_metadata = own.segment(image, roi, geometric=np.zeros((7, *roi.shape), np.float32))
        baseline_seconds = time.monotonic()-start
        row = {'name': case['name'], 'source': case['source'], 'image': str(case['image']),
            'baseline_seconds': baseline_seconds, 'baseline_foreground': int(np.count_nonzero(baseline))}
        destination = args.out/case['name']; error = None; start = time.monotonic()
        try:
            mask, metadata = foundation.segment(image, roi)
            np.savez_compressed(destination.parent/f'{case["name"]}_auxiliary.npz', **foundation.auxiliary)
            row.update(instance_count=metadata['instance_count'], metadata=metadata)
            write_image(destination/'foundation.png', mask)
        except (ValueError, RuntimeError) as exc:
            error = str(exc); mask = np.zeros(roi.shape, np.uint8)
            row.update(error=error, instance_count=0)
        row['foundation_seconds'] = time.monotonic()-start
        row['foundation_foreground'] = int(np.count_nonzero(mask))
        # Labels are read only by the score step after inference is finished.
        if case['truth']:
            truth = cv2.imread(str(case['truth']), 0)
            row['baseline_metrics'] = metrics(baseline, truth)
            row['foundation_metrics'] = metrics(mask, truth)
        write_image(destination/'baseline.png', baseline)
        old_text = 'Own RGB' + (f' IoU {row["baseline_metrics"]["iou"]:.3f}' if case['truth'] else '')
        new_text = 'Foundation' + (f' IoU {row["foundation_metrics"]["iou"]:.3f}' if case['truth'] else '')
        if error:
            new_text = 'FAILED - see report'
        panels = [preview(image, case['name']), preview(mask_overlay(image, baseline), old_text),
                  preview(mask_overlay(image, mask), new_text)]
        combined = np.concatenate(panels, axis=1)
        write_image(destination/'comparison.jpg', combined)
        sheets[case['source']].append(combined)
        rows.append(row); write_json(args.out/'results.json', {'protocol': protocol, 'rows': rows})
        print(json.dumps({k: row.get(k) for k in ('name', 'instance_count', 'foundation_seconds', 'error',
                                                 'baseline_metrics', 'foundation_metrics')}, ensure_ascii=False), flush=True)
    for source, panels in sheets.items():
        if panels:
            # Split contact sheets to avoid hiding thin boundaries in huge rasters.
            for chunk in range(0, len(panels), 8):
                write_image(args.out/f'{source}_comparison_{chunk//8+1}.jpg', np.concatenate(panels[chunk:chunk+8], axis=0))
    after = {name: file_digest(Path(name)) for name in before}
    reviewed = [r for r in rows if r['source'] == 'd455']
    summary = {'cases': len(rows), 'failures': sum('error' in r for r in rows),
        'inputs_and_own_checkpoint_unchanged': before == after,
        'd455': ({'scope': 'same_scene_development_regression_RGB_only', 'views': len(reviewed),
                  'baseline': summarize([r['baseline_metrics'] for r in reviewed]),
                  'foundation': summarize([r['foundation_metrics'] for r in reviewed])} if reviewed else None),
        'torm': {'views': sum(r['source'] == 'torm' for r in rows), 'iou_available': False},
        'foundation_median_seconds': float(np.median([r['foundation_seconds'] for r in rows])),
        'foundation_p95_seconds': float(np.percentile([r['foundation_seconds'] for r in rows], 95)),
        'cuda_peak_allocated_mb': torch.cuda.max_memory_allocated()/1024**2 if args.device == 'cuda' else None}
    write_json(args.out/'summary.json', summary)
    if before != after:
        raise RuntimeError('A protected input changed during benchmarking.')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--torm', type=Path)
    parser.add_argument('--d455', type=Path)
    parser.add_argument('--torm-frames', type=int, nargs='+', default=[0, 12, 24, 36])
    parser.add_argument('--d455-frames', nargs='+', default=[f'{i:04}' for i in range(10, 20)])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'models/transparent3d_mask_multitask.pt')
    parser.add_argument('--config', type=Path, default=ROOT/'configs/foundation.yaml')
    args = parser.parse_args(); print(json.dumps(run(args), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
