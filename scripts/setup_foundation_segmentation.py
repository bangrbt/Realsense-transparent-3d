#!/usr/bin/env python3
"""Explicitly download official segmentation assets, pin revisions and hash files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'outputs/.cache/foundation_models')
    parser.add_argument('--detector-revision', default='a2bb814dd30d776dcf7e30523b00659f4f141c71')
    parser.add_argument('--segmenter-revision', default='665f8e2ad61cf5f53d65644ff27c8ee525124610')
    args = parser.parse_args()
    os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    from huggingface_hub import HfApi, snapshot_download
    from transparent3d.scene import write_json
    args.out.mkdir(parents=True, exist_ok=True)
    models = {}
    for role, repo, revision in (('detector', 'IDEA-Research/grounding-dino-tiny', args.detector_revision),
                       ('segmenter', 'facebook/sam2.1-hiera-large', args.segmenter_revision)):
        info = HfApi().model_info(repo, revision=revision)
        destination = args.out/role
        print(f'Downloading {repo}@{info.sha} -> {destination}', flush=True)
        snapshot_download(repo_id=repo, revision=info.sha, local_dir=destination,
            allow_patterns=['*.json', 'model*.safetensors', '*.txt', '*.model', 'merges*', 'vocab*', 'LICENSE*', 'README.md'],
            max_workers=3)
        files = {str(p.relative_to(destination)): sha256(p) for p in sorted(destination.rglob('*'))
                 if p.is_file() and '.cache' not in p.relative_to(destination).parts}
        if not any(name.endswith('.safetensors') for name in files):
            raise RuntimeError(f'No safetensors weights available for {repo}')
        models[role] = {'repo_id': repo, 'revision': info.sha, 'path': role,
                        'license': 'Apache-2.0', 'files': files}
    manifest = {'format': 'transparent3d-foundation-assets-v1', 'models': models,
                'pretrained_weights_used': True, 'inference_uploads_images': False}
    write_json(args.out/'manifest.json', manifest)
    print(json.dumps({'manifest': str(args.out/'manifest.json'),
                      'models': {k: v['revision'] for k, v in models.items()}}, indent=2))


if __name__ == '__main__':
    main()
