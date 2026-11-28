#!/usr/bin/env python3
"""Download and cache SAM 2.1 Small and Fast-FoundationStereo locally in models/ & third_party/."""

from __future__ import annotations

from pathlib import Path
import argparse
import subprocess
import sys

from huggingface_hub import hf_hub_download
from transformers import Sam2Model, Sam2Processor

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
THIRD_PARTY_DIR = ROOT / "third_party"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam2-only", action="store_true", help="Download only SAM 2.1 for multi-view RGB segmentation")
    args = parser.parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    THIRD_PARTY_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Download Meta SAM 2.1 Small (Apache-2.0, native HuggingFace transformers)
    sam2_id = "facebook/sam2.1-hiera-small"
    print(f"[1/3] Downloading {sam2_id} into {MODELS_DIR} ...")
    Sam2Processor.from_pretrained(sam2_id, cache_dir=str(MODELS_DIR))
    Sam2Model.from_pretrained(sam2_id, cache_dir=str(MODELS_DIR))
    print(f"  -> Cached {sam2_id} successfully.")

    if args.sam2_only:
        return 0

    # 2. Clone NVlabs/Fast-FoundationStereo repository into third_party/
    ffs_repo = THIRD_PARTY_DIR / "Fast-FoundationStereo"
    if not (ffs_repo / "core").exists():
        print(f"[2/3] Cloning NVlabs/Fast-FoundationStereo into {ffs_repo} ...")
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/NVlabs/Fast-FoundationStereo.git",
                str(ffs_repo),
            ],
            check=True,
        )
    else:
        print(f"[2/3] {ffs_repo} already exists.")

    # 3. Download Fast-FoundationStereo 23-36-37 weights (highest accuracy variant)
    ffs_weights_dir = MODELS_DIR / "fast_foundation_stereo"
    ffs_weights_dir.mkdir(parents=True, exist_ok=True)
    print(f"[3/3] Downloading Fast-FoundationStereo 23-36-37 weights into {ffs_weights_dir} ...")
    for rel_file in [
        "foundationstereo/23-36-37/cfg.yaml",
        "foundationstereo/23-36-37/model_best_bp2_serialize.pth",
    ]:
        p = hf_hub_download(
            repo_id="Miayan/stereo-matching-weights",
            filename=rel_file,
            local_dir=str(ffs_weights_dir),
        )
        print(f"  -> {p}")

    print("[DONE] All SOTA models cached locally.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
