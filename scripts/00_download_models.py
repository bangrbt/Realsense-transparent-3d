#!/usr/bin/env python3
"""Tải trước và kiểm tra mô hình học sâu Depth Anything V2 trên GPU CUDA."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.depth_restore import TransparentDepthRestorer


def main() -> int:
    with open(ROOT / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    t0 = time.time()
    restorer = TransparentDepthRestorer.from_config(cfg, use_deep_model=True)
    dummy_bgr = np.full((480, 848, 3), 128, dtype=np.uint8)
    pred = restorer.predict_relative_depth(dummy_bgr)
    dt = time.time() - t0
    print(
        f"[OK] Đã tải & chạy thử {restorer.hf_model_id} trên {restorer.device} "
        f"| Output shape={pred.shape} | Thời gian={dt:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
