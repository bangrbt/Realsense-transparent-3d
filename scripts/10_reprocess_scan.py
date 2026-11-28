#!/usr/bin/env python3
"""Reprocess a saved scan into a separate output folder without using a camera."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import cv2
import numpy as np
import open3d as o3d
import yaml
from PySide6.QtCore import QCoreApplication

from src.gui.workers import ProcessingWorker, load_scan_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--masks-dir", type=Path, help="Optional folder of edited PNG silhouettes named by frame stem")
    parser.add_argument("--classical-only", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if args.masks_dir is not None and not args.masks_dir.is_dir():
        parser.error("--masks-dir must be an existing directory")
    app = QCoreApplication([])
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    if args.device:
        cfg["depth_restoration"]["device"] = args.device
    try:
        intr, records, samples = load_scan_samples(args.scan_dir, cfg, args.masks_dir)
    except (OSError, ValueError, KeyError) as exc:
        print(exc, file=sys.stderr)
        return 1
    if not samples:
        print("Phiên quét chưa có khung hình.", file=sys.stderr)
        return 1
    worker = ProcessingWorker(cfg, samples, intr, selected_idx=len(samples) - 1,
                              use_deep_model=not args.classical_only)
    results, errors = [], []
    worker.progressUpdated.connect(lambda percent, message: print(f"{percent:3d}% {message}", flush=True))
    worker.finishedSuccess.connect(results.append)
    worker.failedError.connect(errors.append)
    worker.run()
    if errors:
        print(errors[0], file=sys.stderr)
        return 1
    result = results[0]
    mesh = result["mesh"]
    if mesh is None or not len(mesh.vertices):
        print("Không dựng được mesh. Kiểm tra mặt nạ và tư thế camera.", file=sys.stderr)
        return 1
    out = args.out_dir or args.scan_dir / "results_3d" / datetime.now().strftime("review_%Y%m%d_%H%M%S_%f")
    if out.resolve() == args.scan_dir.resolve():
        parser.error("--out-dir must differ from --scan-dir")
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("masks_refined", "depth_restored", "overlays"):
        (out / sub).mkdir(exist_ok=True)

    used = set(result["used_views"])
    for sample in samples:
        if sample.restoration is not None and sample.label in used:
            depth_file = np.clip(np.rint(sample.restoration.depth_restored_m * 1000), 0, 65535).astype(np.uint16)
            cv2.imwrite(str(out / "depth_restored" / f"{sample.label}.png"), depth_file)
        if sample.features is not None:
            cv2.imwrite(str(out / "masks_refined" / f"{sample.label}.png"), sample.features.transparent_mask)
            cv2.imwrite(str(out / "overlays" / f"{sample.label}.png"), sample.features.vis_overlay)
    if not (o3d.io.write_triangle_mesh(str(out / "mesh_restored.ply"), mesh)
            and o3d.io.write_triangle_mesh(str(out / "mesh_restored.obj"), mesh)
            and o3d.io.write_point_cloud(str(out / "pointcloud_restored.ply"), result["pcd"])):
        raise OSError(f"Không xuất được mô hình trong {out}")
    refined = [dict(record, T_cam_from_world=(sample.processing_pose if sample.processing_pose is not None
                                             else sample.T_cam_from_world).tolist())
               for record, sample in zip(records, samples)]
    (out / "frames_refined.json").write_text(json.dumps(refined, indent=2), encoding="utf-8")
    refinement = result.get("pose_refinement")
    quality = result["diagnostics"]
    report = {
        "source": str(args.scan_dir), "views": len(samples),
        "used_views": result["used_views"], "rejected_views": result["rejected_views"],
        "height_cm_estimate": result["height_cm"], "width_cm_estimate": result["diameter_cm"],
        "vertices": len(mesh.vertices), "triangles": len(mesh.triangles), "watertight": mesh.is_watertight(),
        "method": quality.get("method", result["active_sample"].restoration.mode_used),
        "pose_refinement_accepted": bool(refinement and refinement.accepted),
        "held_out_alignment_before_mm": refinement.before_mm if refinement and refinement.constraints else None,
        "held_out_alignment_after_mm": refinement.after_mm if refinement and refinement.constraints else None,
        "quality": {key: value for key, value in quality.items()
                    if key not in ("used_indices", "rejected_indices", "method")},
        "note": "Depth maps in multiview are mesh reprojections. IoU and estimated dimensions are not ground-truth accuracy.",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Saved: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
