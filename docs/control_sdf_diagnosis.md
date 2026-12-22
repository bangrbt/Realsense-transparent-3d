# Control learned-SDF isolation and read-only storage audit

This follow-up fits scene geometry only; it does not train MaskNet, acquire frames, download anything, change defaults or clean disk. Outputs use a new directory. The original `models/transparent3d_mask_multitask.pt`, legacy scans, prior reports, Studio and robot calibration remain unchanged.

## Exact reproduction

From the project root, use a **new** output root to replay:

```bash
P=.venv/bin/python
E=outputs/experiments/control_sdf_replay
env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 "$P" -m transparent3d.control_sdf "$E" prepare --device cuda
env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 "$P" -m transparent3d.control_sdf "$E" fit --device cuda --branches control control_no_edit control_hflip
env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 "$P" -m transparent3d.control_sdf "$E" score
"$P" -m transparent3d.diagnose_control_masks "$E/mask_diagnosis"
"$P" -m transparent3d.read_only_disk_audit --out "$E/disk_audit"
```

The completed run is `outputs/experiments/control_sdf_20261221`. Every fit branch and preparation/diagnostic directory refuses overwrite. Nothing is automatically removed. Fitting branches can be run individually with `--branches control`, `control_no_edit` or `control_hflip`.

`prepare` verifies sensor/checkpoint hashes and the exact cached control masks against the prior predicted-contour experiment. It loads the self-trained control checkpoint at `outputs/experiments/residual_isolation_20261221/control/B/transparent3d_real.pt` (selected step 400). It predicts an additional explicitly labeled hflip-only set, using the same prediction-derived 3D centers and native mask procedure as the prior evaluator, without post-consensus edits. Legacy cached masks stay byte-identical. If hflip is byte-identical, its fit is skipped and scoring reuses control; otherwise it receives its own full fit.

The complete resolved `FitConfig` is checked against `geometry/run_B/report.json`, and its declared fields against `geometry/protocol.json` from `residual_isolation_20261221`. This locks seed 17, 32→48 tetrahedral grids, 96→128 training image bounds, 600 SDF optimization iterations and 200 hull-initialization steps. All 104 immutable camera-from-world poses, K, metric workspace, and the 84/20 donor/held-out split remain the same. Bounds use the previous measured workspace with `auto_bounds=false`; no GT/reference-derived bounds or new view filters are introduced. Hull initialization uses the existing 10th percentile of inside distances; the separate contour-field routine uses a roughly 96th percentile of outside distances. They are different reconstruction routes.

Only `score` opens reference surfaces. It reuses the three previously fitted original_hflip, run_B and GT_diagnostic meshes, so no new GT-mask fitting is done. Point-to-triangle surface scoring uses 60k samples in each direction, seed 17, no alignment or rescaling, and source-world-Z bands `[20,90)` mm and `<20` mm. Watertightness and zero bad edges are topology checks, not dimensional-accuracy guarantees. Results include F1@1/2/5 mm and actual connected-component counts.

## Diagnose without fitting changes

`diagnose_control_masks` opens only cached predicted masks, RGB and sensor poses. It prints min/p5/p10/median mask area and zero-mask count, records all 104 per-view entries, and exports `worst8.png` and `coarse_z_support.csv`. Worst-view order uses missing support on a fixed workspace-center probe over z=20–90 mm, with smaller predicted area as tie breaker. The plot labels donors/held-out views explicitly. Yellow is the workspace axis, red is the prediction; there is no GT overlay.

Enclosed-hole counts and gaps in each prediction's own convex envelope are diagnostic proxies. A convex envelope also covers legitimate concavities and unrelated false-positive components; it must not be treated as a target mask. These probes never alter masks, choose fit bounds, drop donors or select parameters.

The current contour rule is **not a strict hard intersection**: sort valid signed distances, choose `valid-1-round(.04*(valid-1))`, average its adjacent three ranks, and require 75% valid observations. With 84 valid donors, indices 79,80,81 (zero-based) contribute. Five background votes can make all three selected values positive. Thus a modest rotating minority can erase a region even when most views support it. Do not describe this as an empty-view failure unless the measured masks are actually empty.

A conservative future experiment could require negative carving evidence to agree across distinct camera-azimuth sectors and let low-confidence/disagreeing observations abstain. This criterion is **not implemented or tuned here**; it needs independent validation and must abstain from claiming geometry when evidence is insufficient. Globally deleting small-area masks is not justified by the present audit.

## Read-only storage review

The audit runs `df -h`, byte-accurate `df`, `du` on project outputs/data/environment/models and caches, `findmnt`, and `lsblk`. Commands, exit codes, sizes and mount information are saved in `disk_audit/audit.json`; no deletion, move, filesystem repair or mount operation is performed. Directory sizes include their descendants: do not add cache and experiment subtotals again to their parent `outputs` total.

Review generated `outputs/.cache/material_features_v1` (derived training features) and `outputs/.cache/real_edges_reference_interrupted` first if considering manual cleanup. Confirm provenance and that no process depends on them before any future removal. Preserve original captures, labels, `frames.json`, prior reports and checkpoint provenance. `.venv` is the active runtime and should be preserved unless deliberately rebuilding the environment. Experiment previews can be inspected for reproducibility, but directory names alone do not prove duplication.

There is no additional mounted persistent data volume with verified spare capacity. `/mnt` and `/media` are currently on the same root filesystem; tmpfs is RAM-backed, not durable dataset storage. `lsblk` lists unmounted NTFS partitions, but their **capacity is not free space**. Manually mount/check only a partition you own and understand, or use an external SSD, then run `df -h /chosen/mount`. No partition was mounted or modified by this task. The 14 archive sizes are not locally known; budget for archives plus retained RGB/Dt/masks and outputs before acquiring data separately.

## Verification

```bash
env QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
env QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest tests.test_core.CoreTests.test_custom_cuda_renderer_backpropagates -v
sha256sum models/transparent3d_mask_multitask.pt
```

Required default SHA-256: `697316946b45f40a41f32b2eecd800b8621189e2c29acde488c6c6dd7e92a19c`.
