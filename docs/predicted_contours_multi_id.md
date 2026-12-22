# Predicted contour fields and locked multi-ID training

Run from the repository root with `.venv/bin/python`. Keep the original checkpoint and all existing scan/report paths. No command below changes Studio or robot calibration. Generated data, predictions and weights stay outside Git.

## Reproduce the 0.8 mm predicted-mask experiment

```bash
P=.venv/bin/python
E=outputs/experiments/predicted_contours_replay
"$P" -m transparent3d.predicted_contours "$E" run
"$P" -m transparent3d.predicted_contours "$E" score
```

`run` refuses an existing output directory and reads frozen predicted masks from `residual_isolation_20261221`. It verifies all 104 poses, intrinsics, workspace, checkpoint fingerprints and the control step 400. Control weights are `outputs/experiments/residual_isolation_20261221/control/B/transparent3d_real.pt`; `control_no_edit` uses cached predictions made with exactly those weights and residual bound zero. Each branch derives fine bounds from its own predicted-mask coarse hull with the previous 12 mm padding. Geometry uses 84 donor views; 20 held-out views are retained in the protocol. Field spacing is 0.8 mm, Gaussian sigma 1, and both modes use the same floor and extraction. Empty hulls are failures, never repaired using reference geometry.

Only the separate `score` action opens the publisher reference and the cached diagnostic GT mesh. Distances use 60,000 uniformly sampled points per direction, seed 17, actual point-to-triangle distance, no alignment/rescaling. Regional distances select samples by their source world Z in mm. F1 thresholds are 1/2/5 mm. Bad edges include boundaries and nonmanifold edges. All render panels use identical metric orthographic projection.

## Inspect existing local data

```bash
P=.venv/bin/python
M=outputs/experiments/multi_id_pipeline_20261221
"$P" -m transparent3d.audit_keypose --roots /home/anhbang /tmp /mnt /media --out "$M/disk_inventory_verified.json"
"$P" -m transparent3d.multi_id_data prepare --keypose-root data/public/keypose_full --out "$M/manifest_final.json"
```

An incomplete manifest is valid as an inventory, with `ready: false`. The trainer refuses it before constructing a network, creating its output directory or loading any training targets. Do not run the old three-scene fallback. The available local base has 120 training frames (70 scene1/3/4 + 50 manually confirmed D455 bottle), 20 scene2 validation frames, and no new blind frames.

## Manual data acquisition — not executed by this task

The publisher documents per-object archives and the RGB/Dt/mask layout in its [KeyPose README](https://github.com/google-research/google-research/blob/master/keypose/README.md). Use data archives only. The ingest command retains only left RGB, transparent `Dt` and binary mask files; it excludes opaque `Do`, CAD, calibration text, code and weights. All 40 texture/pose sequences must contain valid matched triplets for every requested ID. Depth remains in publisher-native units and is not a model input; no assumed metric conversion or normal targets are fabricated.

The project disk currently has about 4.8 GiB free. Choose storage with enough space for archives, retained triplets and training outputs; do not delete existing sessions. Set `ARCHIVES` to your chosen directory before running these manual commands. If a publisher URL fails, stop and obtain access from the publisher.

```bash
ARCHIVES=/path/to/your/keypose_archives
mkdir -p "$ARCHIVES"
for id in bottle_1 bottle_2 cup_0 mug_1 mug_2 mug_3 heart_0 tree_0 cup_1 mug_4 ball_0 mug_0 mug_5 mug_6; do
  curl --fail --location --retry 3 --output "$ARCHIVES/$id.zip" "https://storage.googleapis.com/keypose-transparent-object-dataset/$id.zip"
done

P=.venv/bin/python
"$P" -m transparent3d.multi_id_data ingest --archives "$ARCHIVES"/*.zip --out data/public/keypose_full
"$P" -m transparent3d.multi_id_data prepare --keypose-root data/public/keypose_full --out outputs/experiments/multi_id_pipeline_20261221/manifest_full.json
```

For an already extracted official data directory, replace `--archives ...` with `--sources /path/to/existing/keypose/data`. Ingest refuses existing destinations, duplicate members, path traversal and symlinks. Manifest construction rejects incomplete/invalid rasters, duplicate decoded RGBs, cross-split physical IDs and opaque depth. Fetching training/validation samples verifies hashes again. Blind target loading is blocked during training.

| Role | Required IDs |
|---|---|
| Train | scene1/3/4, locked physical D455 bottle (50 confirmed frames), KeyPose bottle_1/2, cup_0, mug_1/2/3, heart_0, tree_0 |
| Validation | scene2, KeyPose cup_1 and mug_4 |
| Blind | KeyPose ball_0, mug_0/5/6 |
| Existing regression/test roles, unchanged | bottle_0, scene5, Canister, ClearGrasp cup |

NeTO dog and the 21/5-pair unlabeled bottle sessions and 17-pair cup session are excluded. Scene2 only has a multi-object union mask, so validation has **three equally weighted groups**, not separate instance scores for its three objects. Selection is the mean across these groups of `(BF1@2 + BF1@4 + Worst-5% IoU) / 3`. No blind/regression metric participates.

## Train and evaluate after the complete cohort is present

```bash
P=.venv/bin/python
MANIFEST=outputs/experiments/multi_id_pipeline_20261221/manifest_full.json
TRAIN=outputs/experiments/multi_id_run_b
EVAL=outputs/experiments/multi_id_blind_regression
"$P" -m transparent3d.train_multi_id --manifest "$MANIFEST" --out "$TRAIN" --steps 1200 --device cuda --coarse-window 512
"$P" -m transparent3d.eval_multi_id infer --manifest "$MANIFEST" --checkpoint "$TRAIN/transparent3d_multi_id.pt" --out "$EVAL" --device cuda
"$P" -m transparent3d.eval_multi_id score --manifest "$MANIFEST" --out "$EVAL"
```

This keeps Run B's self-written two-stage network, 192 px coarse inputs, 144 px native tiles, bounded residual 1.5, hflip inference, losses, optimizer, cosine schedule and 25% procedural training mix. Depth/homography channels are zero throughout. Real groups are sampled uniformly, so large KeyPose objects cannot dominate by frame count. The one input-sampling option is fixed 512 px windows independent of labels: a 38–42 px object becomes about 14–16 px on the coarse input rather than 6 px. Inference blends fixed-window probabilities with the full-frame probability (75%/25%). `--coarse-window 0` restores the previous full-frame input behavior. This preprocessing is recorded in checkpoint metadata; old checkpoints default to zero. Its real accuracy remains unmeasured until full data are available.

The separate inference and scoring commands prevent blind masks from reaching prediction. Scores include per-object IoU, worst-5%, BF1@2/4, glass FN and top/bottom recall, plus titled overlays (green GT, red prediction); opaque FP remains unavailable without opaque labels. Evaluation runs the original checkpoint and candidate identically on the four new blind IDs and the existing regressions. No default replacement occurs automatically.

```bash
env QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest tests.test_core.CoreTests.test_custom_cuda_renderer_backpropagates -v
sha256sum models/transparent3d_mask_multitask.pt
```

Required original SHA-256: `697316946b45f40a41f32b2eecd800b8621189e2c29acde488c6c6dd7e92a19c`.
