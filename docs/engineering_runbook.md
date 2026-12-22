# Transparent3D: safe reconstruction, D455 pilot and multi-ID handoff

Run commands from the project root. Existing scans, reviewed labels, checkpoints and reports are preserved. The commands below do not download anything; capture and training commands are instructions for a future operator, not actions performed during the engineering pass.

## 1. Normal reconstruction: default auto routing

```bash
P=.venv/bin/python
SCAN=data/scans/your_session
OUT=outputs/experiments/your_session_auto
"$P" project.py reconstruct "$SCAN" --out "$OUT" --device cuda --allow-estimated-poses
```

Replace `your_session` with an existing sensor session. Omit `--allow-estimated-poses` for calibrated poses. Use a fresh output directory outside the source scan. The command reads RGB, original depth as sensor features, K, sensor pose records and measured workspace. It does not read manual targets, CAD, projected reference masks or session-model overrides. Default checkpoint is unchanged; new predictions are written under the new output root. Distorted sensor rasters are rectified together with masks before pinhole geometry.

`--geometry-mode auto` is the default for this CLI. It checks donor support only (held-out masks are excluded): at least 12 donor views and six of eight azimuth sectors, nonempty coarse hull, vertical support continuity, low within-row mask gaps and low disagreement between legacy and sector fields. A one-voxel shell is ignored for aliasing. Policy constants are recorded in `routing.json`; they were fixed using synthetic fixtures before Canister evaluation.

When the gate passes, the router attempts an isotropic 0.8 mm contour field. Round-slice stabilization is OFF. A failed or disconnected/nonwatertight/self-intersecting contour candidate falls back to learned SDF. Under disagreement, fallback is the fixed safe 32→48 grid, seed 17, 200 hull-init steps and 600 SDF iterations; metadata includes the resolved settings. This is a safe baseline, not a guarantee that missing observation evidence becomes correct geometry. Empty input foreground produces an explicit insufficient-evidence error, never a fabricated object.

Options:

```bash
"$P" project.py reconstruct "$SCAN" --out outputs/experiments/explicit_sdf --geometry-mode learned_sdf --device cuda --allow-estimated-poses
"$P" project.py reconstruct "$SCAN" --out outputs/experiments/explicit_contour --geometry-mode contour_field --consensus-mode rank_trim --device cuda --allow-estimated-poses
"$P" project.py reconstruct "$SCAN" --out outputs/experiments/sector_experiment --geometry-mode contour_field --consensus-mode sector_agreement --device cuda --allow-estimated-poses
```

`--contour-on` explicitly enables legacy near-circular stabilization in the standalone contour route. `--geometry-mode legacy` retains the configured SDF optimization recipe; it still uses the sensor-only loader to avoid implicit manual-target use. The legacy `refine(..., stabilize=True)` Python API retains round-slice behavior explicitly. Existing Studio layout and direct Studio algorithm calls are unchanged; the new routing default applies to `project.py reconstruct`.

The optional sector rule takes a median signed distance within each of eight azimuth sectors and requires positive/background agreement from two sectors separated by at least 90 degrees. Unknown observations abstain. It is robust to some rotating mask gaps, but can bloat erroneous contours and cannot recover cavities hidden in every silhouette. It remains opt-in: on Canister it was worse than learned SDF despite improving over legacy contour fields. No Canister threshold tuning was performed.

## 2. D455 glass01 pilot with table-light suppression

Capture is optional future hardware work. In the SDK preview choose the pixel coordinates `(U,V)` of the empty-table world origin; enter them explicitly. AE/AWB/color gain, depth exposure/gain and emitter are locked across both passes; original depth is saved. No markers are detected or used.

```bash
P=.venv/bin/python
PAIR=data/scans/glass01_pair
read -r -p 'Empty-table origin pixel U V: ' U V
"$P" -m transparent3d.capture_table_pair --out "$PAIR" --object-id glass01 --origin "$U" "$V" --empty-seconds 30 --object-seconds 60 --interval 1 --radius 0.12 --height 0.25 --emitter 1
```

Choose a rectangular table area `(X,Y,W,H)` in the actual image that contains valid flat-table texture. Saved workspace ROIs exclude the object when estimating ORB registration. Do not invent image coordinates or reuse those of another resolution.

```bash
read -r -p 'Table rectangle X Y W H: ' X Y W H
LABELS=outputs/experiments/glass01_auto_labels
"$P" -m transparent3d.table_dataset mask --source "$PAIR/object" --reference "$PAIR/empty" --out "$LABELS" --object-id glass01 --partition train --table-box "$X" "$Y" "$W" "$H" --suppress-table-light
"$P" project.py reconstruct "$LABELS" --masks-dir "$LABELS/masks" --out outputs/experiments/glass01_auto_3d --geometry-mode auto --device cuda --allow-estimated-poses
```

The suppression is opt-in and combines smooth luminance gain, chromaticity invariance, local correlation and gradient agreement against registered empty RGB. It reduces soft illumination-only changes on textured flat table, while opaque white material fails texture agreement and is retained. Suppressed or ambiguous pixels remain unknown with confidence <0.6; they are not taught as definite background. Confidence maps carry into geometry as `valid_mask`, so unknown pseudo-label holes do not carve the object.

Registration QC checks spatial inliers, RMS, coverage, blur and dense residuals. Rejected views remain rejected with reasons. A passing registration is not confirmation of a complete glass silhouette; inspect confidence overlays and physical dimensions independently. Textureless table, saturation, parallax or indistinguishable material/illumination can remain unresolved.

One pilot object is insufficient for disjoint training. Collect independent physical objects for train/val/blind (for example glass01 train, glass02 val, glass03 blind), export their accepted pseudo-label sessions, and preserve their roles permanently:

```bash
"$P" -m transparent3d.table_dataset export --sessions outputs/experiments/glass01_auto_labels outputs/experiments/glass02_auto_labels outputs/experiments/glass03_auto_labels --out outputs/experiments/d455_disjoint_dataset
"$P" -m transparent3d.pipeline_handoff --data-root data/scans --out-root outputs/experiments/d455_multi_id_run --dataset outputs/experiments/d455_disjoint_dataset/dataset.json
```

Add `--execute --device cuda` only when ready. This trains a new candidate without changing the default; pseudo-label metrics are agreement measures, not independent ground truth. Source hashes, duplicate RGB and cross-object/split leaks are checked. The 21/5-pair unlabeled bottle sessions, 17-pair contaminated cup session and NeTO dog are excluded.

## 3. Full KeyPose on spacious storage: preflight then one-command handoff

Place already acquired official RGB L / transparent Dt / mask triplets under your chosen storage, with all 40 texture/pose sequences per each of these 14 IDs:

| Role | KeyPose IDs |
|---|---|
| Train | bottle_1, bottle_2, cup_0, mug_1, mug_2, mug_3, heart_0, tree_0 |
| Val | cup_1, mug_4 |
| Blind | ball_0, mug_0, mug_5, mug_6 |

Expected layout is `DATA/bottle_1/texture_0_pose_0/000000_L.png`, matching `_Dt.exr`, `_mask.png`, etc. No external model/weight is imported. Optional local archive import (no network) checks allowed members and estimated uncompressed size before writing:

```bash
P=.venv/bin/python
DATA=/path/to/spacious_drive/keypose_rgb_dt_masks
OUT=/path/to/spacious_drive/transparent3d_multi_id_run
df -h "$(dirname "$DATA")" "$(dirname "$OUT")"
# Only if data are still in existing archives and DATA does not exist:
# "$P" -m transparent3d.multi_id_data ingest --archives /path/to/local_archives/*.zip --out "$DATA"
"$P" -m transparent3d.pipeline_handoff --data-root "$DATA" --out-root "$OUT"
"$P" -m transparent3d.pipeline_handoff --data-root "$DATA" --out-root "$OUT" --execute --device cuda --steps 1200
```

The first call is read-only readiness. The second runs validated prepare → train → inference → downstream Canister regression 3D fit → separate 2D/3D scores. There is no three-scene fallback or automatic download. Checkpoints are selected only by equal-weight validation groups, `(BF1@2 + BF1@4 + Worst-5% IoU)/3`; scene2 is a union-mask group, plus cup_1 and mug_4. Blind and regression scores cannot select the checkpoint. A missing boundary score on sparse pseudo-labels contributes zero and is explicitly reported unavailable.

The real base is locked scene1/3/4 plus the 50 confirmed D455 bottle frames; scene2 remains validation. No bottle_0, scene5, Canister, ClearGrasp cup or blind ID enters train/selection. Existing procedural train data supply 25% synthetic mix; `--background-bars` and `--base-mat-clutter` are enabled by handoff, or individually available in `train_multi_id`. They modify background only and retain label 0. Depth/homography stay OFF, native input sampling and self-written Run B architecture stay compatible.

`statvfs` checks actual free bytes on both data and output destinations before any mutation; default minimum reserves are 8 GiB each, not an estimate of complete dataset size. The guard adds both reserves when paths share a filesystem, so the same free bytes cannot be counted twice. Existing archive ingest adds exact uncompressed members plus a 1 GiB reserve. Adjust the explicit minimum reserve upward for your workload; the guard does not know future archive sizes. It refuses a 4.43 GiB disk with exact available/required bytes. In the latest measurement this root volume has about 15 GiB available; all 14 IDs are also still absent. No NTFS volume was mounted or modified, and no file deleted.

## 4. Reproduce verification and engineering regression

```bash
P=.venv/bin/python
env QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 "$P" -m unittest discover -s tests -v
env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 "$P" -m unittest tests.test_core.CoreTests.test_custom_cuda_renderer_backpropagates -v
sha256sum models/transparent3d_mask_multitask.pt

E=outputs/experiments/engineering_pass_replay
env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 "$P" -m transparent3d.engineering_evaluation "$E" fit --device cuda
env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 "$P" -m transparent3d.engineering_evaluation "$E" score
```

Regression preserves the old 104 poses/K/workspace, 84/20 split, seed 17 and 32→48/600/200 schedule. Geometry policy hashes are frozen before fitting; score refuses policy changes. GT_diagnostic and GT_contour_off are existing fitted ceiling meshes read only by the score action. No GT masks are refitted. Results and labeled renders live in the fresh experiment root; previous reports are never rewritten.

Expected default SHA-256: `697316946b45f40a41f32b2eecd800b8621189e2c29acde488c6c6dd7e92a19c`.
