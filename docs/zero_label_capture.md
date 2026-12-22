# Empty-table capture to object-ID training data

Use [the one-page capture checklist](d455_capture_checklist.md). This workflow uses only the existing local image, geometry and PyTorch libraries. The hardware command opens an OpenCV preview and requires a physically connected D455. No camera capture or training was run during implementation.

## Capture and label one object

The following example assumes the negotiated RGB image is 1280 × 720 and the tabletop contains pixel (640, 500). Choose the origin and table rectangle from your actual preview. Rectangles are x, y, width, height in original RGB pixels.

```bash
P=.venv/bin/python
"$P" -m transparent3d.capture_table_pair   --out data/scans/capture_glass01 --object-id glass01   --origin 640 500 --empty-seconds 30 --object-seconds 90   --interval 1.5 --radius 0.12 --height 0.25 --emitter 1

"$P" -m transparent3d.table_dataset mask   --source data/scans/capture_glass01/object   --reference data/scans/capture_glass01/empty   --object-id glass01 --partition train   --table-box 80 180 1120 520   --out outputs/experiments/capture_labels/glass01
```

The same camera connection spans both passes. RGB AE/AWB and gain are locked from measured values. Depth exposure/gain and emitter settings are fixed and restored on exit. BackgroundTracker estimates camera motion outside the workspace without invoking any segmentation model. Raw depth and poses are saved separately from masks. These poses are estimates with possible drift.

The object pass supplies its saved workspace ROI, or an optional --box can override that search rectangle. ORB matching uses only tabletop background outside a dilated object workspace. Up to 12 evenly spaced empty-table references are tried. The chosen view minimizes dense background residual plus reprojection RMS, independent of any labels. This replaces the old assumption that independently initialized passes have comparable camera centers.

Session intrinsics must match. Nonzero distortion is removed before estimating homographies, and masks and confidence are remapped to the original RGB raster for export. There must be at least 30 RANSAC inliers with spatial support, reprojection RMS no more than 1.5 px, at least 80% registered ROI coverage, sufficient sharpness and low dense background residual. Highly repetitive patterns may have low descriptor inlier ratios. Dense photometric verification is required in addition to geometric inliers.

SSIM, Sobel and corrected luminance differences detect the changed target, including opaque bottoms. Confidence covers warp support, inlier count, reprojection error and dense residual. Stable interior pixels can still be glass. They are marked unknown and ignored in losses, rather than labeled as background. Subtraction does not distinguish a newly added opaque distractor from the target. Preserve other objects across both passes.

Outputs include masks/, confidence/, float confidence NPZ files, overlays/, per-frame QC and rejected-frame reasons in session.json. labels.json records pseudo-label provenance. predictions.json permits overlay display. The derived session copies accepted color/ and depth_raw/ frames without linking back to originals and retains only accepted records in frames.json. source_frames.json retains the full record list. studio_geometry_ready is true only with at least three accepted records declaring valid poses. Neither this flag nor registration QC certifies physical pose or 3D accuracy.

For a single already rectified image pair, keep the existing standalone command and enable strict QC.

```bash
"$P" -m transparent3d.table_pair   --image occupied.png --reference empty.png   --box 500 150 280 480 --table-box 80 180 1120 520   --handheld --strict-qc --out outputs/experiments/table_pair_qc
```

Without --strict-qc this command retains its legacy behavior and labels its QC status as unverified. Session export always uses the strict path.

## Export a disjoint dataset

Repeat the capture and mask commands for each physical object. Assign train/val/blind before training, and use the same ID across repeat sessions. For the example below, glass01–glass05 are train, glass06 is val and glass07–glass08 are blind.

```bash
"$P" -m transparent3d.table_dataset export   --sessions     outputs/experiments/capture_labels/glass01     outputs/experiments/capture_labels/glass02     outputs/experiments/capture_labels/glass03     outputs/experiments/capture_labels/glass04     outputs/experiments/capture_labels/glass05     outputs/experiments/capture_labels/glass06     outputs/experiments/capture_labels/glass07     outputs/experiments/capture_labels/glass08   --out outputs/experiments/d455_capture_dataset

"$P" -m unittest tests.test_table_dataset -v
```

The exporter rejects cross-partition physical IDs, duplicate images and changed hashes. dataset.json stores absolute image, mask and confidence references and explicit train/val/blind lists. The optional trainer loader reads only train and val targets and rejects blind. Confidence below 0.6 is encoded as unknown and excluded from BCE, Dice, boundary and normal supervision. Boundary scoring also excludes an uncertain neighborhood. This is pseudo-label validation and cannot establish independent glass accuracy. Genuine blind evaluation requires separately verified reference labels or independent measurements.

## TTA and a prepared ablation

segmentation.tta_mode defaults to hflip. Set legacy_multiscale in a YAML override to reproduce flip plus scaling. Set none to restore the old single forward path for multitask checkpoints. No checkpoint tensors are changed. Both mask and multi-view cache keys include the runtime mode.

```yaml
base_config: default.yaml
segmentation:
  tta_mode: legacy_multiscale
```

The following commands are prepared for future use only. They were not run. Each is a 1200-step Run B recipe with identical data, seed and legacy TTA. The second disables only the native residual contribution. Boundary training remains active. Use fresh output directories. Capture validation has automatic targets and its metrics must be reported with that limitation.

```bash
"$P" -m transparent3d.train_real_edges outputs/experiments/d455_control   --run B --steps 1200 --device cuda --tta-mode legacy_multiscale   --dataset-manifest outputs/experiments/d455_capture_dataset/dataset.json   --ablation none

"$P" -m transparent3d.train_real_edges outputs/experiments/d455_no_residual   --run B --steps 1200 --device cuda --tta-mode legacy_multiscale   --dataset-manifest outputs/experiments/d455_capture_dataset/dataset.json   --ablation disable_native_residual
```

This isolates whether residual editing helps on the new captures. It does not add the Step 2 distance/context inputs. There is no automatic launch or registration as the default checkpoint.
