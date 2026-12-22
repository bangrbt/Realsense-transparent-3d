# Transparent3DMaskNet mask and boundary experiments

Use the existing virtual environment from the repository root. These experiments are opt-in. The default checkpoint, model selection gate, Studio layout and old scan folders stay unchanged. Choose an explicit checkpoint in Studio Tab 2 on a **copy of the session** to save predictions there. The commands below keep evaluation artifacts outside the input sessions. No downloads are required.

## Reproduce the run

The commands use Bash. Use a fresh output directory for each complete run. The original experiment used `outputs/experiments/mask_edges`. Limit BLAS and OpenMP threads when running several jobs on CPU.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
PY=.venv/bin/python
E=outputs/experiments/mask_edges_replay
M=models/transparent3d_mask_multitask.pt
T=data/public/transcg_completion_20261219
S4=data/public/transcg_new_scene4_20261219
C=outputs/experiments/btoge_single_canister_20261220/session
mkdir -p "$E" outputs/diagnostics

"$PY" -m transparent3d.mask_benchmark --root "$T/scene5" --checkpoint "$M" --out "$E/ablation5"
"$PY" -m transparent3d.mask_benchmark --root "$T/scene2" --checkpoint "$M" --out "$E/ablation2"
"$PY" -m transparent3d.edge_data --out "$E/data"
"$PY" -m transparent3d.train_edges --data "$E/data" --out "$E/train" --steps 800 --device cpu
N="$E/train/transparent3d_edges.pt"

run_mask_evaluation() {
    "$PY" -m transparent3d.eval_edges infer --root "$1" --source "$2" --checkpoint "$3" --baseline "$M" --out "$E/$4" &&
    "$PY" -m transparent3d.eval_edges score --out "$E/$4"
}

run_mask_evaluation "$E/data" val "$N" val2
run_mask_evaluation "$E/data" blind "$N" blind
run_mask_evaluation "$S4" public "$N" scene4
run_mask_evaluation "$T/scene5" public "$N" scene5
run_mask_evaluation "$C" session "$N" canister

"$PY" -m transparent3d.frozen_edges --root "$T/scene2" --checkpoint "$M" --out "$E/frozen"
F="$E/frozen/transparent3d_frozen_tta.pt"
if test -f "$F"
then
    run_mask_evaluation "$S4" public "$F" frozen_scene4
    run_mask_evaluation "$T/scene5" public "$F" frozen_scene5
    run_mask_evaluation "$C" session "$F" frozen_canister
fi

env QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
```

The diagnostic frozen checkpoint is written only when a flip ensemble wins on the published scene2 validation subset. Its learned tensors are identical to the local project's original checkpoint. No frozen weights enter the scratch training command. The frozen variant does not have a native crop network.

## Empty table without labels

For two equally sized images use either of the following. The handheld box is the workspace to exclude from feature matching, in original pixels. Adjust it to contain the entire object. The example filenames are placeholders.

```bash
.venv/bin/python -m transparent3d.table_pair --image occupied.png --reference empty.png --out outputs/experiments/fixed_pair
.venv/bin/python -m transparent3d.table_pair --image occupied.png --reference empty.png --box 300 100 640 500 --handheld --out outputs/experiments/handheld_pair
.venv/bin/python project.py auto-label-reference path/to/session --reference path/to/empty_session --handheld --out outputs/experiments/table_session
```

For a fixed camera the reference already occupies the same pixels. In handheld mode ORB uses points outside the object workspace in the occupied image. The empty reference contains no object. The matcher requires background correspondences spread over a plane, estimates the reference-to-occupied homography with RANSAC and masks invalid warps. SSIM and Sobel differences produce the change mask. Confidence reflects warp coverage, the inlier fraction and nearby residual failures. The reference method cannot distinguish an opaque change from glass or recover invisible boundaries on a textureless table. The resulting mask and confidence are pseudo-labels. No GrabCut or manual strokes are required.

## Geometry and training

* Coordinates are camera right, down and forward. World lengths and raw depth after scaling are in metres. The camera transform is `X_cam = R X_world + t`. Camera center is `-R.T @ t`. Distortion is applied to projections in raw frames. The unit camera normals reverse their x component under horizontal image reflection.
* D455 sessions use their recorded world-to-camera poses or a supplied corrected pose file. TransCG evaluation derives relative motion by agreement of publisher rigid transforms, estimates the table from raw depth and bounds the coarse grid by raw point percentiles. No pose agreement means no vote. Scene4 and scene2 lack a reliable support plane so the table residual and signed difference are unavailable. Canister uses supplied camera poses and the existing workspace around the measured table origin. Its projected labels enter scoring only. No printed pattern is decoded as a marker.
* The new model has independent randomly initialized coarse and fine networks. Local RGB and Sobel are computed at the input sampling scale. The homography residual is local normalized correlation weighted by texture and visibility. Depth includes missing measurements and signed measured-minus-plane distance clipped to ±0.3 m and divided by 0.3. The last three channels receive a factor of 0.5. Independent dropout probabilities are 0.4 for homography and 0.4 for the depth pair.
* The 96-pixel full-frame proposal produces half-open crop boxes padded by 18% per side. Predicted regions drive training crops. Stage 2 uses native pixels and a second 0.8 scale with mirrored inference. Coarse and frozen inference use a second 1.25 scale. The training loss combines weighted BCE, weighted soft Dice, 0.6 times weighted boundary BCE on a four-pixel band and 0.15 times masked cosine loss. Thin parts are detected by morphological opening and the end bands receive extra weight. Checkpoint selection uses 0.25 BF1@2 + 0.25 BF1@4 + 0.5 minimum validation IoU.
* The generator intersects rays with cylinders and boxes. Glass appearance approximates refraction and highlights. Surface normals, masks and visible opaque negatives come from the same analytic depth ordering. Only generated training targets enter gradient updates. The 42 object IDs have disjoint session and background seeds. Shape families repeat across splits. The blind test measures new synthetic instances, not new physical glass or a different renderer.
* Coarse votes use projected probabilities and camera quality. Saturation, low sharpness or bad pose QC remove donors. At least four donors and a translated baseline are required. Out-of-frame pixels abstain. Projected 3D component centers split touching proposals. A single union mask remains available for reconstruction. The separate 16-bit instance maps have per-view IDs and can misassign occlusions. Their IDs are not persistent object tracks.
* Post-processing requires high boundary probability for exterior snapping. It fills uncertain enclosed gaps supported by other predictions, suppresses broad uncertain leakage and small isolated components, and preserves high-confidence openings. The older calibrated contour support path also uses donor QC and a weighted distance percentile when rebuilding support. Its binary-only fallback cannot infer boundary confidence.

## Reading results

Each inference run saves before, raw, post and instance rasters plus a donor manifest and checkpoint hashes. Scoring reads targets separately and saves `scores.json` and overlays in before/raw/post order, with green reference edges and red predictions. Raw denotes the fine head after proposal selection, including any 3D crop separation, before edge snapping or mask correction. The coarse vote includes the target if it is an eligible donor. This is multi-view segmentation, not a leave-one-camera-out geometry test.

Metrics are equal-view means. Worst 5% averages the lowest ceil(0.05 N) IoUs. BF1 uses one-pixel inner contours including holes and bidirectional Euclidean pixel tolerance. Band recalls pool the first or last fifth of each connected target within a frame. They are indirect measures of thin feature recovery. Scene5 opaque FPR samples two small toy interiors per view chosen from RGB for evaluation only. Other real datasets have no dense opaque labels. The synthetic comparison gives the old model table residuals instead of its usual depth reprojection residual. Its baseline is therefore indicative only. Never interpret mask IoU or BF1 as surface accuracy in millimetres.
