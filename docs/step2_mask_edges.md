# Higher resolution and global tile context

Run from the project root with existing data. Choose a fresh output folder for a replay. The default checkpoint is never overwritten.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 QT_QPA_PLATFORM=offscreen
P=.venv/bin/python
E=outputs/experiments/step2_edges_replay
mkdir -p "$E"
cp outputs/experiments/real_edges/split.json "$E/split.json"
cp outputs/experiments/step2_edges/extra_test.json "$E/extra_test.json"
"$P" -m transparent3d.step2_diagnostics "$E/diagnostics"
"$P" -m transparent3d.train_step2 "$E" --run both --steps 3000 --device cuda
"$P" -m transparent3d.eval_step2 "$E" reference canister scene5 scene4 scene2 bottle cup
"$P" -m transparent3d.eval_step2 "$E" infer bottle cup scene2 scene4 scene5 canister --device cuda
"$P" -m transparent3d.eval_step2 "$E" score bottle cup scene2 scene4 scene5 canister
"$P" -m transparent3d.report_step2 --root "$E"
"$P" -m unittest discover -s tests -v
"$P" -m unittest tests.test_core.CoreTests.test_custom_cuda_renderer_backpropagates -v
```

The commands copy the saved source inventory into the replay folder. It records why NeTO dog is excluded. No dog image is valid RGB in the downloaded subset. The evaluator checks the inventory hashes. No new dataset is downloaded.

The two new networks start randomly and share seed 1023. Real data and the object-ID split are identical to Run B. S25 uses one synthetic sample in every batch of four. S40 uses one every step and a second on three of every five steps. Over a 3000-step run these are exactly 25% and 40%. Cosine decay and data augmentation are the same between runs. Every 300 steps the selection score is 0.25 BF1@2 + 0.25 BF1@4 + 0.5 worst-5% IoU on scene2. Test and regression inputs cannot enter the dataset loader. Masks supervise only the declared training partition.

The first stage is the local project network with a 320-pixel square input and existing dilated context. Its loss adds foreground-weighted focal BCE to the prior BCE, Dice and boundary objectives. The native stage sees RGB, Sobel, the detached stage-one probability, a clipped signed distance from that prediction and a grayscale wider crop centered on each tile. All these features come from RGB predictions. No depth or table homography enters the network. Seven input slots preserve checkpoint serialization. Their interpretation is recorded in native_policy. Native corrections are bounded to ±4 log odds. This bound can be changed in a new experimental checkpoint through residual_bound, validated between 0 and 8. The old schema retains ±1.5.

Synthetic renders come only from the existing procedural training IDs. Added patterns are warped inside known rendered bodies. Top and bottom material bands are shaded inside the silhouette. Some complete rendered scenes are reduced and inserted into unrelated textured canvases. Opaque neighbors remain zero. These are appearance approximations with no optical realism guarantee. Object families still overlap across procedural splits.

TTA diagnostics isolate plain, hflip, scale (1 and 1.25) and both transforms with the same frozen weights and equal RGB/physical branch averaging. There is no consensus in this diagnostic. KeyPose overlays use full-frame predictions before reading GT. Small projected bbox dimensions are measurements for scoring, never inference crops.

The evaluator uses identical frames and pixel tolerances for Original, B, S25 and S40. Original uses its recorded inputs on calibrated regression scenes. On KeyPose and ClearGrasp all physical channels are zero for Original. New networks use RGB and gradient everywhere. Raw native predictions can include coarse 3D crop separation. Post uses the conservative no-removal gate from Step 1. Stage-1 recall thresholds at 0.42. Stage-2 glass loss is the fraction of target glass within proposal boxes that the raw mask misses. For the single-stage original this column describes final missed glass within its proposals rather than a learned second stage.

Use explicit checkpoints in Studio on copies of scans. The new schema exports masks, boundaries and per-view instances. Normals remain disabled because there is no independent real normal supervision.
