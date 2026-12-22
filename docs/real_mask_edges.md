# Real RGB and gradient experiments

The December synthetic experiment and its outputs must already exist locally. Use [mask_edges.md](mask_edges.md) for that baseline. The commands here do not download inputs. They do not replace the default Studio checkpoint. Run from the project root and choose a fresh E for each full repeat.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 QT_QPA_PLATFORM=offscreen
P=.venv/bin/python
E=outputs/experiments/real_edges_replay
"$P" -m transparent3d.real_protocol "$E"
for s in scene4 scene5 canister
do
    "$P" -m transparent3d.diagnose_edges "$s" --out "$E/diagnosis"
done
"$P" -m transparent3d.inspect_real_inputs "$E"
"$P" -m transparent3d.train_real_edges "$E" --run both --steps 1200 --device cuda
"$P" -m transparent3d.eval_real_edges "$E" reference canister scene5 scene4 scene2 bottle cup
"$P" -m transparent3d.eval_real_edges "$E" infer canister scene5 scene4 scene2 bottle cup --device cuda
"$P" -m transparent3d.eval_real_edges "$E" score canister scene5 scene4 scene2 bottle cup
"$P" -m unittest discover -s tests -v
```

For a CPU-only replay set both device flags to cpu. The reference path uses CPU to check exact prior masks. A and B run from random initialization and write separate `transparent3d_real.pt` files under E. Choose a checkpoint explicitly in Studio Tab 2 to experiment with it on a copy of a scan.

## Data and selection

The partition is fixed by session and object ID before fitting. The manifest records input hashes, test gates, original checkpoint digest and procedural split digest. Public inputs come from existing local TransCG RGB frames, KeyPose bottle_0 texture_5_pose_0 full left images, the previously defined ClearGrasp 130 cup crop, and B-TOGE Canister j_002. No labels or mesh projections provide inference regions. Real train masks are supervised targets only. No normals are estimated from real annotation masks. The unsupervised normal head is disabled on export.

| Use | Session or object | Views |
|---|---|---:|
| Train | TransCG scene1, scene3 and scene4 | 70 |
| Validation | TransCG scene2 | 20 |
| Test | KeyPose bottle_0, ClearGrasp cup | 3 + 1 |
| Regression only | TransCG scene5 and B-TOGE Canister | 20 + 104 |

Scene4 doubles as a training-set sanity check. Neither model trains on scene2, scene5, Canister, bottle or cup. These test objects are distinct from the training object IDs. The small test sets already had historical reports. Their scores cannot support a population-wide generalization claim. KeyPose has no measured depth available. The RGB-only comparison uses the same supplied crop or full frame for every model and zero auxiliary channels on both test objects, including the original model. No verified poses are supplied there, so voting abstains.

Both runs use seed 1023, AdamW, the same decay schedule and four samples per step. A draws four real examples. B uses the identical first three real examples and replaces the fourth with an analytic training render. Every 200 steps the score is 0.25 BF1@2 + 0.25 BF1@4 + 0.5 minimum view IoU on scene2 only. No other scene selects a checkpoint. A replacement should at least match the default on held-out object IoU, worst-tail IoU and boundary F1 without increasing glass misses. With just two objects the comparison is a screen for failure.

## Why the model changed

Stage 1 uses local RGB plus Sobel at 192 square pixels inside the normal input workspace. The final three slots remain zero on every training and inference tensor. Stage 2 uses native 144-pixel overlapping tiles on proposals with 18% margins. It corrects the global mask log odds within ±1.5 rather than reclassifying the entire crop independently. The two heads train separately through a detached coarse prior. Tile positions are chosen from image predictions or at random. Both scales use mirrored inference. Surface-normal supervision is unavailable in this comparison.

The visual hull uses camera poses and measured depth only to define the voting grid. The network receives no depth or homography cues. Votes abstain when mask-to-support IoU falls below 0.80 or mean foreground confidence falls below 0.80. Added pixels must form small enclosed holes entirely supported by the hull, with probability at least 0.40 and boundary score below 0.35. No foreground is removed. Raw and post share the same proposed regions. In the real evaluator the voting comparison excludes snapping. The older `eval_edges` and the diagnostic command retain the historical post-processing for replay.

## Scoring

Mean IoU, worst ceil(5% × N) IoU, inner-contour BF1 at 2 and 4 native pixels, glass false negative rate and opaque false positive rate use the same functions as the earlier report. Repeated objects with different views remain in one session. Test aggregate is an equal-view average. For four views worst 5% is the minimum. Opaque samples are manually identified RGB toy or shoe interiors from scene2/4/5, for scoring only. No dense opaque truth exists. Other sessions report unavailable and include a separate all-background FP rate. The Canister publisher projection is only a scoring reference. None of these metrics measures metric reconstruction accuracy.
