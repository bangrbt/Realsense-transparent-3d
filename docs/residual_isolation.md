# Run B residual and Canister geometry isolation

Use a fresh output directory. All fitting inputs come from existing local files. No D455 capture, image download or external weight is required. The capture manifest option in zero_label_capture.md is intentionally omitted here because that dataset has not been collected.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 QT_QPA_PLATFORM=offscreen
P=.venv/bin/python
E=outputs/experiments/residual_isolation_replay
mkdir -p "$E/control" "$E/disabled"
cp outputs/experiments/real_edges/split.json "$E/split.json"
cp "$E/split.json" "$E/control/split.json"
cp "$E/split.json" "$E/disabled/split.json"

"$P" -m transparent3d.train_real_edges "$E/control" --run B --steps 1200 --device cuda --tta-mode legacy_multiscale --ablation none
"$P" -m transparent3d.train_real_edges "$E/disabled" --run B --steps 1200 --device cuda --tta-mode legacy_multiscale --ablation disable_native_residual
"$P" -m transparent3d.eval_residual "$E" infer --device cuda
"$P" -m transparent3d.eval_residual "$E" score

"$P" -m transparent3d.isolation_3d "$E" prepare
"$P" -m transparent3d.isolation_3d "$E" fit --device cuda
"$P" -m transparent3d.isolation_3d "$E" score
"$P" -m transparent3d.audit_local_objects --out "$E/local_audit.json"
"$P" -m transparent3d.report_residual --root "$E"

"$P" -m unittest discover -s tests -v
"$P" -m unittest tests.test_core.CoreTests.test_custom_cuda_renderer_backpropagates -v
sha256sum models/transparent3d_mask_multitask.pt
```

Control and disabled use the same 70 TransCG training views, 20 scene2 validation views, 25% procedural mix, seed, optimizer and selection rule. They start from random weights. scene4 is a trained-scene sanity check. scene5, Canister, KeyPose and ClearGrasp never select weights. The original Run B selection uses minimum-view IoU plus BF1, equivalent to worst 5% on 20 validation frames.

The evaluator also copies the selected control in memory and sets its native residual bound to zero without changing tensors. This control_no_edit branch isolates the immediate inference contribution. The trained disabled model also changes gradients and can select a different step, so those two comparisons answer different questions. The raw/post metrics and overlays include all three.

The geometry comparison uses the original checkpoint with hflip and the previously locked Step 1 Run B raw masks from outputs/experiments/real_edges/evaluation/canister/B_raw. This is separate from the freshly trained ablation control. Its checkpoint digest is recorded. prepare computes all learned-mask inputs before copying GT masks into a separate diagnostic directory.

All three SDF fits share publisher camera poses, the existing measured-table workspace, 32-to-48 grids, 600 optimization steps, 200 hull-initialization steps, seed and 5-view holdout stride. There is no pose refinement, depth surface fitting, RGB rim fitting or independent mesh read during fitting. Original RGB is present only for output overlays. No auto-bounds adapt the search domain per model.

After the GT-mask SDF, a separate 0.8 mm contour field is derived from the same GT-mask observations. A coarse mask hull within the fixed workspace bounds the field with a 12 mm margin. This prevents coarse SDF omissions from truncating spouts. Boundary closure is checked before extraction. Off and on use exactly the same field and differ only in stabilize_round_sections. The function infers eligible slices from the field. The historical 130 count is not a fixed input parameter.

These contour candidates are a GT-mask diagnostic, not the production prediction pipeline. Their finer field resolution can improve detail independently of stabilization. The reference mesh is read only by score. Distances are bidirectional surface distances from 60,000 points per direction, seed 17, with no ICP or rescaling. Regional scores classify each sampled source point by its world height. The full reference surface may include parts that silhouettes cannot recover. F-scores are reported at 1, 2 and 5 mm. Front and side figures share fixed metric camera bounds.

The local audit is read-only. The cup and unlabeled bottle captures are candidates requiring physical ID and label validation. A filename saying empty_table does not certify that the workspace was empty. The next public split is a recommendation only and does not download anything.
