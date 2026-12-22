"""Summarize the frozen predicted-contour experiment without rerunning fitting."""
from pathlib import Path
import hashlib
import json

ROOT=Path('outputs/experiments/predicted_contours_20261221')
PIPE=Path('outputs/experiments/multi_id_pipeline_20261221')


def report():
    scores=json.loads((ROOT/'surface_scores.json').read_text())
    manifest=json.loads((PIPE/'manifest_final.json').read_text())
    inventory=json.loads((PIPE/'disk_inventory_verified.json').read_text())
    text=['# Predicted contour fields + multi-ID readiness — 21 December 2026','',
        'Contour off/on does not improve these predicted masks. Original hflip produces no valid coarse hull; the three other sources produce incomplete meshes. Keep contour_off opt-in; do not replace the default checkpoint. Full KeyPose is absent, so no real multi-ID training or blind accuracy comparison was run.','',
        '## Geometry protocol','',
        'Frozen 104 camera-from-world poses in metres, identical K/workspace and view split (84 donor / 20 held-out). Each predicted source independently derives its fine search bounds from its own 3 mm coarse mask hull, then adds 12 mm padding. No GT-derived numeric bounds are reused. Fine spacing 0.8 mm, Gaussian sigma 1 and the existing floor/mesh extraction are unchanged. The fitting function is run with surface-file reads forbidden. The reference and cached GT mesh are opened only by the separate score action. No ICP, rescaling, camera adjustment or threshold tuning on Canister.','',
        'Control: `outputs/experiments/residual_isolation_20261221/control/B/transparent3d_real.pt`, verified selected_step=400. Control_no_edit uses the same checkpoint bytes and cached residual-bound-zero masks. Original_hflip and old Run B use the original frozen cached predictions. Source/checkpoint/frame/mask hashes are recorded in the new experiment.','',
        'Symmetric point-to-triangle distances pool 60,000 samples from each direction, seed 17. Units mm; body is 20 <= world z < 90 mm; bottom is world z < 20 mm. Region membership uses the sampled source point, not nearest-point coordinates. F1 columns are percentages. N/A means reconstruction failure, not a measured zero.','',
        '| Source / contour | Mean | Median | P95 | F1@1 | F1@2 | F1@5 | Watertight | Self pairs | Bad edges | Components |',
        '|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|']
    for name,r in scores.items():
        if r.get('failed'):
            text.append(f'| {name} | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |')
        else:
            a=r['regions']['all'];f=[r['fscore_mm'][str(k)]['fscore']*100 for k in (1,2,5)]
            text.append(f"| {name} | {a['mean_mm']:.4f} | {a['median_mm']:.4f} | {a['p95_mm']:.4f} | {f[0]:.2f} | {f[1]:.2f} | {f[2]:.2f} | {r['watertight']} | {r['self_intersection_pairs']} | {r['nonmanifold_edges']} | {r['connected_components']} |")
    text += ['', 'Bad edges count both boundary and nonmanifold edges. Watertightness describes topology only; it does not imply object completeness or dimensional accuracy. GT_contour_off is a cached diagnostic ceiling, rescored identically without refitting. It is not an inference candidate.','',
        '| Source (off = on) | Body mean / median / P95 mm | Bottom mean / median / P95 mm |',
        '|---|---:|---:|']
    for name in ('run_B_off','control_off','control_no_edit_off','GT_contour_off_DIAGNOSTIC'):
        r=scores[name]['regions']
        fmt=lambda region:' / '.join(f'{r[region][k]:.4f}' for k in ('mean_mm','median_mm','p95_mm'))
        text.append(f'| {name} | {fmt("body20_90")} | {fmt("bottom_lt20")} |')
    text += ['', '## Interpretation and renders','',
        'Original_hflip fails with `No mask-supported coarse hull`; no reference-guided fallback was attempted. This direct contour-field result is a different reconstruction route from the earlier learned SDF; it does not mean that every SDF reconstruction is empty.','',
        'All three successful sources have **zero eligible round slices**. Off/on PLY files are byte-identical per source, so the ablation is inactive on these masks. This does not establish that disabling stabilization improves predicted geometry. Keep contour_off available for explicit experiments; keep existing defaults.','',
        'Front/side inspection: Run B retains mainly an upper fragment and misses the body/base. Control retains a distorted bottom fragment plus a detached upper speck; control_no_edit has more disconnected artifacts. Neither recovers the publisher spouts and continuous base rim. Thus the immediate failure is inconsistent/incomplete mask support through the existing consensus, before near-circular slice stabilization. No independent D455 dimensional claim is made from these publisher metrics.','',
        '| Predicted source | Front: reference / off / on | Side: reference / off / on |','|---|---|---|']
    for name in ('original_hflip','run_B','control','control_no_edit'):
        base='../experiments/predicted_contours_20261221/'+name
        text.append(f'| {name} | [front]({base}/front.png) | [side]({base}/side.png) |')
    text += ['', '[Full numerical results](../experiments/predicted_contours_20261221/surface_scores.json) · [Geometry log](../diagnostics/predicted_contours_complete.log)','',
        '## Local cohort readiness','',
        f"Read-only search roots: {', '.join(inventory['searched_roots'])}. No full requested ID folder and no matching KeyPose/ID-named archive found. Only the existing bottle_0 sample (3 RGB, no Dt) exists; it remains test-only. Search excludes environment/secret directories and records inaccessible system-private directories. Unrelated/renamed archive contents were not exhaustively opened. No external data, models or checkpoints were downloaded.", '',
        f"Manifest ready={manifest['ready']}; missing IDs: {', '.join(manifest['missing'])}. Available base counts: train={len(manifest['split']['train'])} (scene1/3/4=70, confirmed D455=50), val={len(manifest['split']['val'])}, blind={len(manifest['split']['blind'])}. Train command was intentionally checked against the incomplete manifest and refused before model/output creation; `should_not_train` does not exist. No fallback three-scene run and no candidate checkpoint were produced.", '',
        'Strict plan: train KeyPose bottle_1/2, cup_0, mug_1/2/3, heart_0, tree_0; val cup_1/mug_4 plus scene2; blind ball_0/mug_0/5/6. D455 has one locked physical bottle ID with exactly 50 manually confirmed labels. Other sessions and NeTO dog are excluded. All prior regression/test roles remain unchanged.','',
        'Ingest retains only RGB L, transparent Dt and masks. It rejects traversal/symlinks/duplicate members. Manifests record byte hashes, decoded-RGB identity, dimensions and provenance metadata; reject duplicate RGB and physical-ID cross-split overlap; validate complete 40-sequence membership per ID. Lazy train/val loading verifies hashes and blocks blind targets. Dt is unused and retains publisher units.','',
        'Prepared training keeps the Run B network/loss/residual, RGB+Sobel with all physical channels zero, 25% existing procedural training mix, and independent object-group sampling. The sole optional input visibility change is 512 px fixed windows (native small objects remain ~14–16 px at coarse input), recorded in checkpoint metadata; old checkpoints retain coarse_window=0. Its real impact has not been measured.','',
        'Validation weighting is explicitly **three equal groups**: scene2 union mask, cup_1, mug_4. Scene2 does not provide separate instance annotations here, so per-instance equal-object scoring is unavailable. Selection averages BF1@2, BF1@4 and Worst-5% IoU within each group, then averages groups. Blind/regression inference and scoring are separate actions. Original-vs-candidate blind metrics are N/A until the missing data are supplied.','',
        '[Manifest](../experiments/multi_id_pipeline_20261221/manifest_final.json) · [Disk inventory](../experiments/multi_id_pipeline_20261221/disk_inventory_verified.json) · [Expected missing-data guard log](../diagnostics/multi_id_guard.log)','',
        '## Changed/created files and exact commands','',
        'New modules: `transparent3d/predicted_contours.py`, `multi_id_data.py`, `audit_keypose.py`, `train_multi_id.py`, `eval_multi_id.py`, `report_predicted_contours.py`. Added tests: `tests/test_multi_id.py`, `tests/test_predicted_contours.py`. Updated only optional preprocessing/metadata in `transparent3d/real_masks.py` and `transparent3d/segmentation.py`; old checkpoints default to unchanged input behavior. Added `docs/predicted_contours_multi_id.md` and this report. New experiment outputs live in `outputs/experiments/predicted_contours_20261221` and `multi_id_pipeline_20261221`; tests in `outputs/diagnostics`. No UR3/hand-eye, Studio layout, original checkpoint, old scans or prior reports were edited by this follow-up.','',
        'All executable commands, official manual download URLs and locked split instructions are in [the reproducibility guide](../../docs/predicted_contours_multi_id.md). Manual download commands were documented, not executed. About 4.8 GiB free was observed on the project volume; choose adequate data storage before a manual download.','',
        '```bash',
        '.venv/bin/python -m transparent3d.predicted_contours outputs/experiments/predicted_contours_20261221 run',
        '.venv/bin/python -m transparent3d.predicted_contours outputs/experiments/predicted_contours_20261221 score',
        '.venv/bin/python -m transparent3d.multi_id_data prepare --keypose-root data/public/keypose_full --out outputs/experiments/multi_id_pipeline_20261221/manifest_final.json',
        '```','',
        'The first command created the results in this report and refuses to overwrite them; use a new output root for replay. Future complete-data train/eval commands (not run):','',
        '```bash',
        'P=.venv/bin/python',
        'M=outputs/experiments/multi_id_pipeline_20261221/manifest_full.json',
        '"$P" -m transparent3d.train_multi_id --manifest "$M" --out outputs/experiments/multi_id_run_b --steps 1200 --device cuda --coarse-window 512',
        '"$P" -m transparent3d.eval_multi_id infer --manifest "$M" --checkpoint outputs/experiments/multi_id_run_b/transparent3d_multi_id.pt --out outputs/experiments/multi_id_blind_regression --device cuda',
        '"$P" -m transparent3d.eval_multi_id score --manifest "$M" --out outputs/experiments/multi_id_blind_regression',
        '```','',
        '## Verification','',
        'Full suite: 228 tests in 39.606 s, OK, one sandbox CUDA skip; separate native CUDA renderer gradient test: one test in 0.637 s, OK. New tests include a one-step backward/checkpoint round trip on temporary fabricated fixtures only, missing-data refusal, blind-label isolation, duplicate/leak/hash rejection, allowlisted archive ingest, equal-group weighting and target-independent input windows. No real-data training occurred. Existing Studio tests passed.','',
        '[Full suite](../diagnostics/predicted_contours_multi_id_tests_final.log) · [CUDA gradient](../diagnostics/predicted_contours_multi_id_cuda.log) · [Focused tests](../diagnostics/multi_id_unit_final.log)','']
    digest=hashlib.sha256(Path('models/transparent3d_mask_multitask.pt').read_bytes()).hexdigest()
    assert digest=='697316946b45f40a41f32b2eecd800b8621189e2c29acde488c6c6dd7e92a19c'
    text += ['Default checkpoint SHA-256 verified before/after: `'+digest+'`. It remains the default.']
    path=Path('outputs/reports/predicted_contours_multi_id_20261221.md');path.write_text('\n'.join(text)+'\n')
    print(path)


if __name__=='__main__':report()
