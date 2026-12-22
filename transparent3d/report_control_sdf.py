"""Create a new report from completed fits, separated scoring and read-only audits."""
from pathlib import Path
import csv
import json
import re
import numpy as np
from transparent3d.scene import read_json,write_json
from transparent3d.real_protocol import ORIGINAL,sha
from transparent3d.control_sdf import SOURCE,EXPECTED,configuration

ROOT=Path('outputs/experiments/control_sdf_20261221')


def report():
    scores=read_json(ROOT/'surface_scores.json');protocol=read_json(ROOT/'protocol.json')
    diagnosis=read_json(ROOT/'mask_diagnosis/diagnosis.json');audit=read_json(ROOT/'disk_audit_final/audit.json')
    cfg=configuration();old=read_json(SOURCE/'geometry/run_B/report.json');proof={}
    for name in ('control','control_no_edit','control_hflip'):
        r=read_json(ROOT/'geometry'/name/'report.json')
        assert r['settings']==cfg.to_dict() and r['iterations']==600 and r['mesh_grid_resolution']==48
        assert r['training_views']==old['training_views'] and r['independent_test_views']==old['independent_test_views']
        assert r['initialization']['steps']==200 and not r['initialization']['reference_mesh_used']
        proof[name]=dict(settings_identical=True,training_count=len(r['training_views']),heldout_count=len(r['independent_test_views']),
            mesh_sha256=scores[name]['mesh_sha256'],initialization=r['initialization'],elapsed_optimization_seconds=r['elapsed_seconds'])
    prior=read_json(SOURCE/'geometry/surface_scores.json')
    for name in ('original_hflip','run_B','GT_diagnostic'):
        assert scores[name]['regions']==prior[name]['regions']
    assert sha(ORIGINAL)==EXPECTED==protocol['original_sha256']
    write_json(ROOT/'verification.json',dict(default_sha256_before=protocol['original_sha256'],default_sha256_after=sha(ORIGINAL),
        original_baseline_scores_reproduced_exactly=True,branches=proof,no_masknet_retraining=True,files_deleted_by_disk_audit=0))
    text=['# Control learned SDF, mask failure diagnosis and storage — 21 December 2026','',
        'The learned SDF recovers a continuous body from these masks, whereas the direct contour field loses it. However, control and control_no_edit remain worse than the old Run B in measured 3D accuracy. Hflip-only control is also worse in global mean distance. No default, mask, view filtering or consensus setting was changed.','',
        '## Locked geometry and scoring','',
        'Source protocol: `residual_isolation_20261221/geometry/protocol.json`. Complete resolved configuration also matches the old predicted Run B fit: seed 17, grid 32→48, image sizes 96→128, 600 SDF iterations, 200 hull-init steps, 104 immutable poses/K/workspace, 84 identical fit views and 20 identical held-out views. Auto bounds and contour refinement are disabled. No reference/CAD/GT rasters are opened by prepare/fit/diagnosis; runtime guards forbid GT raster and surface reads. Original/Run B/GT diagnostic fits are reused, never refitted.','',
        'Control checkpoint: `outputs/experiments/residual_isolation_20261221/control/B/transparent3d_real.pt`, selected step 400, SHA-256 `'+protocol['control_sha256']+'`. Cached legacy-multiscale control/control_no_edit masks match prior recorded mask hashes exactly; no_edit means residual bound zero. The separate hflip set uses identical control weights and the previous prediction-only native crop procedure; all 104 views differ (241,658 changed pixels in total). No post-consensus edits were added.','',
        'Only the separate score command opens the publisher reference and previously fitted surfaces. Symmetric point-to-triangle distance: 60,000 uniform samples/direction, seed 17, no ICP/alignment/rescaling. Body uses source-point world z in [20,90) mm; bottom uses z<20 mm. Each distance triplet is mean / median / P95 in mm. F1 triplets are @1 / @2 / @5 mm in percent.','',
        '| Mask source / TTA | All mm (mean / median / P95) | Body mm | Bottom mm | F1@1/2/5 % | Watertight | Self pairs | Bad edges | Components |',
        '|---|---:|---:|---:|---:|---|---:|---:|---:|']
    for name,row in scores.items():
        fmt=lambda key:' / '.join(f"{row['regions'][key][v]:.4f}" for v in ('mean_mm','median_mm','p95_mm'))
        f=' / '.join(f"{row['fscore_mm'][str(k)]['fscore']*100:.2f}" for k in (1,2,5))
        label=name+(' (legacy_multiscale)' if name in ('control','control_no_edit') else ' (ceiling only)' if name=='GT_diagnostic' else '')
        text.append(f"| {label} | {fmt('all')} | {fmt('body20_90')} | {fmt('bottom_lt20')} | {f} | {row['watertight']} | {row['self_intersection_pairs']} | {row['nonmanifold_edges']} | {row['connected_components']} |")
    text += ['', 'All three historical baseline scores reproduce exactly. Bad edges include boundary and nonmanifold edges. All meshes are watertight with one component; this does not imply recovery of fine features.','',
        'Control_no_edit improves global mean by 0.1977 mm and bottom mean by 0.5853 mm versus control in this fixed fit, while F1@1 decreases. Control hflip increases global mean error by 0.2898 mm versus cached legacy control, despite a smaller P95 and bottom error. These are descriptive Canister regression results, not grounds to select a default or tune a checkpoint. All predicted fits still miss the spouts and smooth away the base rim. Even the low-resolution GT-mask diagnostic misses these details. Do not equate a better silhouette IoU or lower single aggregate distance with complete transparent geometry.','',
        'Required order: Publisher reference | run_B | control | control_no_edit | GT_diagnostic.','',
        '[Front](../experiments/control_sdf_20261221/front.png) · [Side](../experiments/control_sdf_20261221/side.png) · [Front including hflip](../experiments/control_sdf_20261221/front_with_hflip.png) · [Side including hflip](../experiments/control_sdf_20261221/side_with_hflip.png)','',
        '[Numerical scores](../experiments/control_sdf_20261221/surface_scores.json) · [Protocol](../experiments/control_sdf_20261221/protocol.json) · [Verification](../experiments/control_sdf_20261221/verification.json) · [Fit log](../diagnostics/control_sdf_fit.log)','',
        '## Why the contour field loses the body','',
        'All 104 masks were inspected without targets. Mask area is a count of predicted foreground pixels; zero-area count is zero.','',
        '| Min | P5 | P10 | Median | Empty / total |','|---:|---:|---:|---:|---:|']
    area=diagnosis['mask_area_px']
    text += [f"| {area['min']} | {area['p5']:.1f} | {area['p10']:.1f} | {area['median']:.1f} | {area['zero_count']} / {area['views']} |",'',
        '`predicted_contours.contour_pair` passes the fixed 84 donors to `contour_field.consensus`. That rule sorts signed distances, takes rank `valid-1-round(.04*(valid-1))`, averages ranks ±1, and requires 75% valid observations. With 84 valid donors it averages zero-based ranks 79,80,81. It is a near-intersection with trimming, not an exact hard intersection. Five positive/background votes can occupy all three selected ranks.','']
    rows=[r for r in diagnosis['per_view'] if r['role']=='donor'];a=diagnosis['axis_probe']
    central=np.array(a['positive_donors']);z=np.array(a['world_z_mm']);middle=(z>=40)&(z<90)
    text += [f"On the fixed workspace axis at z=20–90 mm, {sum((r['axis_background_fraction'] or 0)>0 for r in rows)}/84 donors miss at least one probe; 20/84 miss at least a quarter, and four miss more than half. At z=40–90 mm there are {central[middle].min()}–{central[middle].max()} background votes per sampled height (median {np.median(central[middle]):.0f}/84). All these axis samples have positive consensus distance. At 47/50 heights there are at least nine background votes: dropping any four donors would still leave at least five background votes, so the three selected ranks would remain positive. This is an analytical vote-count observation, not a filtered/refitted experiment.", '',
        f"Own-mask convex-envelope gaps in the middle 60% of mask height exceed 25% in {sum(r['mid_convex_gap_fraction']>.25 for r in rows)}/84 donor masks; median gap is {np.median([r['mid_convex_gap_fraction'] for r in rows])*100:.2f}%. Enclosed holes occur in {sum(r['enclosed_holes_px']>0 for r in rows)}/84 donors, but most lost support is open gaps/fragmentation rather than a single closed interior hole. Own envelopes can also span legitimate concavities or false-positive components; these are diagnostic proxies, never GT.", '',
        'The four strongest axis failures are 000004 (75.7% missing), 000002 (65.7%), 000003 (62.9%) and 000006 (60.0%). Moderate failures also occur at 000049, 000007, 000036 and other viewpoints. Thus (a) a few empty views is ruled out; the evidence supports (b) widespread partial body fragmentation plus some severe outliers. It does not mean most donors miss the axis at the same height: a rotating minority is already enough for the 96th-percentile rule. Removing only the four worst views would not resolve most central-body samples.','',
        'The unmodified 3 mm coarse field has support at z≈0–36 mm and a tiny fragment at z=102–108 mm, but no negative nodes over the central gap z=39–99 mm. Slice stabilization acts after this loss and has zero eligible slices, so it cannot restore the absent body. Learned SDF instead starts from a softer 10th-percentile inside-distance hull target and optimizes average silhouette loss with a low-resolution field. This can retain a smooth body through inconsistent masks, at the cost of blurring details; the different objectives explain why the routes diverge.','',
        'No donor was dropped, mask filled or threshold tuned. Small-area rejection alone is unsafe. If a future GT-free outlier guard is studied, require carving/background evidence to agree across independent camera-azimuth sectors and make uncertain/disagreeing views abstain, with an insufficient-evidence failure state. This is a proposal only; it needs independent validation and is not an attempted Canister fix.','',
        '[Worst-8 titled RGB/prediction grid](../experiments/control_sdf_20261221/mask_diagnosis/worst8.png) · [104 per-view diagnostics and Z votes](../experiments/control_sdf_20261221/mask_diagnosis/diagnosis.json) · [Coarse Z support](../experiments/control_sdf_20261221/mask_diagnosis/coarse_z_support.csv)','',
        'Worst-8 uses workspace-axis missing support as its explicit ranking proxy, then predicted area; one held-out view appears and is labeled as such. Yellow is the workspace axis, red is the predicted mask; there is no GT overlay. These probes do not select training observations or bounds.','',
        '## Read-only disk audit','',
        'No file was deleted, moved, remounted or cleaned. Values below are allocated GiB (2^30 bytes), so parent and child rows must not be summed twice. Snapshot was taken after the fits.','',
        '| Directory | GiB | Action / interpretation |','|---|---:|---|']
    sizes={}
    for name in ('project','experiments','caches'):
        for line in audit['results'][name]['stdout'].splitlines():
            size,path=line.split('\t',1);sizes[path]=int(size)
    entries=[('outputs','Includes all experiments/caches; preserve provenance'),
        ('outputs/experiments','Inspect generated derivatives individually; directory names do not prove duplicates'),
        ('outputs/experiments/btoge_single_canister_20261220','Largest experiment; contains original session, do not blanket-remove'),
        ('outputs/experiments/completion_20261219','Prior experiment; preserve report/source relationships'),
        ('data','Keep original RGB/depth/labels/frames'),('.venv','Active runtime; preserve unless deliberately rebuilding'),
        ('outputs/.cache','First manual review candidate; not an automatic cleanup instruction'),
        ('outputs/.cache/material_features_v1','Derived feature cache; rebuild only if exact source data still exist'),
        ('outputs/.cache/real_edges_reference_interrupted','Review interrupted derived results and dependencies before manual cleanup'),
        (str(Path.home()/'.cache'),'Outside project; mixed application caches, not all disposable')]
    for path,note in entries:text.append(f'| `{path}` | {sizes[path]/2**30:.3f} | {note} |')
    df=audit['results']['df_bytes']['stdout'].splitlines()
    root=next(line.split() for line in df[1:] if line.split()[-1]=='/')
    text += ['',f"Root `/dev/nvme0n1p8`: {int(root[1])/2**30:.2f} GiB total, {int(root[2])/2**30:.2f} GiB used, {int(root[3])/2**30:.2f} GiB available ({root[4]}). `/mnt` and `/media` are on this same root volume, not extra free capacity. No other mounted persistent data volume with sufficient measured free space was found. tmpfs is RAM-backed and unsuitable as durable KeyPose storage.", '',
        '`lsblk` shows unmounted NTFS partitions of 323.1G and 60G; their free space and filesystem state were not measured. They were not mounted or modified. Manually check an owned/healthy data partition or external SSD, then measure free space with `df -h /chosen/mount`. Do not treat partition capacity as available space or use system/recovery partitions for the dataset.','',
        'The 14 KeyPose archive sizes are not present locally, so a complete storage budget cannot be verified without the archives. Allow space for archives + retained RGB/Dt/masks + outputs, and avoid filling the root disk. Cache review can recover at most the measured candidate sizes and does not establish enough space for full KeyPose. No existing capture, label, checkpoint, report, environment or scan was marked for automatic deletion.','',
        '[Raw df/du/findmnt/lsblk and exit codes](../experiments/control_sdf_20261221/disk_audit_final/audit.json)','',
        '## Commands, files and verification','',
        'New files only: `transparent3d/control_sdf.py`, `diagnose_control_masks.py`, `read_only_disk_audit.py`, `report_control_sdf.py`; `tests/test_control_sdf.py`; `docs/control_sdf_diagnosis.md`; this report and the new experiment/log files. No existing algorithm defaults or prior reports were edited.','',
        '[Complete reproduction guide](../../docs/control_sdf_diagnosis.md). The following commands created the current outputs; replay with a fresh root because outputs refuse overwrite.','',
        '```bash',
        'P=.venv/bin/python',
        'E=outputs/experiments/control_sdf_20261221',
        'env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 "$P" -m transparent3d.control_sdf "$E" prepare --device cuda',
        'env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 "$P" -m transparent3d.control_sdf "$E" fit --device cuda --branches control control_no_edit control_hflip',
        'env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 "$P" -m transparent3d.control_sdf "$E" score',
        '"$P" -m transparent3d.diagnose_control_masks "$E/mask_diagnosis"',
        '"$P" -m transparent3d.read_only_disk_audit --out "$E/disk_audit_final"',
        '"$P" -m transparent3d.report_control_sdf',
        '```','']
    unit=Path('outputs/diagnostics/control_sdf_tests_final.log').read_text();cuda=Path('outputs/diagnostics/control_sdf_cuda.log').read_text()
    ran=re.search(r'Ran \d+ tests in [\d.]+s',unit)
    assert ran and 'OK (skipped=1)' in unit and '\nOK\n' in cuda
    text += [ran.group(0)+': OK, one CUDA test skipped in sandbox; the same standalone CUDA gradient test passed outside sandbox (1 test, 0.637 s). Five new tests verify locked settings, no-reference guards, changed-protocol refusal, hole statistics and out-of-image abstention. Existing Studio tests passed. No UR3/hand-eye source, 3-tab layout or legacy data was changed.','',
        '[Full suite](../diagnostics/control_sdf_tests_final.log) · [Focused tests](../diagnostics/control_sdf_unit.log) · [CUDA gradient](../diagnostics/control_sdf_cuda.log)','',
        'Default SHA-256 before/after: `'+sha(ORIGINAL)+'` (exact expected value). No MaskNet retraining, external download, external checkpoint, ArUco computation or D455 capture was performed.']
    path=Path('outputs/reports/control_sdf_diagnosis_20261221.md');path.write_text('\n'.join(text)+'\n');print(path)


if __name__=='__main__':report()
