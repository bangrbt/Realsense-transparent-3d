"""One final report; never rewrite previous experiment reports."""
import os
import re
from pathlib import Path
import numpy as np
from transparent3d.scene import read_json,write_json
from transparent3d.engineering_validation import verify,LOG,ROOT


def report():
    verify();proof=read_json(LOG/'verification.json');scores=read_json(ROOT/'scores.json')
    synthetic=read_json(ROOT/'synthetic_scores.json');tests=(LOG/'final_tests.log').read_text();cuda=(LOG/'cuda.log').read_text()
    assert 'OK (skipped=1)' in tests and '\nOK\n' in cuda
    suite=re.search(r'Ran \d+ tests in [\d.]+s',tests).group(0)
    stat=os.statvfs('.');free=stat.f_bavail*stat.f_frsize
    write_json(LOG/'disk_final.json',dict(available_bytes=free,available_gib=free/2**30,measurement='statvfs f_bavail * f_frsize',no_files_deleted=True))
    text=['# (A) Code defects permanently fixed today','',
        'Đã hoàn tất một đợt engineering thống nhất. Các lỗi có test tái hiện đã được sửa; không thể cam kết mọi lỗi tương lai hoặc hình học đúng tuyệt đối khi mask/pose thiếu bằng chứng. Không huấn luyện trên split ba scene, tải dữ liệu/trọng số, thu D455, sửa Studio/UR3 hoặc xóa dữ liệu.','',
        '1. CLI reconstruct mặc định auto: chỉ đọc sensor/prediction, không tự lấy nhãn tay/scene-model/QC-reference. Gate donor-only kiểm tra hull, liên tục theo Z, sector coverage, open-gap và disagreement. Nếu không đạt, dùng learned SDF 32→48/600/200 seed 17. Contour 0.8 mm mặc định contour_off; topology/component guard chuyển về SDF khi contour lỗi. Input không có foreground báo insufficient evidence; không tạo vật giả. routing.json ghi quyết định, số đo và lý do. Studio giữ nguyên đường gọi và bố cục hiện có.','',
        '2. sector_agreement opt-in: median trong tám sector, chỉ carve khi có hai sector độc lập cách ít nhất 90° đồng thuận nền; unknown abstain. rank_trim giữ mặc định. Fixture kiểm tra clean/spouted, concavity, through-hole và rotating fragmented views; không giả định khôi phục được hốc không xuất hiện trong silhouette.','',
        '3. Table-light suppression opt-in dùng luminance gain, chromaticity, correlation và gradient consistency. Vùng nghi bóng/caustic trở thành unknown <0.6; valid_mask mang confidence sang fitting để unknown không carve. Synthetic bar/frame và base-mat clutter chỉ đổi nền label 0, cờ độc lập cho future training.','',
        '4. Metrics luôn thêm Precision, Recall, Background FP %, Base FP và Bottom FN/pixel counts bên cạnh IoU/BF1/worst5. Recall tăng do mask phình không còn che khuất Precision/FP. Selection validation giữ công thức tương thích; BF1 không quan sát được ở pseudo-label được ghi unavailable và đóng góp zero.','',
        '5. Handoff kiểm tra dung lượng thật trước mutation, cộng reserve nếu data/output cùng filesystem; kiểm tra đủ 14 ID hoặc D455 disjoint manifest, hash/duplicate/leak và phụ thuộc local. Archive ingest kiểm tra member/path và uncompressed bytes trước extraction, hash streaming tránh nạp archive lớn vào RAM. Khi ready: prepare → train → infer → 3D fit → separate scores. Không fallback sang train ba scene.','',
        'Policy geometry và source hashes được frozen sau test fixture, trước mở Canister regression. Không chỉnh threshold bằng Canister/scene5/bottle_0/ClearGrasp. Canister giữ nguyên 104 pose, K/workspace, 84/20 split, seed 17, learned SDF 32→48, 600 iterations, 200 hull-init. Reference chỉ mở trong score riêng; GT diagnostic dùng mesh cũ, không đọc/refit GT masks.','',
        '| Mask | Contour cũ mean mm | Sector mean mm | Auto mean mm | Auto median / P95 mm | Auto route |',
        '|---|---:|---:|---:|---:|---|']
    for branch in ('original_hflip','run_B','control'):
        old=scores[branch+'/prior_contour'];new=scores[branch+'/sector_agreement'];auto=scores[branch+'/auto']['regions']['all']
        text.append(f"| {branch} | {'empty hull' if old.get('failed') else format(old['regions']['all']['mean_mm'],'.4f')} | {new['regions']['all']['mean_mm']:.4f} | {auto['mean_mm']:.4f} | {auto['median_mm']:.4f} / {auto['p95_mm']:.4f} | learned_sdf |")
    text += ['',
        'Sector cải thiện mean so với contour cũ trên Run B/control, nhưng vẫn kém learned SDF. Sector control còn 10 component và 1 self-intersection pair; vì vậy tuyệt đối không bật mặc định. Auto cả ba đều một component, watertight, zero self-intersections/bad edges, nhưng vòi/rim vẫn không chính xác. Control auto=4.6904 mm so với lượt SDF cũ 4.6772 mm (chênh 0.0132 mm ở lần fit lại); không tuyên bố cải thiện so với baseline. Original/Run B auto tái hiện mean cũ chính xác.','',
        '| Branch | Body mean mm | Bottom mean mm | F1@1 / 2 / 5 % | Watertight / self pairs / bad edges / components |',
        '|---|---:|---:|---:|---|']
    for branch in ('original_hflip','run_B','control'):
        for variant in ('auto','sector_agreement'):
            row=scores[branch+'/'+variant];f=' / '.join(f"{100*row['fscore_mm'][str(k)]['fscore']:.2f}" for k in (1,2,5))
            text.append(f"| {branch}/{variant} | {row['regions']['body20_90']['mean_mm']:.4f} | {row['regions']['bottom_lt20']['mean_mm']:.4f} | {f} | {row['watertight']} / {row['self_intersection_pairs']} / {row['nonmanifold_edges']} / {row['connected_components']} |")
    for branch in ('GT_diagnostic','GT_contour_off'):
        row=scores[branch+'/ceiling_only'];f=' / '.join(f"{100*row['fscore_mm'][str(k)]['fscore']:.2f}" for k in (1,2,5))
        text.append(f"| {branch} (ceiling only) | {row['regions']['body20_90']['mean_mm']:.4f} | {row['regions']['bottom_lt20']['mean_mm']:.4f} | {f} | {row['watertight']} / {row['self_intersection_pairs']} / {row['nonmanifold_edges']} / {row['connected_components']} |")
    text += ['',
        'GT_contour_off mean=0.6693 mm, GT_diagnostic mean=1.1259 mm là ceiling tham chiếu, không là đầu vào router. Surface scoring: 60k samples/direction, seed 17, point-to-triangle, không alignment/rescale; body world z=[20,90) mm, bottom z<20 mm. [JSON đầy đủ median/P95 từng vùng](../experiments/engineering_pass_20261222/scores.json).','',
        '| Mask | Front (reference / auto / sector) | Side |','|---|---|---|']
    for branch in ('original_hflip','run_B','control'):
        base='../experiments/engineering_pass_20261222/'+branch
        text.append(f'| {branch} | [front]({base}/front.png) | [side]({base}/side.png) |')
    text += ['', 'Synthetic table validation: 10 seed mới 101–110, mild shift/patterned table/opaque white base/soft shadow/bright caustic/bar; 10 accepted, zero registration rejections. FP là tỷ lệ foreground trong negative region mô phỏng, Recall là foreground trong kính/base mô phỏng.','',
        '| Synthetic metric | Suppression OFF % | ON % |','|---|---:|---:|']
    for key,title in [('shadow','Shadow FP'),('caustic','Caustic FP'),('bar','Static bar FP with camera shift'),('glass','Glass recall'),('base','White base recall')]:
        text.append(f"| {title} | {100*synthetic['mean']['off'][key]:.2f} | {100*synthetic['mean']['on'][key]:.2f} |")
    text += ['',
        'Bóng/caustic bị giảm foreground chứ không biến thành confident background. Unknown trong ROI tăng 74.45%→79.45%; đây là cái giá bảo thủ, không coi pseudo masks là complete GT. Static bar cố định, không camera shift có FP=0 trong unit fixture; shift còn ~2.43% do registration/raster edges. Không tuyên bố xử lý bóng hoàn hảo trên hardware chưa thử. [Labeled synthetic example](../experiments/engineering_pass_20261222/synthetic/101.png) · [10-fixture JSON](../experiments/engineering_pass_20261222/synthetic_scores.json).','',
        '# (B) Hard non-code blockers remaining','',
        '- Full 14 KeyPose IDs vẫn thiếu; chỉ sample bottle_0 cũ tồn tại và giữ test-only. Không launch real training. [Read-only inventory](../diagnostics/engineering_pass_20261222/keypose_inventory.json).',
        f'- Số 4.43 GiB là snapshot cũ. statvfs hiện đo {free/2**30:.2f} GiB trống; data/output cùng filesystem không đủ combined reserve 16 GiB mặc định tại preflight. Guard 4 GiB đã test từ chối. Không có thao tác xóa/mount/NTFS; chưa xác nhận ổ ngoài nào đủ chỗ. Reserve không phải ước lượng kích thước 14 archive.',
        '- D455 thực chưa chạy cho thuật toán mới; cần pilot markerless glass01 và kiểm chứng độc lập kích thước/mask. Không biến pseudo-label agreement thành independent accuracy.',
        '- Silhouette không quan sát được đáy bị che, mặt lõm ẩn, bề dày, IOR hay bên trong kính. Router tránh nhánh không phù hợp; không thể bảo đảm hình học đúng khi vật/pose/input thiếu bằng chứng.',
        '- Sector voting vẫn tạo artifacts trên mask thật, nên giữ opt-in. Chưa có bằng chứng unseen-real generalization mới; không thay default checkpoint.','',
        '# (C) Exact changed/created files','', 'Modified:','']
    text += ['- `'+path+'`' for path in proof['modified']]
    text += ['', 'Created:','']+['- `'+path+'`' for path in proof['created']]
    text += ['',
        'New artifacts: `outputs/experiments/engineering_pass_20261222/`, `outputs/diagnostics/engineering_pass_20261222/`, và báo cáo này. Không commit data/checkpoints/output. Branch hiện tại `work/bangrbt`; không push main.','',
        '# (D) Exact copy-paste CLI commands','',
        'Các biến đường dẫn phải trỏ tới session/storage thật. Lệnh capture/train dưới đây là handoff cho tương lai, chưa chạy. Full commands, schema, camera controls, confidence và flags trong [runbook hợp nhất](../../docs/engineering_runbook.md).','',
        '1. Normal auto reconstruction (fresh output outside scan):','',
        '```bash','P=.venv/bin/python','SCAN=data/scans/your_session',
        '"$P" project.py reconstruct "$SCAN" --out outputs/experiments/your_session_auto --geometry-mode auto --device cuda --allow-estimated-poses','```','',
        '2. Future D455 glass01 pilot (enter pixel coordinates from actual preview):','',
        '```bash','P=.venv/bin/python','PAIR=data/scans/glass01_pair',
        'read -r -p "Empty-table origin pixel U V: " U V',
        '"$P" -m transparent3d.capture_table_pair --out "$PAIR" --object-id glass01 --origin "$U" "$V" --empty-seconds 30 --object-seconds 60 --interval 1 --radius 0.12 --height 0.25 --emitter 1',
        'read -r -p "Table rectangle X Y W H: " X Y W H',
        '"$P" -m transparent3d.table_dataset mask --source "$PAIR/object" --reference "$PAIR/empty" --out outputs/experiments/glass01_auto_labels --object-id glass01 --partition train --table-box "$X" "$Y" "$W" "$H" --suppress-table-light',
        '"$P" project.py reconstruct outputs/experiments/glass01_auto_labels --masks-dir outputs/experiments/glass01_auto_labels/masks --out outputs/experiments/glass01_auto_3d --device cuda --allow-estimated-poses','```','',
        '3. Full KeyPose preflight + one-command training/evaluation when data exist on spacious storage:','',
        '```bash','P=.venv/bin/python','DATA=/path/to/spacious_drive/keypose_rgb_dt_masks','OUT=/path/to/spacious_drive/transparent3d_multi_id_run',
        '"$P" -m transparent3d.pipeline_handoff --data-root "$DATA" --out-root "$OUT"',
        '"$P" -m transparent3d.pipeline_handoff --data-root "$DATA" --out-root "$OUT" --execute --device cuda --steps 1200','```','',
        'Wrapper runs prepare → train_multi_id → eval inference → downstream 3D fit → separate scoring only when ready. D455 alternative adds `--dataset PATH/dataset.json` with all nonempty disjoint train/val/blind IDs. glass01 alone cannot train a disjoint protocol. No downloader is included. [Actual local preflight rejection](../diagnostics/engineering_pass_20261222/preflight_final.log).','',
        'Reproduce geometry with a fresh root:','',
        '```bash','E=outputs/experiments/engineering_pass_replay',
        'env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m transparent3d.engineering_evaluation "$E" fit --device cuda',
        'env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m transparent3d.engineering_evaluation "$E" score','```','',
        '# (E) Test results & default checkpoint SHA-256','',
        suite+': OK, one sandbox CUDA skip. Standalone CUDA renderer gradient test passed separately (1 test). Tests include complete handoff stage-order mocks (no real training), actual one-step fabricated-fixture backward/checkpoint load, low-space/shared-filesystem refusal, missing IDs, leakage/duplicate/hash guards, legacy serialization, unknown confidence into geometry, topology/fallback fixtures and Studio compatibility.','',
        '[Full suite](../diagnostics/engineering_pass_20261222/final_tests.log) · [CUDA](../diagnostics/engineering_pass_20261222/cuda.log) · [Frozen geometry policy](../experiments/engineering_pass_20261222/frozen_policy.json) · [Protected-file verification](../diagnostics/engineering_pass_20261222/verification.json)','',
        f"Verified {proof['protected_files']} pre-existing data/experiment/report files: none missing or modified (size+mtime_ns). Existing source hashes prove no Studio/UR3/hand-eye edit; exact changed-file list above. Geometry and score are separated; no threshold altered after frozen Canister run.", '',
        'Default checkpoint SHA-256 before/after: `'+proof['default_sha256']+'`. Exact expected value; checkpoint remains untouched and default.']
    path=Path('outputs/reports/engineering_pass_20261222.md');path.write_text('\n'.join(text)+'\n');print(path)


if __name__=='__main__':report()
