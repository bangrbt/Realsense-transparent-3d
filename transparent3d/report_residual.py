"""Full metric tables, provenance and renders for the residual experiment."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from transparent3d.scene import read_json,write_json
from transparent3d.real_protocol import ORIGINAL,sha


def report(root):
    scores={name:read_json(root/'evaluation'/name/'scores.json') for name in
            ('scene2','scene4','scene5','canister','bottle','cup')}
    geometry=read_json(root/'geometry/surface_scores.json')
    curve={}
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for label in ['control','disabled']:
        data=read_json(root/label/'B/validation.json');history=data['history']
        chosen=max(history,key=lambda row:row['score'])
        curve[label]=dict(selected_step=chosen['step'],validation=chosen,seed=data['seed'])
        for ax,key in zip(axes,['iou','score']):
            ax.plot([r['step'] for r in history],[r[key] for r in history],marker='.',label=label)
            ax.set_xlabel('Step');ax.set_title('scene2 '+key);ax.grid(alpha=.25)
    axes[0].legend();fig.tight_layout();fig.savefig(root/'validation_curve.png',dpi=160);plt.close(fig)
    write_json(root/'selected.json',curve)
    lines=['# Run B residual và Canister 3D · 21 December 2026','',
        'Hai lượt 1200 bước đã chạy trên split cũ, không thu D455 mới. scene2 là nguồn chọn checkpoint duy nhất. Tệp checkpoint mặc định giữ nguyên. Kết quả không ủng hộ tắt residual cho mọi vật chưa học.',
        '',
        '[Lệnh tái hiện](../../docs/residual_isolation.md) · [Bộ chỉ số](../experiments/residual_isolation_20261221/) · [Đường học](../experiments/residual_isolation_20261221/validation_curve.png)',
        '',
        '## Run B ablation',
        '',
        'Giữ nguyên các cờ yêu cầu --run B --steps 1200 --tta-mode legacy_multiscale. Control dùng --ablation none, lượt còn lại dùng disable_native_residual. Thay đường dẫn D455 chưa thu bằng split có sẵn, không dùng --dataset-manifest. Train scene1/3/4 và 25% ảnh tự sinh. Mạng khởi tạo ngẫu nhiên, seed 1023, cùng optimizer và cùng rule chọn. Đây là hai lượt train mới, không giả định byte-for-byte trùng checkpoint Run B cũ.',
        '',
        f"Control chọn bước {curve['control']['selected_step']}, disabled chọn bước {curve['disabled']['selected_step']}. Tập đánh giá được chấm sau khi khóa checkpoint. scene4 là cảnh đã học. scene5/Canister chỉ hồi quy, KeyPose/ClearGrasp là các vật giữ riêng đã có báo cáo lịch sử.",
        '',
        'Thêm control_no_edit bằng chính trọng số control, chỉ đặt residual bound về 0 lúc suy luận. So sánh này giữ cả Stage 1 cố định. Lượt disabled được train lại còn thay gradient, clipping và bước được chọn, nên không thể quy mọi chênh lệch của nó cho bước sửa mask lúc suy luận.',
        '',
        '| Cảnh / nhánh | IoU | Worst5 | BF2 | BF4 | Glass FN | Top | Bottom |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,d in scores.items():
        for model in ['control','disabled','control_no_edit']:
            for suffix in ['raw','post']:
                row=d['mean'][model+'_'+suffix]
                vals=[row[k] for k in ['iou','worst5','bf2','bf4','glass_fn','top','bottom']]
                lines.append('| '+name+' '+model+' '+suffix+' | '+' | '.join(f'{v*100:.3f}' for v in vals)+' |')
    lines+=['',
        'Ở cùng trọng số control, bật residual làm IoU thay đổi khoảng -1,09 điểm trên Canister, -0,88 trên scene5, -0,09 trên KeyPose và +0,92 trên ClearGrasp. Recall đáy Canister tăng khoảng 1,03 điểm, scene5 tăng 0,38, ClearGrasp giảm 0,96. Hiệu ứng trực tiếp nhỏ và không đồng nhất. Lượt train disabled cải thiện IoU scene5/KeyPose nhưng giảm Canister/ClearGrasp và làm recall đáy Canister giảm mạnh. Vì vậy chưa có cơ sở tắt residual toàn cục. Lỗi phân loại/khái quát của Stage 1 và checkpoint selection vẫn quan trọng.',
        '',
        '## Canister 3D isolation',
        '',
        'Các lượt Original hflip, Run B và GT SDF dùng cùng 104 pose, cùng workspace, grid 32→48, 600 bước SDF, 200 bước khởi tạo hull, seed và holdout. Không đọc mesh tham chiếu khi fit, không ICP, không đổi scale. Mask Run B ở đây là checkpoint đã khóa của Step 1, không phải control vừa train. Hash nằm trong geometry/protocol.json. RGB được cung cấp để xuất overlay, không đưa vào loss hình học. Không có depth bề mặt hoặc hiệu chỉnh pose.',
        '',
        'GT mask là hình chiếu publisher, chỉ được dùng trong diagnostic ceiling theo yêu cầu. Nó không đi vào mask inference hoặc fit của hai nhánh dự đoán. Bề mặt tham chiếu chỉ được mở sau khi xuất mesh. GT contour off/on là một phép hậu xử lý trường đường bao riêng trên cùng GT mask, cùng fine field 0,8 mm, khác đúng bước ổn định lát. Nó không chứng minh SDF coarse tự học được chi tiết tương ứng.',
        '',
        '| Mesh | Mean mm | Median mm | P95 mm | Body mean mm | Body median | Body P95 | Bottom mean mm | Bottom median | Bottom P95 | F1@1mm | F1@5mm | Kín | Cặp tự giao | Cạnh lỗi |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|']
    for label,d in geometry.items():
        regions=d['regions'];values=[]
        for key in ['all','body20_90','bottom_lt20']:
            for stat in ['mean_mm','median_mm','p95_mm']:values.append(f'{regions[key][stat]:.4f}')
        values.extend([f"{d['fscore_mm']['1']['fscore']:.4f}",f"{d['fscore_mm']['5']['fscore']:.4f}",
                       str(d['watertight']),str(d['self_intersection_pairs']),str(d['nonmanifold_edges'])])
        lines.append('| '+label+' | '+' | '.join(values)+' |')
    post=read_json(root/'geometry/GT_contour_on/post.json')
    lines+=['',
        'Khoảng cách là point-to-surface hai chiều, 60000 mẫu mỗi chiều, seed 17. Vùng thân lấy 20 ≤ z < 90 mm, đáy z < 20 mm theo từng điểm nguồn trong mỗi chiều, không cắt mesh rồi tạo thêm nắp. F-score có đủ ngưỡng 1/2/5 mm trong surface_scores.json. GT mask không thể xác định hoàn toàn đáy khuất hoặc lòng trong.',
        '',
        f"Thuật toán nhận {post['eligible_slices']} lát đủ điều kiện trong lượt hiện tại. 130 là số liệu lịch sử của lượt khác, không phải tham số cố định và không được ép vào thí nghiệm mới.",
        '',
        'Ứng viên contour đầu tiên dùng bbox của SDF thô và bị cắt phần nhô, tạo cạnh hở. Đã giữ bản đó ở outputs/diagnostics/GT_contour_*_truncated. Sửa miền tìm kiếm dựa vào coarse hull của mask trong workspace và kiểm tra field kín trước khi trích mặt. Không dùng sai số so với mesh tham chiếu để chọn miền hay chọn checkpoint. Các lượt SDF không đổi. Bật ổn định lát làm trường thân mượt hơn nhưng tăng sai số thân và sai số trung bình so với contour off trong phép đo này. Phần đáy vẫn khó ngay với GT mask.',
        '',
        '![Front](../experiments/residual_isolation_20261221/geometry/front_comparison.png)',
        '',
        '![Side](../experiments/residual_isolation_20261221/geometry/side_comparison.png)',
        '',
        '## Dữ liệu cục bộ',
        '',
        'Có dữ liệu RGB-D chưa gán nhãn, vì vậy không kết luận ổ đĩa không còn ảnh thật. Phiên cup scene_20261202_224853_465842 có 17 cặp hợp lệ và không có ID vật thể hoặc nhãn được xác nhận. File initialization/empty_table_color.png thực tế chứa chiếc cốc ngay trong workspace đã khai báo, nên không dùng nó như nền trống. [Ảnh kiểm tra ROI](../experiments/residual_isolation_20261221/cup_initialization_roi.jpg) giữ nguyên ảnh gốc và chỉ vẽ đường biên workspace. Hai phiên chai không có nhãn xác nhận có 21 và 5 cặp, ID vật thể chưa rõ. Chúng là ứng viên cần xác nhận danh tính/nhãn, chưa tự động trở thành ID train/test mới. Không đưa các phiên này vào hai lượt đã chạy. Ngoài ra còn 50 frame chai D455 đã có nhãn xác nhận, vốn được dùng bởi checkpoint gốc nhưng chưa nằm trong recipe Run B ba scene. Chúng có thể bổ sung miền D455 cho lượt train tương lai sau khi khóa ID, vẫn giữ các phiên chai chưa rõ danh tính ngoài blind split cho đến khi xác nhận.',
        '',
        'Các RGB-D public hiện có đều đã thuộc train/val hoặc được giữ lại. KeyPose chỉ có RGB trái ở local subset. NeTO dog có 36/36 image trùng mask và bị loại. [Audit JSON](../experiments/residual_isolation_20261221/local_audit.json) ghi số cặp, nhãn và trạng thái từng phiên.',
        '',
        'Đề xuất tiếp theo nếu được cấp phép bổ sung dữ liệu là full KeyPose với split theo physical object ID. Train bottle_1, bottle_2, cup_0, mug_1, mug_2, mug_3, heart_0, tree_0. Val cup_1, mug_4. Blind mới ball_0, mug_0, mug_5, mug_6. Giữ bottle_0 và các tập test/hồi quy hiện tại ở vai trò cũ. Dùng các texture/pose của mỗi ID trong đúng split đó, chỉ lấy RGB, transparent Dt depth và mask. Không lấy mô hình hay trọng số.',
        '',
        'Danh sách ID và định dạng dữ liệu được đối chiếu từ [README chính thức KeyPose](https://raw.githubusercontent.com/google-research/google-research/master/keypose/README.md). TransCG cũng cung cấp RGB-D, mask và pose theo [trang dữ liệu chính thức](https://graspnet.net/transcg), nhưng metadata đang có không đủ để xác nhận object-ID disjoint cho mọi scene chưa tải. Không gán tùy ý scene6/7 thành train/test khi chưa kiểm tra model_list.',
        '',
        '## Kiểm thử và giới hạn',
        '',
        'Full suite có 218 bài đạt trong sandbox và 1 bài CUDA chạy riêng đạt, tổng 219. Các kiểm tra mới gồm khoảng cách bề mặt của mesh giống nhau, thống kê vùng theo chiều cao, render giữ scale và ổn định lát không ép số 130. Có một lỗi kỹ thuật ban đầu ở helper 3D thiếu RGB để xuất overlay. Đã chạy lại các SDF từ đầu với cùng mask/cấu hình, không dùng kết quả fit dở.',
        '',
        '[Test log](../diagnostics/residual_isolation_tests_final.log) · [CUDA](../diagnostics/residual_isolation_cuda_test.log)',
        '',
        'Không sửa UR3/hand-eye, layout Studio, scan hay báo cáo cũ. Các module mới là eval_residual.py, isolation_3d.py, audit_local_objects.py, report_residual.py. Thêm docs/residual_isolation.md và tests/test_residual_isolation.py. Không có mạng hoặc trọng số bên ngoài.',
        '',
        'SHA-256 checkpoint mặc định trước và sau là '+sha(ORIGINAL)+'.',
        '',
        '## Lệnh chính xác','']
    code=Path('docs/residual_isolation.md').read_text().split('```bash')[1].split('```')[0]
    lines+=['```bash'+code+'```']
    Path('outputs/reports/residual_isolation_20261221.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('outputs/experiments/residual_isolation_20261221'))
    report(p.parse_args().root)
