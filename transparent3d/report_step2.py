"""Export reproducible training curves and complete native-pixel comparisons."""
from pathlib import Path
import json
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from transparent3d.scene import read_json,write_json,write_image
from transparent3d.real_protocol import sha,ORIGINAL

ROOT=Path('outputs/experiments/step2_edges')


def run():
    curves={}
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for name in ('S25','S40'):
        d=read_json(ROOT/name/'validation.json');h=d['history']
        if h[-1]['step']!=3000:raise ValueError('Training incomplete')
        for ax,key in zip(axes,('iou','score','worst5')):
            ax.plot([v['step'] for v in h],[v[key] for v in h],label=name,marker='.')
            ax.set_title(key);ax.set_xlabel('Training step');ax.grid(alpha=.25)
        selected=max(h,key=lambda r:r['score'])
        curves[name]=dict(selected_step=selected['step'],selected=selected,
             last_score=h[-1]['score'],last_three_score_range=max(v['score'] for v in h[-3:])-min(v['score'] for v in h[-3:]),
             last_three_gain=h[-1]['score']-h[-3]['score'],
             status='validation still varies; no proof of convergence' if max(v['score'] for v in h[-3:])-min(v['score'] for v in h[-3:])>.005 else 'last three measurements approximately flat')
    axes[0].legend();fig.tight_layout();fig.savefig(ROOT/'training_curve.png',dpi=180);plt.close(fig)
    write_json(ROOT/'saturation.json',curves)
    rows=['# Transparent3D Step 2',
        '',
        'Hai cấu hình Step 2 không đạt yêu cầu thay thế. Chất lượng trên cảnh đã học tăng nhưng Canister và cốc ClearGrasp giảm rõ rệt. Checkpoint mặc định được giữ nguyên. Các cấu hình được chọn chỉ theo scene2. Dữ liệu test có hai vật thể và đã từng có báo cáo, chưa phải mẫu mù hoàn toàn.',
        '',
        '[Lệnh chạy](../../docs/step2_mask_edges.md) · [Nguồn gốc](../experiments/step2_edges/provenance.json) · [Đường học](../experiments/step2_edges/training_curve.png)',
        '',
        '## Chẩn đoán trước khi học',
        '',
        'Không tìm thấy ClearGrasp trong các nguồn train đã ghi nhận của checkpoint gốc. Chuỗi serialization có một tham chiếu lịch sử vòng nên không thể chứng minh tuyệt đối mọi lần học trước đây. Các báo cáo liên kết ghi nhận TransCG, D455 tự thu và dữ liệu tự sinh. Điểm tốt trên một crop ClearGrasp không đủ xác định nguồn train.',
        '',
        'NeTO dog có 36/36 ảnh trùng mask, nên loại khỏi suy luận. Không tìm thêm được ID có RGB hợp lệ để mở rộng train/test mà không chuyển vật thể giữ riêng sang train.',
        '',
        'KeyPose có bbox kính rộng 38–42 px trên ảnh 1280 × 720, tương ứng 5,7–6,3 px ở mạng 192 px. Run B có recall Stage 1 và bbox 100% nhưng nhận nhầm nền lớn. Gốc bỏ sót toàn bộ chai. Nhãn và RGB đồng kích thước, overlay bám đúng chai. Ảnh có vùng sáng bão hòa bên phải nhưng chưa có thí nghiệm can thiệp độ sáng để khẳng định nguyên nhân.',
        '',
        '[Ba overlay KeyPose](../experiments/step2_edges/diagnostics/) có tiêu đề, xanh lá là GT và đỏ là dự đoán.',
        '',
        '| Dataset | Plain IoU | Hflip IoU | Scale IoU | Both IoU |',
        '|---|---:|---:|---:|---:|']
    for n in ('scene4','scene5','canister'):
        d=read_json(ROOT/'diagnostics'/f'{n}.json')
        rows.append('| '+n+' | '+' | '.join(f"{d[k]['iou']*100:.3f}" for k in ('plain','hflip','scale','both'))+' |')
    rows+=['','Scale gồm trung bình tỷ lệ 1 và 1,25, hflip giữ nguyên tỷ lệ. Cả bốn nhánh dùng cùng trọng số và trung bình nhánh RGB/physical. Không có consensus ở phép tách này. Hflip giúp nhẹ Canister, multi-scale gây phần lớn mức giảm.',
        '',
        '## Kiến trúc và train',
        '',
        'Khởi tạo ngẫu nhiên, 320 px ở Stage 1, context dilated sẵn có và bổ sung focal BCE tăng trọng số tiền cảnh. Stage 2 dùng ô native 144 px có RGB/Sobel, coarse probability, signed distance của coarse mask và ảnh xám ngữ cảnh rộng. Depth/homography tắt. Giới hạn chỉnh log-odds ±4 được lưu trong metadata. Các quy ước kênh mới có native_policy riêng và tương thích checkpoint cũ.',
        '',
        'Hai lượt cùng seed 1023, 3000 bước, cosine LR, cùng dữ liệu thật. Tỷ lệ synthetic 25% và 40% là chính xác trên toàn lịch. Thêm họa tiết bị biến dạng bên trong thân kính, viền xám/viền trắng trong silhouette và cảnh thu nhỏ. Opaque neighbors giữ nhãn 0. Đây là mô phỏng gần đúng.',
        '',
        'Chọn bằng 0,25 BF1@2 + 0,25 BF1@4 + 0,5 Worst-5% IoU mỗi 300 bước trên scene2. Train scene1/3/4, val scene2, test KeyPose/ClearGrasp. Scene5/Canister chỉ hồi quy. Không dùng CAD/GT để tạo đề xuất hay context.',
        '',
        '![Validation](../experiments/step2_edges/training_curve.png)',
        '']
    for n,c in curves.items():rows.append(f"- {n} chọn bước {c['selected_step']}, score cuối {c['last_score']:.5f}, biên độ ba mốc cuối {c['last_three_score_range']:.5f}. {c['status']}.")
    rows+=['','## Chỉ số',
        '',
        'Mean theo ảnh, Worst-5% là ceil(0,05 N) góc tệ nhất, BF1 đo ở pixel ảnh gốc. Stage-1 recall tại 0,42, mất kính Stage 2 tính trên kính nằm trong bbox. Với gốc, cột mất kính chỉ là mask cuối trong bbox, không có Stage 2 riêng. Post dùng gate không xóa pixel của Step 1, không gradient snap. Raw có thể dùng vị trí thành phần 3D để tách crop.',
        '',
        '| Dataset / model | IoU | Worst5 | BF2 | BF4 | Glass FN | Top | Bottom | S1 recall | Bbox recall | S2 loss in bbox |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    scores={}
    for n in ('scene2','scene4','scene5','canister','bottle','cup'):
        d=read_json(ROOT/'evaluation'/n/'scores.json');scores[n]=d
        for model in ('original','B','S25','S40'):
            for stage in ('raw','post'):
                v=d['mean'][model+'_'+stage]
                cells=['—' if v.get(k) is None else f"{v[k]*100:.3f}" for k in
                      ('iou','worst5','bf2','bf4','glass_fn','top','bottom','stage1_recall','box_recall','stage2_loss_inside')]
                rows.append('| '+n+' '+model+' '+stage+' | '+' | '.join(cells)+' |')
    write_json(ROOT/'all_scores.json',{k:d['mean'] for k,d in scores.items()})
    for name in ('canister','scene5','bottle'):
        paths=sorted((ROOT/'evaluation'/name/'overlays').glob('*.jpg'))
        if not paths:continue
        # Preserve titled full panels, resize uniformly for the summary sheet.
        tiles=[cv2.resize(cv2.imread(str(p)),(1600,250)) for p in paths[:4]]
        write_image(ROOT/(name+'_comparison.jpg'),np.vstack(tiles))
    detail=[]
    for frame in ('000001','000031','000061','000091'):
        path=ROOT/'evaluation/canister/overlays'/f'{frame}.jpg'
        im=cv2.imread(str(path))
        if im is None:continue
        panels=[]
        for title,panel in zip(('Original','Run B 1200','Step 2 syn 25%','Step 2 syn 40%'),np.hsplit(im,4)):
            crop=panel[100:520,480:830]
            crop=cv2.resize(crop,(350,420))
            crop=cv2.copyMakeBorder(crop,58,0,0,0,cv2.BORDER_CONSTANT,value=(20,20,20))
            cv2.putText(crop,title,(8,23),0,.65,(255,255,255),1)
            cv2.putText(crop,'GT green / pred red',(8,47),0,.5,(255,255,255),1)
            panels.append(crop)
        detail.append(np.hstack(panels))
    if detail:write_image(ROOT/'canister_detail.jpg',np.vstack(detail))
    baseline=scores['cup']['mean']['original_raw']
    passes={}
    for model in ('S25','S40'):
        passes[model]=all(scores[n]['mean'][model+'_raw']['iou']>=scores[n]['mean']['original_raw']['iou']
                and scores[n]['mean'][model+'_raw']['bf2']>=scores[n]['mean']['original_raw']['bf2']
                for n in ('cup','bottle','scene5','canister'))
    write_json(ROOT/'replacement_gate.json',dict(passes=passes,original_sha256=sha(ORIGINAL),
                scope='Two test objects plus regression nondegradation, not independent metrology'))
    rows+=['','## Giới hạn và quyết định','',
        'S25 đạt 93,92% IoU trên scene4 đã học nhưng chỉ 16,92% trên Canister. S40 đạt 92,06% và 26,25%. Run B trước đó đạt 90,21% và 51,70%. Trên Canister, recall Stage 1 giảm từ 76,85% của B xuống 29,15% và 42,75%. Stage 2 tiếp tục bỏ sót 68,98% và 57,77% kính trong bbox. Như vậy lần thay đổi này gây mất kính ngay ở tầng phát hiện, đồng thời chưa khắc phục được lỗi trong các ô ảnh. Không có bằng chứng chỉ tăng độ phân giải và kéo dài huấn luyện là đủ.',
        '',
        'S25 bỏ sót toàn bộ chai KeyPose. S40 đạt 2,19% IoU, BF1@4 đạt 4,15%, nhưng recall đáy bằng 0. Trên crop ClearGrasp, S25/S40 chỉ đạt 23,06%/44,91%. Các ảnh so sánh đã kiểm tra cho thấy nhãn bám đúng vật, lỗi là dự đoán. Mask Run B được tính lại và khớp từng pixel với bộ chấm Step 1 trên đủ 178 ảnh, bao gồm validation và các nhóm kiểm tra. Điều này loại trừ việc thay bộ chấm gây ra chênh lệch lớn quan sát được.',
        '',
        'Điều kiện thay mặc định được kiểm tra trên hai vật test và hai cảnh hồi quy. Kết quả '+str(passes)+'. Gốc được giữ nguyên. Điểm cao trên scene4 là kiểm tra cảnh đã học. Các thay đổi độ phân giải, context, loss và dữ liệu được thử đồng thời, chưa phân lập tác động từng thay đổi.',
        '',
        'Bộ kiểm thử đầy đủ có 207 bài đạt và 1 bài CUDA bị bỏ qua trong sandbox, tổng cộng 208 bài. Bài CUDA riêng đạt. Log ở outputs/diagnostics/step2_tests_final.log và bài CUDA riêng ở step2_cuda_test.log. Không sửa UR3/hand-eye hay bố cục Studio. Các module mới là step2_diagnostics.py, step2_masks.py, train_step2.py, eval_step2.py và report_step2.py. Cập nhật real_masks.py và segmentation.py chỉ để đọc schema mới. Dữ liệu gốc và checkpoint mặc định được bảo toàn.',
        '',
        '[Canister](../experiments/step2_edges/canister_detail.jpg) · [scene5](../experiments/step2_edges/scene5_comparison.jpg) · [KeyPose](../experiments/step2_edges/bottle_comparison.jpg)',
        '',
        '## Lệnh chính xác','']
    commands=Path('docs/step2_mask_edges.md').read_text().split('```bash')[1].split('```')[0]
    rows+=['```bash'+commands+'```']
    Path('outputs/reports/step2_edges_20261220.md').write_text('\n'.join(rows)+'\n')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT)
    ROOT=parser.parse_args().root
    run()
