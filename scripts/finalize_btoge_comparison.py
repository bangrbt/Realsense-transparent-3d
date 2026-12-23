#!/usr/bin/env python3
"""Collect paired BTOGE runs after scoring; preserve every measured outcome."""
import sys,html
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,open3d as o3d
from PIL import Image,ImageDraw,ImageFont
from transparent3d.scene import read_json,write_json
from transparent3d.mesh_preview import OrthographicPreview
from transparent3d.foundation_segmentation import file_digest


def finalize(out):
    out=Path(out);protocol=read_json(out/'protocol.json');parent=Path(protocol['parent_run'])
    a=read_json(parent/'evaluation.json');b=read_json(out/'evaluation.json')
    assert read_json(parent/'protocol.json')['configuration']==protocol['configuration']
    assert read_json(parent/'session/frames.json')==read_json(out/'session/frames.json')
    af=a['surface_metrics']['final'];bf=b['surface_metrics']['final']
    rows=[['Mask IoU so scan chiếu',f"{a['segmentation']['iou']*100:.2f}%",f"{b['segmentation']['iou']*100:.2f}%"],
        ['BF@2px',f"{a['segmentation']['bf2']*100:.2f}%",f"{b['segmentation']['bf2']*100:.2f}%"],
        ['IoU mesh 20 góc heldout',f"{a['geometry_silhouette']['heldout']['final']['iou']*100:.2f}%",f"{b['geometry_silhouette']['heldout']['final']['iou']*100:.2f}%"],
        ['Surface mean mm',f"{af['symmetric_mean_mm']:.3f}",f"{bf['symmetric_mean_mm']:.3f}"],
        ['Surface median mm',f"{af['median_mm']:.3f}",f"{bf['median_mm']:.3f}"],
        ['Surface P95 mm',f"{af['p95_mm']:.3f}",f"{bf['p95_mm']:.3f}"],
        ['F1@2 mm',f"{af['thresholds_mm']['2']['fscore']*100:.2f}%",f"{bf['thresholds_mm']['2']['fscore']*100:.2f}%"],
        ['F1@5 mm',f"{af['thresholds_mm']['5']['fscore']*100:.2f}%",f"{bf['thresholds_mm']['5']['fscore']*100:.2f}%"]]
    summary=dict(before=str(parent),after=str(out),metrics=rows,views=104,changed_masks=37,
        same_camera_and_split=True,same_SDF_settings=True,SDF_iterations_each=600,
        after_extra_compute='one geometry-guided SAM2 pass plus a second SDF fit',
        strict_LOVO=False,blind_test=False,reference_used_for_fit_or_surface_candidate_selection=False,
        evaluation_scope='development regression against publisher scan in publisher registration',
        geometry_heldout_projection_improved=False,surface_mean_improved=bf['symmetric_mean_mm']<af['symmetric_mean_mm'],
        tests=dict(full_suite_total=382,passed=381,skipped=1),
        final_mesh_sha256=file_digest(out/'mesh_final.ply'))
    write_json(out/'comparison.json',summary)
    reference=ROOT/'outputs/experiments/btoge_single_canister_20261220/session/reference.ply'
    meshes=[o3d.io.read_triangle_mesh(str(p)) for p in [parent/'mesh_final.ply',out/'mesh_final.ply',reference]]
    common=np.concatenate([np.asarray(m.vertices) for m in meshes]);center=(common.min(0)+common.max(0))/2
    board=Image.new('RGB',(1440,460),'#17202c');draw=ImageDraw.Draw(board);font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    labels=['Trước vòng prompt hình học','Sau vòng prompt hình học','Scan nguồn chỉ để chấm']
    subtitles=[f"Mean {af['symmetric_mean_mm']:.2f} mm • P95 {af['p95_mm']:.2f} mm",f"Mean {bf['symmetric_mean_mm']:.2f} mm • P95 {bf['p95_mm']:.2f} mm",'Cùng hệ tọa độ • không ICP/fit scale']
    for col,(mesh,label,sub) in enumerate(zip(meshes,labels,subtitles)):
        preview=OrthographicPreview(np.asarray(mesh.vertices),np.asarray(mesh.triangles));preview.vertices=common;preview.center=center
        board.paste(Image.fromarray(preview.render(480,390,.65)),(480*col,0))
        draw.text((480*col+12,400),label,font=ImageFont.truetype(font,18),fill='white')
        draw.text((480*col+12,432),sub,font=ImageFont.truetype(font,15),fill='#bad3df')
    board.save(out/'before_after_mesh.jpg',quality=95)
    table='<table><tr><th>Phép đo</th><th>Trước</th><th>Sau prompt hình học</th></tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'
    block='<section id="paired-regression"><h2>Đối chiếu đầy đủ cùng 104 ảnh</h2>'+table+'<p>IoU hình chiếu heldout giảm nhẹ, dù mask IoU và khoảng cách bề mặt được cải thiện. Đây là regression cảnh đã dùng phát triển, không phải blind test. Nhánh sau thêm một vòng SAM2 và một lượt SDF; không coi là cùng ngân sách toàn hệ.</p><img src="before_after_mesh.jpg"><p><a href="comparison.json">Số liệu so sánh</a> · <a href="'+str(parent/'index.html')+'">Lượt baseline đầy đủ</a></p></section>'
    page=out/'index.html';text=page.read_text()
    if 'id="paired-regression"' not in text:text=text.replace('<h2>Mesh thực và mẫu quét tham chiếu</h2>',block+'<h2>Mesh thực và mẫu quét tham chiếu</h2>')
    page.write_text(text)
    relative='../experiments/'+out.name
    md=['# BTOGE — kết quả phân đoạn và tái tạo 3D','',f'[Mở báo cáo tương tác và toàn bộ 104 ảnh]({relative}/index.html).','',
        'Cảnh j_002 Canister, 104 ảnh/4 vòng camera. Dùng SAM2.1 pretrained cục bộ và Transparent3DSDF tự viết; pose robot nguồn cố định. '+
        'Không dùng adapter D455 bị thu hồi. Lượt sau thêm một vòng mesh train dẫn hướng box/ba điểm SAM2 cho 37 ảnh rồi fit lại SDF cùng 600 bước.','',
        '| Phép đo | Trước | Sau |','|---|---:|---:|']
    md+=['| '+' | '.join(row)+' |' for row in rows]
    t=b['topology']['final']
    md+=['',f"Mesh cuối: **{t['vertices']:,} đỉnh, {t['triangles']:,} tam giác, {t['components']} thành phần, kín={t['watertight']}, tự cắt={t['self_intersecting']}**.",
        '',f'![Mesh trước sau và scan nguồn]({relative}/before_after_mesh.jpg)','',
        f'[Tải mesh dự án PLY]({relative}/mesh_final.ply) · [Xoay mô hình với bản đồ sai số]({relative}/mesh_interactive.html) · [Ví dụ góc 000104]({relative}/gallery/000104.jpg).','',
        'Sai số lấy 60.000 mẫu mỗi chiều tới scan nhà phát hành, cùng hệ tọa độ, không ICP/fit scale. Reference mask là hình chiếu từ cùng scan; '+
        'không phải manual mask độc lập. Sai số phụ thuộc đăng ký nguồn; chưa xác nhận bề dày/hốc khuất. Cảnh đã dùng phát triển, không phải test mù. '+
        'Prompt của góc train có thể phụ thuộc gián tiếp mask ban đầu qua mesh, nên đây chưa phải LOVO nghiêm ngặt.','',
        'Không phải mọi chỉ số đều tăng: IoU mesh heldout giảm nhẹ từ 94,91% xuống 94,61%. Báo đủ kết quả và giữ tất cả run/candidate riêng.','',
        'Đã kiểm bảo toàn 643 file BTOGE. Bộ kiểm tra phần mềm cuối: 382 test, 381 đạt, 1 bỏ qua. '+
        'Lượt fit dài có worker/PID/log riêng để không mất việc khi terminal hết thời gian; chưa có optimizer-resume trong core.','',
        'Đính chính D455: 50 mask chai chưa được review thực. Đã sửa annotation status, giữ raster/weights, thu hồi validation adapter và mạng riêng cảnh; '+
        'mạng MaskNet toàn cục và SDF của dự án vẫn được giữ. Các IoU/BF D455 cũ chỉ là độ khớp annotation chưa xác minh.','',
        '[Quy trình tái lập](../../docs/BTOGE_GEOTRANS.md) · [Nguồn B-TOGE TU Wien](https://researchdata.tuwien.at/records/3b85h-y6t96).']
    (ROOT/'outputs/reports/btoge_geotrans_20261223.md').write_text('\n'.join(md)+'\n')
    print('FINALIZED',out,'mean_mm',bf['symmetric_mean_mm'],'P95_mm',bf['p95_mm'],flush=True)


if __name__=='__main__':finalize(ROOT/'outputs/experiments/btoge_geotrans_prompted_20261223')
