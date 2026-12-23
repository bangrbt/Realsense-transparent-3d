"""Offline mask gallery and interactive mesh viewer for a completed local run."""
import html
import json
from pathlib import Path
import cv2
import numpy as np


def panel(image, width=340, height=360):
    scale=min(width/image.shape[1],height/image.shape[0])
    resized=cv2.resize(image,(max(1,round(image.shape[1]*scale)),max(1,round(image.shape[0]*scale))))
    out=np.full((height,width,3),(35,30,23),np.uint8)
    y=(height-resized.shape[0])//2;x=(width-resized.shape[1])//2
    out[y:y+resized.shape[0],x:x+resized.shape[1]]=resized
    return out


def build_report(out):
    import open3d as o3d
    import plotly.graph_objects as go
    import plotly.io as pio
    from PIL import Image
    from transparent3d.scene import read_json,write_image,write_json
    from transparent3d.mesh_preview import OrthographicPreview
    out=Path(out);summary=read_json(out/'summary.json');source=Path(summary['source'])
    evaluation=summary.get('segmentation') or {};scores=evaluation.get('rows',{})
    entries=read_json(out/'segmentation/predictions.json')
    labels=read_json(source/'labels.json') if (source/'labels.json').exists() else {}
    gallery=out/'gallery';gallery.mkdir(exist_ok=True)
    names=sorted(entries);frames=[];overview=[]
    selected=set(np.linspace(0,len(names)-1,min(12,len(names))).round().astype(int))
    for index,name in enumerate(names):
        rgb=cv2.imread(str(source/'color'/(name+'.png')))
        mask=cv2.imread(str(out/'segmentation/masks'/(name+'.png')),0)>0
        entry=labels.get(name,{})
        truth=cv2.imread(str(source/entry['path']),0)>0 if entry.get('human_reviewed') is True and entry.get('source')=='manual' else None
        yy,xx=np.where(mask)
        if len(xx):
            pad=max(24,round(.20*(yy.max()-yy.min()+1)))
            x0,x1=max(0,xx.min()-pad),min(rgb.shape[1],xx.max()+pad+1)
            y0,y1=max(0,yy.min()-pad),min(rgb.shape[0],yy.max()+pad+1)
        else:x0,y0,x1,y1=0,0,rgb.shape[1],rgb.shape[0]
        overlay=rgb.copy()
        overlay[mask]=(.78*overlay[mask]+.22*np.array([40,220,40])).astype(np.uint8)
        contours,_=cv2.findContours(np.uint8(mask),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay,contours,-1,(30,235,40),1)
        difference=np.zeros_like(rgb)
        if truth is not None:
            contours,_=cv2.findContours(np.uint8(truth),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay,contours,-1,(230,70,230),1)
            difference[mask&truth]=(55,170,65)
            difference[mask&~truth]=(20,70,245)
            difference[~mask&truth]=(245,170,20)
        else:difference[mask]=(55,170,65)
        crops=[image[y0:y1,x0:x1] for image in (rgb,overlay,difference)]
        labeled=[]
        for image,title in zip(crops,('RGB','Prediction (green) / reviewed (pink)','TP green / FP red / FN blue')):
            tile=panel(image)
            tile=cv2.copyMakeBorder(tile,30,0,0,0,cv2.BORDER_CONSTANT,value=(35,30,23))
            cv2.putText(tile,title,(8,21),cv2.FONT_HERSHEY_SIMPLEX,.42,(235,235,235),1,cv2.LINE_AA)
            labeled.append(tile)
        triptych=np.hstack(labeled)
        write_image(gallery/(name+'.jpg'),triptych)
        measured=scores.get(name,{}).get('geotrans',{})
        frames.append({'name':name,'image':'gallery/'+name+'.jpg',
                       'iou':measured.get('iou'),'bf2':measured.get('bf2'),
                       'holdout':name in summary['geometry'].get('independent_test_views',[]),
                       'warnings':entries[name].get('needs_review_reasons',[])})
        if index in selected:
            tile=panel(crops[1],240,280)
            cv2.putText(tile,name+(f' IoU {measured["iou"]:.3f}' if measured.get('iou') is not None else ''),
                        (8,20),0,.45,(0,255,255),1,cv2.LINE_AA)
            overview.append(tile)
    columns=4;rows=(len(overview)+columns-1)//columns
    contact=np.full((rows*280,columns*240,3),(35,30,23),np.uint8)
    for i,tile in enumerate(overview):contact[i//columns*280:(i//columns+1)*280,i%columns*240:(i%columns+1)*240]=tile
    write_image(out/'mask_overview.jpg',contact)
    mesh=o3d.io.read_triangle_mesh(str(out/'reconstruction/mesh.ply'));mesh.compute_vertex_normals()
    vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.triangles)
    preview=OrthographicPreview(vertices,faces)
    rendered=[Image.fromarray(preview.render(420,420,float(a))) for a in np.linspace(0,2*np.pi,48,endpoint=False)]
    rendered[0].save(out/'mesh_turntable.gif',save_all=True,append_images=rendered[1:],duration=90,loop=0)
    write_image(out/'mesh_preview.png',cv2.cvtColor(np.concatenate([np.asarray(rendered[i]) for i in (0,12,24)],axis=1),cv2.COLOR_RGB2BGR))
    # Mesh coordinates retain world metres. Displaying in mm is a unit conversion,
    # never a fitted rescaling against a reference object.
    xyz=vertices*1000
    fig=go.Figure(go.Mesh3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],i=faces[:,0],j=faces[:,1],k=faces[:,2],
        color='#58bbd9',flatshading=True,lighting=dict(ambient=.4,diffuse=.8,specular=.25,roughness=.6),name='Transparent3DSDF'))
    fig.update_layout(template='plotly_dark',paper_bgcolor='#111827',height=580,margin=dict(l=0,r=0,b=0,t=10),
        scene=dict(aspectmode='data',xaxis_title='X (mm)',yaxis_title='Y (mm)',zaxis_title='Z (mm)',
                   camera=dict(up=dict(x=0,y=0,z=1),eye=dict(x=1.5,y=-2,z=1.2))))
    mesh_html=pio.to_html(fig,include_plotlyjs=True,full_html=False,config={'displaylogo':False,'responsive':True})
    metric=evaluation.get('geotrans') or {}
    def number(value):return f'{value:.4f}' if isinstance(value,(float,int)) else 'chưa có'
    geometry=summary['geometry']
    reasons=geometry.get('quality',{}).get('reasons',[])
    reasons_html=''.join('<li>'+html.escape(str(reason))+'</li>' for reason in reasons)
    frames_json=json.dumps(frames,ensure_ascii=False).replace('</','<\\/')
    page='''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GeoTrans — Kết quả D455</title><style>
body{margin:0;background:#0b1020;color:#e6edf7;font:16px/1.65 system-ui,sans-serif}main{max-width:1200px;margin:auto;padding:32px 24px}h1,h2{line-height:1.25}h1{font-size:32px;margin-bottom:12px}h2{margin-top:38px}a{color:#7dd3fc}.muted{color:#a6b4c9}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.card,section{background:#111827;border:1px solid #29354c;border-radius:12px;padding:18px}.card b{display:block;font-size:26px;color:#7dd3fc}img{max-width:100%;height:auto;border-radius:8px}input[type=range]{width:64%;vertical-align:middle}button,select{background:#233451;color:#e6edf7;border:1px solid #456080;border-radius:6px;padding:8px;margin:4px}code{overflow-wrap:anywhere;font-size:13px}.note{border-left:4px solid #f0b85d;padding:12px 18px;background:#242031;border-radius:6px}.downloads{display:flex;gap:22px;flex-wrap:wrap}@media(max-width:700px){.cards{grid-template-columns:1fr 1fr}main{padding:20px 12px}}
</style><main><p class="muted">TRANSPARENT3D · GEOTRANS-SAM2 · THỰC NGHIỆM CỤC BỘ</p>
<h1>COUNT góc D455 → phân đoạn → hình dạng 3D</h1>
<p>Chai trong suốt được giữ cố định; camera di chuyển quanh vật. Grounding DINO + SAM 2.1 và kiểm tra LOVO chạy cục bộ. Transparent3DSDF tối ưu từ đầu; không dùng nhãn xác nhận để suy luận hoặc khớp mesh.</p>
<div class="cards"><div class="card">Ảnh đã phân đoạn<b>COUNT</b></div><div class="card">IoU mask / nhãn xác nhận<b>MASKIOU</b></div><div class="card">Boundary F1 @ 2 px<b>MASKBF</b></div><div class="card">IoU mesh ở góc giữ lại<b>MESHTEST</b></div></div>
<p class="note">Đây là kiểm tra cùng cảnh phát triển. Pose D455 là ước lượng; IoU silhouette và kích thước mesh chưa xác nhận độ chính xác 3D theo mm. Adapter BR-TEM/ABR smoke không được dùng trong lượt này.</p>
<h2>1. Kiểm tra mask từng góc</h2><section><p><button id="prev">← Trước</button><select id="select"></select><button id="next">Sau →</button><span id="frameMeta"></span></p><input id="range" type="range" min="0" max="MAXFRAME" value="0"><span id="position"></span><p><img id="frame" alt="RGB, prediction và sai khác so với nhãn đã xác nhận"></p><p id="warnings" class="muted"></p><p class="muted">Ảnh đã phóng vùng vật theo prediction để thấy rõ biên. Các chỉ số được chấm trên raster gốc.</p></section>
<h2>2. Xoay và phóng to mesh</h2><section>MESHVIEW<p class="muted">Kéo chuột để xoay; cuộn để phóng. Trục hiển thị mm được đổi đơn vị từ world mét, không căn scale theo mẫu chuẩn.</p></section>
<p class="downloads"><a href="reconstruction/mesh.ply" download>Tải mesh PLY</a><a href="summary.json">Số liệu và cấu hình JSON</a><a href="reconstruction/report.json">Báo cáo hình học</a><a href="segmentation/evaluation.json">Chấm mask từng ảnh</a></p>
<h2>3. Bản xem nhanh</h2><section><img src="mesh_preview.png" alt="Ba hướng mesh"><p><img src="mesh_turntable.gif" width="420" alt="Mesh quay 360 độ"></p><img src="mask_overview.jpg" alt="Mask tại 12 góc"></section>
<h2>4. Giới hạn của lượt chạy</h2><section><ul>REASONS</ul><p>Giữ riêng các góc để chấm silhouette; chưa có CAD/quét phủ mờ hoặc đo vật lý độc lập. Hình bao ngoài không xác nhận lòng sâu hoặc độ dày. Mesh được xuất trực tiếp từ thuật toán, không được sửa hình thủ công cho trang báo cáo.</p><p class="muted">Nguồn: <code>SOURCE</code><br>Tệp gốc, pose gốc và nhãn: bảo toàn SHA-256.</p></section></main>
<script>const frames=FRAME_DATA;let current=0;const range=document.getElementById('range'),sel=document.getElementById('select');frames.forEach((f,i)=>{let o=document.createElement('option');o.value=i;o.textContent=f.name+(f.holdout?' · giữ lại':'');sel.appendChild(o)});function show(i){current=(i+frames.length)%frames.length;let f=frames[current];range.value=current;sel.value=current;document.getElementById('frame').src=f.image;document.getElementById('position').textContent=(current+1)+' / '+frames.length;document.getElementById('frameMeta').textContent='IoU '+(f.iou==null?'—':f.iou.toFixed(4))+' · BF1 '+(f.bf2==null?'—':f.bf2.toFixed(4));document.getElementById('warnings').textContent=f.warnings.join(' · ')}range.oninput=()=>show(+range.value);sel.onchange=()=>show(+sel.value);document.getElementById('prev').onclick=()=>show(current-1);document.getElementById('next').onclick=()=>show(current+1);show(0);</script></html>'''
    for key,value in {'COUNT':str(summary['predicted_views']),'MASKIOU':number(metric.get('iou')),
        'MASKBF':number(metric.get('bf2')),'MESHTEST':number(geometry.get('heldout_mean_iou')),
        'MAXFRAME':str(len(frames)-1),'REASONS':reasons_html,
        'SOURCE':html.escape(str(source)),'FRAME_DATA':frames_json,'MESHVIEW':mesh_html}.items():page=page.replace(key,value)
    (out/'index.html').write_text(page,encoding='utf-8')
    write_json(out/'viewer_manifest.json',{'frames':len(frames),'mesh_vertices':len(vertices),'mesh_triangles':len(faces),
        'html':'index.html','interactive_mesh':True,'external_assets':False,'predicted_model_altered':False})
    (out/'README.md').write_text('# Kết quả GeoTrans trên D455\n\nMở `index.html` để xem mesh xoay và mask từng ảnh.\n\n'
        'Nguồn: '+str(source)+'\n\nCác chỉ số chỉ thuộc cùng cảnh; chưa xác nhận độ chính xác 3D theo mm.\n',encoding='utf-8')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('out',type=Path)
    build_report(parser.parse_args().out)
