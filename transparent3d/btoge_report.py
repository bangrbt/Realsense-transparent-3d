"""B-TOGE evaluation only after train-only surface selection is locked."""
from pathlib import Path
import html
import cv2,numpy as np,open3d as o3d
from PIL import Image,ImageDraw,ImageFont
from transparent3d.scene import read_json,write_json
from transparent3d.foundation_segmentation import file_digest
from transparent3d.geotrans_training import binary_metrics
from transparent3d.evaluation import surface_metrics,raycast_silhouettes,component_diagnostics,split_mesh
from transparent3d.quality import geometry_view_split
from transparent3d.mesh_preview import OrthographicPreview
from transparent3d.mesh_check import topology as topology_of
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


def topology(mesh):
    return dict(vertices=len(mesh.vertices),triangles=len(mesh.triangles),components=len(mesh.cluster_connected_triangles()[1]),
        **dict(zip(('watertight','self_intersecting'),topology_of(mesh))),
        self_intersection_pairs=len(mesh.get_self_intersecting_triangles()),
        boundary_or_nonmanifold_edges=len(mesh.get_non_manifold_edges(allow_boundary_edges=False)),
        bbox_min_m=np.asarray(mesh.vertices).min(0).tolist(),bbox_max_m=np.asarray(mesh.vertices).max(0).tolist(),
        extent_mm=(np.ptp(np.asarray(mesh.vertices),axis=0)*1000).tolist(),
        component_diagnostics=component_diagnostics(split_mesh(mesh)))


def paint(image,binary,color):
    im=image.copy();use=binary>0;im[use]=np.uint8(.7*im[use]+.3*np.array(color))
    cv2.drawContours(im,cv2.findContours(np.uint8(use),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0],-1,color,1)
    return im


def build_btoge_report(out,source):
    out,source=Path(out),Path(source)
    from scripts.test_btoge_geotrans import scene_for
    selection=read_json(out/'surface_candidates/selection.json')
    final_path=out/'mesh_final.ply';raw_path=out/'reconstruction/mesh.ply'
    final_hash=file_digest(final_path)
    # This is the first reference geometry/mask read in this experiment.
    protocol=read_json(out/'protocol.json');labels=read_json(source/'labels.json')
    parent_run=Path(protocol['parent_run']) if protocol.get('parent_run') else None
    parent_evaluation=(read_json(parent_run/'evaluation.json') if parent_run and (parent_run/'evaluation.json').exists() else None)
    reference=o3d.io.read_triangle_mesh(str(source/'reference.ply'))
    meshes=dict(raw=o3d.io.read_triangle_mesh(str(raw_path)),final=o3d.io.read_triangle_mesh(str(final_path)))
    scene=scene_for(out);train,held=geometry_view_split(scene.views,5);lookup={v.name:i for i,v in enumerate(scene.views)}
    names=[r['stem'] for r in read_json(out/'session/frames.json')];mask_rows=[]
    targets={}
    for name in names:
        y=cv2.imread(str(source/labels[name]['path']),0)>0;targets[name]=y
        mask=cv2.imread(str(out/'segmentation/masks'/(name+'.png')),0)
        metrics=binary_metrics(mask/255.,y)
        mask_rows.append(dict(name=name,metrics=metrics,reference='publisher_scanned_mesh_projection_not_independent_manual_mask'))
    summary={m:float(np.mean([r['metrics'][m] for r in mask_rows])) for m in ('iou','bf2')}
    mask_eval=dict(summary=summary,per_view=mask_rows,views=104,GT_used_for_inference=False,
        labels_origin='publisher_scanned_mesh_projection_with_publisher_registration',
        independent_manual_masks=False,previously_inspected_scene=True,blind_unseen_object_claim=False)
    write_json(out/'segmentation/evaluation.json',mask_eval)
    views=[(v.mask.shape,v.pose) for v in scene.views]
    renders={k:list(raycast_silhouettes(m,views,scene.K)) for k,m in meshes.items()}
    geom_rows=[]
    for i,v in enumerate(scene.views):
        geom_rows.append(dict(name=v.name,split='heldout' if i in held else 'train' if i in train else 'duplicate_direction',
            metrics={k:binary_metrics(np.float32(r[i]),targets[v.name]) for k,r in renders.items()}))
    geom_summary={split:{k:{m:float(np.mean([r['metrics'][k][m] for r in geom_rows if r['split']==split]))
        for m in ('iou','bf2')} for k in meshes} for split in ('train','heldout','duplicate_direction')
        if any(r['split']==split for r in geom_rows)}
    surface={k:surface_metrics(m,reference,samples=protocol['surface_samples_per_direction'],seed=protocol['seed']) for k,m in meshes.items()}
    top={k:topology(m) for k,m in meshes.items()}
    # Exact self-intersection testing of the half-million-face publisher scan
    # is not a model-quality metric and can dominate this evaluation stage.
    top['reference']=dict(vertices=len(reference.vertices),triangles=len(reference.triangles),
        watertight='not_checked',self_intersecting='not_checked',
        extent_mm=(np.ptp(np.asarray(reference.vertices),axis=0)*1000).tolist())
    result=dict(dataset='B-TOGE',scene='j_002',object='Canister',views=104,
        segmentation=summary,geometry_silhouette=geom_summary,surface_metrics=surface,topology=top,
        surface_selection=selection,per_view=geom_rows,training_views=len(train),heldout_views=len(held),
        same_metric_coordinates=True,ICP_applied=False,scale_fitted_to_reference=False,
        reference_mesh_used_for_fit=False,reference_masks_used_for_fit=False,reference_used_for_selection=False,
        D455_adapter_used=False,scope=protocol['scope'],
        geometry_guided_prompt_policy=protocol.get('guided_prompt_policy'),
        parent_run=str(parent_run) if parent_run else None,
        caution='Surface distances depend on publisher hand-eye/object registration. Silhouette measures exterior envelope, not unseen wall thickness or cavities. Reference masks are projections of this same scan, not independent manual labels.')
    write_json(out/'evaluation.json',result)
    # Full per-frame gallery, with failures retained.
    gallery=out/'gallery';gallery.mkdir(exist_ok=True)
    for name in names:
        image=cv2.imread(str(out/'session/color'/(name+'.png')));pred=cv2.imread(str(out/'segmentation/masks'/(name+'.png')),0)>0;y=targets[name]
        previous=(cv2.imread(str(parent_run/'segmentation/masks'/(name+'.png')),0)>0 if parent_run else None)
        union=pred|y
        if previous is not None:union|=previous
        yy,xx=np.where(union)
        if not len(xx):x0,y0,x1,y1=0,0,image.shape[1],image.shape[0]
        else:x0,y0=max(0,xx.min()-30),max(0,yy.min()-30);x1,y1=min(image.shape[1],xx.max()+31),min(image.shape[0],yy.max()+31)
        panels=[('RGB',image),('SAM2 prediction',paint(image,pred,(20,220,250))),
            ('Scan-projected reference',paint(image,y,(70,210,70)))]
        if previous is not None:panels.insert(1,('SAM2 initial before guide',paint(image,previous,(20,220,250))))
        if name in lookup:
            i=lookup[name];panels.append(('Mesh final reprojection',paint(image,renders['final'][i],(240,150,40))))
        width=350;height=max(220,min(500,int(width*(y1-y0)/(x1-x0))))
        board=Image.new('RGB',(width*len(panels),height+65),'#17202c');draw=ImageDraw.Draw(board)
        for c,(label,panel) in enumerate(panels):
            rgb=cv2.cvtColor(cv2.resize(panel[y0:y1,x0:x1],(width,height)),cv2.COLOR_BGR2RGB)
            board.paste(Image.fromarray(rgb),(width*c,0));draw.text((width*c+8,height+7),label,font=ImageFont.truetype(FONT,17),fill='white')
        metrics=next(r['metrics'] for r in mask_rows if r['name']==name)
        draw.text((8,height+35),f"{name} | mask IoU {metrics['iou']:.3f} | publisher scan projection, not manual GT",font=ImageFont.truetype(FONT,15),fill='#bad3df')
        board.save(gallery/(name+'.jpg'),quality=94)
    chosen=[names[i] for i in (0,13,26,39,52,65,78,91)]
    images=[]
    for name in chosen:
        im=Image.open(gallery/(name+'.jpg'));im.thumbnail((1400,520));images.append(im.copy())
    board=Image.new('RGB',(max(im.width for im in images),sum(im.height for im in images)),'#17202c');y=0
    for im in images:board.paste(im,(0,y));y+=im.height
    board.save(out/'segmentation_reprojection_comparison.jpg',quality=93)
    # Mesh previews all use the same scale and center; GT is displayed only now.
    common=np.concatenate([np.asarray(m.vertices) for m in [meshes['raw'],meshes['final'],reference]])
    center=(common.min(0)+common.max(0))/2
    previews={k:OrthographicPreview(np.asarray(m.vertices),np.asarray(m.triangles)) for k,m in dict(meshes,reference=reference).items()}
    for preview in previews.values():preview.vertices=common;preview.center=center
    board=Image.new('RGB',(1440,450),'#17202c');draw=ImageDraw.Draw(board)
    titles={'raw':'Transparent3DSDF raw','final':'Project final mesh','reference':'Publisher scan reference'}
    for col,k in enumerate(('raw','final','reference')):
        board.paste(Image.fromarray(previews[k].render(480,390,.65)),(480*col,0))
        draw.text((480*col+10,401),titles[k],font=ImageFont.truetype(FONT,18),fill='white')
        draw.text((480*col+10,427),f"watertight {top[k]['watertight']} | triangles {top[k]['triangles']}",font=ImageFont.truetype(FONT,14),fill='#bad3df')
    board.save(out/'mesh_comparison.jpg',quality=95)
    gif=[]
    for angle in np.linspace(0,2*np.pi,24,endpoint=False):
        board=Image.new('RGB',(960,400),'#17202c');draw=ImageDraw.Draw(board)
        for col,k in enumerate(('final','reference')):
            board.paste(Image.fromarray(previews[k].render(480,365,float(angle))),(480*col,0))
            draw.text((480*col+10,372),titles[k],font=ImageFont.truetype(FONT,17),fill='white')
        gif.append(board)
    gif[0].save(out/'mesh_rotation.gif',save_all=True,append_images=gif[1:],duration=120,loop=0)
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig=make_subplots(rows=1,cols=2,specs=[[{'type':'scene'},{'type':'scene'}]],subplot_titles=['Project final','Publisher reference only for evaluation'])
    distance_scene=o3d.t.geometry.RaycastingScene(nthreads=2)
    distance_scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(reference))
    vertex_error_mm=1000*distance_scene.compute_distance(o3d.core.Tensor(np.asarray(meshes['final'].vertices,dtype=np.float32)),nthreads=2).numpy()
    for col,k in enumerate(('final','reference'),1):
        mesh=meshes[k] if k in meshes else reference;v=np.asarray(mesh.vertices)*1000;tri=np.asarray(mesh.triangles)
        color_args=(dict(intensity=vertex_error_mm,colorscale='Turbo',cmin=0,cmax=5,
            colorbar=dict(title='Vertex error mm',x=.46),customdata=vertex_error_mm,
            hovertemplate='X %{x:.1f} mm<br>Y %{y:.1f} mm<br>Z %{z:.1f} mm<br>Vertex to scan %{customdata:.3f} mm<extra></extra>')
            if col==1 else dict(color='#e5b85f'))
        fig.add_trace(go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=tri[:,0],j=tri[:,1],k=tri[:,2],name=k,**color_args),row=1,col=col)
        fig.update_scenes(aspectmode='data',xaxis=dict(range=(common[:,0]*1000).take([np.argmin(common[:,0]),np.argmax(common[:,0])]).tolist(),title='X mm'),
            yaxis=dict(range=[common[:,1].min()*1000,common[:,1].max()*1000],title='Y mm'),zaxis=dict(range=[common[:,2].min()*1000,common[:,2].max()*1000],title='Z mm'),row=1,col=col)
    fig.update_layout(height=700,title='B-TOGE: same metric coordinates, no ICP or rescaling',template='plotly_dark')
    fig.write_html(str(out/'mesh_interactive.html'),include_plotlyjs=True,full_html=True)
    changed=[p for p,d in protocol['protected_before'].items() if not Path(p).is_file() or file_digest(p)!=d]
    if changed or file_digest(final_path)!=final_hash:raise ValueError('Source or selected surface changed during score.')
    write_json(out/'verification.json',dict(protected_files_checked=len(protocol['protected_before']),changed=changed,
        selected_mesh_sha256=final_hash,all_views_preserved=len(names)==104,D455_adapter_used=False))
    def table(headers,rows):return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'
    s=surface['final'];body='<h1>B-TOGE Canister — tái tạo GeoTrans và Transparent3DSDF</h1>'
    body+='<p>104 ảnh RGB, pose robot nguồn và K pinhole; SAM2.1 Large đóng băng, không dùng adapter D455 bị thu hồi. Mesh scan/nhãn chiếu chỉ đọc sau khi đã khóa surface selection. Cảnh đã từng được dùng phát triển, đây là regression, không phải benchmark mù.</p>'
    if protocol.get('guided_prompt_policy'):
        guided_index=read_json(out/'segmentation/predictions.json')
        count=sum(m.get('geometry_prompt',{}).get('accepted',False) for m in guided_index.values())
        body+=f'<p><b>Nhánh có prompt hình học:</b> {count}/104 mask được chọn lại bằng box và ba điểm từ mesh dự án fit trên train ở lượt đầu. Một vòng, không học thêm trọng số. Không phải LOVO nghiêm ngặt: prompt của góc train có thể phụ thuộc gián tiếp mask ban đầu của chính nó; heldout không vào fit mesh dẫn hướng. Không dùng scan chuẩn tạo prompt.</p>'
    body+='<p><b>Đính chính D455:</b> Chủ dự án xác nhận các mask chai trước đây chưa review thực. Các số cũ chỉ là khớp annotation chưa xác minh; adapter đã thu hồi validation.</p>'
    body+='<h2>Kết quả đo</h2>'+table(['Phép đo','Giá trị'],[
        ['Mask IoU so nhãn chiếu scan',f"{summary['iou']*100:.2f}%"],['BF@2px',f"{summary['bf2']*100:.2f}%"],
        ['Surface mean đối xứng',f"{s['symmetric_mean_mm']:.3f} mm"],['Surface median',f"{s['median_mm']:.3f} mm"],['Surface P95',f"{s['p95_mm']:.3f} mm"],
        ['F1@1/2/5 mm',' / '.join(f"{s['thresholds_mm'][str(i)]['fscore']*100:.2f}%" for i in (1,2,5))],
        ['Góc geometry train/heldout',f'{len(train)} / {len(held)}'],['Mesh final',f"{top['final']['vertices']} đỉnh / {top['final']['triangles']} tam giác"],
        ['Kín / tự cắt',f"{top['final']['watertight']} / {top['final']['self_intersecting']}"],['Số thành phần',top['final']['components']]])
    body+='<p>Khoảng cách theo mm dựa trên hệ tọa độ đăng ký của nhà phát hành, không áp ICP hoặc fit scale. Mask tham chiếu là hình chiếu từ cùng scan, không phải nhãn tay độc lập. Silhouette không xác nhận thành trong, hốc khuất hoặc độ dày kính.</p>'
    if parent_evaluation:
        before=parent_evaluation;old=before['surface_metrics']['final']
        body+='<h2>Đối chiếu một vòng mesh dẫn hướng prompt</h2>'+table(['Phép đo','Lượt đầu','Sau prompt hình học'],[
            ['Mask IoU',f"{before['segmentation']['iou']*100:.2f}%",f"{summary['iou']*100:.2f}%"],
            ['Surface mean mm',f"{old['symmetric_mean_mm']:.3f}",f"{s['symmetric_mean_mm']:.3f}"],
            ['Surface P95 mm',f"{old['p95_mm']:.3f}",f"{s['p95_mm']:.3f}"],
            ['F1@2 mm',f"{old['thresholds_mm']['2']['fscore']*100:.2f}%",f"{s['thresholds_mm']['2']['fscore']*100:.2f}%"]])
        body+='<p>Cùng camera, cùng split, mỗi SDF 600 bước. Nhánh sau thêm một vòng tạo prompt/SAM2 và một lượt SDF nên tổng thời gian tính lớn hơn. Không coi đây là test mù hoặc LOVO nghiêm ngặt.</p>'
    body+='<h2>Mesh thực và mẫu quét tham chiếu</h2><img src="mesh_comparison.jpg"><p><a href="mesh_interactive.html">Xoay mesh tương tác</a> · <a href="mesh_rotation.gif">GIF final so scan</a> · <a href="mesh_final.ply">Tải mesh dự án PLY</a> · <a href="reconstruction/transparent3d_scene_sdf.pt">Checkpoint SDF</a></p>'
    body+='<h2>Hình chiếu ở các vòng camera</h2><img src="segmentation_reprojection_comparison.jpg">'
    body+='<h2>Ảnh có IoU phân đoạn thấp nhất</h2>'+table(['Ảnh','IoU','BF@2px'],[[r['name'],f"{r['metrics']['iou']:.4f}",f"{r['metrics']['bf2']:.4f}"] for r in sorted(mask_rows,key=lambda x:x['metrics']['iou'])[:10]])
    body+='<details><summary>Toàn bộ 104 ảnh</summary>'+''.join(f'<a href="gallery/{n}.jpg"><img loading="lazy" src="gallery/{n}.jpg"></a>' for n in names)+'</details>'
    body+='<p><a href="evaluation.json">Số liệu đầy đủ</a> · <a href="protocol.json">Protocol</a> · <a href="surface_candidates/selection.json">Candidate selection chỉ dùng train</a> · <a href="verification.json">Bảo toàn nguồn</a> · <a href="https://researchdata.tuwien.at/records/3b85h-y6t96">Nguồn B-TOGE TU Wien</a></p>'
    (out/'index.html').write_text('<!doctype html><html lang="vi"><meta charset="utf-8"><title>BTOGE GeoTrans reconstruction</title><style>body{max-width:1500px;margin:auto;padding:32px;background:#101821;color:#e3edf5;font:17px/1.6 system-ui}img{max-width:100%;height:auto}td,th{border:1px solid #456074;padding:8px 15px}table{border-collapse:collapse}a{color:#75d2f3}</style>'+body+'</html>')
    from transparent3d.config import ROOT
    held_metrics=geom_summary.get('heldout',{}).get('final',{})
    lines=['# BTOGE Canister — kết quả GeoTrans và Transparent3DSDF','',
        '[Mở báo cáo có 104 ảnh, mesh tương tác và tải PLY](../experiments/'+out.name+'/index.html).','',
        '104 ảnh RGB cảnh j_002; SAM2.1 Large đóng băng, Transparent3DSDF học riêng cảnh. '+
        'Camera nguồn cố định; không dùng adapter D455 bị thu hồi, không dùng nhãn/scan để fit hoặc chọn candidate. '+
        'Cảnh đã từng được dùng phát triển nên đây là regression, không phải blind test.','',
        '| Phép đo | Kết quả |','|---|---:|',
        f"| Mask IoU so scan chiếu | {summary['iou']*100:.2f}% |",
        f"| BF@2px | {summary['bf2']*100:.2f}% |",
        f"| Mesh silhouette heldout so scan chiếu | {held_metrics.get('iou',0)*100:.2f}% |",
        f"| Surface mean đối xứng | {s['symmetric_mean_mm']:.3f} mm |",
        f"| Surface median | {s['median_mm']:.3f} mm |",
        f"| Surface P95 | {s['p95_mm']:.3f} mm |",
        f"| F1@1 mm | {s['thresholds_mm']['1']['fscore']*100:.2f}% |",
        f"| F1@2 mm | {s['thresholds_mm']['2']['fscore']*100:.2f}% |",
        f"| F1@5 mm | {s['thresholds_mm']['5']['fscore']*100:.2f}% |",
        f"| Đỉnh / tam giác | {top['final']['vertices']} / {top['final']['triangles']} |",
        f"| Kín / tự cắt | {top['final']['watertight']} / {top['final']['self_intersecting']} |",'',
        '![Mesh dự án raw, final và scan nguồn](../experiments/'+out.name+'/mesh_comparison.jpg)','',
        f"Candidate được chọn: `{selection['selected']}`; train {len(train)} góc, heldout {len(held)} góc. "+
        'Giữ raw mesh, checkpoint SDF và mọi candidate bị từ chối riêng.','',
        'Khoảng cách bề mặt dùng 60.000 mẫu mỗi chiều, cùng hệ tọa độ nguồn, không ICP hoặc fit scale. '+
        'Reference mask là hình chiếu của chính scanned mesh và pose nguồn, không phải manual mask độc lập. '+
        'Sai số còn phụ thuộc đăng ký nhà phát hành; silhouette không xác nhận độ dày kính hoặc hốc khuất.','',
        f"Đã kiểm SHA của {len(protocol['protected_before'])} tệp BTOGE; không đổi dữ liệu nguồn. "+
        'Đính chính D455 được ghi riêng: mask chưa review thực, validation adapter và scene model đã thu hồi; weights giữ để truy vết.','',
        '[Quy trình tái lập](../../docs/BTOGE_GEOTRANS.md) · '+
        '[Nguồn TU Wien B-TOGE](https://researchdata.tuwien.at/records/3b85h-y6t96).']
    (ROOT/'outputs/reports'/('btoge_geotrans_20261223.md')).write_text('\n'.join(lines)+'\n')
    print('REPORT',out/'index.html',flush=True)
    print('SURFACE_FINAL',s,flush=True)
    return result
