"""Offline evidence from actual masks, rays and exported meshes; no generated shapes."""
from pathlib import Path
import html
import cv2
import numpy as np
import open3d as o3d
from PIL import Image,ImageDraw,ImageFont
from transparent3d.scene import read_json,write_json
from transparent3d.geotrans_comparison import D455,TORM,VARIANTS,comparison_scene
from transparent3d.config import ROOT
from transparent3d.foundation_segmentation import file_digest
from transparent3d.geotrans_training import binary_metrics
from transparent3d.evaluation import raycast_silhouettes
from transparent3d.mesh_preview import OrthographicPreview
from transparent3d.quality import geometry_view_split
from transparent3d.mesh_check import topology as topology_of

FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


def _overlay(rgb,mask,color=(30,220,120)):
    result=rgb.copy();use=mask>0
    result[use]=np.uint8(.65*result[use]+.35*np.array(color))
    contours,_=cv2.findContours(np.uint8(use),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result,contours,-1,color,1)
    return result


def _gallery(out,scene):
    target=out/scene/'gallery';target.mkdir(parents=True,exist_ok=True)
    protocol=read_json(out/'adaptation/protocol.json');drows={r['name']:r for r in protocol['rows']}
    if scene=='d455':names=[r['name'] for r in protocol['rows']];source=None
    else:names=[f'exp_{i}' for i in range(49)];source=ROOT/read_json(TORM/'protocol.json')['source']
    for name in names:
        if scene=='d455':
            row=drows[name];image=cv2.imread(row['image']);gt=cv2.imread(row['label'],0)
        else:image=cv2.imread(str(source/(name+'.jpg')));gt=None
        masks={v:cv2.imread(str(out/scene/'segmentation'/v/(name+'.png')),0) for v in VARIANTS}
        if any(v is None for v in masks.values()):raise ValueError('Gallery predictions incomplete.')
        union=np.logical_or.reduce([m>0 for m in masks.values()]+([gt>0] if gt is not None else []))
        yy,xx=np.where(union);margin=30
        x0,y0=max(0,xx.min()-margin),max(0,yy.min()-margin)
        x1,y1=min(image.shape[1],xx.max()+margin+1),min(image.shape[0],yy.max()+margin+1)
        panels=[('RGB',image),('SAM2 hiện tại',_overlay(image,masks['baseline'])),
            ('SAM2 crop',_overlay(image,masks['crop'])),('BR-TEM + ABR đã học',_overlay(image,masks['improved']))]
        if gt is not None:panels.append(('Mask đã xác nhận',_overlay(image,gt,(240,185,40))))
        width=320;height=max(200,min(470,int((y1-y0)/(x1-x0)*width)))
        canvas=Image.new('RGB',(width*len(panels),height+76),'#17202c');draw=ImageDraw.Draw(canvas)
        for col,(label,panel) in enumerate(panels):
            crop=cv2.resize(panel[y0:y1,x0:x1],(width,height),interpolation=cv2.INTER_AREA)
            canvas.paste(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)),(col*width,0))
            draw.text((col*width+9,height+7),label,font=ImageFont.truetype(FONT,17),fill='white')
            suffix=(row['split'] if gt is not None else 'TORM • chưa có GT')
            if col in (1,2,3) and gt is not None:
                score=binary_metrics(masks[VARIANTS[col-1]]/255.,gt/255.)
                suffix+=f" • IoU {score['iou']:.3f}"
            draw.text((col*width+9,height+36),name+' • '+suffix,font=ImageFont.truetype(FONT,14),fill='#bad3df')
        canvas.save(target/(name+'.jpg'),quality=94)
    chosen=['0000','0016','0018','0037','0041','0044','0047','0048'] if scene=='d455' else ['exp_0','exp_9','exp_19','exp_29','exp_39','exp_48']
    thumbs=[]
    for name in chosen:
        im=Image.open(target/(name+'.jpg'));im.thumbnail((1500,500));thumbs.append(im.copy())
    board=Image.new('RGB',(max(i.width for i in thumbs),sum(i.height for i in thumbs)),'#17202c');y=0
    for im in thumbs:board.paste(im,(0,y));y+=im.height
    board.save(out/scene/'segmentation_comparison.jpg',quality=94)


def _topology(mesh):
    _,counts,_=mesh.cluster_connected_triangles()
    return dict(vertices=len(mesh.vertices),triangles=len(mesh.triangles),components=len(counts),
        **dict(zip(('watertight','self_intersecting'),topology_of(mesh))),
        self_intersection_pairs=len(mesh.get_self_intersecting_triangles()),
        nonmanifold_edges=len(mesh.get_non_manifold_edges(allow_boundary_edges=False)),
        boundary_or_nonmanifold_vertices=len(mesh.get_non_manifold_vertices()),
        bbox_extent_m=np.ptp(np.asarray(mesh.vertices),axis=0).tolist(),
        extent_accuracy_verified=False)


def selected_surface(folder):
    for name in ('retessellation_selection.json','postprocessing_selection.json','contour_refinement.json'):
        if (folder/name).exists():
            info=read_json(folder/name)
            return folder/info.get('selected_mesh','mesh_final.ply'),info
    return folder/'mesh.ply',dict(accepted=False,reason='No postprocess',heldout_masks_used=False)


def _geometry(out,scene_name):
    scene=comparison_scene(out,scene_name,'baseline');improved_scene=comparison_scene(out,scene_name,'improved')
    if [v.name for v in scene.views]!=[v.name for v in improved_scene.views]:raise ValueError('Geometry comparisons require identical views.')
    if not np.array_equal(scene.K,improved_scene.K) or any(not np.array_equal(a.pose,b.pose) or a.geometry_holdout!=b.geometry_holdout for a,b in zip(scene.views,improved_scene.views)):
        raise ValueError('Geometry cameras or locked split changed between variants.')
    meshes={};files={};chosen_refinement=None
    for v in ('baseline','improved'):
        folder=out/scene_name/('geometry_'+v)
        path,info=selected_surface(folder)
        if v=='improved':chosen_refinement=info
        files[v]=path;meshes[v]=o3d.io.read_triangle_mesh(str(path))
        if not meshes[v].has_triangles():raise ValueError('Missing actual mesh '+str(path))
    raw=out/scene_name/'geometry_improved/mesh.ply';meshes['learned_sdf']=o3d.io.read_triangle_mesh(str(raw))
    train,held=geometry_view_split(scene.views,5);protocol=read_json(out/'adaptation/protocol.json')
    selection=dict(additional_joint_ablation_available=False,joint_selected=False,heldout_used_for_selection=False,reference_used=False)
    joint_folder=out/scene_name/'geometry_joint'
    if (joint_folder/'comparison_report.json').exists():
        from transparent3d.contour_field import score
        jpath,jinfo=selected_surface(joint_folder);joint=o3d.io.read_triangle_mesh(str(jpath))
        donors=[improved_scene.views[i] for i in train]
        fixed_score=score(meshes['improved'],donors,scene.K,None);joint_score=score(joint,donors,scene.K,None)
        topology=topology_of(joint)==(True,False)
        promote=bool(topology and joint_score>=fixed_score+.002)
        selection.update(additional_joint_ablation_available=True,joint_selected=promote,
            fixed_model_common_camera_training_iou=fixed_score,joint_model_common_camera_training_iou=joint_score,
            joint_topology_passed=topology,reason='Require topology and >=0.002 train IoU gain under unchanged background cameras')
        if promote:meshes['improved']=joint;files['improved']=jpath;chosen_refinement=jinfo
    write_json(out/scene_name/'geometry_selection.json',selection)
    reference={r['name']:r for r in protocol['rows']}
    gt_maps={}
    if scene_name=='d455':
        intr=read_json(Path(protocol['source'])/'intrinsics.json')
        h,w=scene.views[0].mask.shape
        mx,my=cv2.initUndistortRectifyMap(scene.K,np.asarray(intr['coeffs']),None,scene.K,(w,h),cv2.CV_32FC1)
        gt_maps={v.name:cv2.remap(cv2.imread(reference[v.name]['label'],0),mx,my,cv2.INTER_NEAREST)>0 for v in scene.views}
    renders={name:list(raycast_silhouettes(mesh,[(v.mask.shape,v.pose) for v in scene.views],scene.K)) for name,mesh in meshes.items()}
    rows=[]
    for i,v in enumerate(scene.views):
        target=gt_maps[v.name] if gt_maps else v.mask>0
        row=dict(name=v.name,split='heldout' if i in held else 'train' if i in train else 'duplicate_direction',
            target='reviewed_manual_mask_rectified' if gt_maps else 'same_baseline_SAM2_prediction_not_GT')
        row['metrics']={name:binary_metrics(np.float32(predictions[i]),target) for name,predictions in renders.items()}
        rows.append(row)
    metrics={split:{name:{m:float(np.mean([r['metrics'][name][m] for r in rows if r['split']==split]))
        for m in ('iou','bf2')} for name in meshes} for split in ('train','heldout')}
    topology={k:_topology(m) for k,m in meshes.items()}
    refinement=chosen_refinement
    result=dict(summary=metrics,topology=topology,per_view=rows,contour_refinement=refinement,
        same_cameras=not selection['joint_selected'],same_evaluation_cameras=True,same_SDF_fit_budget=not selection['joint_selected'],
        fixed_pose_pair_same_budget=True,each_SDF_fit_iterations=400,model_selection=selection,
        train_views=len(train),heldout_views=len(held),
        geometry_heldout_used_for_fit=False,metric_accuracy_verified=False,
        segmentation_training_uses_only_D455_train=True,
        heldout_scope='held-out silhouettes; camera estimation previously saw all RGB views; scene previously inspected',
        source_gt_available=bool(gt_maps),mesh_files={k:str(p.relative_to(out)) for k,p in files.items()})
    write_json(out/scene_name/'geometry_evaluation.json',result)
    common=np.concatenate([np.asarray(m.vertices) for m in meshes.values()]);center=(common.min(0)+common.max(0))/2
    previews={name:OrthographicPreview(np.asarray(m.vertices),np.asarray(m.triangles)) for name,m in meshes.items()}
    for p in previews.values():p.vertices=common;p.center=center
    labels={'baseline':'Trước: SAM2 → SDF','learned_sdf':'Sau: BR-TEM/ABR → SDF','improved':'Sau kiểm tra contour/topology'}
    order=['baseline','learned_sdf','improved'];canvas=Image.new('RGB',(1440,450),'#17202c');draw=ImageDraw.Draw(canvas)
    for col,name in enumerate(order):
        canvas.paste(Image.fromarray(previews[name].render(480,390,.65)),(col*480,0))
        draw.text((col*480+12,400),labels[name],font=ImageFont.truetype(FONT,17),fill='white')
        draw.text((col*480+12,425),f"Kín: {topology[name]['watertight']} • tự cắt: {topology[name]['self_intersecting']}",font=ImageFont.truetype(FONT,15),fill='#bad3df')
    canvas.save(out/scene_name/'mesh_comparison.jpg',quality=95)
    frames=[]
    for angle in np.linspace(0,2*np.pi,24,endpoint=False):
        frame=Image.new('RGB',(960,400),'#17202c');d=ImageDraw.Draw(frame)
        for col,name in enumerate(('baseline','improved')):
            frame.paste(Image.fromarray(previews[name].render(480,365,float(angle))),(480*col,0))
            d.text((col*480+12,373),labels[name],font=ImageFont.truetype(FONT,16),fill='white')
        frames.append(frame)
    frames[0].save(out/scene_name/'mesh_rotation.gif',save_all=True,append_images=frames[1:],duration=120,loop=0)
    # Same aspect ratio and camera ranges in the two interactive viewports.
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig=make_subplots(rows=1,cols=2,specs=[[{'type':'scene'},{'type':'scene'}]],subplot_titles=['Trước','Sau'])
    for col,name in enumerate(('baseline','improved'),1):
        xyz=np.asarray(meshes[name].vertices);tri=np.asarray(meshes[name].triangles)
        fig.add_trace(go.Mesh3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],i=tri[:,0],j=tri[:,1],k=tri[:,2],color='#62bedb',name=name),row=1,col=col)
        params=dict(aspectmode='data',xaxis=dict(range=[common[:,0].min(),common[:,0].max()],title='X (m, scale chưa kiểm chứng)'),
            yaxis=dict(range=[common[:,1].min(),common[:,1].max()],title='Y'),zaxis=dict(range=[common[:,2].min(),common[:,2].max()],title='Z'))
        fig.update_scenes(**params,row=1,col=col)
    fig.update_layout(height=650,title=f'{scene_name.upper()}: mesh thực đã xuất • camera ước lượng • không phải CAD chuẩn',template='plotly_dark')
    fig.write_html(str(out/scene_name/'mesh_interactive.html'),include_plotlyjs=True,full_html=True)
    # Direct RGB reprojections expose wrong bulges that a turntable can conceal.
    selected=[0,len(scene.views)//3,2*len(scene.views)//3,len(scene.views)-1]
    board=Image.new('RGB',(1280,250*len(selected)),'#17202c');d=ImageDraw.Draw(board)
    for row,i in enumerate(selected):
        v=scene.views[i];target=gt_maps.get(v.name,v.mask>0)
        panels=[('RGB',v.image),('GT đã xác nhận' if gt_maps else 'SAM2 dự đoán (chưa GT)',_overlay(v.image,target)),
            ('Mesh trước chiếu lại',_overlay(v.image,renders['baseline'][i],(240,185,40))),
            ('Mesh sau chiếu lại',_overlay(v.image,renders['improved'][i]))]
        for col,(label,panel) in enumerate(panels):
            board.paste(Image.fromarray(cv2.cvtColor(cv2.resize(panel,(320,180)),cv2.COLOR_BGR2RGB)),(col*320,row*250))
            d.text((col*320+7,row*250+186),label,font=ImageFont.truetype(FONT,14),fill='white')
        d.text((8,row*250+218),v.name+' • '+rows[i]['split'],font=ImageFont.truetype(FONT,16),fill='#bad3df')
    board.save(out/scene_name/'mesh_reprojection.jpg',quality=94)
    return result


def build_upgrade_report(out):
    out=Path(out).resolve();seg=read_json(out/'d455/segmentation/evaluation.json');geometry={}
    for scene in ('d455','torm'):
        _gallery(out,scene);geometry[scene]=_geometry(out,scene)
    protocol=read_json(out/'adaptation/protocol.json')
    unchanged=all(file_digest(r['image'])==r['image_sha256'] for r in protocol['rows'])
    d455_protected=read_json(D455/'segmentation/run.json')['inputs_sha256']
    d455_changed=[p for p,digest in d455_protected.items() if not Path(p).is_file() or file_digest(p)!=digest]
    torm_protocol=read_json(TORM/'protocol.json');own=ROOT/'models/transparent3d_mask_multitask.pt'
    protected=torm_protocol['protected_sources_before']
    changed=[p for p,digest in protected.items() if not (ROOT/p).is_file() or file_digest(ROOT/p)!=digest]
    verified=dict(d455_RGB_unchanged=unchanged,d455_protected_files_checked=len(d455_protected),d455_changed=d455_changed,
        torm_files_checked=len(protected),torm_changed=changed,
        own_MaskNet_unchanged=file_digest(own)==torm_protocol['own_checkpoint_sha256'],
        source_frames_unchanged=file_digest(Path(protocol['source'])/'frames.json')==protocol['source_frames_sha256'],
        source_label_index_unchanged=file_digest(Path(protocol['source'])/'labels.json')==protocol['labels_index_sha256'])
    if not unchanged or changed or d455_changed or not verified['own_MaskNet_unchanged']:raise ValueError('Protected sources changed.')
    write_json(out/'verification.json',verified)
    summary=dict(segmentation_D455=seg['summary'],geometry=geometry,verification=verified,
        TORM_ground_truth_available=False,unseen_object_generalization_verified=False,metric_accuracy_verified=False)
    write_json(out/'summary.json',summary)
    def table(headers,rows):return '<table><tr>'+''.join('<th>'+html.escape(str(c))+'</th>' for c in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(c))+'</td>' for c in r)+'</tr>' for r in rows)+'</table>'
    body='<h1>GeoTrans: kết quả thực D455 và TORM RW4</h1><p>BR-TEM/ABR học thêm trên SAM2.1 Large đóng băng; tái tạo bằng Transparent3DSDF và contour đa góc có kiểm tra. Giữ nguyên MaskNet và dữ liệu gốc.</p>'
    body+='<p><b>Phạm vi:</b> D455 cùng một chai, 30 train / 10 validation / 10 test theo khối góc. Cảnh đã xem trong phát triển; đây là thích nghi cảnh, chưa chứng minh tổng quát vật mới. TORM không có GT/CAD; không kết luận sai số mm hoặc IoU phân đoạn với GT. Camera D455 tracking nền, TORM camera suy ra chưa hiệu chuẩn độc lập.</p>'
    body+='<h2>Phân đoạn D455 — số đo ở độ phân giải gốc</h2>'+table(['Tập','Nhánh','IoU','BF@2px'],[[split,v,f"{s['iou']:.4f}",f"{s['bf2']:.4f}"] for split,variants in seg['summary'].items() for v,s in variants.items()])
    worst=sorted(seg['per_view'],key=lambda r:r['metrics']['improved']['iou'])[:8]
    body+='<h3>Các góc còn sai nhiều — giữ cả trường hợp bị giảm</h3>'+table(['Ảnh','Tập','IoU trước','IoU sau'],[[r['name'],r['split'],f"{r['metrics']['baseline']['iou']:.4f}",f"{r['metrics']['improved']['iou']:.4f}"] for r in worst])
    for name,g in geometry.items():
        body+=f'<h2>{name.upper()}</h2><p>Baseline → crop → adapter học. Màu phủ chỉ thể hiện prediction; nhãn xác nhận chỉ có ở D455.</p>'
        body+=f'<a href="{name}/segmentation_comparison.jpg"><img src="{name}/segmentation_comparison.jpg"></a>'
        body+='<h3>Tái tạo: cùng camera đối chiếu và tập góc đánh giá</h3>'
        if g['model_selection']['additional_joint_ablation_available']:
            body+='<p>Đã thử thêm pose bị chặn 8 mm / 1,5° có prior và smoothness; mỗi SDF 400 bước. Chọn bằng hình chiếu train dưới camera nền ban đầu, không đọc GT hoặc heldout để chọn. Có chọn nhánh joint: <b>'+str(g['model_selection']['joint_selected'])+'</b>. Nhánh có joint thêm tham số/tối ưu pose nên không coi là cùng ngân sách tính toán toàn hệ thống.</p>'
        body+=table(['Tập','Nhánh','IoU chiếu lại','Mục tiêu'],[[s,v,f"{m['iou']:.4f}",'Mask thủ công' if name=='d455' else 'SAM2 baseline, chưa GT'] for s,variants in g['summary'].items() for v,m in variants.items()])
        body+=table(['Mesh','Đỉnh','Tam giác','Thành phần','Kín','Tự cắt'],[[v,t['vertices'],t['triangles'],t['components'],t['watertight'],t['self_intersecting']] for v,t in g['topology'].items()])
        body+='<p>Hậu xử lý được chấp nhận: <b>'+str(g['contour_refinement']['accepted'])+'</b> — '+html.escape(g['contour_refinement'].get('method',''))+' — '+html.escape(g['contour_refinement']['reason'])+'</p>'
        body+=f'<img src="{name}/mesh_comparison.jpg"><p><a href="{name}/mesh_interactive.html">Xoay mesh tương tác</a> · <a href="{name}/mesh_rotation.gif">GIF xoay trước/sau</a> · <a href="{name}/geometry_evaluation.json">Số liệu từng góc</a></p><img src="{name}/mesh_reprojection.jpg">'
        for variant,path in g['mesh_files'].items():body+=f'<p><a href="{path}">Tải PLY {variant}</a></p>'
        body+='<details><summary>Toàn bộ ảnh phân đoạn</summary>'
        names=[r['name'] for r in protocol['rows']] if name=='d455' else [f'exp_{i}' for i in range(49)]
        body+=''.join(f'<a href="{name}/gallery/{n}.jpg"><img loading="lazy" src="{name}/gallery/{n}.jpg"></a>' for n in names)+'</details>'
    body+='<h2>Giới hạn cần giữ khi báo cáo</h2><p>Silhouette chỉ ràng buộc vỏ nhìn thấy; không xác nhận bề dày kính, hốc khuất, chiết suất hay kích thước thật. Test không tham gia chọn adapter/fit hình học; camera ước lượng trước đó dùng toàn bộ RGB. TORM là chuyển miền từ chai D455 sang nhiều vật, cần gán nhãn độc lập trước khi kết luận phân đoạn tốt hơn.</p><p><a href="summary.json">JSON tổng hợp</a> · <a href="adaptation/selection.json">Lịch sử chọn checkpoint bằng validation</a> · <a href="verification.json">Kiểm tra bảo toàn nguồn</a></p>'
    document='<!doctype html><html lang="vi"><meta charset="utf-8"><title>GeoTrans real comparison</title><style>body{max-width:1500px;margin:auto;padding:32px;background:#101821;color:#e2edf5;font:17px/1.6 system-ui}img{max-width:100%;height:auto;margin:10px 0}table{border-collapse:collapse;margin:20px 0}td,th{border:1px solid #426077;padding:7px 15px;text-align:left}a{color:#75d2f3}h1,h2{line-height:1.3}</style>'+body+'</html>'
    (out/'index.html').write_text(document,encoding='utf-8')
    finalize_decision(out)
    print('REPORT',out/'index.html',flush=True)
    return summary


def finalize_decision(out):
    """Explicit transfer rollback using training consistency and fragmentation."""
    out=Path(out);geometry={s:read_json(out/s/'geometry_evaluation.json') for s in ('d455','torm')}
    t=geometry['torm'];before=t['summary']['train']['baseline']['iou'];after=t['summary']['train']['improved']['iou']
    passed=(after>=before-.002 and t['topology']['improved']['components']<=t['topology']['baseline']['components'])
    torm_variant='improved' if passed else 'baseline'
    decision=dict(d455=dict(segmentation='scene_adapted_BR_TEM_ABR',
            geometry=geometry['d455']['mesh_files']['improved'],scope='same_physical_bottle_not_unseen_object'),
        torm=dict(transfer_passed=passed,recommended_segmentation=torm_variant,
            recommended_geometry=t['mesh_files'][torm_variant],
            raw_transfer_geometry=t['mesh_files']['improved'],train_common_prediction_iou_before=before,
            train_common_prediction_iou_after=after,heldout_used_for_selection=False,reference_used=False,
            reason='Transfer increases fragmentation or worsens train consistency; keep original SAM2 baseline' if not passed else 'Transfer passed conservative train consistency guard',
            accuracy_verified=False),metric_accuracy_verified=False)
    write_json(out/'decision.json',decision)
    path=out/'index.html'
    if path.exists():
        text=path.read_text(encoding='utf-8')
        if 'id="transfer-decision"' not in text:
            message='<aside id="transfer-decision" style="border:2px solid #eead55;padding:16px"><b>Kết luận sử dụng:</b> D455 dùng adapter thích nghi cảnh. '
            if not passed:message+='TORM chưa đạt kiểm tra chuyển miền: giữ SAM2 baseline (3 thành phần), không tự áp adapter D455. Các kết quả sau bên dưới là thí nghiệm chuyển miền bị giảm, được giữ để đối chiếu. '
            message+='<a href="decision.json">Quyết định và đường dẫn mesh nên dùng</a>.</aside>'
            text=text.replace('</h1>','</h1>'+message,1);path.write_text(text,encoding='utf-8')
    return decision
