"""CLI additions isolated from legacy command and future robot adapters."""
from pathlib import Path

COMMANDS={'generate-synthetic','train-multitask','export-features','auto-label-reference',
          'pseudo-label','align-coated','auto-qc','import-blender'}


def register_commands(sub,root):
    parsers={name:sub.add_parser(name) for name in sorted(COMMANDS)}
    for parser in parsers.values():parser.add_argument('--config',type=Path,default=root/'configs/default.yaml')
    p=parsers['generate-synthetic'];p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scenes',type=int,default=8);p.add_argument('--views',type=int,default=8)
    p.add_argument('--size',type=int,default=96);p.add_argument('--seed',type=int,default=17)
    p=parsers['train-multitask'];p.add_argument('dataset',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--seed',type=int,default=17)
    p.add_argument('--init-checkpoint',type=Path,help='Fine-tune checkpoint đa nhiệm do dự án tự huấn luyện')
    p.add_argument('--image-size',type=int,help='Cỡ ảnh vuông 32–512 khi gộp dữ liệu nhiều độ phân giải')
    p=parsers['export-features'];p.add_argument('scene',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--pose-file',type=Path)
    for name in ('auto-label-reference','pseudo-label'):
        p=parsers[name];p.add_argument('scene',type=Path);p.add_argument('--out',type=Path,required=True)
        p.add_argument('--partition',choices=['train','validation'],default='train');p.add_argument('--pose-file',type=Path)
    p=parsers['auto-label-reference'];p.add_argument('--reference',type=Path,required=True);p.add_argument('--handheld',action='store_true')
    p=parsers['pseudo-label'];p.add_argument('--mesh',type=Path,required=True)
    p.add_argument('--source',choices=['sdf_pseudo','coated_reference_estimate','synthetic_geometry'],default='sdf_pseudo')
    p=parsers['align-coated'];p.add_argument('--coated',type=Path,required=True);p.add_argument('--transparent',type=Path,required=True)
    p.add_argument('--reference-mesh',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p=parsers['auto-qc'];p.add_argument('scene',type=Path);p.add_argument('--mesh',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--pose-file',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--accept-iou',type=float);p.add_argument('--drop-iou',type=float);p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p=parsers['import-blender'];p.add_argument('render',type=Path);p.add_argument('--out',type=Path,required=True)


def run_command(args,config):
    from transparent3d.zero_label import generate_dataset,train_multitask,export_features
    from transparent3d.auto_labels import label_scene,align_coated
    command=args.command
    if command=='generate-synthetic':
        report=generate_dataset(args.out,args.scenes,args.views,args.size,args.seed)
        return dict(output=str(args.out),samples=len(report['samples']),split={k:len(v) for k,v in report['split'].items()},
                    physically_accurate_optical_simulation=False)
    if command=='train-multitask':return train_multitask(args.dataset,args.out,args.epochs,args.batch_size,args.device,args.seed,args.init_checkpoint,args.image_size)
    if command=='export-features':return export_features(args.scene,args.out,args.pose_file)
    if command=='auto-label-reference':return label_scene(args.scene,args.out,args.partition,reference=args.reference,
        handheld=args.handheld,pose_file=args.pose_file,source='empty_table_subtraction_pseudo')
    if command=='pseudo-label':return label_scene(args.scene,args.out,args.partition,mesh_path=args.mesh,pose_file=args.pose_file,source=args.source)
    if command=='align-coated':return align_coated(args.coated,args.transparent,args.reference_mesh,args.out)
    if command=='import-blender':
        from transparent3d.zero_label import import_blender_dataset
        return import_blender_dataset(args.render,args.out)
    if command=='auto-qc':
        import copy
        import open3d as o3d
        from transparent3d.scene import load_scene
        from transparent3d.auto_qc import check_scene
        options=copy.deepcopy(config);options['allow_estimated_poses']=True;options['auto_qc']={'enabled':False}
        scene=load_scene(args.scene,options,checkpoint=args.checkpoint,device=args.device,pose_file=args.pose_file)
        qc=dict(config.get('auto_qc',{}),holdout_stride=config.get('reconstruction',{}).get('holdout_stride',5))
        if args.accept_iou is not None:qc['accept_iou']=args.accept_iou
        if args.drop_iou is not None:qc['drop_iou']=args.drop_iou
        _,report=check_scene(scene,o3d.io.read_triangle_mesh(str(args.mesh)),qc,args.out,mesh_path=args.mesh)
        return report
    raise ValueError('Lệnh zero-label không hợp lệ.')
