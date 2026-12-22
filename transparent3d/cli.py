"""One entry point for the group's own models and the image-processing workflow."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def parser():
    p = argparse.ArgumentParser(description='Transparent 3D · Tự xây mô hình · Không dùng mạng/trọng số tải sẵn')
    sub = p.add_subparsers(dest='command', required=True)
    setup = sub.add_parser('setup', help='Cài thư viện nền tảng; không tải mô hình')
    doctor = sub.add_parser('doctor', help='Kiểm tra CUDA và gradient renderer tự viết')
    doctor.add_argument('--camera', action='store_true')
    hand_eye = sub.add_parser('hand-eye', help='Giải tay–mắt eye-in-hand từ ≥8 mẫu đo (không cần ArUco)')
    hand_eye.add_argument('--samples', type=Path, required=True)
    hand_eye.add_argument('--out', type=Path, required=True)
    hand_eye.add_argument('--tcp-frame', required=True)
    hand_eye.add_argument('--world', type=Path, required=True, help='JSON ma trận T_base_from_world 4×4, mét')
    studio = sub.add_parser('studio', help='Chụp, gán nhãn và tái tạo trong giao diện của dự án')
    capture_report=sub.add_parser('capture-report',help='Kiểm tra phủ góc/độ nét/depth nền và chỉ ra góc cần chụp thêm')
    capture_report.add_argument('scene',type=Path);capture_report.add_argument('--out',type=Path,required=True)
    capture_report.add_argument('--pose-file',type=Path)
    segment = sub.add_parser('segment', help='Xem từng bước XLA của một ảnh RGB')
    segment.add_argument('image', type=Path); segment.add_argument('--background', type=Path)
    segment.add_argument('--roi', nargs=4, type=int, required=True, metavar=('X', 'Y', 'W', 'H'))
    segment.add_argument('--out', type=Path, required=True)
    automatic=sub.add_parser('auto-segment',help='Tự chọn vật và vẽ viền bằng RGB-D đa góc, không dùng nhãn tay')
    automatic.add_argument('scene',type=Path);automatic.add_argument('--pose-file',type=Path)
    automatic.add_argument('--out',type=Path,required=True)
    train = sub.add_parser('train', help='Huấn luyện Transparent3DMaskNet từ trọng số ngẫu nhiên')
    source = train.add_mutually_exclusive_group(required=True)
    source.add_argument('--synthetic', type=int, help='Số ảnh mô phỏng do dự án tự sinh')
    source.add_argument('--dataset', type=Path, help='color/, labels.json, split.json do nhóm tạo')
    train.add_argument('--out', type=Path, default=ROOT/'models/transparent3d_mask.pt')
    train.add_argument('--epochs', type=int); train.add_argument('--batch-size', type=int)
    mask_eval=sub.add_parser('evaluate-mask',help='Đánh giá checkpoint riêng trên nhãn validation/test, không cập nhật model')
    mask_eval.add_argument('dataset',type=Path);mask_eval.add_argument('--checkpoint',type=Path,required=True)
    mask_eval.add_argument('--out',type=Path,required=True)
    adapt=sub.add_parser('learn-scene',help='Học model riêng từ ≥6 nhãn đã kiểm tra trong một phiên')
    adapt.add_argument('scene',type=Path);adapt.add_argument('--steps',type=int,default=800)
    adapt.add_argument('--image-size',type=int,default=192);adapt.add_argument('--batch-size',type=int,default=8)
    dataset = sub.add_parser('dataset', help='Gộp các phiên gán nhãn, chia train/validation theo phiên tường minh')
    dataset.add_argument('--train-scenes', nargs='+', type=Path, required=True)
    dataset.add_argument('--validation-scenes', nargs='+', type=Path, required=True)
    dataset.add_argument('--out', type=Path, required=True)
    sources=sub.add_parser('data-sources',help='Nguồn dữ liệu công khai chính thức; không tải checkpoint')
    fetch=sub.add_parser('fetch-data',help='Tải tập con dữ liệu từ nhà phát hành, lưu nguồn và SHA256')
    fetch.add_argument('dataset',choices=['transcg','cleargrasp']);fetch.add_argument('--out',type=Path,required=True)
    fetch.add_argument('--scenes',type=int,nargs='+',default=[6,7]);fetch.add_argument('--views',type=int,default=20)
    importer=sub.add_parser('import-data',help='Nhập dữ liệu công khai, giữ split và phân biệt GT với đầu vào')
    importer.add_argument('dataset',choices=['transcg','cleargrasp']);importer.add_argument('source',type=Path)
    importer.add_argument('--scene',type=int);importer.add_argument('--out',type=Path,required=True)
    reconstruct = sub.add_parser('reconstruct', help='Tự học Transparent3DSDF từ RGB/mask và pose đã hiệu chuẩn')
    reconstruct.add_argument('scene', type=Path); reconstruct.add_argument('--out', type=Path, required=True)
    reconstruct.add_argument('--masks-dir', type=Path); reconstruct.add_argument('--mask-model', type=Path)
    reconstruct.add_argument('--geometry-mode',choices=['auto','learned_sdf','contour_field','legacy'],default='auto')
    reconstruct.add_argument('--consensus-mode',choices=['rank_trim','sector_agreement'],default='rank_trim')
    reconstruct.add_argument('--contour-on',action='store_true',help='Opt-in legacy round-slice stabilization')
    reconstruct.add_argument('--qc-mesh',type=Path,help='Mesh coarse để Auto-QC trước tối ưu cuối')
    reconstruct.add_argument('--allow-estimated-poses', action='store_true', help='Thí nghiệm với pose ước lượng, không coi là hiệu chuẩn chuẩn')
    reconstruct.add_argument('--refine-background-poses', action='store_true', help='Hiệu chỉnh pose cầm tay từ RGB-D nền đục; lưu riêng pose gốc')
    demo = sub.add_parser('demo', help='Tự tạo ảnh, mask chuẩn và hai vật để kiểm tra toàn quy trình')
    demo.add_argument('--out', type=Path, default=ROOT/'outputs/experiments/demo')
    demo.add_argument('--gt-masks', action='store_true', help='Chỉ kiểm tra hình học với mask chuẩn; không đánh giá phân đoạn')
    benchmark=sub.add_parser('benchmark',help='Kiểm chứng nhiều hình dạng bằng mesh chuẩn tự sinh và depth xuyên thấu giả lập')
    benchmark.add_argument('--out',type=Path,default=ROOT/'outputs/experiments/benchmark')
    benchmark.add_argument('--iterations',type=int,default=600);benchmark.add_argument('--grid',type=int,default=32)
    benchmark.add_argument('--image-size',type=int,default=160);benchmark.add_argument('--views',type=int,default=20)
    benchmark.add_argument('--shapes',nargs='+',choices=['bottle','bowl','ring','asymmetric','multiple'])
    export = sub.add_parser('export', help='Trích mesh ở lưới mới từ Transparent3DSDF của nhóm đã huấn luyện')
    export.add_argument('checkpoint', type=Path); export.add_argument('--resolution', type=int, help='Mặc định giữ lưới đã huấn luyện')
    export.add_argument('--out', type=Path, required=True)
    evaluate = sub.add_parser('evaluate', help='Đánh giá bề mặt với mẫu chuẩn độc lập theo mm')
    evaluate.add_argument('--mesh', type=Path, required=True)
    reference=evaluate.add_mutually_exclusive_group(required=True)
    reference.add_argument('--reference', type=Path)
    reference.add_argument('--height-mm', type=float, help='Chiều cao thật theo mm; chỉ kiểm tra extent theo world z, không scale mesh')
    evaluate.add_argument('--out', type=Path, required=True)
    evaluate.add_argument('--align',action='store_true',help='Căn cứng mặt bàn + ICP, giữ scale=1')
    evaluate.add_argument('--thresholds-mm',type=float,nargs='+',default=[1,2,5])
    evaluate.add_argument('--regions',type=Path);evaluate.add_argument('--table-planes',type=Path)
    evaluate.add_argument('--session-report',type=Path,help='Bổ sung đánh giá vào report JSON đã chỉ định')
    for command in (doctor, studio, train, adapt, reconstruct, demo, export,benchmark,mask_eval,automatic):
        command.add_argument('--device', choices=['cpu', 'cuda'])
    for command in (reconstruct, demo):
        command.add_argument('--iterations', type=int); command.add_argument('--grid', type=int); command.add_argument('--image-size', type=int)
        command.add_argument('--holdout-stride', type=int)
        command.add_argument('--allow-incomplete-coverage',action='store_true',help='Chỉ chạy chẩn đoán thiếu góc; không coi mesh là bề mặt đã được xác nhận.')
        command.add_argument('--full-frame', action='store_true', help='Đối chiếu với loss trên toàn ảnh thu nhỏ')
        command.add_argument('--no-envelope', action='store_true'); command.add_argument('--no-eikonal', action='store_true')
    for command in (doctor, hand_eye, studio, segment, train, adapt, dataset, reconstruct, demo, export, evaluate,benchmark,sources,fetch,importer,mask_eval,automatic,capture_report):
        command.add_argument('--config', type=Path, default=ROOT/'configs/default.yaml')
    from transparent3d.zero_label_cli import register_commands
    register_commands(sub,ROOT)
    return p


def main(argv=None):
    args = parser().parse_args(argv if argv is not None else (sys.argv[1:] or ['studio']))
    if args.command == 'setup':
        python = ROOT/'.venv/bin/python'
        if not python.exists():
            import venv
            venv.EnvBuilder(with_pip=True).create(ROOT/'.venv')
        return subprocess.run([str(python), '-m', 'pip', 'install', '-r', str(ROOT/'requirements.txt')], check=False).returncode
    try:
        from transparent3d.config import load_config, FitConfig, select_device
        from transparent3d.scene import write_json,read_json
        config = load_config(args.config)
        from transparent3d.zero_label_cli import COMMANDS,run_command
        if args.command in COMMANDS:
            report=run_command(args,config)
            print(json.dumps(report,indent=2,ensure_ascii=False));return 0
        device_name = getattr(args, 'device', None) or config['device']
        if args.command=='capture-report':
            from transparent3d.capture_report import audit_capture
            result=audit_capture(args.scene,args.out,config,args.pose_file)
            print(json.dumps({'capture_plan':result['capture_quality']['capture_plan'],'issues':result['issues']},indent=2,ensure_ascii=False));return 0
        if args.command=='auto-segment':
            from transparent3d.automatic_rgbd import build_selector,export_selection
            from transparent3d.scene import read_json,intrinsics_matrix
            config['segmentation']['automatic_rgbd']=True
            pose_file=args.pose_file
            if pose_file is None:
                from transparent3d.pose_refinement import prepare_scene_poses
                pose_file,_=prepare_scene_poses(args.scene,args.out/'pose_refinement',config,
                    progress=lambda i,n,phase:print(f'Pose {phase}: {i}/{n}',flush=True))
            intr=read_json(args.scene/'intrinsics.json');volume=(read_json(args.scene/'workspace.json')
                if (args.scene/'workspace.json').exists() else config['workspace'])
            selector=build_selector(args.scene,read_json(pose_file or args.scene/'frames.json'),intrinsics_matrix(intr),intr,
                volume,config,device_name,progress=lambda i,n,t:print(f'{t}: {i}/{n}',flush=True))
            if selector is None:raise ValueError('Cần phiên RGB-D có ít nhất ba pose hợp lệ và depth đã căn chỉnh với RGB.')
            export_selection(selector,args.out);print(args.out);return 0
        if args.command=='data-sources':
            from transparent3d.public_data import CATALOG
            print(json.dumps(CATALOG,indent=2,ensure_ascii=False));return 0
        if args.command=='evaluate-mask':
            from transparent3d.training import evaluate_mask_model
            result=evaluate_mask_model(args.dataset,args.checkpoint,device_name,args.out)
            print(json.dumps({k:v for k,v in result.items() if k!='per_view'},indent=2));return 0
        if args.command=='fetch-data':
            from transparent3d.public_data import fetch_cleargrasp_samples,fetch_transcg_subset
            progress=lambda *values:print('Download:',*values,flush=True)
            result=(fetch_cleargrasp_samples(args.out,progress) if args.dataset=='cleargrasp' else
                    fetch_transcg_subset(args.out,args.scenes,args.views,progress))
            print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2));return 0
        if args.command=='import-data':
            from transparent3d.dataset_import import import_cleargrasp,import_transcg
            if args.dataset=='transcg' and args.scene is None:raise ValueError('Nhập TransCG cần --scene.')
            result=(import_cleargrasp(args.source,args.out) if args.dataset=='cleargrasp' else import_transcg(args.source,args.scene,args.out))
            print(json.dumps(result,indent=2));return 0
        if args.command == 'studio':
            config['device'] = device_name
            from transparent3d.studio import launch
            return launch(config)
        if args.command=='benchmark':
            from transparent3d.benchmark import run_benchmark
            result=run_benchmark(args.out,config,device_name,args.iterations,args.grid,args.image_size,args.views,args.shapes,
                progress=lambda name,i,n:print(f'{name}: {i}/{n}',flush=True))
            print(json.dumps(result,indent=2));return 0
        if args.command == 'doctor':
            import torch
            from transparent3d.rendering import soft_silhouette
            device = select_device(device_name)
            x = torch.randn(32, 32, device=device); value = x@x
            vertices = torch.tensor([[-.1, -.1, 1.], [.1, -.1, 1.], [0., .15, 1.]], device=device, requires_grad=True)
            mask = soft_silhouette(vertices, torch.tensor([[0, 1, 2]], device=device), torch.eye(4, device=device),
                                   torch.tensor([[80., 0, 24], [0, 80., 24], [0, 0, 1.]], device=device), (48, 48))
            mask.sum().backward()
            valid = bool(torch.isfinite(value).all() and torch.isfinite(vertices.grad).all() and vertices.grad.abs().sum() > 0)
            if not valid: raise RuntimeError('Phép tính hoặc gradient renderer tự viết thất bại.')
            report = {'device': str(device), 'torch': torch.__version__, 'pretrained_weights_used': False,
                      'renderer': 'own_PyTorch', 'gradient_ok': valid,
                      'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None}
            if args.camera:
                from transparent3d.camera import devices
                report['cameras'] = devices()
                report['camera_ready'] = bool(report['cameras'])
            write_json(ROOT/'outputs/diagnostics/doctor.json', report); print(json.dumps(report, indent=2))
            return 0 if not args.camera or report['camera_ready'] else 1
        if args.command == 'hand-eye':
            from transparent3d.calibration import calibrate_hand_eye
            from transparent3d.geometry import validate_pose
            from transparent3d.scene import read_json
            result = calibrate_hand_eye(read_json(args.samples))
            result.update(format='transparent3d-eye-in-hand-v1', tcp_frame=args.tcp_frame,
                          T_base_from_world=validate_pose(read_json(args.world)).tolist())
            write_json(args.out,result); print(json.dumps(result,indent=2)); return 0
        if args.command == 'segment':
            import cv2
            import numpy as np
            from transparent3d.segmentation import classical_segment
            image = cv2.imread(str(args.image))
            if image is None: raise ValueError('Không đọc được RGB.')
            background = cv2.imread(str(args.background)) if args.background else None
            if args.background and background is None: raise ValueError('Không đọc được nền trống.')
            x, y, w, h = args.roi
            if min(x, y) < 0 or min(w, h) <= 0 or x+w > image.shape[1] or y+h > image.shape[0]: raise ValueError('ROI vượt ảnh hoặc không hợp lệ.')
            roi = np.zeros(image.shape[:2], np.uint8); roi[y:y+h, x:x+w] = 255
            result = classical_segment(image, roi, config['segmentation'], background)
            args.out.mkdir(parents=True, exist_ok=True)
            for key in ('mask', 'edges', 'gradient', 'difference', 'threshold', 'overlay'):
                cv2.imwrite(str(args.out/f'{key}.png'), getattr(result, key))
            write_json(args.out/'report.json', result.provenance); print(args.out); return 0
        if args.command == 'train':
            from transparent3d.training import train_mask_model
            options = config['training'].copy()
            if args.epochs is not None: options['epochs'] = args.epochs
            if args.batch_size is not None: options['batch_size'] = args.batch_size
            report = train_mask_model(args.out, options, device_name, args.synthetic, args.dataset,
                                      progress=lambda epoch, total, score: print(f'Epoch {epoch}/{total} · validation IoU {score:.3f}', flush=True))
            print(json.dumps(report, indent=2)); return 0
        if args.command == 'learn-scene':
            from transparent3d.scene_training import train_scene_mask
            result=train_scene_mask(args.scene,device_name,args.steps,args.image_size,args.batch_size,
                progress=lambda step,total,score:print(f'{step}/{total} · validation IoU {score:.3f}',flush=True))
            print(json.dumps({k:v for k,v in result.items() if k not in ('history','sources')},indent=2));return 0
        if args.command == 'dataset':
            from transparent3d.training import build_training_dataset
            print(json.dumps(build_training_dataset(args.train_scenes, args.validation_scenes, args.out), indent=2)); return 0
        if args.command in ('reconstruct', 'demo'):
            from transparent3d.scene import load_scene
            from transparent3d.reconstruction import reconstruct
            options = config['reconstruction'].copy()
            for key, attribute in [('iterations', 'iterations'), ('grid_resolution', 'grid'), ('image_size', 'image_size'), ('holdout_stride', 'holdout_stride')]:
                if getattr(args, attribute) is not None: options[key] = getattr(args, attribute)
            # An explicit CLI resolution overrides the YAML multilevel schedule.
            if args.grid is not None:options['fine_grid_resolution']=0
            if args.image_size is not None:options['fine_image_size']=0
            if args.full_frame: options.update(crop_to_volume=False,focus_foreground=False)
            if args.no_envelope: options.update(alpha_start=1., alpha_end=1.)
            if args.no_eikonal: options['eikonal_weight'] = 0.
            if args.allow_incomplete_coverage:options['allow_incomplete_coverage']=True
            config['reconstruction']=options.copy()  # Shared proposal uses exactly the same held-out split.
            select_device(device_name)
            if args.command=='reconstruct':
                from transparent3d.geometry_router import load_sensor_scene,reconstruct_routed
                if args.out.exists():raise ValueError('Use a fresh reconstruction output; existing files are never overwritten')
                if args.scene.resolve()==args.out.resolve() or args.scene.resolve() in args.out.resolve().parents:
                    raise ValueError('Keep reconstruction output outside the original scan')
                if args.qc_mesh or args.refine_background_poses:
                    raise ValueError('Safe router consumes sensor poses/predictions only; run pose estimation separately')
                scene=load_sensor_scene(args.scene,args.out,args.mask_model or ROOT/'models/transparent3d_mask_multitask.pt',
                    config,device_name,args.masks_dir,args.allow_estimated_poses)
                captured={row['stem']:row for row in read_json(args.scene/'frames.json')}
                for view in scene.views:
                    if 'geometry_holdout' not in captured[view.name]:
                        stride=options.get('holdout_stride',5)
                        view.geometry_holdout=bool(stride and len(captured)>=10 and view.sequence_index%stride==stride-1)
                if args.masks_dir:
                    from transparent3d.table_dataset import apply_pseudo_confidence
                    apply_pseudo_confidence(scene,args.masks_dir,read_json(args.scene/'intrinsics.json'))
                _,report=reconstruct_routed(scene,FitConfig.from_dict(options),device_name,args.out,
                    progress=lambda i,n,q:print(f'{i}/{n} {q:.3f}',flush=True),mode=args.geometry_mode,
                    consensus_mode=args.consensus_mode,contour_on=args.contour_on)
                print(json.dumps(report['routing'],indent=2));return 0
            if args.command == 'demo':
                from transparent3d.synthetic import create_scene
                path = create_scene(args.out/'input')
                masks = path/'ground_truth_masks' if args.gt_masks else None; checkpoint = None
            else:
                path, masks, checkpoint = args.scene, args.masks_dir, args.mask_model
                if args.qc_mesh:config.setdefault('auto_qc',{}).update(enabled=True,mesh=str(args.qc_mesh))
                if args.allow_estimated_poses: config['allow_estimated_poses'] = True
                if args.refine_background_poses:
                    if masks is not None:raise ValueError('Hiệu chỉnh pose cần nhãn của phiên; không kết hợp --masks-dir vì có thể lấy nhầm nền.')
                    config.setdefault('pose_refinement',{})['enabled']=True
            from transparent3d.pose_refinement import prepare_scene_poses
            pose_file,_=prepare_scene_poses(path,args.out/'pose_refinement',config,checkpoint,
                progress=lambda i,n,phase:print(f'Pose {phase}: {i}/{n}',flush=True))
            if args.command=='reconstruct' and masks is None:
                from transparent3d.annotations import predict_session
                predict_session(path,config,checkpoint,device_name,pose_file=pose_file,
                    progress=lambda i,n,name:print(f'Phân đoạn {i}/{n}',flush=True))
            scene = load_scene(path, config, masks, checkpoint, device_name, args.out,pose_file=pose_file)
            if args.command=='reconstruct':
                from transparent3d.geometry_router import reconstruct_routed
                mesh, report = reconstruct_routed(scene,FitConfig.from_dict(options),device_name,args.out,
                    progress=lambda step,total,score:print(f'{step}/{total} · training IoU {score:.3f}',flush=True),
                    mode=args.geometry_mode,consensus_mode=args.consensus_mode,contour_on=args.contour_on)
            else:
                mesh, report = reconstruct(scene, FitConfig.from_dict(options), device_name, args.out,
                    progress=lambda step,total,score: print(f'{step}/{total} · training IoU {score:.3f}',flush=True))
            if args.command == 'demo':
                import open3d as o3d
                from transparent3d.evaluation import surface_metrics
                reference = o3d.io.read_triangle_mesh(str(path/'reference.ply'))
                metrics = surface_metrics(mesh, reference)
                metrics['input_masks'] = 'ground_truth_geometry_only' if args.gt_masks else 'own_classical_segmentation'
                write_json(args.out/'evaluation.json', metrics)
            print(json.dumps({k: report[k] for k in ('device', 'median_iou', 'object_count', 'watertight', 'self_intersecting', 'elapsed_seconds')}, indent=2)); return 0
        if args.command == 'export':
            import open3d as o3d
            from transparent3d.reconstruction import mesh_from_checkpoint
            mesh = mesh_from_checkpoint(args.checkpoint, args.resolution, device_name)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            if not o3d.io.write_triangle_mesh(str(args.out), mesh): raise OSError('Không xuất được mesh.')
            print(args.out); return 0
        if args.command == 'evaluate':
            import open3d as o3d
            from transparent3d.evaluation import evaluate_geometry,height_metrics
            mesh=o3d.io.read_triangle_mesh(str(args.mesh))
            result = (height_metrics(mesh,args.height_mm) if args.height_mm is not None else
                      evaluate_geometry(mesh,o3d.io.read_triangle_mesh(str(args.reference)),align=args.align,
                          thresholds_mm=args.thresholds_mm,regions=read_json(args.regions) if args.regions else None,
                          table_planes=read_json(args.table_planes) if args.table_planes else None))
            if args.session_report:
                existing=read_json(args.session_report)
                existing.setdefault('evaluation_history',[]).append(result)
                write_json(args.session_report,existing)
            write_json(args.out, result); print(json.dumps(result, indent=2)); return 0
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0
