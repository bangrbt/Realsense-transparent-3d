"""Read-only sensor input, isolated GeoTrans outputs and validation calibration."""
import argparse
import hashlib
from pathlib import Path
import time
import cv2
import numpy as np

from transparent3d.config import ROOT
from transparent3d.scene import read_json, write_json, write_image


def register_commands(sub):
    video = sub.add_parser('geotrans-video', help='SAM2 video với cổng ghi memory thật và geometry độc lập')
    video.add_argument('scene', type=Path)
    video.add_argument('--geometry-run', type=Path, required=True)
    video.add_argument('--out', type=Path, required=True)
    video.add_argument('--gate-threshold', type=float, default=.75)
    video.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    video.add_argument('--config', type=Path, default=ROOT/'configs/geotrans.yaml')
    train = sub.add_parser('geotrans-train', help='Huấn luyện BR-TEM/ABR qua SAM2 frozen trên split theo vật')
    train.add_argument('manifest', type=Path)
    train.add_argument('--out', type=Path, required=True)
    train.add_argument('--steps', type=int, default=200)
    train.add_argument('--image-size', type=int, default=192)
    train.add_argument('--width', type=int, default=8)
    train.add_argument('--seed', type=int, default=17)
    train.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    train.add_argument('--config', type=Path, default=ROOT/'configs/geotrans.yaml')
    board = sub.add_parser('board-poses', help='Ước lượng pose từ bảng ArUco đo trước; xuất pose riêng')
    board.add_argument('scene', type=Path)
    board.add_argument('--layout', type=Path, required=True)
    board.add_argument('--out', type=Path, required=True)
    board.add_argument('--config', type=Path, default=ROOT/'configs/geotrans.yaml')
    command = sub.add_parser('geotrans-segment', help='SAM2 + phản hồi hình học LOVO; giữ nguồn RGB-D và nhãn')
    command.add_argument('scene', type=Path)
    command.add_argument('--out', type=Path, required=True)
    command.add_argument('--pose-file', type=Path)
    command.add_argument('--device', choices=['cpu', 'cuda'])
    command.add_argument('--config', type=Path, default=ROOT/'configs/geotrans.yaml')
    calibration = sub.add_parser('geotrans-calibrate', help='Fit temperature trên logits/nhãn validation tường minh')
    calibration.add_argument('bundle', type=Path, help='NPZ: logits, labels, object_ids; cùng raster hoặc flat')
    calibration.add_argument('--protocol', type=Path, required=True, help='JSON: model_signature, validation_object_ids, excluded_object_ids')
    calibration.add_argument('--out', type=Path, required=True)
    calibration.add_argument('--config', type=Path, default=ROOT/'configs/geotrans.yaml')
    evaluate = sub.add_parser('geotrans-evaluate', help='Chấm sau suy luận bằng nhãn đã xác nhận, không cập nhật model')
    evaluate.add_argument('scene', type=Path)
    evaluate.add_argument('run', type=Path)
    evaluate.add_argument('--out', type=Path, required=True)
    evaluate.add_argument('--config', type=Path, default=ROOT/'configs/geotrans.yaml')


def protected_files(source, pose_file=None):
    paths = [source/p for p in ('frames.json', 'intrinsics.json', 'workspace.json', 'labels.json')]
    for folder in ('color', 'depth_raw', 'depth_native_raw', 'roi', 'labels'):
        paths += sorted((source/folder).rglob('*'))
    if pose_file:
        paths.append(Path(pose_file))
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}


def export_session(source, out, config, device='cpu', pose_file=None, progress=None, cancelled=None):
    from transparent3d.annotations import AnnotationSession
    from transparent3d.foundation_segmentation import mask_overlay
    source, out = Path(source), Path(out)
    if source.resolve() == out.resolve() or source.resolve() in out.resolve().parents:
        raise ValueError('Chọn output bên ngoài phiên quét, ví dụ outputs/experiments/geotrans_run01.')
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output phải mới; không ghi đè thí nghiệm cũ.')
    if config['segmentation'].get('backend') != 'geotrans_sam2':
        raise ValueError('Lệnh này cần backend geotrans_sam2.')
    if config['segmentation'].get('use_scene_model'):
        raise ValueError('Tắt use_scene_model để chạy GeoTrans tường minh; MaskNet dùng profile riêng.')
    before = protected_files(source, pose_file)
    session = AnnotationSession(source, config, device=device, pose_file=pose_file, progress=progress, cancelled=cancelled)
    if not hasattr(session.predictor, 'segment_record'):
        raise ValueError('GeoTrans không được thay bằng checkpoint MaskNet trong lệnh này.')
    out.mkdir(parents=True, exist_ok=True)
    rows, failed = {}, {}
    started = time.monotonic()
    write_json(out/'run.json', {'status': 'running', 'source': str(source.resolve()), 'configuration': config,
                              'model_signature': session.model_digest, 'inputs_sha256': before})
    was_cancelled = False
    try:
        for index, record in enumerate(session.records):
            if cancelled and cancelled():
                was_cancelled = True
                break
            name = record['stem']
            try:
                mask, metadata = session.predictor.segment_record(record)
                image, _, _ = session.inputs(record)
                write_image(out/'masks'/(name+'.png'), mask)
                write_image(out/'overlays'/(name+'.jpg'), mask_overlay(image, mask))
                aux = session.predictor.auxiliary
                np.savez_compressed(out/(name+'_auxiliary.npz'), **aux)
                write_image(out/'baseline_masks'/(name+'.png'), np.uint8(aux['initial_probability'] > .5)*255)
                write_image(out/'proposal_masks'/(name+'.png'), np.uint8(aux['proposal_probability'] > .5)*255)
                rows[name] = dict(metadata, source='automatic_prediction', human_reviewed=False,
                    path='masks/'+name+'.png', mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                    auxiliary_path=name+'_auxiliary.npz',
                    auxiliary_sha256=hashlib.sha256((out/(name+'_auxiliary.npz')).read_bytes()).hexdigest())
            except InterruptedError:
                was_cancelled = True
                break
            except (ValueError, OSError, RuntimeError, cv2.error) as exc:
                failed[name] = str(exc)
            write_json(out/'predictions.json', rows)
            if progress:
                progress(index+1, len(session.records), name)
    finally:
        after = protected_files(source, pose_file)
        report = {'status': 'cancelled' if was_cancelled else 'needs_review' if failed else 'inference_complete_unvalidated',
            'predicted': len(rows), 'failed': failed, 'cancelled': was_cancelled,
            'elapsed_seconds': time.monotonic()-started, 'inputs_preserved': before == after,
            'source': str(source.resolve()), 'model_signature': session.model_digest,
            'pose_file': str(Path(pose_file).resolve()) if pose_file else None,
            'device': str(device),
            'configuration': config, 'inputs_sha256': before, 'human_labels_used_for_inference': False,
            'metric_accuracy_verified': False, 'confidence_calibrated': False,
            'changed_pixels': sum(r['geotrans']['changed_pixels'] for r in rows.values()),
            'proposed_changed_pixels': sum(r['geotrans'].get('proposed_changed_pixels', r['geotrans']['changed_pixels']) for r in rows.values()),
            'geometry_available_views': sum(r['geotrans']['geometry']['status'] == 'available' for r in rows.values())}
        write_json(out/'run.json', report)
        if before != after:
            raise RuntimeError('Dữ liệu nguồn đã thay đổi trong khi chạy GeoTrans.')
    return report


def run_command(args, config):
    if args.command == 'geotrans-video':
        from transparent3d.geotrans_memory import export_gated_video
        return export_gated_video(args.scene, args.geometry_run, args.out, config, args.device,
            gate_threshold=args.gate_threshold, progress=lambda i,n,name: print(f'{i}/{n} · {name}', flush=True))
    if args.command == 'geotrans-train':
        from transparent3d.geotrans_training import train_adapter
        return train_adapter(args.manifest, args.out, config, args.device, steps=args.steps,
            image_size=args.image_size, width=args.width, seed=args.seed,
            progress=lambda i, n, row: print(f'{i}/{n}: loss={row["loss"]:.5f}', flush=True))
    if args.command == 'board-poses':
        from transparent3d.fiducial_pose import export_board_poses
        return export_board_poses(args.scene, args.out, args.layout, config.get('capture_pose'))
    if args.command == 'geotrans-evaluate':
        return evaluate_run(args.scene, args.run, args.out)
    if args.command == 'geotrans-segment':
        from transparent3d.config import select_device
        device = args.device or config.get('device', 'cpu')
        select_device(device)
        return export_session(args.scene, args.out, config, device, args.pose_file,
                              progress=lambda i, n, name: print(f'{i}/{n} · {name}', flush=True))
    from transparent3d.geotrans_calibration import fit_temperature
    if args.out.exists():
        raise ValueError('Calibration output phải là tệp mới.')
    protocol = read_json(args.protocol)
    with np.load(args.bundle, allow_pickle=False) as bundle:
        logits, labels = bundle['logits'], bundle['labels']
        identities = set(map(str, bundle['object_ids'].ravel()))
        if identities != set(map(str, protocol['validation_object_ids'])):
            raise ValueError('Object trong bundle không khớp protocol validation.')
        result = fit_temperature(logits, labels, **protocol)
    result['bundle_sha256'] = hashlib.sha256(args.bundle.read_bytes()).hexdigest()
    write_json(args.out, result)
    return result


def evaluate_run(source, run, out):
    """Development regression by default; references enter only this score step."""
    from transparent3d.mask_benchmark import metrics, summarize
    source, run, out = Path(source), Path(run), Path(out)
    if out.exists():
        raise ValueError('Báo cáo đánh giá phải là tệp mới.')
    protocol = read_json(run/'run.json')
    if protocol['source'] != str(source.resolve()):
        raise ValueError('Nguồn ảnh không khớp run suy luận.')
    for path, expected in protocol['inputs_sha256'].items():
        if not Path(path).is_file() or hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError('Nguồn ảnh/nhãn/pose đã thay đổi so với run suy luận.')
    labels = read_json(source/'labels.json')
    predictions = read_json(run/'predictions.json')
    rows, missing = {}, []
    # Failed views with reviewed labels are scored as empty masks, never dropped.
    for name in sorted(set(predictions) | set(protocol.get('failed', {}))):
        entry = labels.get(name, {})
        if entry.get('source') != 'manual' or entry.get('human_reviewed') is not True:
            missing.append(name)
            continue
        truth = cv2.imread(str(source/entry['path']), 0)
        if truth is None:
            raise ValueError(f'Nhãn đã kiểm tra bị thiếu: {name}')
        baseline = cv2.imread(str(run/'baseline_masks'/(name+'.png')), 0)
        refined = cv2.imread(str(run/'masks'/(name+'.png')), 0)
        if name in protocol.get('failed', {}):
            baseline = refined = np.zeros_like(truth)
        if baseline is None or refined is None:
            raise ValueError(f'Không đọc được mask của {name}.')
        if name in predictions and hashlib.sha256(refined.tobytes()).hexdigest() != predictions[name]['mask_sha256']:
            raise ValueError(f'Mask thí nghiệm đã đổi: {name}')
        rows[name] = {'baseline': metrics(baseline, truth), 'geotrans': metrics(refined, truth),
                      'failed': name in protocol.get('failed', {})}
    result = {'scope': 'same_scene_development_regression_not_independent_objects',
        'reference_used_for_inference': False, 'metric_accuracy_verified': False,
        'views': len(rows), 'missing_reviewed_labels': missing, 'failed': protocol.get('failed', {}),
        'baseline': summarize([r['baseline'] for r in rows.values()]) if rows else None,
        'geotrans': summarize([r['geotrans'] for r in rows.values()]) if rows else None,
        'rows': rows, 'run': str(run.resolve()),
        'note': '2D mask regression only; no millimetre accuracy or generalization claim.'}
    write_json(out, result)
    return result
