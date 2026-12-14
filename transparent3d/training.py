"""Train our own Transparent3DMaskNet from random weights on documented ground truth."""
from pathlib import Path
import csv
import hashlib
import shutil
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from transparent3d.config import select_device
from transparent3d.networks import Transparent3DMaskNet
from transparent3d.segmentation import feature_tensor, roi_bounds
from transparent3d.scene import read_json, write_json


def verified_label(annotation, partition=None):
    source=annotation.get('source')
    if source=='manual':return annotation.get('human_reviewed') is True
    if source=='synthetic_ground_truth':return True
    if source=='dataset_ground_truth':
        if not annotation.get('official_annotation') or not annotation.get('dataset_id'):return False
        original=annotation.get('official_partition')
        if original not in ('train','test','validation'):return False
        if partition=='train' and original!='train':
            raise ValueError('Không đưa nhãn test/validation chính thức vào huấn luyện.')
        return True
    return False


def build_training_dataset(training_scenes, validation_scenes, output):
    """Merge reviewed labels with an explicit split by scene, never random frames."""
    training_scenes = [Path(p).resolve() for p in training_scenes]
    validation_scenes = [Path(p).resolve() for p in validation_scenes]
    if set(training_scenes) & set(validation_scenes):
        raise ValueError('Không dùng cùng phiên ở cả train và validation.')
    output = Path(output)
    if (output/'labels.json').exists():
        raise ValueError('Dataset đích đã tồn tại; chọn thư mục mới để không ghi đè nhãn.')
    rows = []; seen = {}; split = {'train': [], 'validation': []}; objects={'train':set(),'validation':set()}
    for partition, scenes in (('train', training_scenes), ('validation', validation_scenes)):
        for index, scene in enumerate(scenes):
            labels = read_json(scene/'labels.json')
            provenance=read_json(scene/'dataset_provenance.json') if (scene/'dataset_provenance.json').exists() else {}
            if provenance:
                if partition=='train' and (provenance.get('role')=='evaluation_only' or provenance.get('official_partition')!='train'):
                    raise ValueError('Scene công khai dành cho test/validation không được đưa vào train.')
                objects[partition].update((provenance.get('dataset_id'),str(i)) for i in provenance.get('object_ids',[]))
            for stem, annotation in labels.items():
                if not verified_label(annotation,partition):
                    continue
                image = scene/'color'/f'{stem}.png'; mask = scene/annotation['path']
                if not image.is_file() or not mask.is_file():
                    raise ValueError(f'Thiếu ảnh/nhãn đã gán: {stem}')
                pixels = cv2.imread(str(image)); labels_image = cv2.imread(str(mask), 0)
                if pixels is None or labels_image is None or pixels.shape[:2] != labels_image.shape:
                    raise ValueError(f'Ảnh/nhãn không đọc được hoặc khác kích thước: {stem}')
                digest = hashlib.sha256(pixels.tobytes()).hexdigest()
                if digest in seen:
                    if seen[digest] != partition:
                        raise ValueError('Có ảnh giống nhau ở train và validation; không tạo dataset bị rò rỉ.')
                    continue
                seen[digest] = partition
                name = f'{partition}_{index:02d}_{stem}'
                rows.append((name, image, mask, scene,annotation)); split[partition].append(name)
    if objects['train']&objects['validation']:
        raise ValueError('Vật thể vật lý của dataset công khai trùng giữa train và validation.')
    if not split['train'] or not split['validation']:
        raise ValueError('Mỗi phần cần nhãn đã kiểm tra hoặc ground truth có nguồn gốc chính thức.')
    (output/'color').mkdir(parents=True, exist_ok=True); (output/'labels').mkdir(exist_ok=True)
    annotations = {}
    for name, image, mask, scene,annotation in rows:
        shutil.copy2(image, output/'color'/f'{name}.png'); shutil.copy2(mask, output/'labels'/f'{name}.png')
        annotations[name] = dict(annotation,path=f'labels/{name}.png',origin_scene=str(scene),pretrained_weights_used=False)
        background = scene/'background'/image.name
        # A global empty image is invalid after moving the camera.
        # Dataset assembly only copies explicitly paired per-view backgrounds.
        if background.is_file():
            (output/'background').mkdir(exist_ok=True)
            shutil.copy2(background, output/'background'/f'{name}.png')
        roi = scene/'roi'/image.name
        if roi.is_file():
            (output/'roi').mkdir(exist_ok=True); shutil.copy2(roi,output/'roi'/f'{name}.png')
    write_json(output/'labels.json', annotations); write_json(output/'split.json', split)
    report={'train_images': len(split['train']), 'validation_images': len(split['validation']),
            'object_ids':{k:sorted(v) for k,v in objects.items()},'publisher_test_used_for_model_selection':any(
                a.get('official_partition')=='test' for name,_,_,_,a in rows if name in split['validation']),
            'note': 'Hold out different physical objects/scenes to test generalization.'}
    write_json(output/'assembly.json',report);return report


class SegmentationData(Dataset):
    def __init__(self, size, count=0, seed_offset=0, directory=None, names=None, partition=None):
        self.size, self.count, self.seed_offset = size, count, seed_offset
        self.directory = Path(directory) if directory else None
        self.names = names
        self.cache = {}; self.cached_bytes = 0
        if self.directory:
            self.labels = read_json(self.directory/'labels.json')
            self.names = list(names if names is not None else self.labels)
            for name in self.names:
                if not verified_label(self.labels[name],partition):
                    raise ValueError('Chỉ nhận nhãn đã kiểm tra hoặc ground truth có nguồn gốc; không học từ dự đoán.')

    def __len__(self):
        return len(self.names) if self.directory else self.count

    def __getitem__(self, index):
        if index in self.cache: return self.cache[index]
        background = None
        if self.directory:
            name = self.names[index]
            image = cv2.imread(str(self.directory/'color'/f'{name}.png'))
            mask = cv2.imread(str(self.directory/self.labels[name]['path']), 0)
            if image is None or mask is None or mask.shape != image.shape[:2]:
                raise ValueError(f'Ảnh hoặc nhãn không hợp lệ: {name}')
            reference = self.directory/'background'/f'{name}.png'
            if not reference.is_file(): reference = self.directory/'background.png'
            if reference.is_file(): background = cv2.imread(str(reference))
            roi_path = self.directory/'roi'/f'{name}.png'
            if roi_path.is_file():
                roi = cv2.imread(str(roi_path),0)
                if roi is None or roi.shape != image.shape[:2]: raise ValueError('ROI huấn luyện không khớp ảnh.')
                x0,y0,x1,y1 = roi_bounds(roi)
                outside = mask.copy(); outside[y0:y1,x0:x1] = 0
                if outside.any(): raise ValueError('ROI huấn luyện cắt mất nhãn vật.')
                image = image[y0:y1,x0:x1]; mask = mask[y0:y1,x0:x1]
                if background is not None: background = background[y0:y1,x0:x1]
        else:
            from transparent3d.synthetic import segmentation_example
            image, mask, background = segmentation_example(self.seed_offset+index, self.size, with_background=True)
            if index % 5 == 0: background = None  # Learn an explicit missing-background mode too.
        label = cv2.resize(np.float32(mask > 0), (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        result = torch.tensor(feature_tensor(image, self.size, background)), torch.tensor(label[None])
        size_bytes = sum(t.numel()*t.element_size() for t in result)
        if self.cached_bytes+size_bytes <= 128*1024*1024:
            self.cache[index] = result; self.cached_bytes += size_bytes
        return result


def segmentation_loss(logits, target):
    probability = logits.sigmoid()
    intersection = (probability*target).sum((1, 2, 3))
    dice = (2*intersection+1)/(probability.sum((1, 2, 3))+target.sum((1, 2, 3))+1)
    return F.binary_cross_entropy_with_logits(logits, target)+(1-dice).mean()


def train_mask_model(output, config, device_name, synthetic_count=None, dataset=None, progress=None):
    device = select_device(device_name)
    size = int(config.get('image_size', 96)); seed = int(config.get('seed', 17))
    if size < 32 or int(config['epochs']) < 1:
        raise ValueError('image_size phải ≥32, epochs phải dương.')
    if synthetic_count is not None:
        if synthetic_count < 16:
            raise ValueError('Cần ít nhất 16 ảnh mô phỏng để chia tập train/validation.')
        training = SegmentationData(size, synthetic_count, seed_offset=seed*1000)
        validation = SegmentationData(size, max(16, synthetic_count//5), seed_offset=1000000+seed*1000)
        data_origin = 'own_procedural_images_only_not_validated_on_real_glass'
        split = {'training_seeds': [seed*1000, seed*1000+synthetic_count-1],
                 'validation_seeds': [1000000+seed*1000, 1000000+seed*1000+len(validation)-1]}
    elif dataset:
        path = Path(dataset)
        # Explicit split required: neighbouring views of the same scene are not
        # an independent test, so never randomly split camera frames silently.
        split = read_json(path/'split.json')
        if set(split['train']) & set(split['validation']):
            raise ValueError('Train và validation không được trùng ảnh.')
        training = SegmentationData(size, directory=path, names=split['train'],partition='train')
        validation = SegmentationData(size, directory=path, names=split['validation'],partition='validation')
        data_origin = 'explicit_verified_labels_and_split_no_claim_of_scene_independence'
    else:
        raise ValueError('Chọn dataset gán nhãn hoặc synthetic_count tường minh.')
    if not len(training) or not len(validation):
        raise ValueError('Cần cả tập train và validation khác rỗng.')
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type == 'cuda' else []):
        torch.manual_seed(seed); model = Transparent3DMaskNet().to(device)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(training, batch_size=config.get('batch_size', 16), shuffle=True, generator=generator)
    val_loader = DataLoader(validation, batch_size=config.get('batch_size', 16))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.get('learning_rate', .001))
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    best = -1.; history = []
    for epoch in range(int(config['epochs'])):
        model.train(); total = 0.; count = 0
        for image, target in loader:
            image, target = image.to(device), target.to(device)
            loss = segmentation_loss(model(image), target)
            if not bool(torch.isfinite(loss)):
                raise ValueError('Loss phân đoạn không hữu hạn.')
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            total += float(loss.detach())*len(image); count += len(image)
        model.eval(); scores = []
        with torch.inference_mode():
            for image, target in val_loader:
                prediction = model(image.to(device)).sigmoid() > .5
                truth = target.to(device) > .5
                intersection = (prediction & truth).sum((1, 2, 3))
                union = (prediction | truth).sum((1, 2, 3)).clamp_min(1)
                scores.extend((intersection/union).cpu().tolist())
        score = float(np.mean(scores))
        history.append({'epoch': epoch+1, 'loss': total/max(count, 1), 'validation_iou': score})
        if score > best:
            best = score
            pending = output.with_name(output.name+'.pending')
            torch.save({'format': model.format_name, 'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        'image_size': size, 'pretrained_weights_used': False, 'trained_from_random_init': True,
                        'epoch': epoch+1, 'validation_iou': score, 'data_origin': data_origin,
                        'input_features': ['red', 'green', 'blue', 'canny', 'background_difference'],
                        'seed': seed}, pending)
            pending.replace(output)
        if progress: progress(epoch+1, int(config['epochs']), score)
    with output.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0])); writer.writeheader(); writer.writerows(history)
    report = {'model': 'own_Transparent3DMaskNet', 'pretrained_weights_used': False, 'device': str(device),
              'data_origin': data_origin, 'split': split, 'best_validation_iou': best,
              'training_samples': len(training), 'validation_samples': len(validation), 'settings': config}
    write_json(output.with_suffix('.json'), report)
    return report


def evaluate_mask_model(directory,checkpoint,device_name,output):
    """Native-image scores on the explicitly declared validation/test partition."""
    from transparent3d.segmentation import LearnedSegmenter
    directory=Path(directory);output=Path(output);device=select_device(device_name)
    labels=read_json(directory/'labels.json');split=read_json(directory/'split.json')
    names=split.get('validation',[])
    if not names:raise ValueError('Dataset không có phần validation/test tường minh.')
    predictor=LearnedSegmenter(checkpoint,device);rows={}
    for name in names:
        if not verified_label(labels[name],'validation'):raise ValueError('Không có ground truth đã kiểm tra để đánh giá.')
        image=cv2.imread(str(directory/'color'/f'{name}.png'));truth=cv2.imread(str(directory/labels[name]['path']),0)
        if image is None or truth is None:raise ValueError('Thiếu ảnh hoặc ground truth đánh giá.')
        roi_path=directory/'roi'/f'{name}.png';roi=cv2.imread(str(roi_path),0) if roi_path.exists() else np.full(truth.shape,255,np.uint8)
        path=directory/'background'/f'{name}.png';background=cv2.imread(str(path)) if path.exists() else None
        predicted,_=predictor.segment(image,roi,background);predicted=predicted>0;truth=truth>0
        intersection=int(np.count_nonzero(predicted&truth));union=int(np.count_nonzero(predicted|truth))
        rows[name]={'iou':intersection/max(1,union),'precision':intersection/max(1,int(predicted.sum())),
                    'recall':intersection/max(1,int(truth.sum()))}
    provenance=read_json(directory/'dataset_provenance.json') if (directory/'dataset_provenance.json').exists() else {}
    report={'checkpoint':str(checkpoint),'checkpoint_sha256':hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
            'dataset':str(directory),'dataset_provenance':provenance,'samples':len(rows),'per_view':rows,
            'means':{key:float(np.mean([r[key] for r in rows.values()])) for key in ('iou','precision','recall')},
            'scope':'Segmentation only; no claim about 3D accuracy or all unseen objects.',
            'evaluation_did_not_update_weights_or_threshold':True,'pretrained_external_weights_used':False}
    write_json(output,report);return report
