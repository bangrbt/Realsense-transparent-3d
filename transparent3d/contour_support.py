"""Optional fixed-scene support from calibrated MaskNet predictions only."""
from pathlib import Path
import hashlib
import cv2
import numpy as np

from transparent3d.scene import read_json, write_json, write_image
from transparent3d.mesh_check import is_watertight


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def context(root, checkpoint, records, stride):
    """Invalidate all projections together if even one donor or pose changes."""
    root=Path(root)
    files=[root/name for name in ('intrinsics.json','workspace.json','frames.json')]
    for row in records:
        for name in ('color','roi'):
            files.append(root/name/(row['stem']+'.png'))
    return dict(model=digest(checkpoint), stride=stride,
                inputs={str(p.relative_to(root)):digest(p) for p in files})


def build(root, destination):
    """Make immutable support for an identical copy of the input session."""
    from transparent3d.annotations import prediction_bundle_files, prediction_index
    from transparent3d.scene import load_scene
    from transparent3d.quality import geometry_view_split, reconstruction_preflight
    from transparent3d.contour_field import consensus, extract_surface
    from transparent3d.evaluation import raycast_silhouettes
    from scipy.ndimage import gaussian_filter
    root=Path(root)
    prep=read_json(root/'prepared_run.json')
    if prep['files'] != prediction_bundle_files(root) or prep.get('GT_used_for_inference') is not False:
        raise ValueError('Dữ liệu dự đoán không khớp bản đã chuẩn bị.')
    config=prep['config']
    records=read_json(root/'frames.json')
    checkpoint=root/read_json(root/'segmentation_model.json')['checkpoint']
    stride=config['reconstruction']['holdout_stride']
    info=context(root,checkpoint,records,stride)
    index=prediction_index(root)
    if info['model'] != prep['checkpoint_sha256'] or any(
            r.get('source')!='automatic_prediction' or r.get('inference_fusion')!='mean_two_scale_flip_rgb'
            for r in index.values()):
        raise ValueError('Chỉ nhận mask tự động hai độ phân giải của cùng model.')
    if (root/'labels.json').exists() or (root/'reconstruction/mesh.ply').exists() or not stride:
        raise ValueError('Cần phiên dự đoán riêng trước khi dựng hình, có góc giữ lại.')
    scene=load_scene(root,config,masks_dir=root/'predictions',mask_metadata=index)
    train,held=geometry_view_split(scene.views,stride)
    if (len(train)<24 or not held or len(scene.views)!=len(records)
        or any(v.pose_source!='calibrated' for v in scene.views)
        or np.any(read_json(root/'intrinsics.json')['coeffs'])):
        raise ValueError('Cần phiên pinhole đã hiệu chuẩn và đủ góc quan sát.')
    from transparent3d.edge_consensus import quality
    from transparent3d.zero_label import pose_confidence
    weights = {i:quality(scene.views[i].image,np.float32(scene.views[i].mask>0),
                         pose_confidence(scene.views[i].pose_quality)) for i in train}
    train = [i for i in train if weights[i]>0]
    if len(train)<24:
        raise ValueError('Insufficient reliable views after excluding glare, blur and low pose confidence')
    info['donor_weights'] = {scene.views[i].name:weights[i] for i in train}
    donors=[scene.views[i] for i in train]
    reconstruction_preflight([v.pose for v in donors],90.)
    from transparent3d.volume import fit_volume
    center,scale,bounds=fit_volume(scene,train,[0,0,scene.height*.5],
                                  [1.4*scene.radius,1.4*scene.radius,.7*scene.height],'cpu')
    if not bounds.get('accepted') or bounds.get('search_boundary_touched'):
        raise ValueError('Không xác định được vùng vật an toàn.')
    step=max(.001,float(max(scale))/85)
    axes=[np.arange(a,b,step,dtype=np.float32) for a,b in zip(center-scale,center+scale)]
    field=consensus(axes,donors,scene.K,weights=[weights[i] for i in train])
    field=np.maximum(gaussian_filter(field,1.),-axes[2]-.0005)
    if not np.isfinite(field).all() or any(np.take(field,[0,-1],axis=k).min()<=0 for k in range(3)):
        raise ValueError('Vùng quan sát không đủ tạo đường bao hỗ trợ.')
    hull,_=extract_surface(field,axes)
    if not is_watertight(hull):
        raise ValueError('Thể tích đồng thuận chưa kín.')
    output=Path(destination)/'contour_support'
    output.mkdir(exist_ok=False)
    info.update(donors=[v.name for v in donors],heldout=[scene.views[i].name for i in held],
                projections={},source=str(root),step_m=step)
    for v,m in zip(scene.views,raycast_silhouettes(hull,[(v.mask.shape,v.pose) for v in scene.views],scene.K)):
        path=output/(v.name+'.png')
        write_image(path,np.uint8(m)*255)
        info['projections'][v.name]=digest(path)
    write_json(output/'manifest.json',info)


class ContourSupport:
    def __init__(self,root,checkpoint,records,stride):
        self.folder=Path(root)/'contour_support'
        self.key=None
        path=self.folder/'manifest.json'
        if not checkpoint or not path.is_file():
            return
        self.info=read_json(path)
        if self.info['model']!=digest(checkpoint):
            return
        if records!=read_json(Path(root)/'frames.json') or any(
                self.info[k]!=v for k,v in context(root,checkpoint,records,stride).items()):
            raise ValueError('Dữ liệu phiên đã đổi. Tạo lại hỗ trợ đa góc trong phiên mới.')
        if set(self.info['projections'])!={r['stem'] for r in records} or any(
                digest(self.folder/(name+'.png'))!=value for name,value in self.info['projections'].items()):
            raise ValueError('Ảnh hỗ trợ đã thay đổi, không tái sử dụng cache.')
        self.key='soft-v2-'+digest(path)

    def apply(self,name,mask,roi,metadata):
        if not self.key:
            return mask,metadata
        path=self.folder/(name+'.png')
        if digest(path)!=self.info['projections'][name]:
            raise ValueError('Đường bao hỗ trợ không khớp phiên.')
        silhouette=cv2.imread(str(path),0)
        if silhouette is None or silhouette.shape!=mask.shape:
            raise ValueError('Sai kích thước đường bao hỗ trợ.')
        from transparent3d.edge_consensus import combine
        result = np.uint8(combine(mask,silhouette) & (roi>0))*255
        return result,dict(metadata,contour_support=self.key,changed_pixels=int((result!=mask).sum()),
                           support_from_training_predictions_only=True)
