"""SAM2 FPN adapters with a frozen backbone and an explicit training boundary.

No external imports/model downloads here. The caller provides the already loaded
local image SAM2. FPN extraction is frozen; decoder operations still propagate
gradients to the BR-TEM residuals. Native image coordinates are retained.
"""
import hashlib
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from transparent3d.geotrans_models import GeoTransBRTem, GeoTransABR, tiled_abr

FORMAT = 'transparent3d-geotrans-adapter-v1'


class GeoTransAdapter(nn.Module):
    def __init__(self, width=8, cue_size=256, abr_tile_size=128, max_logit_residual=2., boundary_active=False, boundary_radius=5):
        super().__init__()
        self.brtem = GeoTransBRTem(width=width)
        self.abr = GeoTransABR(width=width)
        self.architecture = dict(width=width, cue_size=cue_size, abr_tile_size=abr_tile_size,
            max_logit_residual=max_logit_residual,boundary_active=boundary_active,boundary_radius=boundary_radius)
        self.cue_size = int(cue_size)
        self.abr_tile_size = int(abr_tile_size)
        self.max_logit_residual=float(max_logit_residual)
        self.boundary_active=bool(boundary_active);self.boundary_radius=int(boundary_radius)
        if not 64 <= self.cue_size <= 512 or not 32 <= self.abr_tile_size <= 512:
            raise ValueError('Kích thước cues/ABR vượt phạm vi hỗ trợ.')
        if not 0 < self.max_logit_residual <= 10 or not 1 <= self.boundary_radius <= 16:
            raise ValueError('Biên độ residual/bán kính biên adapter không hợp lệ.')

    def encode(self, rgb, fpn):
        cue_rgb = F.interpolate(rgb, (self.cue_size, self.cue_size), mode='bilinear', align_corners=False)
        return self.brtem(cue_rgb, fpn)

    def decode(self, sam, processor_values, rgb, fpn, target_shape, *, geometry=None, geometry_confidence=None,
               training=False):
        adapted, cues = self.encode(rgb, fpn)
        # Exactly mirrors SAM2 get_image_features and its no-memory embedding.
        # Passing image_embeddings bypasses Hiera; it does not bypass the decoder.
        features = [sam.mask_decoder.conv_s0(adapted[0]), sam.mask_decoder.conv_s1(adapted[1]),
                    adapted[2]+sam.no_memory_embedding.reshape(1, -1, 1, 1)]
        indices=processor_values.get('_candidate_indices')
        output = sam(image_embeddings=features, input_boxes=processor_values['input_boxes'], multimask_output=indices is not None)
        low=(torch.stack([output.pred_masks[0,i,int(c)] for i,c in enumerate(indices)]) if indices is not None
             else output.pred_masks.flatten(0,2))
        logits = F.interpolate(low[:, None].float(), size=target_shape,
                               mode='bilinear', align_corners=False)
        # Per-box masks are aggregated with max logits, retaining holes. This
        # training mode is declared union segmentation, not instance-ID training.
        z = logits.amax(0, keepdim=True)
        boundary = F.interpolate(cues['boundary_logits'], size=target_shape, mode='bilinear', align_corners=False)
        reflection = F.interpolate(cues['reflection_logits'], size=target_shape, mode='bilinear', align_corners=False)
        g = torch.zeros_like(z) if geometry is None else geometry.to(z)
        c = torch.zeros_like(z) if geometry_confidence is None else geometry_confidence.to(z)
        residual_map = c*(g-z.sigmoid()).abs()
        inputs = torch.cat((F.interpolate(rgb, size=target_shape, mode='bilinear', align_corners=False),
                            z.clamp(-20, 20), boundary.sigmoid(), reflection.sigmoid(), g, residual_map, c), 1)
        uncertainty = (1-torch.abs(2*z.sigmoid()-1))+.5*residual_map
        if self.boundary_active:
            binary=(z.detach()>0).to(z)
            r=self.boundary_radius
            band=F.max_pool2d(binary,2*r+1,1,r)+F.max_pool2d(-binary,2*r+1,1,r)
            uncertainty=torch.maximum(uncertainty,band)
        active = uncertainty[0, 0] > .10
        if training:
            # Sampled training crop is already a selected tile. Full differentiable
            # ABR avoids retaining overlapping tile graphs on a 6 GB GPU.
            delta = self.abr(inputs)
            info = {'mode': 'training_raster', 'selected_tiles': 1}
        else:
            delta, info = tiled_abr(self.abr, inputs, active, tile_size=self.abr_tile_size,
                                   overlap=self.abr_tile_size//4)
        # Bounded residual, only on ambiguity/disagreement; smooth spatial weight.
        blend = uncertainty.clamp(0, 1)
        refined = z+self.max_logit_residual*torch.tanh(delta)*blend
        return refined, dict(cues, base_logits=z, boundary_logits_native=boundary,
                             reflection_logits_native=reflection, abr=info)


def prepare_rgb(image, device):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].float().to(device)/255


def frozen_fpn(sam, values):
    with torch.no_grad():
        return tuple(t.detach() for t in sam.vision_encoder(values['pixel_values']).fpn_hidden_states)


def load_adapter(path, base_signature, device='cpu', *, allow_unvalidated=False):
    path = Path(path)
    from transparent3d.model_review import reject_revoked_checkpoint
    reject_revoked_checkpoint(path)
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('format') != FORMAT or state.get('base_signature') != base_signature:
        raise ValueError('GeoTrans adapter không khớp định dạng hoặc pretrained/options hiện hành.')
    if not state.get('trained_steps') or state.get('contains_external_backbone_weights') is not False:
        raise ValueError('Adapter chưa được huấn luyện hoặc chứa backbone ngoài không đúng quy ước.')
    if not allow_unvalidated and state.get('validation', {}).get('registered_for_inference') is not True:
        raise ValueError('Adapter chưa đạt đăng ký validation độc lập; chỉ dùng --allow-unvalidated trong thí nghiệm nghiên cứu.')
    adapter = GeoTransAdapter(**state['architecture'])
    adapter.input_mode=state.get('protocol',{}).get('input_mode','full_raster')
    adapter.load_state_dict(state['state_dict'], strict=True)
    adapter.to(device).eval()
    info = {k: state[k] for k in ('format', 'architecture', 'base_signature', 'trained_steps', 'validation', 'protocol')}
    info.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), source=str(path.resolve()),
                trained_locally=True, published_geotrans_checkpoint=False)
    return adapter, info


def infer_adapter(base, adapter, image, roi, boxes=None, geometry=None, confidence=None):
    if getattr(adapter,'input_mode','full_raster')=='native_object_crop':
        raise ValueError('Native-crop adapter requires infer_native_crop_adapter; full-raster inference changes the trained scale.')
    base.load()
    rgb_np = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if boxes is None:
        boxes, _, _ = base.detect(rgb_np, roi)
    if not len(boxes):
        raise ValueError('Không có box cho GeoTrans adapter; không tạo mask toàn ROI.')
    base.activate('segmenter')
    values = base.sam_processor(images=rgb_np, input_boxes=[np.asarray(boxes).tolist()], return_tensors='pt').to(base.device)
    with torch.inference_mode():
        rgb = prepare_rgb(image, base.device)
        fpn = frozen_fpn(base.sam, values)
        # Use the trained ABR/cue raster explicitly. Changing local network scale
        # at deployment would invalidate the validation selection protocol.
        shape = (adapter.cue_size, adapter.cue_size)
        g = F.interpolate(torch.from_numpy(geometry)[None, None].to(base.device), size=shape,
                          mode='bilinear', align_corners=False) if geometry is not None else None
        c = F.interpolate(torch.from_numpy(confidence)[None, None].to(base.device), size=shape,
                          mode='nearest') if confidence is not None else None
        z, cues = adapter.decode(base.sam, values, rgb, fpn, shape, geometry=g, geometry_confidence=c)
        z = F.interpolate(z, size=roi.shape, mode='bilinear', align_corners=False)
        p = z.sigmoid()[0, 0].float().cpu().numpy()
    p[roi == 0] = 0
    auxiliary = {name: F.interpolate(cues[key], size=roi.shape, mode='bilinear', align_corners=False).sigmoid()[0, 0].cpu().numpy()
                 for name, key in (('adapter_boundary', 'boundary_logits_native'), ('adapter_reflection', 'reflection_logits_native'),
                                   ('adapter_base_probability', 'base_logits'))}
    return p, auxiliary, dict(cues['abr'], trained_raster=list(shape), output_raster=list(roi.shape))
