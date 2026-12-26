"""Small, validated configuration for the from-scratch pipeline."""
from dataclasses import dataclass, asdict
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None,_seen=None):
    path=Path(path or ROOT/'configs/default.yaml').resolve();seen=set(_seen or ())
    if path in seen or len(seen)>8:raise ValueError('Cấu hình kế thừa tạo vòng lặp hoặc quá sâu.')
    seen.add(path);cfg=yaml.safe_load(path.read_text())
    if not isinstance(cfg, dict):
        raise ValueError('Cấu hình phải là một mapping YAML.')
    base=cfg.pop('base_config',None)
    if base:
        result=load_config(path.parent/base,seen)
        def merge(target,updates):
            for key,value in updates.items():
                if isinstance(value,dict) and isinstance(target.get(key),dict):merge(target[key],value)
                else:target[key]=value
        merge(result,cfg);cfg=result
    return cfg


@dataclass
class FitConfig:
    grid_resolution: int = 32
    image_size: int = 128
    iterations: int = 2500
    learning_rate: float = .001
    batch_views: int = 2
    alpha_start: float = 3.
    alpha_end: float = 1.
    decay_fraction: float = .65
    eikonal_weight: float = .02
    contour_weight: float = 0.
    seed: int = 17
    holdout_stride: int = 5
    max_azimuth_gap_deg: float = 120.
    allow_incomplete_coverage: bool = False
    crop_to_volume: bool = True
    focus_foreground: bool = False
    normalize_mask_loss: bool = False
    workspace_bounds: bool = False
    fine_grid_resolution: int = 0
    fine_image_size: int = 0
    refine_after_fraction: float = .5
    frequency_bands: int = 2
    hidden_width: int = 96
    select_best_training: bool = False
    normal_weight: float = 0.
    optimise_estimated_poses: bool = False
    optimise_fiducial_poses: bool = False
    pose_translation_limit_m: float = .03
    pose_rotation_limit_deg: float = 3.
    pose_prior_weight: float = .02
    support_plane_weight: float = 0.
    depth_weight: float = 0.
    auto_bounds: bool = False
    hull_initialization_steps: int = 0
    soft_hull_initialization: bool = False
    rgb_rim_constraints: bool = False
    silhouette_top_constraint: bool = False
    learning_rate_end_ratio: float = 1.
    gradient_clip_norm: float = 0.
    allow_interior_depth: bool = False
    edt_weight: float = 0.
    predicted_normal_weight: float = 0.
    refractive_weight: float = 0.
    narrow_band_export_resolution: int = 0
    narrow_band_epsilon: float = .12
    refine_calibrated_contours: bool = False
    ray_fit: bool = False
    rays_per_step: int = 4096
    hull_anchor_weight: float = .1
    ray_eikonal_weight: float = .1
    ray_smooth_weight: float = .5

    def validate(self):
        if not isinstance(self.optimise_fiducial_poses, bool):
            raise ValueError('optimise_fiducial_poses phải là true hoặc false.')
        if not 0 < self.pose_translation_limit_m <= .05 or not 0 < self.pose_rotation_limit_deg <= 5:
            raise ValueError('Giới hạn pose cần translation (0,0.05] mét và rotation (0,5] độ.')
        if not isinstance(self.soft_hull_initialization, bool):
            raise ValueError('soft_hull_initialization phải là true hoặc false.')
        if not isinstance(self.silhouette_top_constraint, bool):
            raise ValueError('silhouette_top_constraint phải là true hoặc false.')
        if not isinstance(self.refine_calibrated_contours, bool):
            raise ValueError('refine_calibrated_contours phải là true hoặc false.')
        if not 6 <= self.grid_resolution <= 96 or not 1 <= self.iterations <= 20000:
            raise ValueError('Lưới cần 6–96 ô mỗi chiều, iterations 1–20000.')
        if not 32 <= self.image_size <= 1024 or self.batch_views < 1:
            raise ValueError('image_size cần 32–1024 và batch_views dương.')
        if not 0 < self.learning_rate <= .03 or not 0 < self.decay_fraction <= 1:
            raise ValueError('Learning rate hoặc thời gian envelope không hợp lệ.')
        if not self.alpha_start >= self.alpha_end > 0 or min(self.eikonal_weight, self.contour_weight, self.normal_weight, self.pose_prior_weight, self.support_plane_weight,self.depth_weight) < 0:
            raise ValueError('Envelope và trọng số loss không hợp lệ.')
        if self.holdout_stride != 0 and self.holdout_stride < 3:
            raise ValueError("holdout_stride cần 0 (tắt) hoặc ≥3.")
        if not 30<=self.max_azimuth_gap_deg<=180:raise ValueError('max_azimuth_gap_deg cần thuộc [30,180].')
        if self.fine_grid_resolution and not self.grid_resolution<=self.fine_grid_resolution<=96:
            raise ValueError('Lưới tinh phải từ lưới thô đến 96; mức 96 cần kiểm tra VRAM.')
        if self.fine_image_size and not self.image_size<=self.fine_image_size<=1024:
            raise ValueError('Ảnh tinh phải lớn hơn ảnh thô và không quá 1024.')
        if not 0<self.refine_after_fraction<1 or not 1<=self.frequency_bands<=6 or not 32<=self.hidden_width<=256:
            raise ValueError('Tham số đa mức/MLP không hợp lệ.')
        if (self.optimise_estimated_poses or self.optimise_fiducial_poses) and self.pose_prior_weight<=0:
            raise ValueError('Hiệu chỉnh pose cần prior dương để giữ ràng buộc metric.')
        if not 0<=self.hull_initialization_steps<=3000:raise ValueError('Số bước khởi tạo hình học phải từ 0 đến 3000.')
        if not 0<self.learning_rate_end_ratio<=1 or self.gradient_clip_norm<0:
            raise ValueError('Tỷ lệ learning rate cuối cần (0,1], giới hạn gradient không âm.')
        if min(self.edt_weight,self.predicted_normal_weight,self.refractive_weight)<0:
            raise ValueError('Trọng số EDT/normal/refraction phải không âm.')
        if self.narrow_band_export_resolution and not self.grid_resolution<=self.narrow_band_export_resolution<=96:
            raise ValueError('Narrow-band export cần độ phân giải từ lưới coarse đến 96.')
        if not 0<self.narrow_band_epsilon<1:raise ValueError('Narrow-band epsilon cần thuộc (0,1).')
        if not isinstance(self.ray_fit, bool):
            raise ValueError('ray_fit phải là true hoặc false.')
        if not 256 <= self.rays_per_step <= 65536 or min(self.hull_anchor_weight, self.ray_eikonal_weight, self.ray_smooth_weight) < 0:
            raise ValueError('rays_per_step cần 256–65536 và trọng số ray fit không âm.')
        if self.ray_fit and max(self.depth_weight, self.predicted_normal_weight, self.refractive_weight) > 0:
            raise ValueError('ray_fit chỉ dùng silhouette; đặt depth_weight, predicted_normal_weight và refractive_weight bằng 0 hoặc tắt ray_fit.')
        return self

    @classmethod
    def from_dict(cls, values):
        unknown = set(values)-set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f'Tham số tối ưu không được hỗ trợ: {sorted(unknown)}')
        return cls(**values).validate()

    def alpha(self, iteration):
        phase = min(iteration/max(1, self.iterations*self.decay_fraction), 1.)
        return self.alpha_start+(self.alpha_end-self.alpha_start)*phase

    def to_dict(self):
        return asdict(self)


def select_device(name):
    import torch
    if name not in ('cpu', 'cuda'):
        raise ValueError('Thiết bị phải là cpu hoặc cuda.')
    if name == 'cuda' and not torch.cuda.is_available():
        from transparent3d.cuda_diagnostics import unavailable_message
        raise RuntimeError(unavailable_message())
    return torch.device(name)
