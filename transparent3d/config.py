"""Small, validated configuration for the from-scratch pipeline."""
from dataclasses import dataclass, asdict
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    cfg = yaml.safe_load(Path(path or ROOT/'configs/default.yaml').read_text())
    if not isinstance(cfg, dict):
        raise ValueError('Cấu hình phải là một mapping YAML.')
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
    crop_to_volume: bool = True

    def validate(self):
        if not 6 <= self.grid_resolution <= 64 or not 1 <= self.iterations <= 20000:
            raise ValueError('Lưới cần 6–64 ô mỗi chiều, iterations 1–20000.')
        if not 32 <= self.image_size <= 1024 or self.batch_views < 1:
            raise ValueError('image_size cần 32–1024 và batch_views dương.')
        if not 0 < self.learning_rate <= .03 or not 0 < self.decay_fraction <= 1:
            raise ValueError('Learning rate hoặc thời gian envelope không hợp lệ.')
        if not self.alpha_start >= self.alpha_end > 0 or min(self.eikonal_weight, self.contour_weight) < 0:
            raise ValueError('Envelope và trọng số loss không hợp lệ.')
        if self.holdout_stride != 0 and self.holdout_stride < 3:
            raise ValueError("holdout_stride cần 0 (tắt) hoặc ≥3.")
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
        raise RuntimeError('CUDA chưa hoạt động. Chạy project.py doctor hoặc chọn --device cpu tường minh.')
    return torch.device(name)
