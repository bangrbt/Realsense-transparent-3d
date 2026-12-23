"""Read-only CUDA diagnostics. Never reload drivers or silently change devices."""
import os
from pathlib import Path
import subprocess


def diagnose_cuda():
    import torch
    result = {'torch': str(torch.__version__), 'torch_cuda_runtime': torch.version.cuda,
              'cuda_available': bool(torch.cuda.is_available()),
              'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'device_nodes': sorted(str(p) for p in Path('/dev').glob('nvidia*')),
              'nvidia_module_present': Path('/sys/module/nvidia').exists(),
              'uvm_module_present': Path('/sys/module/nvidia_uvm').exists()}
    try:
        command = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                                 capture_output=True, text=True, timeout=10, check=False)
        result.update(nvidia_smi_exit=command.returncode, nvidia_smi=(command.stdout+command.stderr).strip())
    except (OSError, subprocess.TimeoutExpired) as exc:
        result.update(nvidia_smi_exit=None, nvidia_smi=str(exc))
    if result['cuda_available']:
        try:
            x = torch.ones(16, 16, device='cuda', requires_grad=True)
            (x@x).square().mean().backward()
            torch.cuda.synchronize()
            result.update(status='cuda_ready', gpu=torch.cuda.get_device_name(0),
                          autograd_ok=bool(torch.isfinite(x.grad).all()))
        except RuntimeError as exc:
            result.update(status='cuda_execution_failed', error=str(exc))
    elif torch.version.cuda is None:
        result.update(status='cpu_only_pytorch', action='Cài wheel PyTorch CUDA tương thích; hiện torch là bản CPU.')
    elif result['visible_devices'] in ('', '-1'):
        result.update(status='gpu_hidden_by_environment', action='Bỏ CUDA_VISIBLE_DEVICES rỗng/-1 trong tiến trình chạy nếu muốn dùng GPU.')
    elif result['nvidia_module_present'] and (not result['device_nodes'] or result['nvidia_smi_exit'] != 0):
        result.update(status='gpu_access_restricted_or_driver_unavailable',
            action='Kiểm tra cùng lệnh ở terminal máy chủ/ngoài sandbox. Nếu máy chủ chạy được thì cấp quyền GPU cho môi trường; không cài lại driver hoặc reload UVM.')
    else:
        result.update(status='cuda_initialization_failed',
            action='Đối chiếu nvidia-smi, driver/runtime và quyền device trên máy chủ trước khi thay đổi cài đặt.')
    return result


def unavailable_message():
    return ('Không khởi tạo được CUDA trong tiến trình hiện tại. GPU có thể bị sandbox/container hoặc '
            'CUDA_VISIBLE_DEVICES che khuất; điều này chưa chứng minh driver hỏng. '
            'Chạy project.py doctor --device cpu để lưu chẩn đoán, rồi kiểm tra '
            'project.py doctor --device cuda trong terminal máy chủ/có quyền GPU. '
            'Chọn --device cpu tường minh nếu cần chạy CPU.')
