#!/usr/bin/env bash
# Optional host-driver recovery; not part of the model or training code.
set -euo pipefail
if [[ $(id -u) -ne 0 ]]; then
    echo 'Chạy: sudo bash scripts/repair_cuda_uvm.sh' >&2
    exit 1
fi
if [[ -d /sys/module/nvidia_uvm ]]; then
    if [[ $(cat /sys/module/nvidia_uvm/refcnt) -ne 0 ]]; then
        echo 'Module UVM đang được sử dụng; đóng tác vụ CUDA trước.' >&2
        exit 1
    fi
    modprobe -r nvidia_uvm
fi
modprobe nvidia_uvm
udevadm settle
echo 'Đã nạp lại UVM. Chạy project.py doctor để kiểm chứng CUDA.'
