#!/usr/bin/env bash
# Cài đặt quyền truy cập USB (udev rules) chính thức cho camera Intel RealSense D400/D455 trên Ubuntu 22.04
set -euo pipefail

RULE_FILE="/etc/udev/rules.d/99-realsense-libusb.rules"
echo "[INFO] Đang tải và cài đặt udev rule cho Intel RealSense D455 -> ${RULE_FILE}"

sudo tee "${RULE_FILE}" > /dev/null << 'EOF'
# Intel RealSense D400 / D455 USB permissions
SUBSYSTEMS=="usb", ATTRS{idVendor}=="8086", ATTRS{idProduct}=="0b5c", MODE:="0666", GROUP:="plugdev", RUN+="/bin/sh -c 'chmod 666 /sys$env{DEVPATH}/power/control || true'"
SUBSYSTEMS=="usb", ATTRS{idVendor}=="8086", MODE:="0666", GROUP:="plugdev"
KERNEL=="iio:device*", ATTRS{idVendor}=="8086", MODE:="0666", GROUP:="plugdev"
EOF

sudo udevadm control --reload-rules
sudo udevadm trigger
echo "[OK] Đã cập nhật quyền USB cho Intel RealSense D455 thành công!"
