# Cấu trúc và bảo trì thư mục

Transparent3D là đồ án môn **Xử lý ảnh và Thị giác robot**. Mã nguồn, hướng dẫn và dữ liệu được tổ chức như sau:

```text
XLA_ML/
├── README.md                  Bắt đầu nhanh và liên kết tài liệu
├── AGENTS.md                  Quy ước phát triển của dự án
├── project.py                 Điểm chạy Studio và CLI
├── requirements.txt           Thư viện nền tảng
├── configs/                   Cấu hình camera, phân đoạn, tối ưu
├── transparent3d/             Mã xử lý ảnh, hình học, mô hình và Studio
├── tests/                     Kiểm thử
├── scripts/                   Benchmark, bridge UR3 và công cụ hỗ trợ
│   └── launchers/             Shortcut cục bộ, không đưa lên Git
├── docs/                      Hướng dẫn sử dụng và tổ chức dự án
├── data/                      Dữ liệu cục bộ, không đưa lên Git
│   ├── scans/                 Phiên quét gốc và kết quả gắn với phiên
│   └── raw_pointclouds/       Point cloud ghi gốc của các phiên cũ
├── models/                    Checkpoint tự huấn luyện, không đưa lên Git
├── outputs/                   Sản phẩm sinh ra, không đưa lên Git
│   ├── experiments/           Từng lượt thí nghiệm và đối chiếu trước/sau
│   ├── diagnostics/           Kiểm tra máy, tracking và ảnh chẩn đoán
│   ├── reports/               Báo cáo, bản tóm tắt, ảnh minh chứng
│   ├── maintenance/           Nhật ký sắp xếp và kiểm tra toàn vẹn
│   └── .cache/                Cache có thể tạo lại
└── .venv/                     Môi trường Python cục bộ
```

`.project_git/` là nơi lưu Git hiện hành của workspace này. Không xóa hoặc di chuyển thư mục này. `.git`, `.agents`, `.codex` và `.aws` là các đường dẫn do môi trường quản lý; không dọn chúng cùng output. Với bản clone thông thường, dùng Git như trong hướng dẫn đóng góp.

## Vị trí kết quả sau khi sắp xếp

Các thư mục thí nghiệm trước đây nằm trực tiếp dưới `outputs/` được chuyển nguyên thư mục vào `outputs/experiments/`, giữ nguyên tên và nội dung bên trong. Ví dụ:

- `outputs/public_data_trials_20261203/` → `outputs/experiments/public_data_trials_20261203/`.
- `outputs/reconstruction_upgrade_20261203/` → `outputs/experiments/reconstruction_upgrade_20261203/`.
- `outputs/geometry_upgrade/` → `outputs/experiments/geometry_upgrade/`.
- `outputs/automatic_rgbd/` → `outputs/experiments/automatic_rgbd/`.
- `outputs/real_captures/` → `data/raw_pointclouds/`.

Các JSON lịch sử giữ nguyên nội dung để bảo toàn thông tin thực nghiệm, bao gồm đường dẫn ghi tại thời điểm chạy. Khi tra một đường dẫn cũ, áp dụng bảng chuyển vị trí trong `outputs/maintenance/cleanup_20261214.json`. Nhật ký này chỉ có trên máy thực nghiệm. Không dùng một báo cáo cũ như bằng chứng rằng cấu hình hiện hành đã được chạy lại.

Kết quả đang dùng trong `<phiên>/reconstruction/`, RGB, raw depth, `frames.json`, nhãn và checkpoint của các phiên riêng giữ nguyên vị trí. Studio mở phiên bằng đường dẫn `data/scans/<phiên>`.

Ngày 14/12/2026, theo yêu cầu tiếp theo của chủ dự án, các thư mục TransCG/ClearGrasp trong `data/public/`, `data/datasets/`, checkpoint `models/public_pilot/` và đầu ra thử nghiệm liên quan đã được xóa. Các thư mục cha rỗng cũng được dọn. Nhật ký cục bộ `outputs/maintenance/remove_public_artifacts_20261214.json` ghi phạm vi xóa và kiểm tra toàn vẹn các tệp được giữ. Nhật ký này bổ sung cho lần sắp xếp trước; các đường dẫn thí nghiệm công khai trong bảng chuyển vị trí cũ không còn tồn tại. Ghi chép số liệu trong tài liệu/báo cáo cũ là lịch sử. Không tự tải lại dữ liệu đã xóa.

## Quy tắc lưu mới

- Mô hình phân đoạn mang tên `Transparent3DMaskNet`, mô hình hình học mang tên `Transparent3DSDF`. Checkpoint mới dùng `transparent3d_mask*.pt` và `transparent3d_scene_sdf.pt`. File CSV/JSON đi cùng checkpoint giữ cùng tên gốc. Đổi tên không đổi kiến trúc, trọng số hay thuật toán.
- Định dạng checkpoint vẫn là `transparent3d-mask-v2` và `transparent3d-sdf-v1`, nên checkpoint cũ vẫn nạp được khi chọn đúng đường dẫn. Manifest mô hình của phiên được cập nhật đường dẫn và giữ nguyên SHA-256. Báo cáo lịch sử có thể còn tên cũ; bảng đổi tên cục bộ nằm ở `outputs/maintenance/rename_project_models_20261214.json`.
- Chạy lệnh từ thư mục gốc của dự án. Xem [hướng dẫn đầy đủ](GUIDE.md).
- Chọn output riêng cho mỗi lần thí nghiệm: `outputs/experiments/<tên_lượt_chạy>`. Giữ báo cáo, cấu hình, nguồn pose và số liệu cùng lượt chạy.
- Báo cáo tổng hợp và tài liệu xuất đặt trong `outputs/reports/`; không đưa lên Git.
- `doctor` mặc định ghi `outputs/diagnostics/doctor.json`; `demo` và `benchmark` mặc định ghi dưới `outputs/experiments/`.
- Cache Matplotlib đặt ở `outputs/.cache/matplotlib/`. `__pycache__` do Python tự tạo. Có thể xóa các cache này khi không chạy chương trình.
- Cache matching `.npz` trong các thư mục `features/` và `pairs/` của pose refinement có thể tạo lại từ đầu vào gốc. Giữ các JSON pose/kết quả và ảnh minh họa thuật toán khi dọn cache.
- Không xóa dữ liệu, mô hình hoặc cả thư mục thí nghiệm chỉ vì cũ. Giữ kết quả trước/sau và phép đo độc lập để phục vụ đánh giá môn học.

Git chỉ chứa mã nguồn, cấu hình, kiểm thử và hướng dẫn. Mô hình trong dự án phải tự triển khai/tự huấn luyện; không thêm checkpoint bên ngoài.
