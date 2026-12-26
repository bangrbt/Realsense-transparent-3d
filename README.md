# Transparent3D — Xử lý ảnh và Thị giác robot

Đồ án tái tạo hình dạng 3D của vật trong suốt từ ảnh RGB đa góc, nội tại camera, pose và các mẫu depth được kiểm tra. Vật đặt cố định trên bàn; hiện dùng RealSense D455 cầm tay quanh vật, chuẩn bị thay nguồn pose bằng UR3 sau hiệu chuẩn tay–mắt.

Mã xử lý ảnh, Transparent3DMaskNet, Transparent3DSDF, Marching Tetrahedra và renderer được triển khai trong dự án. Hướng mới **GeoTrans-SAM2** bổ sung SAM 2.1 cục bộ, phản hồi hình học LOVO, khởi tạo SDF mềm, runner huấn luyện BR-TEM/ABR và thí nghiệm cổng bộ nhớ SAM2 video. Giữ MaskNet tự viết làm nhánh đối chiếu; adapter chỉ bật tường minh sau validation. Có thể chọn pose nền RGB-D hoặc bảng ArUco. Xem [đánh giá, cách chạy và giới hạn hiện tại](docs/GEOTRANS_SAM2.md).

## Bắt đầu nhanh

```bash
git clone --branch work/bangrbt https://github.com/bangrbt/Realsense-transparent-3d.git
cd Realsense-transparent-3d
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python project.py doctor --device cuda --camera
.venv/bin/python project.py studio --device cuda
```

Chọn `--device cpu` nếu cần chạy trên CPU. Các lệnh thực hiện từ thư mục gốc dự án. Cài thư viện không tải checkpoint. Hướng dẫn clone dùng nhánh tích hợp hiện hành; thành viên sửa mã trên nhánh cá nhân.

Để cài nhánh pretrained, chạy `pip install -r requirements-foundation.txt` trong `.venv`, rồi `.venv/bin/python scripts/setup_foundation_segmentation.py`. Sau setup, Studio tự chọn `configs/geotrans.yaml`; dùng `--config configs/foundation.yaml` cho SAM2 từng ảnh hoặc `--config configs/default.yaml` cho pipeline cũ. Chọn checkpoint MaskNet tường minh vẫn ưu tiên mạng tự viết. Xem [cài CUDA và nguồn trọng số](docs/foundation_segmentation.md).

## Quy trình sử dụng

1. Chuẩn bị bàn đục phẳng, nền tĩnh có họa tiết; chọn vùng đặt vật khi bàn còn trống để khởi tạo hệ tọa độ.
2. Đặt vật cố định, di chuyển D455 quanh vật và thu ảnh ở nhiều độ cao. Space lưu góc đầu/bật tự chọn góc, A bật hoặc tạm dừng tự quét.
3. Chạy phân đoạn theo cấu hình đã chọn; tùy chọn sửa và xác nhận nhãn hoặc huấn luyện Transparent3DMaskNet từ nhãn đã kiểm tra.
4. Tối ưu Transparent3DSDF và xem mesh trong Studio. Kết quả gắn với phiên nằm ở `<phiên>/reconstruction/`.
5. Kiểm tra góc giữ lại, độ phủ camera và so sánh với mẫu đo độc lập trước khi kết luận độ chính xác.

Studio giữ nguyên ba tab: **thu ảnh đa góc → phân đoạn và gán nhãn → mô hình 3D**. Xem [quy trình D455](docs/GUIDE.md#quét-với-d455-hiện-có) và [hướng dẫn thu đủ góc](docs/GUIDE.md#thu-dữ-liệu-d455-để-cải-thiện-hình-dạng).

## Tài liệu

| Nội dung | Hướng dẫn |
|---|---|
| Chuyển sang GeoTrans-SAM2, đánh giá bản thảo, thuật toán, ablation và phần chưa hoàn tất | [GeoTrans-SAM2](docs/GEOTRANS_SAM2.md) |
| Cách khớp Transparent3DSDF với mask, kiểm tra lưới và số đo trước/sau | [Khớp bằng tia](docs/RAY_FIT.md) |
| Cấu trúc thư mục, vị trí kết quả và bảo trì | [WORKSPACE](docs/WORKSPACE.md) |
| Tái tạo auto, pilot D455 và handoff dữ liệu đa vật | [Runbook hiện hành](docs/engineering_runbook.md) |
| Pipeline xử lý ảnh và hình học camera | [RGB-D và hình học](docs/GUIDE.md#rgb-rgb-d-và-độ-chính-xác-hình-học) |
| Luồng không nhãn tay, MaskNet đa nhiệm, BA, Auto-QC và GT | [D455 zero-label](docs/ZERO_LABEL.md) |
| Test ảnh thật một chai/một cốc với mask chuẩn | [Kiểm tra một vật](docs/SINGLE_OBJECT_TEST.md) |
| Test dữ liệu công khai đa góc, mask và tái tạo | [Kiểm tra đa góc](docs/PUBLIC_MULTIVIEW_TEST.md) |
| Cải thiện MaskNet, tiền xử lý và đánh giá trước/sau | [Huấn luyện lại MaskNet](docs/MASKNET_REFINEMENT.md) |
| Phân biệt kính/đồ đục, chia vật độc lập và chạy lại trong Studio | [MaskNet vật liệu](docs/MATERIAL_PIPELINE.md) |
| Phân đoạn tự động, không cần nhãn tay | [Phân đoạn RGB-D](docs/GUIDE.md#tự-chọn-vật-và-đặt-viền-bằng-rgb-d) |
| Mạng tự viết và huấn luyện từ đầu | [Mô hình riêng](docs/GUIDE.md#mô-hình-riêng-và-dữ-liệu-huấn-luyện) |
| Tái tạo, xuất mesh và đánh giá | [Tái tạo và kiểm chứng](docs/GUIDE.md#tái-tạo-và-kiểm-chứng) |
| Thí nghiệm dữ liệu công khai trước đây | [Lịch sử kiểm chứng](docs/GUIDE.md#dữ-liệu-kính-công-khai-và-kiểm-chứng-vật-mới) |
| Pose UR3, hiệu chuẩn tay–mắt | [Chuẩn bị UR3](docs/GUIDE.md#chuẩn-bị-gắn-ur3) |
| Quy ước phát triển và làm việc nhóm | [AGENTS](AGENTS.md), [đóng góp](.github/CONTRIBUTING.md) |

## Cấu trúc chính

```text
project.py        Điểm chạy Studio và CLI
transparent3d/    Mã xử lý ảnh, hình học, mô hình và giao diện
configs/          Cấu hình
tests/            Kiểm thử
scripts/          Công cụ hỗ trợ và benchmark
docs/             Hướng dẫn chi tiết
data/             Dữ liệu quét và dữ liệu công khai, chỉ lưu cục bộ
models/           Checkpoint tự huấn luyện, chỉ lưu cục bộ
outputs/          Thí nghiệm, chẩn đoán, báo cáo và cache, chỉ lưu cục bộ
```

## Kiểm thử

```bash
QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -m unittest discover -s tests -v
```

Bộ kiểm thử gồm tracking, hình học camera, phân đoạn, gradient renderer, tái tạo, bảo toàn dữ liệu và Studio. Bài kiểm tra CUDA tự bỏ qua khi tiến trình không truy cập GPU; dùng `doctor --device cuda` để kiểm tra GPU riêng.

## Phạm vi hiện tại

Đã có pipeline phần mềm từ thu ảnh đến mô hình 3D và các lượt kiểm chứng tổng hợp/công khai. Pose D455 cầm tay vẫn là ước lượng; tích hợp UR3 chưa được xác nhận trên robot thật. Silhouette không quan sát đầy đủ lòng sâu, hốc khuất hoặc độ dày thành kính. IoU cao và mesh kín không chứng minh sai số mm; cần mẫu chuẩn độc lập. Điều kiện, số liệu và giới hạn từng phép thử được giữ trong hướng dẫn chi tiết và output cục bộ.

Dữ liệu TransCG/ClearGrasp của các lượt cũ đã được xóa theo yêu cầu. Lượt tải mới chỉ thực hiện khi chủ dự án yêu cầu rõ ràng, đặt ở thư mục mới và ghi nguồn; không tự khôi phục dữ liệu đã xóa. Dữ liệu D455 tự thu, nhãn xác nhận và dữ liệu tự sinh được bảo toàn.

Git chỉ chứa mã nguồn, cấu hình, kiểm thử và hướng dẫn. Không đưa dữ liệu, báo cáo, checkpoint, môi trường hoặc output lên Git; không đẩy trực tiếp lên `main`.

Pilot D455 glass01: [quy trình thu nền/vật, QC và R0–R3](docs/glass01_pilot.md).

Tab 1: [Live RGB-D, cloud môi trường, coverage và Replay Scan](docs/live_scan_tab1.md).
