# Kiểm tra một vật thật với B-TOGE

Nguồn: [TU Wien B-TOGE, DOI 10.48436/3b85h-y6t96](https://researchdata.tuwien.at/records/3b85h-y6t96), CC BY 4.0. Tác giả thu ảnh bằng RealSense D435 gắn robot và quét vật sau khi phủ sơn mờ bằng Photoneo. Chỉ tải dữ liệu khi chủ dự án yêu cầu; không tải code/model/trọng số ngoài.

Cảnh `j_002` có đúng **một Canister** trong metadata gốc, 104 cặp RGB-D tương ứng 4 vòng × 26 góc. Đây là vật rỗng trong suốt, không phải lấy riêng một vật bằng cắt ảnh của cảnh nhiều vật. Các đồ trong phòng vẫn có thể xuất hiện ở nền. Nguồn còn có cảnh một lọ chứa hạt cà phê; không dùng cảnh đó để thay thế bài kiểm tra kính rỗng. Giữ mọi ảnh của cảnh đã chọn, không chọn góc sau khi xem điểm model.

## Đầu vào và quy ước

- `camera_d435.yaml`: K của ảnh RGB 1280×720; nguồn không ghi hệ số méo nên dùng mô hình pinhole đã cung cấp và báo giới hạn này.
- `groundtruth_handeye.txt`: TUM `id tx ty tz qx qy qz qw`, camera → world. Đảo ma trận để có `T_camera_from_world`. Không nội suy pose hoặc đặt camera lên quỹ đạo giả. Tên PNG có thể có 5/6 chữ số; ghép theo ID số nguyên.
- Depth giữ nguyên PNG uint16, đơn vị mm theo quy ước [3D-DAT](https://github.com/markus-suchi/3D-DAT), chuyển sang mét chỉ khi tính toán. Kiểm tra mặt bàn từ depth đo và camera thật qua nhiều góc, không dùng GT mask để fit bàn. Pose robot vẫn mang nguồn `calibrated` của nhà phát hành, không phải xác nhận hiệu chuẩn do dự án tự đo.
- Gốc scan là gốc pose vật do nguồn cung cấp chiếu lên mặt bàn đã đo; vì vậy có hỗ trợ định vị đối tượng. Trục z vuông góc bàn; `X_camera = T_camera_from_world @ X_world`, đơn vị mét. ROI vật lý 6 cm bán kính/20 cm cao chọn trước inference; không lấy bounds từ mesh chuẩn. Cấu hình khác phải lưu ở lượt riêng.
- `object_library.yaml` ghi đường dẫn mesh tham chiếu và scale sang mét (`Canister`: 0,001). Mesh chuẩn chỉ dùng chấm sau inference, không làm khởi tạo SDF, không ICP hoặc scale kết quả theo chuẩn.
- Nguồn không có nhãn silhouette tay độc lập trong gói đã tải. `labels/` là **mask chiếu từ mesh quét và pose nguồn**, mang `dataset_ground_truth`, không phải nhãn người dùng xác nhận. IoU với mask này phụ thuộc độ chính xác đăng ký nguồn. Việc mesh chiếu khớp chính mask đã tạo từ nó chỉ là self-consistency; không gọi IoU đó là kiểm chứng hiệu chuẩn độc lập.
- Ảnh nền nguồn có fiducial in sẵn. Dự án không nhận diện marker hoặc dùng marker để tính pose; chỉ đọc camera robot đã cung cấp.

## Tải và nhập

```bash
.venv/bin/python scripts/prepare_btoge_single.py --download \
  --source data/public/btoge_single_new_run \
  --session outputs/experiments/btoge_single_new_run/session
```

Bỏ `--download` để nhập dữ liệu đã tải. Downloader đọc byte range có ngân sách, chỉ lấy một cảnh/mesh cần thiết, kiểm CRC/SHA-256 và giữ nguồn/giấy phép. Archive đầy đủ khoảng 4,4 GB không được tải toàn bộ. Không ghi đè nguồn khác nội dung hoặc session đã có.

Trước suy luận phải cố định checkpoint, ngưỡng 0,5, ROI, số bước SDF, danh sách ảnh và phạm vi test. Không dùng nhãn cảnh này để huấn luyện/chọn checkpoint rồi gọi là test độc lập.

## Chạy model của dự án

```bash
# Lưu mask, auxiliary maps và fingerprint đầu vào.
.venv/bin/python scripts/run_public_benchmark.py \
  outputs/experiments/btoge_single_new_run/session \
  --mask-model path/to/transparent3d_own_frozen.pt \
  --device cpu --iterations 1200 --prepare-only \
  --out outputs/experiments/btoge_single_new_run/automatic

# Dùng nguyên mask/normal/confidence đã xác minh, tối ưu SDF từ đầu.
.venv/bin/python scripts/run_public_benchmark.py \
  outputs/experiments/btoge_single_new_run/session \
  --mask-model path/to/transparent3d_own_frozen.pt \
  --device cpu --iterations 1200 --fit-prepared \
  --out outputs/experiments/btoge_single_new_run/automatic
```

Có thể chọn `cuda` khi tiến trình có quyền GPU. CPU giữ cùng thuật toán/cấu hình nhưng chạy chậm hơn. `--prepare-only` chưa có mesh. `--fit-prepared` chỉ hợp lệ khi model/config/RGB/depth/ROI/frames/mask/aux khớp fingerprint. Output có `evaluation.json` hoàn tất không ghi đè.

`--fit-prepared` cho phép đổi tham số tính toán SDF (số bước/lưới/kích thước render), ghi lại cả cấu hình chuẩn bị cũ và cấu hình tái tạo mới. `holdout_stride` vẫn phải khớp vì nó quyết định các RGB-D donor dùng tính đặc trưng. Không cho đổi config phân đoạn/ROI/pose/QC hoặc dữ liệu dưới danh nghĩa tái dùng cache.

Khi chỉ có CPU, `--config configs/btoge_cpu_preview.yaml --iterations 300` dùng lưới 24→32 và ảnh render 96→128 để tạo bản xem thử nhanh hơn. Phải ghi đây là cấu hình preview, không thay thế số liệu của mặc định lưới 48→64/1200 bước. Giữ toàn bộ 104 view và holdout ban đầu, không lấy ít ảnh đẹp để tăng điểm. Lưu output riêng cho mỗi cấu hình.

Bỏ `--mask-model` và chọn output khác để đối chiếu bộ phân đoạn RGB-D hình học của dự án. `--gt-masks` là nhánh chẩn đoán SDF riêng dùng mask tham chiếu tường minh; phải ghi rõ dùng nhãn chuẩn, không trình bày như kết quả tự động. Không dùng nhánh này để thay điểm của MaskNet kém.

## Xem trong Studio và đọc kết quả

Mở thư mục `session` đã nhập, không mở dữ liệu ZIP thô. Tab 2 xem dự đoán của model đã cố định; nhãn tham chiếu không được tự thành nhãn người dùng. `segmentation_metrics.json` chấm mọi view. `reconstruction/report.json` báo độ phủ, góc giữ riêng và chất lượng với mask tối ưu; `evaluation.json` mới có khoảng cách bề mặt với mesh quét tham chiếu. Cần đọc rõ IoU mask, sai số mm và giới hạn đăng ký nguồn riêng nhau.

Kết quả benchmark giữ trong output riêng. Nếu sao chép mesh tự động mới vào `session/reconstruction/` để xem tab 3, ghi nguồn/hash tại `reconstruction_provenance.json`; không chép mesh chuẩn thành kết quả dự án. Phiên này chưa chứng nhận mọi bề mặt khuất, lòng hoặc độ dày thành kính dù nhiều góc hoặc silhouette cao.

Nếu cần học từ nhãn của chính cảnh, dùng [quy trình thích nghi theo phiên](PUBLIC_SCENE_ADAPTATION.md). Từ đó đây là dữ liệu phát triển, không được tiếp tục gọi là test vật mới độc lập.
