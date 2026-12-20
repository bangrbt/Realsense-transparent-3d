# Kiểm tra dữ liệu công khai đa góc

Dùng dữ liệu có RGB, nội tại và pose chung đã được kiểm tra. Mẫu ClearGrasp một ảnh và mẫu KeyPose thiếu pose chung không thể thay cho một lượt quét đa góc. TransCG có RGB-D D435, pose vật, mask và CAD chuẩn; nguồn chính thức: <https://graspnet.net/transcg>. Giấy phép CC BY-NC-SA 4.0. CAD là **dữ liệu hình học tham chiếu**, không phải trọng số mạng; không tải DFNet hay checkpoint của nhà phát hành.

Chỉ chạy lệnh tải khi người dùng yêu cầu rõ ràng. Lượt tải mới phải ở thư mục mới, không khôi phục ngầm dữ liệu đã xóa. Downloader lấy thành viên ZIP bằng byte range có ngân sách, kiểm CRC và ghi SHA-256/URL trong `provenance.json`, không tải toàn bộ archive nhiều GB.

```bash
.venv/bin/python project.py fetch-data transcg --scenes 4 --views 30 \
  --out data/public/transcg_new_run
.venv/bin/python project.py import-data transcg data/public/transcg_new_run \
  --scene 4 --out outputs/experiments/transcg_new_run/session

# Giữ cố định model của dự án để kiểm tra tổng quát, không train trên cảnh này.
.venv/bin/python scripts/run_public_benchmark.py \
  outputs/experiments/transcg_new_run/session \
  --mask-model models/transparent3d_mask_multitask.pt \
  --device cuda --iterations 1200 \
  --out outputs/experiments/transcg_new_run/learned
```

`--prepare-only` chỉ phân đoạn/kiểm tra và chưa tạo mesh. Sau đó bỏ cờ này, giữ cùng config/output để chạy 3D. Output đã có `evaluation.json` không được ghi đè. Bỏ `--mask-model` để chạy phương pháp RGB-D hình học có sẵn, lưu ở output riêng. `--gt-masks` là một phép thử hình học có nhãn chuẩn tường minh, không được dùng để thay điểm của pipeline tự động; không kết hợp với `--mask-model`.

## Đầu vào và quy ước

- Pose vật từ nhà phát hành có dạng `T_camera_from_object`. Với một vật cố định, `T_camera_i_from_camera_0 = T_camera_i_from_object @ inv(T_camera_0_from_object)`. Bộ nhập yêu cầu nhiều vật xác nhận cùng chuyển động, lọc cặp không nhất quán; không đặt camera trên quỹ đạo tưởng tượng.
- World có bàn z=0, +z hướng khỏi bàn; `X_camera = T_camera_from_world @ X_world`, đơn vị mét. Plane được fit RANSAC/SVD từ **raw depth**, không dùng GT mask để chọn điểm. Gốc và thể tích từ tâm pose vật do nguồn cung cấp: đây là hiệu chuẩn/định vị có trợ giúp, không phải tracking cầm tay D455 của dự án.
- Mask GT không quyết định nhận/loại view hoặc nới ROI. Số pixel GT ngoài ROI chỉ được ghi như audit. RGB/depth/camera ghi riêng, nhãn nguồn vẫn mang `dataset_ground_truth`, không trở thành nhãn người dùng xác nhận.
- View được nguồn đánh dấu calibrated partial có thể chạm biên ảnh, cho cả mask tự động lẫn mask chuẩn. Pixel ngoài ảnh là chưa quan sát; quyền này không áp dụng ngầm cho scan D455 hay pose không rõ nguồn.
- CAD, GT depth và GT mask chỉ chấm điểm trong nhánh tự động. SHA checkpoint được kiểm trước/sau; bản test không đổi model. Transparent3DSDF vẫn được tối ưu riêng cho cảnh từ mask **dự đoán** và đầu vào cho phép; depth trong kính không là bề mặt GT.

## Đọc kết quả

`reference_audit.json` chấm độ khớp CAD/pose/mask của nguồn; không phải kết quả tái tạo. `segmentation_metrics.json` là IoU/precision/recall với GT. `reconstruction/report.json` ghi chất lượng và IoU với mask dùng tối ưu; khi mask sai, con số này có thể cao mà vật vẫn sai. `evaluation.json` mới chứa sai số bề mặt với CAD cùng hệ tọa độ/đơn vị; không tự ICP hoặc scale theo GT.

Renderer cắt các tam giác qua mặt phẳng gần camera Z=10,1 mm trước khi chiếu, thay vì chia cho Z âm hoặc bỏ toàn bộ tam giác. Giao điểm được dùng chung theo cạnh để giữ adjacency/đường bao; vị trí giao vẫn truyền gradient tới đỉnh và pose, còn việc chọn topology là rời rạc. Mesh hoàn toàn phía sau camera cho silhouette trống. Hàm chiếu đỉnh thô vẫn kiểm tra Z>10 mm. Đây là xử lý khả kiến theo camera, không sửa pose, không nắn GT, không làm mask dự đoán chính xác hơn. Mesh xuất vẫn ở world ban đầu; thông số clipping được ghi trong report.

TransCG có cảnh clutter gồm cả đồ đục và vật trong suốt, nhiều view bị cắt, độ phủ có thể thiếu cả một phía. Phải báo số góc tải/nhập/loại, cung phương vị thiếu, phạm vi vật có gá marker IR và độ khớp nguồn. Không nhận diện marker trong pipeline dự án. Sai số theo CAD có gá không phải sai số riêng bề mặt kính; số liệu một cảnh không đại diện toàn bộ benchmark. Official train được dùng như cảnh kiểm tra mới vẫn phải ghi đúng split, không đổi tên thành official test.

Để xem trong Studio, mở **thư mục session đã nhập** có `frames.json`, không mở thư mục ZIP tải thô. Mask tự động nằm trong `session/predictions/`. Nếu tạo bản sao kết quả tại `session/reconstruction/` để xem tab3, giữ kết quả benchmark gốc ở output riêng và ghi nguồn bản sao. Không thay GT thành dự đoán hoặc dùng mesh chuẩn làm mesh tái tạo khi trình bày.

Số liệu từng lượt nằm trong `outputs/reports/`, ví dụ `transcg_new_scene4_20261219.md`; dữ liệu/checkpoint/output không đưa lên Git.
