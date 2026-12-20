# Phân đoạn vật trong suốt trong cảnh có đồ đục

Mask cũ nhận nhầm phần lớn đồ đạc và mặt bàn làm vật. SDF khớp mask sai vẫn có thể đạt IoU cao với chính mask đó. Chương trình cần chấm riêng phân đoạn, độ phủ camera và hình học có tham chiếu. Không diễn giải IoU thành độ chính xác mm.

## Đầu vào và xử lý

`Transparent3DMaskNet` vẫn là encoder/decoder đa nhiệm tự viết, không có backbone hoặc trọng số bên ngoài. Checkpoint định dạng `transparent3d-mask-multitask-v2` giữ nguyên cấu trúc trọng số. Metadata `geometric_schema: rgbd_reprojection_v1` chọn đặc trưng mới; checkpoint cũ tiếp tục dùng schema homography mặt bàn.

RGB/gradient được chuẩn hóa sau crop/resize bằng `canonical_model_pixels_v2`. Các kênh bổ sung là sai khác ảnh đa góc, lỗ depth và chênh depth với bàn khi có bàn đã đo. Điểm có depth đo được được unproject bằng K, đổi từ camera i sang camera j qua `T_j_from_world @ inv(T_i_from_world)`, rồi chiếu sang ảnh donor. Kiểm tra che khuất bằng depth donor và so sánh NCC cục bộ. Cách này giải thích được parallax của đồ đục đứng cao, thay vì coi mọi sai khác với homography bàn là kính. Thiếu depth hoặc pose thì đặc trưng tương ứng không biết; không tạo pose giả hoặc coi toàn ảnh là lỗ depth. Residual không phải nhãn kính. Depth trong kính không tự trở thành bề mặt 3D.

Pose có dạng `X_camera = T_camera_from_world @ X_world`, đơn vị mét. D455 dùng ước lượng nền RGB-D; TransCG dùng đồng thuận các pose vật cố định do nguồn công bố. Không phát hiện ArUco. Cảnh không đủ bàn/pose vẫn dùng được để huấn luyện phân đoạn RGB, nhưng không được tự nhận là phiên tái tạo đã hiệu chuẩn. Khi dùng bản sao frames đã hiệu chỉnh, báo cáo ràng buộc bàn chỉ được nạp lại nếu file frames khớp chính xác bản đã hiệu chỉnh.

Mạng học nhãn công khai chỉ ở split train đã khai báo, nhãn D455 xác nhận và dữ liệu thủ tục của dự án. Crop vật và crop âm khó dùng GT chỉ trong augmentation train. Validation/test dùng toàn ảnh nguồn hoặc ROI capture độc lập với mask; không chọn thành phần theo GT. Loss bổ sung phạt pixel nền dương giả khó nhất. Cùng model chạy cả RGB-D và RGB-only; lấy trung bình xác suất trước ngưỡng cố định 0,5. Không điều chỉnh ngưỡng theo test.

## Huấn luyện và chấm điểm

Chỉ tải dữ liệu khi được chủ dự án yêu cầu; xem [quy ước nguồn công khai](PUBLIC_MULTIVIEW_TEST.md). Mỗi nguồn bên dưới là thư mục tải thô có `transcg/sceneN`, metadata và camera intrinsics. Danh sách train/validation/test phải khác scene và khác object ID. Tập test chỉ đọc metadata khi huấn luyện, chưa mở ảnh/nhãn để chọn model.

```bash
.venv/bin/python scripts/train_material_masknet.py \
  --train path/to/train_scene1 path/to/train_scene3 path/to/train_scene4 \
  --validation path/to/validation_scene2 --test path/to/test_scene5 \
  --d455 path/to/confirmed_D455 --pose-file path/to/refined_frames.json \
  --initial path/to/transparent3d_own_checkpoint.pt \
  --geometry path/to/own_synthetic_geometry \
  --out outputs/experiments/material_run/transparent3d_mask_material.pt \
  --steps 2600 --size 192 --device cuda

# Sau khi chọn và cố định checkpoint bằng validation:
.venv/bin/python scripts/evaluate_material_masknet.py \
  --checkpoint outputs/experiments/material_run/transparent3d_mask_material.pt \
  --source path/to/test_scene5 --role test \
  --baseline path/to/transparent3d_own_baseline.pt \
  --out outputs/experiments/material_run/independent_test --device cuda
```

Trainer ghi `.data.json` (hash nguồn, split, khởi tạo), `.progress.json` và `.json` cùng checkpoint. Có thể tinh chỉnh bằng dữ liệu train với `--public-per-batch 6 --learning-rate .0001 --full-scene-probability .5 --size 256`. Chỉ validation tham gia chọn checkpoint. Khi thay checkpoint phải ghi chuỗi nguồn gốc; checkpoint từ các mô hình tự huấn luyện trước không phải trọng số bên ngoài.

Evaluator giữ mọi ảnh của nguồn, ngưỡng 0,5, chấm ở cạnh dài tối đa 640 pixel, ghi overlay GT xanh lá/dự đoán tím và IoU từng góc. Baseline RGB-only được ghi riêng vì schema hình học cũ khác schema mới. Việc dùng RGB/depth donor ở các góc trong cùng scene là suy luận đa góc; nhãn donor không là đầu vào. Tập vật khác nhau chỉ chứng minh kết quả trên các vật đã chấm, chưa đại diện mọi kính.

Studio tự chọn model toàn cục khi SHA/report khớp, public validation đạt 0,8, object ID ba split không giao nhau và test không dùng chọn model. Model cùng chai đạt cao chưa đủ. Người dùng vẫn chọn checkpoint riêng bằng nút hiện có hoặc dùng model riêng của phiên. Không thay bố cục ba tab.

## Tái tạo và sử dụng giao diện

Mở thư mục **session** có `frames.json`, `color/`, `intrinsics.json`, `workspace.json`; thư mục tải thô chưa dùng trực tiếp được. Chọn checkpoint dự án ở tab 1 hoặc để trống khi đã đăng ký model đủ điều kiện. Với D455 cầm tay chọn đúng chế độ D455; với dữ liệu công khai giữ pose calibrated do bộ nhập ghi.

Ở tab 2 chạy phân đoạn toàn bộ phiên và kiểm tra overlay nhiều góc. Dự đoán ở `predictions/`, không được đổi thành nhãn người dùng đã xác nhận. Nhãn xác nhận có sẵn vẫn được ưu tiên. Nếu muốn đo pipeline tự động, tạo bản sao không chứa nhãn chuẩn; giữ nhãn nguồn ngoài session để chỉ chấm sau inference.

Sau đó bấm **Tái tạo từ các view đã chụp**. Tab 3 đọc mesh ở `session/reconstruction/mesh.ply`, kèm PLY/OBJ, reprojections và report. Cấu hình mặc định chặn cung phương vị thiếu trên 120° (dung sai số 2°) trước tối ưu. Đây là ngưỡng tối thiểu chống thiếu hẳn một phía, không phải xác nhận đủ mọi bề mặt; nên thu nhiều độ cao và gap ≤45°. Lệnh benchmark chỉ được vượt chặn khi bật `--allow-incomplete-coverage` tường minh; report vẫn giữ cảnh báo thiếu góc.

Để chạy đúng các hàm của Studio trên một phiên sao chép không nhãn:

```bash
.venv/bin/python scripts/run_material_scan.py path/to/derived_session \
  --checkpoint path/to/transparent3d_mask_material.pt \
  --reference-labels path/to/original_confirmed_scene --device cuda
```

Với tiến trình CLI có giới hạn thời gian, có thể tách hai lượt: thêm `--prepare-only` để lưu mask/aux và fingerprint; sau đó chạy cùng lệnh với `--fit-prepared` thay cho cờ đó. Lượt hai xác minh model, cấu hình và checksum RGB/depth/ROI/pose/prediction trước khi tối ưu. Giữ nguyên nguồn dự đoán tự động, normal/boundary/confidence và phép rectify; không đổi mask thành nhãn xác nhận. Nếu đầu vào đổi, chương trình yêu cầu chuẩn bị lại. Không dùng kết quả tối ưu dở thay mesh hoàn tất.

Script chỉ đọc nhãn sau dự đoán để chấm; nhãn không truyền vào SDF. Báo cáo riêng IoU mask và IoU mesh chiếu lại với nhãn người dùng. Không có scan chuẩn độc lập thì không báo sai số bề mặt mm của D455. Không ghi đè mesh có sẵn; dùng phiên dẫn xuất mới cho lượt sau.

Dữ liệu NeTO/DRT `dog` đã kiểm tra có `image/` trùng mask nhị phân. Không dùng nó làm RGB để tuyên bố phân đoạn tự động. Nguồn như vậy chỉ hợp lệ cho phép thử hình học ghi rõ dùng GT mask; `rgb_available: false` trong intrinsics chặn luồng phân đoạn tự động.
