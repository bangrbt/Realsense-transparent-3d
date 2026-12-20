# Kiểm tra model trên một vật trong ảnh thật

Hai công cụ dưới đây chỉ tải **dữ liệu**, không tải code/model/trọng số ngoài. Chỉ tải khi có `--download`; bỏ cờ này để đánh giá dữ liệu đã lưu. Checkpoint mặc định là `models/transparent3d_mask_multitask.pt` do dự án tự huấn luyện. Không huấn luyện lại hay đổi ngưỡng trong quá trình test.

Sau khi xem các mẫu này, coi chúng là regression phát triển, không phải test mới độc lập. Cách cải thiện mạng bằng dữ liệu D455 sẵn có và dữ liệu tự sinh nằm ở [huấn luyện lại MaskNet](MASKNET_REFINEMENT.md). Khi đối chiếu checkpoint, truyền `--checkpoint` và `--out` riêng cho mỗi bản để giữ kết quả trước/sau.

Muốn thử cả tái tạo 3D, xem [dữ liệu công khai đa góc](PUBLIC_MULTIVIEW_TEST.md); các mẫu một ảnh dưới đây không đủ đầu vào cho việc đó.

Đã bổ sung quy trình [B-TOGE một vật, 104 RGB-D và pose robot](BTOGE_SINGLE_OBJECT.md) cho phép thử đa góc thật với mẫu quét tham chiếu. Không dùng GT mask làm dự đoán tự động.

## Một chai: mẫu chính thức KeyPose

Nguồn: [KeyPose, CVPR 2020](https://sites.google.com/view/keypose/home), tác giả Xingyu Liu, Rico Jonschkowski, Anelia Angelova và Kurt Konolige. Dữ liệu theo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Script ghim revision Git, lưu URL và SHA-256 từng file.

```bash
.venv/bin/python scripts/test_keypose_bottle.py --download
# Chạy lại, không truy cập mạng:
.venv/bin/python scripts/test_keypose_bottle.py
```

Mẫu gồm 3 ảnh của `bottle_0/texture_5_pose_0`, mask/biên và metadata do tác giả công bố. Archive đầy đủ bị HTTP 403 tại lần kiểm tra này; không tải toàn bộ archive. Phần mẫu GitHub không kèm raw depth nên kênh homography/depth được đặt 0 theo chế độ channel-dropout; không dựng depth từ mask GT.

Báo riêng hai phép thử: toàn ảnh không trợ giúp vị trí và vùng tìm kiếm rộng lấy từ keypoint metadata. Phép thứ hai **có vị trí đối tượng từ nguồn chuẩn**, không chứng minh tự phát hiện vật. Mask GT chỉ được đọc sau inference để chấm IoU/Dice/precision/recall. Ảnh gốc có fiducial của nhà phát hành; chương trình không nhận diện marker hoặc dùng pose từ marker. Không khẳng định thành phần vật liệu của chai là thủy tinh nếu nguồn không xác nhận.

Dữ liệu ở `data/public/keypose_bottle0_sample_20261219/`; kết quả ở `outputs/experiments/keypose_bottle0_20261219/`. Xem `metadata_loose_roi_comparison.jpg`, `full_frame_comparison.jpg` và `report.json`.

## Một cốc: RGB-D và mask chuẩn ClearGrasp

Nguồn: [ClearGrasp](https://sites.google.com/view/cleargrasp/data), mẫu thật RealSense D435 `000000130`. Giữ nguyên RGB, raw depth EXR, mask và nội tại của nguồn. Giấy phép code trong repository không tự xác định giấy phép riêng của mọi bộ dữ liệu; giữ thông tin và điều kiện từ bản phát hành gốc.

```bash
.venv/bin/python scripts/test_cleargrasp_cup.py --download
# Chạy lại không tải:
.venv/bin/python scripts/test_cleargrasp_cup.py
```

Ảnh nguồn có nhiều vật. Để chỉ kiểm tra **một cốc hoàn chỉnh**, vùng `[980,400,1270,610]` được chọn bằng quan sát RGB trước khi đọc GT. Đây là phân đoạn trong ROI được cung cấp, không là bài tự định vị vật toàn ảnh. Mask nguồn gộp mọi vật trong suốt; khi chấm điểm mới chọn thành phần GT tại tâm ROI để lấy đúng cốc. Không lọc/xóa thành phần của mask dự đoán để làm đẹp điểm. Báo cáo ghi cả pixel GT của vật lân cận lọt vào mép ROI.

Chạy hai cấu hình với cùng checkpoint/ngưỡng: RGB-only và RGB-D có depth-hole/signed-plane-difference. Mặt bàn được fit từ raw depth ở vùng nền đục `[700,430,980,690]` đã chọn từ RGB, tách khỏi ROI vật; không dùng mask hay depth opaque GT để fit bàn. Nội tại camera theo file nguồn, đơn vị depth theo mét. Vì chỉ có một ảnh nên không có homography đa góc; không tạo quỹ đạo camera giả hay đánh giá độ chính xác 3D.

Dữ liệu ở `data/public/cleargrasp_single_cup_20261219/`; đầu vào crop, raw depth, mask chuẩn và kết quả ở `outputs/experiments/cleargrasp_single_cup_20261219/`. Mở `comparison.jpg` để đối chiếu RGB / GT / lỗi dự đoán. Màu xanh lá: đúng vật; đỏ: nền bị nhận nhầm; cyan: phần vật bị bỏ sót.

Các bản tải này theo yêu cầu mới ngày 19/12/2026, tách khỏi dữ liệu công khai đã xóa trước đó. Chỉ dùng để đánh giá; không đưa nhãn nguồn vào huấn luyện hoặc đổi checkpoint đang dùng. Ảnh, checkpoint và kết quả không đưa lên Git. Số liệu thực nghiệm nằm trong `outputs/reports/`, không dùng IoU mask để suy ra sai số bề mặt theo mm.
