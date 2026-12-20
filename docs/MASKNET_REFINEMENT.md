# Cải thiện Transparent3DMaskNet bằng dữ liệu của dự án

Mạng tự viết, không tải trọng số, backbone hoặc dữ liệu mới. Giữ nguyên ba tab Studio. Lệnh dưới đây dùng nhãn D455 **đã được xác nhận từ trước** cùng dữ liệu tự sinh; suy luận không cần nhãn của ảnh mới. Đây là huấn luyện có giám sát từ nhãn sẵn có, không phải một thí nghiệm huấn luyện hoàn toàn không nhãn tay.

Quy trình bổ sung dữ liệu công khai theo yêu cầu mới, chia scene/object độc lập và xử lý đồ đục nằm ở [MaskNet vật liệu](MATERIAL_PIPELINE.md). Các giới hạn về dữ liệu huấn luyện trong tài liệu này mô tả riêng recipe D455 + dữ liệu tự sinh bên dưới.

## Nguyên nhân và cách sửa

Bản thử ban đầu chỉ có 32 ảnh train từ 4 cảnh tổng hợp ở kích thước 64 px. Validation tổng hợp cao không đại diện cho ảnh thật. Khi suy luận ảnh HD, chuẩn hóa cục bộ/Sobel trước resize còn tạo băng tần khác lúc huấn luyện. Depth hole dễ trở thành tín hiệu tắt: mạng chỉ chọn pixel thiếu depth, bỏ vùng kính vẫn có depth trả về.

Phiên bản context nhận 7 kênh như bản đa nhiệm trước: RGB chuẩn hóa, gradient, residual homography có confidence, tỷ lệ thiếu depth và signed plane difference. Ba convolution giãn cách 2/4/8 ở tầng coarse mở rộng vùng ngữ cảnh. Residual context có hệ số học được, khởi tạo bằng 0 để tiếp nhận trọng số cũ của dự án.

Schema `canonical_model_pixels_v2` crop/resize RGB **trước** chuẩn hóa cục bộ và Sobel. Depth difference giữ đơn vị mét tới sau resize rồi chia 0,3 và chặn [-1,1]. Residual và depth-hole được resize bằng trung bình diện tích. Train và inference dùng chung `mask_features.py`. Model cũ thiếu trường preprocessing giữ chính xác `native_features_v1`; checkpoint 5 kênh không đổi. Format context là `transparent3d-mask-multitask-v2`.

Huấn luyện dùng 30 góc D455 train, 10 validation, 10 test theo các khối thứ tự thu rời nhau. Đây là **cùng một chai và cùng phòng**, không phải test vật/cảnh độc lập. Validation/test dùng ROI capture, không lấy bounding box từ mask GT. Crop theo GT chỉ dùng cho augmentation train. RGB/provenance của nguồn được ghi SHA-256 trước huấn luyện. Không thay ảnh/depth/pose/nhãn gốc.

Mỗi batch 8 gồm 2 ảnh D455, 5 ảnh appearance procedural và 1 ảnh hình học tổng hợp của dự án khi có dataset geometry. Appearance procedural mô phỏng khúc xạ gần đúng, viền/glare, cốc/chai/lọ/tay cầm, nền và góc quay ngẫu nhiên, có ảnh âm. Đây không phải mô phỏng quang học chuẩn. Không tạo normal GT giả cho ảnh 2D hoặc D455. Normal chỉ được giám sát ở sample hình học có normal camera thật từ generator.

Loss giữ mask BCE cân bằng + Dice, boundary và masked cosine normal. Dropout các kênh hình học cùng một forward RGB-only bổ sung giúp mạng dùng được viền và vùng bên trong. Chọn checkpoint bằng trung bình IoU validation RGB-D và RGB-only, ngưỡng mask cố định 0,5. Không đưa nhãn công khai hoặc nhãn test D455 vào cập nhật gradient/chọn checkpoint.

## Kiểm chứng qua toàn bộ luồng Studio

Hiệu chỉnh pose thay đổi vị trí thể tích chiếu lên ảnh. Dùng ROI chiếu mới làm ranh giới cắt cứng có thể làm mất thân vật khi pose/tâm bàn còn sai số. `mask_regions.corrected_search_roi` hợp ROI capture với thể tích chiếu mới, thêm đệm ảnh 4% (ít nhất 4 px). Đây chỉ là vùng tìm mask 2D; không thay kích thước vật lý của workspace, pose hay nguồn dữ liệu. ROI người dùng khoanh tường minh vẫn được áp dụng sau bước này. Annotation và nạp scene để tái tạo dùng cùng hàm.

Lượt tinh chỉnh cho Studio có thể bật `--pose-file <refined_frames.json> --native-features --real-per-batch 4 --fusion mean_rgb_rgbd`, ví dụ dùng 1600 bước, ảnh 192 px. Khi bật native features, kênh homography/depth được tính ở ảnh gốc và pose hiệu chỉnh giống pipeline trước khi thu nhỏ. RGB các góc khác trong cùng capture được dùng làm donor, kể cả góc giữ lại; đây là đánh giá **transductive cùng cảnh**, không phải test cảnh mới độc lập. Nhãn donor/validation/test không tham gia gradient.

Fusion lấy trung bình **xác suất** của nhánh đầy đủ và cùng model khi bỏ các kênh hình học, rồi mới threshold 0,5. Chế độ được ghi trong checkpoint và dùng chung khi validation/suy luận; không chỉnh ngưỡng theo GT. Bản cũ không có metadata fusion vẫn chạy một nhánh. Fusion tốn thêm một forward; checkpoint và SHA đổi sẽ làm cache cũ hết hạn, cùng phiên bản cache mới cho ROI.

Để xác nhận đúng đường chạy giao diện, dùng `scripts/verify_studio_masks.py --rerun`: công cụ chạy chính `SegmentationThread` gồm hiệu chỉnh pose và phân đoạn toàn bộ. Truyền `--scene` là bản sao không nhãn, `--checkpoint`, `--reference-scene` có nhãn chuẩn cục bộ chỉ để chấm sau inference, `--before-predictions` chứa PNG dự đoán cũ, `--manifest` chia tập đã cố định và `--out` kết quả mới. Nhãn chuẩn không được truyền vào worker. Báo cáo ghi riêng train/validation/test và mọi góc, hình trước/sau dùng các chỉ số cố định. Không đánh dấu mask thành nhãn người dùng xác nhận.

Tab phân đoạn truyền cùng policy pose theo lựa chọn D455 cầm tay/UR3 như tab tái tạo. Khi có mesh lần trước, QC sau phân đoạn là kiểm tra để báo cáo (`qc_report_only=True`), không được biến một lượt đã lưu mask thành lỗi tối ưu. Cảnh báo QC được giữ trong thông báo hoàn tất; bộ nạp scene cho tối ưu 3D vẫn chặn khi QC không đủ độ phủ theo mặc định. Sau khi thay model/mask, nếu muốn tạo coarse mới, lưu nguyên thư mục kết quả và QC cũ vào output thí nghiệm riêng có ghi nguồn trước khi chạy lại; không xóa dữ liệu quét gốc hoặc tắt QC để bỏ qua kết quả xấu.

## Chạy lại

Thay các đường dẫn bằng nguồn cục bộ tương ứng; dùng output mới cho từng lượt. Dataset geometry là output của `generate-synthetic` trong [ZERO_LABEL](ZERO_LABEL.md), không phải model ngoài.

```bash
.venv/bin/python scripts/refine_masknet.py \
  --scene data/scans/scene_confirmed \
  --out outputs/experiments/masknet_run/transparent3d_mask_context.pt \
  --init-checkpoint path/to/transparent3d_own_baseline.pt \
  --geometry-dataset outputs/experiments/own_geometry/data \
  --steps 1200 --size 128 --batch-size 8 --device cuda --seed 73

.venv/bin/python scripts/evaluate_masknet_refinement.py \
  --scene data/scans/scene_confirmed \
  --manifest outputs/experiments/masknet_run/transparent3d_mask_context.data.json \
  --baseline path/to/transparent3d_own_baseline.pt \
  --candidate outputs/experiments/masknet_run/transparent3d_mask_context.pt \
  --out outputs/experiments/masknet_run/d455_native
```

`--init-checkpoint` và `--geometry-dataset` tùy chọn. Nếu bỏ geometry, không có giám sát normal. `.data.json` ghi danh sách train/validation/test và SHA nguồn; `.progress.json` ghi tiến trình; `.json` ghi điểm chọn và test. Script đánh giá đọc RGB/depth độ phân giải gốc, pose gốc, homography đa góc và ROI capture, gọi cùng `LearnedSegmenter` mà Studio sử dụng; ghi output riêng và kiểm tra hash ảnh/nhãn trước/sau.

Trainer `train-multitask` dùng dataset features cũ không được fine-tune checkpoint canonical: chương trình báo dùng `refine_masknet.py`, tránh đổi ngầm ý nghĩa đầu vào. Dataset/checkpoint/output chỉ lưu cục bộ, không đưa lên Git.

## Sử dụng trong Studio và đọc kết quả

Sau cập nhật mã hoặc thay format checkpoint, **đóng/mở lại Studio**. Để trống ô checkpoint để dùng model tự chọn ở `segmentation.automatic_checkpoint`, hoặc chọn checkpoint dự án bằng nút hiện có. Report cùng tên phải có SHA khớp, public validation đạt ngưỡng, object ID train/validation/test không giao nhau và test không tham gia chọn model. Điểm cùng chai ở recipe này chưa đủ để tự đăng ký model toàn cục. Tab 2 bấm phân đoạn lại ảnh hoặc toàn bộ phiên. Hash model đổi làm cache dự đoán cũ hết hạn; nhãn người dùng đã xác nhận vẫn được giữ và ưu tiên.

Việc chọn vật/ROI vẫn phụ thuộc khởi tạo bàn và thể tích capture. Mạng không bảo đảm phát hiện chai rất nhỏ trong toàn cảnh phòng. Các mẫu cốc ClearGrasp/chai KeyPose từng xem chỉ là regression phát triển: ROI cốc chọn từ RGB; ROI KeyPose dùng keypoint nhà phát hành nên có hỗ trợ định vị. Phải báo cả thất bại full-frame, không gọi các mẫu này là bộ test mới độc lập và không đồng nhất IoU mask với độ chính xác 3D/mm.

Số liệu từng lượt đặt tại `outputs/reports/`; kết quả ngày 19/12/2026 ở `masknet_real_upgrade_20261219.md`. Các ảnh D455 cùng cảnh hoặc vài ảnh công khai không chứng minh tổng quát sang mọi vật kính. Giữ checkpoint trước trong thư mục baseline của thí nghiệm để quay lại khi cần.
