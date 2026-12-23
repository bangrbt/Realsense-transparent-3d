**Phân đoạn Grounding DINO + SAM 2.1 trong Transparent3D**

Chủ dự án cho phép dùng pretrained ngày 23/12/2026, giữ Transparent3DMaskNet và Transparent3DSDF để tiếp tục phát triển. Nhánh mới dùng Grounding DINO Tiny phát hiện box từng vật theo mô tả, SAM 2.1 Large suy luận mask, rồi thử crop từng vật để giữ chi tiết. Các bước chạy trên máy, không gửi ảnh phòng hay ảnh vật lên API.

**Cài và mở Studio**

Chạy tại gốc repository sau khi đã cài `requirements.txt`.

```bash
.venv/bin/python -m pip install -r requirements-foundation.txt
.venv/bin/python scripts/setup_foundation_segmentation.py
.venv/bin/python project.py studio --device cuda
```

Máy phát triển dùng PyTorch 2.14.1+cu130 và Torchvision 0.29.1+cu130. Nếu cần đúng wheel CUDA trên máy này, cài Torchvision bằng lệnh dưới, giữ PyTorch hiện hành.

```bash
.venv/bin/python -m pip install --no-deps torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130
```

Setup tải từ `IDEA-Research/grounding-dino-tiny` và `facebook/sam2.1-hiera-large`, khóa revision và băm từng tệp trong `outputs/.cache/foundation_models/manifest.json`. Tệp safetensors và cache không lên Git. Suy luận chỉ đọc file cục bộ, không tự tải model và không dùng remote code. Hai nguồn công bố Apache-2.0, các model card được giữ cùng asset.

Sau chuyển đổi GeoTrans-SAM2, khi manifest có sẵn, `project.py` tự dùng `configs/geotrans.yaml` cho lệnh mở Studio không chỉ định `--config`. Profile `foundation.yaml` bên dưới vẫn là baseline SAM2 từng ảnh. Các lệnh train/benchmark khác không bị tự đổi cấu hình. Xem [hướng GeoTrans và trạng thái từng mô-đun](GEOTRANS_SAM2.md). Muốn chỉ định tường minh hoặc trở lại nhánh dự án cũ:

```bash
.venv/bin/python project.py studio --device cuda --config configs/foundation.yaml
.venv/bin/python project.py studio --device cuda --config configs/default.yaml
```

Ba tab, thứ tự và bố cục giữ nguyên. Tab 2 dùng các nút “Phân đoạn ảnh này” và “Tự phân đoạn toàn bộ ảnh” hiện có. Chọn checkpoint Transparent3DMaskNet ở nút chọn checkpoint hiện có sẽ ưu tiên dùng mạng tự viết, kể cả khi mở cấu hình foundation. Tùy chọn mạng đã học của phiên vẫn được ưu tiên khi bật. Nút học từ nhãn đã sửa tiếp tục huấn luyện mạng tự viết.

**Đầu vào, hình học và mask**

- Nhánh 2D nhận RGB và ROI ở raster gốc. Không cần depth hoặc pose để suy luận mask. Studio vẫn đọc cấu trúc phiên RGB-D hiện hành; ảnh rời/TORM gốc dùng CLI bên dưới.
- Box từ detector ở tọa độ XYXY pixel. Box trùng giữa các từ khóa được NMS, box phủ gần hết ảnh bị loại theo `max_image_box_fraction`. Từ khóa mặc định là các loại vật cụ thể để giảm nhận nhầm mặt bàn thành kính.
- SAM trả logits, được nội suy về raster ảnh tương ứng trước khi ghép. Crop được đổi tọa độ và đặt lại đúng offset. Chỉ nhận crop khi còn khớp proposal ban đầu và không giảm quá mức score mô hình.
- Giữ lỗ và các phần rời mà mạng dự đoán. Không ép convex hull, không fill toàn box, không tự làm trơn viền hoặc biến ROI thành silhouette.
- Mask hợp lệ phải qua kiểm tra diện tích, predicted IoU, stability và mức nằm trong ROI. Nếu không có mask qua kiểm tra, báo lỗi để xem lại. Điểm cao vẫn có thể sai do miền dữ liệu.
- Ảnh overlay và Studio lấy viền trực tiếp từ raster mask lưu, tô trong mask với alpha nhẹ. Viền hiển thị khớp mask lưu, còn độ khớp vật thật phải được đo bằng nhãn độc lập.
- Danh tính instance hiện là theo từng ảnh. Chưa triển khai tracking ID bền vững đa góc hoặc mask amodal cho phần bị che.
- Metadata lưu model/revision, prompt, box, score, crop, thời gian, nguồn và trạng thái `human_reviewed=false`. Auxiliary lưu instance ID uint16, probability, boundary và confidence chưa hiệu chuẩn. Không xuất pháp tuyến giả cho SDF.

Phân đoạn 2D không chạy BA trước để tránh phụ thuộc vào camera chưa đạt. Bước tái tạo vẫn giữ các kiểm tra pose, nội tại, độ phủ và nguồn depth đang có. Mask tốt không thay cho hiệu chuẩn, và không xác định đầy đủ lòng cốc hoặc bề dày.

**Chạy trên ảnh rời hoặc TORM**

```bash
.venv/bin/python -m transparent3d.foundation_segmentation path/to/image.jpg \
  --device cuda --out outputs/experiments/my_mask_check
```

Thư mục kết quả phải mới. Tùy chọn `--roi X Y W H` giới hạn vùng vật theo pixel. Có thể đưa `--boxes boxes.json` chứa danh sách `[[x0,y0,x1,y1], ...]` để kiểm tra có box người dùng. Chế độ đó được ghi `explicit_user_boxes`, không gọi là tự động hoàn toàn.

Cấu hình chi tiết ở `configs/foundation.yaml`. `offload_between_stages` chuyển mô hình chưa dùng sang CPU để giảm VRAM trên RTX 3060 Laptop 6 GB. CPU có thể chạy với `--device cpu`, cần đo thời gian riêng. Không lấy FPS công bố trên GPU khác làm tốc độ của máy này.

**Bảo toàn mạng riêng và nhãn**

Không đổi file trong `models/`, không sửa RGB/depth/frames.json để chạy nhánh mới. Prediction mới có namespace/context theo mô hình, revision và options, nên cache cũ không được dùng thay cho mô hình mới. Khi batch, giữ nhãn manual đã xác nhận. Chỉ thao tác “Lưu nhãn đã kiểm tra” của người dùng mới tạo nhãn reviewed; nếu nhãn xuất phát từ pretrained, metadata giữ nguồn hỗ trợ đó. Mạng riêng vẫn khởi tạo/huấn luyện theo đường cũ và có thể học từ các nhãn đã được người dùng xác nhận.

**Kiểm tra và đối chiếu**

```bash
env PYTHONPATH=tests QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m unittest tests.test_foundation_segmentation tests.test_annotations tests.test_studio

.venv/bin/python -m transparent3d.foundation_benchmark \
  --torm data/public/torm_real_20261223 \
  --d455 data/scans/scene_20261202_165314_333018 \
  --device cuda --out outputs/experiments/foundation_regression_new
```

Benchmark dùng cùng ảnh và ROI. Baseline là checkpoint riêng hiện có ở chế độ RGB/Sobel với các kênh sensor phụ tắt tường minh; không gọi đây là so sánh đầy đủ pipeline RGB-D đa góc. Nhãn chỉ được đọc ở bước chấm sau suy luận. TORM thật giữ lại chưa có GT mask nên chỉ xem trực quan và báo lỗi. Nhãn D455 thuộc cảnh đã dùng trong phát triển nên là regression, chưa chứng minh tổng quát sang vật mới. Chỉ số BF1 có dung sai pixel ở raster gốc. Failure được tính vào điểm D455, không bỏ khỏi trung bình.

Nguồn triển khai: [Grounding DINO Tiny chính thức](https://huggingface.co/IDEA-Research/grounding-dino-tiny), [SAM 2.1 Large chính thức](https://huggingface.co/facebook/sam2.1-hiera-large), [Transformers SAM2](https://huggingface.co/docs/transformers/model_doc/sam2). Checkpoint Meta chứa cả thành phần video; nhánh hiện tại dùng phần SAM2 ảnh, chưa dùng bộ nhớ video.
