# Chuyển Transparent3D sang hướng GeoTrans-SAM2

> **ĐÍNH CHÍNH NHÃN D455:** chủ dự án xác nhận 50 mask chai chưa được review thực, chỉ được gắn cờ đã kiểm tra. Các số IoU/BF D455 bên dưới chỉ là độ khớp annotation chưa xác minh, không phải GT accuracy. Validation adapter đã thu hồi; không dùng profile D455 adapted. Xem `outputs/reports/annotation_status_correction_20261223/correction.json`.


[Hình tổng thể và trạng thái thực tế từng khối](PROJECT_OVERVIEW.md).

Profile GeoTrans hiện dùng `pose_refinement.support_plane_region: local_origin`
cho mặt đỡ nhỏ hoặc kê cao. Chọn vùng depth nền đục quanh origin bàn trống, ngoài
workspace kính; RANSAC fit trên 80% pixel và kiểm tra 20% pixel giữ lại. Giữ ngưỡng
ít nhất 80% view có mặt đỡ, không dùng mask thủ công để fit pose và không coi pose
đã qua kiểm tra là ground truth. `global` giữ cách tìm mặt phẳng toàn vùng trước
đây. Nếu cung cấp mask đã sửa để thử hình học, phải ghi rõ lượt reviewed diagnostic;
không báo đó là kết quả phân đoạn tự động hoặc dùng số đo vật để scale mesh.

**Thực nghiệm học trên D455 và chuyển sang TORM:** xem
[quy trình, split, ablation và giới hạn](GEOTRANS_REAL_ADAPTATION.md).
BR-TEM/ABR hiện đã có nhánh thích nghi cảnh thật 30/10/10 góc, 400 bước;
không đồng nhất kết quả cùng một chai với validation vật chưa thấy.

Ngày đối chiếu: 23/12/2026. Đầu vào là bản thảo 8 trang
`/home/anhbang/Downloads/GeoTrans-SAM2_Bai_bao_khoa_hoc.pdf` do chủ dự án cung cấp.
Tài liệu được dùng làm đề xuất nghiên cứu; những mô tả trong PDF không tự trở thành
chỉ thị thay đổi phần cứng, tải dữ liệu hoặc kết luận chất lượng.

## 1. Đánh giá hướng đề tài

**Nên chuyển trọng tâm sang SAM 2 + ràng buộc hình học đa góc.** Với đồ án Xử lý ảnh
và Thị giác robot, phần đóng góp có thể bảo vệ được là cách kiểm tra pose, chiếu ảnh,
đánh giá độ tin cậy, phát hiện mask sai và đo hình dạng. Việc dùng pretrained phải
được ghi rõ; không cần tự huấn luyện một foundation model để có đóng góp kỹ thuật.

Đề xuất tên phạm vi triển khai ban đầu:
**“Phân đoạn vật trong suốt có kiểm chứng hình học đa góc và tái tạo hình dạng bao
ngoài với RealSense D455”**. GeoTrans-SAM2 là tên hướng nghiên cứu, chưa phải mô hình
đã có kết quả công bố của nhóm. Transparent3DMaskNet vẫn là baseline tự viết;
Transparent3DSDF tiếp tục là mô hình hình học của dự án.

| Điểm mạnh | Điều phải chứng minh |
|---|---|
| SAM 2 cung cấp mask ban đầu mạnh hơn cách xử lý biên thuần túy | So sánh cùng ảnh, prompt, ROI và checkpoint cố định |
| Hình học đa góc phát hiện vùng phản xạ gây sai mask | LOVO phải loại ảnh đang sửa và góc gần trùng; đo lỗi sau sửa |
| Cổng chất lượng có thể ngăn lỗi lan truyền | Phân biệt cổng proposal ngoài với chặn ghi bộ nhớ SAM 2 thật |
| SDF/tứ diện tận dụng code hình học hiện có | So sánh khởi tạo mềm/cứng, cùng ngân sách tối ưu |
| BR-TEM và ABR tạo đóng góp học được riêng | Cần dữ liệu nhãn, split theo vật và ablation; code mạng chưa là bằng chứng cải thiện |

Phạm vi đầy đủ trong bản thảo gồm nhiều đề tài con: adapter đặc trưng, calibration,
video memory, refinement, pose, DMTet và đánh giá 3D. Không nên đồng thời tuyên bố
tất cả là đóng góp mới trước khi có thí nghiệm. Nên ưu tiên **LOVO + kiểm soát sửa
mask + khởi tạo mềm**, rồi chọn một trong BR-TEM/ABR hoặc memory gate để nghiên cứu sâu.

## 2. Những điểm cần sửa trong bản thảo

1. **Tình trạng kết quả:** mục 4 tự nêu đây là mô hình lý thuyết trước huấn luyện diện
   rộng. Bảng 1 là so sánh thiết kế, không phải bảng benchmark. Các dấu ✓ không chứng
   minh hệ thống GeoTrans đã hoạt động hoặc vượt baseline.
2. **Thu nhận:** dự án đang di chuyển D455 quanh vật cố định, không dùng bàn xoay.
   Chủ dự án đã bỏ giới hạn cấm ArUco ngày 23/12/2026: được chọn tracking RGB-D nền
   hoặc bảng ArUco đo trước; UR3 lấy pose qua tay–mắt. Hiện đã tích hợp ArUco nhiều
   marker, chưa tích hợp ChArUco. Pose marker cũng phải đánh giá tái chiếu và không
   tự trở thành pose ground truth.
3. **Phép chiếu:** biểu thức `q=K Xc` chỉ cho tọa độ thuần nhất. Pixel thực là
   `(fx Xc/Zc + cx, fy Yc/Zc + cy)` và phải áp đúng distortion. Không lấy RGB pixel ở
   raster bị méo để đối chiếu với phép chiếu pinhole chưa hiệu chỉnh.
4. **SE(3):** cộng `Δt` độc lập sau phép quay không tự mô tả đầy đủ exponential SE(3).
   Phải ghi rõ áp nhiễu trái/phải, hệ của translation và camera neo gauge. Code cũ
   `PoseCorrections` đã có neo camera đầu và prior metric; giữ nguyên, không gọi pose
   tối ưu từ silhouette là pose chuẩn.
5. **Carving mềm:** trung bình xác suất theo (6) là điểm đồng thuận, không phải xác suất
   occupancy đã hiệu chuẩn hoặc giao silhouette chính xác. Điểm trong một số silhouette
   vẫn có thể nằm ngoài vật. Ngưỡng 0.85 là heuristic cần ablation.
6. **SDF:** không gọi trực tiếp `0.5-S(X)` là khoảng cách metric. Nhánh mới ngưỡng hóa
   occupancy rồi dùng distance transform có spacing mét để tạo signed distance trên lưới.
7. **Calibration:** fit temperature bằng NLL trên validation riêng theo vật; ECE/Brier
   là chỉ số đánh giá. T=1 chưa fit không phải calibration. Sau biến đổi hình học,
   xác suất mới lại chưa được hiệu chuẩn dù xác suất ban đầu đã fit T.
8. **Pointer gate:** cosine có miền [-1,1]; để điểm tổng nằm [0,1] phải chuẩn hóa, chuẩn
   hóa trọng số và xử lý pointer không tồn tại. Image SAM 2 hiện không có bank/pointer
   của video: không được gọi gate bên ngoài là đã can thiệp video memory.
9. **LOVO nhiều vòng:** bỏ ảnh i chỉ trong vòng cuối vẫn rò rỉ nếu mask i đã ảnh hưởng
   mask j ở vòng trước. Cần donor bất biến, hoặc chạy lại toàn bộ nhánh loại i từ đầu,
   hoặc cross-fit theo cụm. Đồng thời không dùng held-out masks cho geometry feedback.
10. **Cổng tin cậy hình học:** mật độ góc hỗ trợ đo sự đồng thuận, không đo sự đúng đắn.
    Nhiều mask cùng sai hoặc pose cùng lệch vẫn có thể tự nhất quán.
11. **Biên và phản xạ:** Sobel thấy cả nền; đốm sáng độ bão hòa thấp cũng xuất hiện trên
    bàn. Prior phản xạ không phải nhãn phản xạ. Cần giữ giám sát yếu và đánh giá riêng.
12. **Ablation:** bản thảo ghi 7 cấu hình nhưng bảng A0–A7 có 8. A7 đồng thời thêm LOVO
    và SE(3) nên không tách được hai tác dụng. Cần thêm cấu hình bật riêng từng yếu tố.
13. **Mesh kín/mm:** tính kín là thuộc tính topology, không đảm bảo hình dạng thật.
    Đơn vị file mét hay mm cần explicit; mã dự án hiện giữ world mét, đánh giá mới đổi mm.

## 3. Đã triển khai gì trong lần chuyển đổi này

| Thành phần | Trạng thái thực tế | Vị trí |
|---|---|---|
| Grounding DINO Tiny + SAM 2.1 Large, local/offline | Tái sử dụng nhánh pretrained đã có, manifest khóa revision/SHA-256 | `foundation_segmentation.py` |
| Backend `geotrans_sam2`, cấu hình Studio mặc định khi đã setup model | Đã nối vào AnnotationSession/CLI; không đổi ba tab | `geotrans.py`, `configs/geotrans.yaml` |
| Bảo toàn MaskNet và checkpoint | Không sửa architecture/serialization/weights; chọn checkpoint vẫn ưu tiên MaskNet | `segmentation.py` |
| BR-TEM học được | Frozen Hiera, gradient qua decoder SAM2, adapter FPN riêng; có smoke và **thích nghi một cảnh D455 thật**, chưa validation vật chưa thấy để bật toàn cục | `geotrans_models.py`, `geotrans_adapter.py`, `geotrans_crop.py` |
| Cal-UA | Đã có NLL temperature fitting, ECE/Brier, kiểm tra model signature, uncertainty map | `geotrans_calibration.py` |
| ABR học được | Res-UNet, tile/cosine blending; nhánh crop 384 đã huấn luyện cùng BR-TEM trên mask D455, profile opt-in gắn SHA ảnh cảnh; TORM là chuyển miền chưa GT | `geotrans_adapter.py`, `geotrans_crop.py`, `configs/geotrans_d455_adapted.yaml` |
| Đề xuất sửa mask | Baseline residual trên logit trong dải biên, kiểm tra biên RGB, rollback và giới hạn drift; mặc định chờ kiểm tra | `refine_probability` |
| Geo-MemGate | Gate proposal trong Studio; CLI `geotrans-video` đã chặn ghi memory thật, object pointer và lịch sử tracking bằng transaction/rollback, có fallback về SAM2 ảnh | `geotrans_memory.py` |
| LOVO 3D→2D | Carving xác suất + ray marching, donor ban đầu bất biến, loại self/near-duplicate/heldout | `geotrans_geometry.py` |
| D-MVC | Khởi tạo probability carving → metric EDT → Transparent3DSDF/tứ diện hiện có | `geotrans_initialization.py` |
| Pose | Tái sử dụng BA nền và bounded pose correction trong tái tạo; lưu pose riêng | Code hình học hiện hành |
| ArUco | Giải mã ID thật, IPPE đa giả thuyết ở mức marker, kiểm tra leave-one-marker-out, Brown/inverse Brown; nối hai đường thu ảnh Studio, không đổi layout | `fiducial_pose.py`, `configs/geotrans_aruco.yaml` |
| End-to-end joint co-optimization toàn bài | **Chưa triển khai/huấn luyện/kiểm chứng**; phản hồi hiện dùng volume mềm độc lập, chưa dùng DMTet LOVO mỗi vòng | Mục tiêu nghiên cứu sau baseline |
| Tracking instance đa góc/amodal/robot grasp | **Chưa xác nhận** | Không suy từ connected components 2D |

Đây là **nhánh chuyển đổi chạy được cùng runner huấn luyện và video memory thực**,
chưa phải tái lập end-to-end toàn bộ bài báo. Không dùng checkpoint ngẫu nhiên như
mạng đã học. Profile mặc định tạo đề xuất analytic có kiểm tra và giữ mask SAM2 gốc;
adapter chỉ đăng ký khi validation độc lập đạt điều kiện. Checkpoint smoke đã thật
sự cập nhật gradient nhưng không được dùng làm bằng chứng chất lượng vật thật.

## 4. Luồng dữ liệu và hệ tọa độ

```mermaid
flowchart LR
    A[RGB gốc + ROI] --> B[Grounding DINO + SAM 2.1 cục bộ]
    B --> C[Prediction ban đầu bất biến]
    P[Pose nền D455 / tay-mắt UR3 + K + distortion] --> D[Carving mềm chỉ từ donor train]
    C --> D
    D --> E[Ray-march về ảnh i: loại i và góc gần]
    E --> F[Uncertainty + residual biên + rollback]
    C --> F
    F --> G[Mask + probability + provenance]
    G --> H[Carving mềm + metric EDT]
    H --> I[Transparent3DSDF + tứ diện khả vi + pose prior]
    I --> J[Mesh + đánh giá góc giữ lại]
```

- World: mặt bàn `z=0`, vật cố định, đơn vị mét. Giới hạn tìm kiếm là
  `[-radius,+radius] × [-radius,+radius] × [0,height]` từ `workspace.json`.
- Ngoại tại dùng **`T_cam_from_world`**: `X_cam = R X_world + t`.
  Tâm camera trong world là `-R.T @ t`.
- Nội tại: fx/fy/cx/cy ứng với raster RGB gốc; giữ tọa độ pixel qua mọi crop/resize.
- Carving của GeoTrans chạy ở raster gốc bị méo, có cả Brown và inverse Brown của
  D455. Model méo không hỗ trợ thì báo lỗi; không tự coi mọi distortion là Brown.
- Khi nạp scene cho SDF, mask/probability/RGB/ROI nhánh GeoTrans được rectification
  nhất quán về pinhole. Depth gốc không sửa và không tham gia ràng buộc bề mặt kính.
- Nếu thiếu pose, pose không đáng tin hoặc nhiều world-frame: giữ SAM2 ảnh, ghi
  geometry unavailable, yêu cầu kiểm tra. Không dựng phản hồi từ pose giả.
- Pose ước lượng chỉ được dùng hình học khi bật `allow_estimated_poses: true` tường
  minh; trạng thái đó không biến thành calibrated. Mặc định vẫn false.

## 5. Từng bước thuật toán đang chạy

1. SAM2 dự đoán từng ảnh từ detector boxes; giữ holes/topology đã dự đoán. Cache base
   chỉ dùng RGB/ROI, chữ ký pretrained và options. Không đọc mask manual để tạo prompt.
2. Từ union probability của instance, phục hồi logit hữu hạn; áp T nếu đã fit validation.
   Không có calibration record thì T=1 và metadata ghi chưa hiệu chuẩn.
3. Chia geometry train/holdout bằng capture index bất biến. Với ≥10 ảnh, stride 5 mặc
   định giữ mỗi ảnh thứ 5; subset phải mang `sequence_index`/`geometry_holdout` gốc.
4. Chọn tối đa 8 donor train khác ảnh i, cách hướng camera ít nhất 8°. Các hướng gần
   trùng không được đếm nhiều lần. Cần ít nhất 3 donor độc lập.
5. Tại điểm X, chiếu sang donor với K/pose/distortion; chỉ nội suy khi toàn bộ vùng
   mẫu thuộc raster và ROI quan sát. Điểm ngoài ROI/ngoài ảnh không bỏ phiếu background.
6. Trọng số hiện dùng quality từ score SAM2 và `.25+.75*abs(2p-1)`. Đây là heuristic,
   không phải score đã được calibration. Dựng S(X) bằng trung bình xác suất có trọng số.
   Confidence còn nhân hệ số `clip(1-4*weighted_variance,0,1)` để nhiều donor mâu thuẫn
   nhau không bị coi là chắc chắn chỉ vì số lượng lớn.
7. Với mỗi ray của ảnh i, lấy mẫu trong metric AABB, tìm occupancy lớn nhất có đủ donor.
   Chuyển occupancy sang soft silhouette với threshold/softness explicit. Vùng ray
   không đủ quan sát giữ confidence=0. Dải biên hai pixel ở raster phản hồi thô bị
   đánh dấu không chắc chắn trước khi nội suy, tránh coi biên lệch do aliasing là thật.
8. Tính uncertainty từ ambiguity, disagreement và boundary band. Tính gate proposal
   ngoài từ quality/geometry agreement. Không giả lập object pointer.
9. Trong dải biên ±5 pixel, tạo đề xuất trộn logit ban đầu và silhouette geometry theo strength
   tăng dần, tối đa 3 vòng. Mọi vòng vẫn neo vào cùng prediction ban đầu. Chỉ nhận khi
   giảm residual geometry, IoU giữa hình học và mask ban đầu ≥0.80, mask không trống, thay đổi ≤10% diện tích foreground ban
   đầu và score biên RGB không giảm quá ngưỡng. Không đạt thì rollback. Mặc định
   `apply_geometry_updates: false`: chỉ xuất proposal, mask dùng tiếp vẫn là SAM2.
   Chỉ bật true trong thí nghiệm tách biệt; lượt D455 đầu đã giảm IoU khi tự áp dụng.
10. Lưu mask, initial/refined probability, uncertainty, geometry confidence, optical
    cues, các quyết định accept/reject và donor list. `human_reviewed=false`.
11. Khi tái tạo, chỉ training probabilities vào soft carving/EDT. Tập heldout không
    tham gia khởi tạo SDF, bounds hoặc gradient silhouette. Model Transparent3DSDF và
    Marching Tetrahedra hiện có tiếp tục tối ưu/export theo cơ chế của dự án.

Giới hạn chi phí: ray marching mặc định raster cạnh dài 160, 64 mẫu/ray, tối đa 8
donor, xử lý từng chunk. Cạnh 512/256 samples chỉ dùng sau khi đo tài nguyên. SAM2
Large trên CPU có thể mất lâu; không suy FPS từ GPU khác.

## 6. Cài và sử dụng

Không tải lại TransCG/ClearGrasp hoặc dataset khác. Trọng số đã cài dùng lại qua
manifest hiện có; setup chỉ cần khi máy chưa có assets:

```bash
.venv/bin/python -m pip install -r requirements-foundation.txt
.venv/bin/python scripts/setup_foundation_segmentation.py
.venv/bin/python project.py studio --device cuda --config configs/geotrans.yaml
```

Lệnh mở Studio thông thường tự chọn GeoTrans khi manifest pretrained tồn tại.
Ba tab và nút hiện có giữ nguyên. “Phân đoạn ảnh này” trong GeoTrans có thể cần chạy
prediction ban đầu của cả phiên để có donor; cache giúp các lần sau không phải chạy
lại SAM2. “Tự phân đoạn toàn bộ” vẫn giữ nhãn manual đã xác nhận.

Các nhánh đối chiếu:

```bash
# SAM2 ảnh độc lập, baseline pretrained cũ
.venv/bin/python project.py studio --device cuda --config configs/foundation.yaml

# Pipeline dự án trước chuyển đổi
.venv/bin/python project.py studio --device cuda --config configs/default.yaml

# Muốn chắc chắn dùng đúng MaskNet: chọn models/transparent3d_mask_multitask.pt
# bằng nút checkpoint hiện có. Checkpoint tường minh vẫn có quyền ưu tiên.
```

Xuất thí nghiệm độc lập, không ghi predictions vào phiên nguồn:

```bash
.venv/bin/python project.py geotrans-segment data/scans/TEN_PHIEN \
  --device cpu --config configs/geotrans.yaml \
  --out outputs/experiments/geotrans_run01
```

Muốn dùng pose nền đã hiệu chỉnh, thêm `--pose-file path/to/refined_frames.json`.
Với D455 cầm tay, tạo YAML riêng kế thừa `configs/geotrans.yaml` và đặt
`allow_estimated_poses: true` sau khi xem báo cáo tracking/BA. Đường kế thừa YAML là
tương đối với chính file YAML. Không sửa `frames.json` để “chấp nhận” pose.

Output gồm `run.json`, `predictions.json`, `masks/`, `baseline_masks/`, `proposal_masks/`, `overlays/`,
`*_auxiliary.npz`. Hai bộ mask là trước/sau cùng một backbone, cùng ảnh/ROI.
`inputs_preserved` so SHA-256 RGB/depth/ROI/pose/labels trước và sau. Output phải mới.

Đánh giá sau suy luận bằng nhãn manual đã xác nhận:

```bash
.venv/bin/python project.py geotrans-evaluate data/scans/TEN_PHIEN \
  outputs/experiments/geotrans_run01 \
  --out outputs/experiments/geotrans_run01/evaluation.json
```

Evaluator đọc nhãn riêng ở bước chấm, kiểm tra run/source/digest, báo ảnh thiếu nhãn
và chấm ảnh suy luận lỗi thành mask rỗng. Đây mặc định là regression cùng cảnh, chưa
phải test độc lập theo vật. Không lựa chọn tham số từ điểm test rồi báo test khách quan.

Tái tạo trên profile mới qua Studio hoặc CLI hiện hành:

```bash
.venv/bin/python project.py reconstruct data/scans/TEN_PHIEN \
  --device cuda --config configs/geotrans.yaml \
  --out outputs/experiments/geotrans_reconstruction01
```

`--allow-estimated-poses` bật riêng khi dùng pose D455 ước lượng. Tái tạo chạy pose
preparation trước; do đó mask có thể khác lượt tab 2 dùng pose gốc. Signature thay
đổi sẽ vô hiệu cache tương ứng, RGB và depth gốc vẫn được giữ.

## 7. Calibration có thể tái lập

Chuẩn bị NPZ `logits`, `labels` nhị phân, `object_ids` chỉ chứa vật validation;
protocol JSON có `model_signature` của base SAM2 và hai danh sách
`validation_object_ids`, `excluded_object_ids` (toàn bộ train/test IDs). Các nhóm
phải không giao nhau. Logits/label chỉ lấy vùng đã quan sát, không padding/crop giả.

```bash
.venv/bin/python project.py geotrans-calibrate outputs/experiments/val_logits.npz \
  --protocol outputs/experiments/calibration_protocol.json \
  --out outputs/experiments/temperature_validation01.json
```

Đặt đường dẫn record vào `segmentation.geotrans.calibration`. Model signature khác
thì từ chối record, không tự fit lại trên ảnh người dùng. API kiểm tra khai báo split;
nó không thể chứng minh người chuẩn bị đã không sử dụng test trước đó. Phải lưu data
manifest và object identity để người khác kiểm toán. Record chỉ chứng minh calibration
trên phân bố validation đã khai báo; probability sau refinement luôn ghi chưa calibrate.

## 8. BR-TEM và ABR: chuyển từ code kiến trúc sang mô hình đã học

`geotrans_models.py` giữ kiến trúc riêng ngoài `networks.py`. `GeoTransBRTem` nhận
RGB [0,1] và tuple FPN từ SAM2; mặc định hai mức 256 kênh. Projection zero-init để
giữ nguyên pretrained features khi khởi tạo. Nhánh boundary có Sobel/Laplacian và
dilation 1/2/4; reflection dùng luminance/local contrast/saturation qua encoder–decoder.
Đây là điểm chèn **sau Hiera tại FPN**, cần ghi đúng khi viết báo cáo, không gọi là
đã huấn luyện thay đổi Hiera gốc.

`GeoTransABR` nhận 9 kênh `[RGB,z,EB,ER,G,R,geometry_valid]`, trả residual logit.
`tiled_abr` chạy tile có uncertainty, hòa cosine có rim khác 0; code đã có kiểm tra
gradient/không đường nối. Module chỉ gọi khi cấu hình có `adapter_checkpoint` hợp lệ;
profile mặc định không tự chọn checkpoint smoke hoặc tự huấn luyện trên phiên đang mở.

Runner `geotrans-train` đã thực hiện: processor đúng chuẩn → Hiera/FPN frozen trong
`no_grad()` → BR-TEM → frozen SAM2 decoder **vẫn có autograd** → ABR → loss nhãn/cues.
Không bọc cả pipeline bằng `inference_mode()` khi train adapter. Lưu tối đa hai FPN
trên CPU để hạn chế RAM. Cues/ABR dùng raster được lưu trong artifact; suy luận dùng
cùng raster trước khi nội suy logit về ảnh gốc. Không âm thầm đổi scale của ABR.

Huấn luyện curriculum đề xuất:

1. **B0:** khóa detector/SAM2, huấn luyện cue heads BR-TEM bằng nhãn biên xác nhận và
   reflection pseudo-target có weight nhỏ. Không coi pseudo-target là GT vật liệu.
2. **B1:** tối ưu adapter và ABR với BCE + Dice + boundary loss; data augmentation phải
   biến đổi RGB, mask, K/crop nhất quán. Train/validation/test chia theo vật, không ảnh.
3. **B2:** fit T và chọn gate threshold trên validation; giữ test bất động.
4. **B3:** chạy LOVO/cross-fit, huấn luyện ABR với geometry-valid mask và loss hình học
   nhẹ. Stop-gradient donor để hạn chế tự củng cố. Muốn cập nhật donor mỗi vòng phải
   làm cross-fitting theo cụm, không tái dùng mask test.
5. **B4:** thử `geotrans-video` đã tích hợp video predictor và kiểm soát write bank
   thật. Transaction khôi phục conditioning/non-conditioning outputs, pointer và
   tracking history khi từ chối. Cần bổ sung đánh giá vật thật độc lập, occlusion,
   multi-instance và thứ tự frame trước khi đưa tự động vào Studio.

Checkpoint adapter mới lưu riêng `models/geotrans/transparent3d_geotrans_*.pt`, có
format/version, own architecture state, backbone repo/revision/hash, split, seed,
loss config và validation report. Không đặt tên adapter là MaskNet hoặc ghi đè file
`models/transparent3d_mask_*.pt`. Chưa có validation độc lập thì không bật mặc định.

## 9. Giao thức thí nghiệm đề tài

### Thiết kế đối chiếu tối thiểu

| Mã | Cấu hình | Câu hỏi |
|---|---|---|
| G0 | Transparent3DMaskNet tự viết, checkpoint cố định | Baseline nhóm hiện có tốt đến đâu? |
| G1 | Grounding DINO + image SAM2, không geometry | Lợi ích pretrained riêng? |
| G2 | G1 + uncertainty + analytic residual LOVO | Phản hồi hình học giúp/sai ở đâu? |
| G3 | G2 + soft carving/EDT khởi tạo SDF | Hình học/tốc độ hội tụ thay đổi thế nào? |
| G4 | G3 + BR-TEM đã huấn luyện | Hai optical cues có lợi độc lập? |
| G5 | G4 + ABR học được | Hơn analytic residual không? |
| G6 | G5 + video memory gate thật | Giảm drift và mất dấu thế nào? |
| G7a/G7b/G7c | LOVO riêng / SE(3) riêng / cả hai | Tách tác động phản hồi và pose |

G0–G6 có đường code thí nghiệm; G4/G5 cần huấn luyện adapter trên dữ liệu có nhãn,
G6 cần đánh giá video memory riêng. Chưa có bằng chứng vật thật cho toàn hệ thống.
Chọn 3 seeds (17, 29, 43) cho giai đoạn học/tái tạo, cùng iteration budget,
độ phân giải, camera split và raster chấm. Đếm mọi failure.

### Dữ liệu

- Ưu tiên D455 tự thu: mỗi vật có object ID, vài phiên nền/đèn khác nhau, nhiều độ cao.
- Vật đã xuất hiện trong phát triển hoặc dùng để chỉnh tham số chỉ dùng regression.
  Giữ vật test hoàn toàn mới; phiên cùng vật không chia qua hai tập.
- Synthetic của dự án: pose/geometry chuẩn để kiểm tra hình học và tiêm nhiễu.
- Dataset ngoài trong PDF chỉ là phương án tương lai. Không tự tải Trans10K-v2,
  3DReflecNet, TransCG hoặc ClearGrasp trong lần chuyển đổi này.
- Mẫu chuẩn 3D: CAD đúng vật, đo cơ khí độc lập hoặc quét phủ mờ có kiểm soát,
  cùng hệ đơn vị. Không fit scale từ mẫu chuẩn rồi báo sai số kích thước thực.

### Đo lường

- 2D: IoU, Dice, BF1 ở dung sai pixel cụ thể, vùng miệng/đáy/quai; báo trước/sau từng
  ảnh và theo vật. Không chỉ báo trung bình của các ảnh dễ.
- Calibration: foreground ECE (bin explicit), Brier, NLL trên validation và test riêng;
  không trộn với predicted IoU của SAM2.
- 3D: Chamfer định nghĩa rõ hai chiều/không bình phương và đơn vị mm, F-score@1/2/5mm,
  normal consistency, extent/thể tích nếu GT là solid phù hợp. Lòng cốc khác outer hull.
- Hiệu năng: detector, SAM2, geometry feedback, SDF fit, export; tổng latency cả cold
  load/warm cache; peak VRAM, CPU RAM, model size và phần cứng/thư viện.
- Thống kê: trung bình/std qua seeds; bootstrap 95% theo **vật**, không bootstrap từng
  frame tương quan như thể là nhiều vật độc lập.
- Pose stress: xoay ±0.5/1/2° và dịch ±5mm, giữ seed; tách pose nhiễu/pose tinh chỉnh,
  đo mask, geometry residual và 3D nếu có GT. Không suy mm từ IoU silhouette.

### Điều kiện kết luận

Chỉ nói “cải thiện phân đoạn” khi BF1/IoU test riêng tăng và failures không bị loại.
Chỉ nói “cải thiện hình học” khi có 3D GT/đo độc lập. Phải kiểm tra phản ví dụ: nền
họa tiết mạnh, lóa, miệng mảnh, quai, vùng khuất, vật chồng nhau và pose lệch.
Do silhouette không quan sát bề dày/lòng sâu, phạm vi mặc định là **hình bao ngoài**.

## 10. Nguồn tham khảo đã kiểm tra

Các nguồn dưới đây xác nhận hướng liên quan tồn tại; không chứng minh thiết kế
kết hợp của nhóm đã cải thiện. Đã đối chiếu ngày 23/12/2026:

- [SAM 2 chính thức](https://github.com/facebookresearch/sam2): có image/video predictor;
  nhánh dự án hiện dùng image SAM2 qua Transformers.
- [TransCues, arXiv:2512.07034](https://arxiv.org/abs/2512.07034): WACV 2026,
  boundary/reflection features. Mức +4.2 mIoU là kết quả nguồn trên Trans10K-v2,
  không phải kết quả GeoTrans hay Transparent3D.
- [TORM tại HKU](https://hub.hku.hk/handle/10722/375073): RA-L 11(1), 242–249,
  2026, DOI 10.1109/LRA.2025.3632680. Sử dụng multi-view segmentation/DMTet-Multi;
  không lấy tỉ lệ grasping của nguồn làm số liệu dự án.
- [3AM, arXiv:2601.08831](https://arxiv.org/abs/2601.08831): geometric consistency
  qua MUSt3R và routing tokens, bản v6 ngày 16/10/2026.
- [BED-SAM2, arXiv:2605.24893](https://arxiv.org/abs/2605.24893): monocular priors,
  poster tại CVPR 2026 CVinW; không phải chứng minh depth đúng trên kính D455.
- [MGD-SAM2, arXiv:2503.23786](https://arxiv.org/abs/2503.23786): detail-enhanced
  high-resolution segmentation; “multi-view” của nguồn không tự tương đương pose camera đa góc.
- [3DReflecNet, arXiv:2605.10204](https://arxiv.org/abs/2605.10204): nguồn chính
  thay cho paper-notes GitHub trong PDF. Dataset rất lớn; phải xem quyền truy cập,
  GT/split phù hợp và dung lượng trước khi đề xuất sử dụng.
- [DiffTrans, arXiv:2603.00413](https://arxiv.org/abs/2603.00413): FlexiCubes và
  differentiable ray tracing; không coi mọi inverse renderer là DMTet.
- [TransparentGS, arXiv:2504.18768](https://arxiv.org/abs/2504.18768): inverse rendering
  bằng Gaussian, mục tiêu/phần cứng khác baseline silhouette của dự án.
- [Prompt Self-Correction, Electronics 14(18), 3602](https://www.mdpi.com/2079-9292/14/18/3602):
  object pointer/particle filter; các kết quả nguồn thuộc video benchmark của nguồn.

## 11. Kiểm tra và vị trí kết quả

```bash
env PYTHONPATH=tests QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m unittest tests.test_geotrans tests.test_foundation_segmentation \
  tests.test_annotations tests.test_studio -v
```

Kiểm tra mới gồm: loại self/heldout, donor trùng hướng, unknown ROI, Brown/inverse
Brown round-trip, rollback, cache theo donor/pose, bảo toàn nhãn, fallback thiếu pose,
calibration split/model mismatch, EDT metric/training-only, BR-TEM gradient/identity
và ABR cosine blending/gradient. Các bài dùng predictor giả chỉ kiểm tra hợp đồng phần
mềm, không xác nhận chất lượng pretrained. Lượt CPU thật và số liệu được ghi riêng ở
`outputs/experiments/geotrans_d455_cpu_20261223/`; xem báo cáo
`outputs/reports/geotrans_transition_20261223.md` để biết điều gì đã đo thực tế.

Nhánh phát triển cá nhân: `work/geotrans-sam2` trong Git metadata `.project_git`
của workspace này. Không commit dữ liệu/checkpoint/output; không push main.

## 12. Pose bảng ArUco tùy chọn

Chủ dự án cho phép linh động ArUco/ChArUco. Triển khai hiện tại dùng bảng ArUco đã có
trong `scripts/generate_aruco_print_boards.py`, không yêu cầu ChArUco. Sinh bảng:

```bash
python3 scripts/generate_aruco_print_boards.py --out-dir outputs/diagnostics/print_aruco
.venv/bin/python project.py studio --device cuda --config configs/geotrans_aruco.yaml
```

Script in cần ReportLab, chạy Python có ReportLab cục bộ. In đúng 100%, đo lại thước
100 mm và cạnh marker thực tế; nếu tỷ lệ in khác thì phải cập nhật kích thước layout.
Nếu PDF/layout đã có thì dùng lại; script từ chối ghi đè bảng có thể đã được đo.
Giữ bảng phẳng, cố định với vật; camera di chuyển, không xoay vật độc lập trên bảng.
Đặt vật ở vùng trống giữa bảng và giữ ít nhất ba marker nhìn rõ quanh ngoài ROI.
Sau phân đoạn, hệ thống đo độ khớp mask–pose giữa các góc; bước này không phát hiện bảng
in sai tỉ lệ. Xem `docs/POSE_CONSISTENCY.md`.
Chiều cao đỉnh vật và chỏm giả của visual hull: xem `docs/TOP_HEIGHT_BOUND.md`.
Tự nhận, sửa, bỏ mask và bù trôi pose trước khi dựng: xem `docs/MASK_RELIABILITY.md`.

Tab 1 vẫn dùng thao tác chọn tâm hiện có. Profile ArUco giải pose bảng trước, giao
tia qua pixel được chọn với mặt phẳng bảng để đặt world origin, giữ trục x/y/z của
bảng. Không dùng depth trên kính để đặt tâm. Khi mất marker, không lưu pose trước đó,
không nhảy qua tracking nền gây trộn world frame. Muốn dùng tracking nền, mở profile
`geotrans.yaml` và tạo phiên mới.

Giải pose gồm: subpixel corners → mô hình méo đúng loại → IPPE trên cặp marker →
chọn giả thuyết có nhiều **marker hoàn chỉnh** nhất quán → refine LM → kiểm tra
positive depth và camera ở mặt trước bảng → giữ riêng từng marker khỏi phép fit và
đo residual của marker đó. Kiểm tra LOMO khác với tái chiếu chính điểm đã fit.
Ngưỡng mặc định RMS 2 px, LOMO RMS 3 px; đây là heuristic, không chứng minh sai số mm.

Pose lưu `fiducial_board_estimated`, layout SHA-256 và `T_board_from_world` theo mét.
Profile ArUco bật `allow_estimated_poses` tường minh, tùy chọn tối ưu pose có prior
0.05, giới hạn từng trục dịch 5 mm/quay 1°, neo camera đầu. Giới hạn là ngân sách
hiệu chỉnh, không phải mức chính xác đã đo. Pose hiệu chỉnh vẫn lưu riêng.

Với ảnh đã thu thật sự nhìn thấy bảng, có thể xuất pose offline:

```bash
.venv/bin/python project.py board-poses data/scans/TEN_PHIEN \
  --layout outputs/diagnostics/print_aruco/transparent3d_aruco_A3_layout.json \
  --out outputs/experiments/board_pose_run01 --config configs/geotrans_aruco.yaml
```

Offline mặc định dùng tâm bảng làm world origin. Có thể khai báo
`capture_pose.T_board_from_world` để dịch XY/xoay yaw sang tâm vật đã đo, vẫn giữ
mặt bàn z=0 và z-up. Không áp pose bảng cho phiên không có bảng, không gọi phép
chuyển world là cải thiện pose nếu chưa kiểm tra hệ tọa độ/workspace/ROI.

Giải mã ArUco/PnP được tham chiếu từ [tài liệu OpenCV](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html).
Code dự án dùng OpenCV đã khóa 4.10.0.84; có kiểm tra ảnh bảng được render và corner
không nhiễu/có nhiễu, marker ngoại lai và inverse Brown. Chưa xác nhận bảng in bằng
phép đo vật lý độc lập hoặc chạy camera thật trong lượt phát triển này.

## 13. Huấn luyện và nạp adapter BR-TEM/ABR

Dataset manifest tối thiểu:

```json
{
  "format": "transparent3d-geotrans-training-v1",
  "scope": "declared_object_disjoint_validation",
  "items": [
    {
      "split": "train", "object_id": "glass_A", "stem": "0000",
      "image": "../../data/scans/scene_A/color/0000.png",
      "mask": "../../data/scans/scene_A/labels/0000.png",
      "label_role": "human_reviewed",
      "label_index": "../../data/scans/scene_A/labels.json"
    },
    {
      "split": "validation", "object_id": "glass_B", "stem": "0000",
      "image": "../../data/scans/scene_B/color/0000.png",
      "mask": "../../data/scans/scene_B/labels/0000.png",
      "label_role": "human_reviewed",
      "label_index": "../../data/scans/scene_B/labels.json"
    },
    {"split": "test", "object_id": "glass_C", "image": "not_read_during_training.png"}
  ]
}
```

Mọi path tương đối với file manifest; ví dụ cần chỉnh theo vị trí thực. Nhãn
human_reviewed phải được đối chiếu `labels.json`: source manual, reviewed true và
path trùng mask. Prediction không được thăng thành nhãn chỉ bằng cách đổi label_role.
Object train/validation/test không được trùng. Nội dung ảnh trùng giữa train/validation
bị từ chối. Test chỉ đọc object_id để khóa split, không mở ảnh/nhãn khi huấn luyện.

Nếu không cung cấp `boxes`, detector tạo prompt chỉ từ RGB, không lấy box từ mask
GT. Có thể thêm `boxes: [[x0,y0,x1,y1]]` và `prompt_source: explicit_user_box` khi
người dùng thật sự đã chọn box. Phải giữ cùng protocol prompt cho baseline/candidate.

```bash
.venv/bin/python project.py geotrans-train path/to/training_manifest.json \
  --device cuda --steps 1000 --image-size 192 --width 8 \
  --out outputs/experiments/geotrans_training_run01
```

Loss hiện có BCE + Dice + 0.2 boundary + 0.02 weak-reflection. Nhánh BFE/RFE học từ
RGB và nhãn biên; reflection target chỉ là prior quang học yếu. Backbone Hiera và
decoder SAM2 không cập nhật trọng số, decoder vẫn truyền gradient về adapter. Không
tải lại pretrained hoặc lưu trọng số SAM2 vào checkpoint adapter.

Để học ABR có phản hồi hình học, **tất cả** item train/validation thêm `geometry_run`
trỏ tới output `geotrans-segment`, cùng `stem`. Runner kiểm tra: ảnh đúng nguồn run,
auxiliary SHA-256 khớp, geometry available, donor ban đầu bất biến, loại self và
heldout, không dùng nhãn cho suy luận. Hai kênh G/confidence được resize đúng raster
training, thêm geometry L1 có weight 0.05 ở vùng tin cậy. Nếu không có bundle, kênh
hình học giữ vô hiệu; artifact ghi `supports_geometry_feedback=false`, suy luận
không tự bật kênh geometry chưa được học với trọng số ngẫu nhiên.

Validation chọn checkpoint bằng `IoU + 0.25 BF1@2px` trên raster training được ghi
trong protocol. Đăng ký tự động yêu cầu ≥2 vật validation thật, ≥6 ảnh validation,
toàn nhãn xác nhận, không prompt từ GT, IoU vượt baseline ít nhất 0.001 và BF1 không
giảm. Đây là tiêu chuẩn kỹ thuật của dự án, không phải kiểm định kết quả nghiên cứu
đầy đủ. Đánh giá native raster và test theo vật vẫn cần thực hiện sau đó.

Đặt trong YAML riêng để thử checkpoint:

```yaml
base_config: geotrans.yaml
segmentation:
  geotrans:
    adapter_checkpoint: outputs/experiments/geotrans_training_run01/transparent3d_geotrans_adapter.pt
    allow_unvalidated_adapter: false
```

Base signature không khớp, artifact chưa train hoặc chưa được đăng ký thì từ chối.
Chỉ thí nghiệm nghiên cứu tách biệt mới đặt `allow_unvalidated_adapter: true`; không
dùng kết quả đó để khẳng định tổng quát. Checkpoint thử 6 bước từ dữ liệu tự sinh đã
chạy CUDA thành công và giữ trạng thái research-only. Không ghi đè MaskNet.

## 14. Geo-MemGate trên bộ nhớ SAM2 video thật

[SAM2 Video API](https://huggingface.co/docs/transformers/model_doc/sam2_video) được
dùng từ Transformers 4.57.6 đã cài, cùng model/revision trong manifest pretrained.
Không tải thêm model và không dùng remote code. CLI thí nghiệm:

```bash
.venv/bin/python project.py geotrans-video data/scans/TEN_PHIEN \
  --geometry-run outputs/experiments/geotrans_run01 \
  --out outputs/experiments/geotrans_video_run01 --device cuda
```

Geometry run phải khớp ảnh/pose/auxiliary digest. Nó cung cấp silhouette/confidence
LOVO từ prediction ảnh ban đầu, không dùng output lan truyền video để dựng donor.
Chuỗi hiện dùng union một đối tượng; connected components không trở thành ID bền
vững đa vật. Mất/thêm instance cần tracker liên kết ID riêng, chưa được xác nhận.

Sau mỗi frame, model tạo output/pointer tạm. Gate dùng cosine pointer được đổi từ
[-1,1] sang [0,1], IoU hình học ở vùng có confidence và certainty của mask. Nguồn
thiếu thì chuẩn hóa lại trọng số; geometry IoU thấp không được pointer cao bù qua.
Object score âm hoặc heldout luôn bị chặn. Seed từ SAM2 ảnh được ghi rõ là bootstrap
prediction tự động, không coi là nhãn thật. Heldout trước seed xuất fallback ảnh,
không bỏ khỏi đánh giá và không seed memory.

Nếu từ chối, transaction khôi phục cả conditioning/non-conditioning output stores,
object pointers và `frames_tracked_per_obj` trước frame kế tiếp. Pixel input cache
được giữ riêng; raw frame cũ được giải phóng trong stream nhưng giữ chỉ số frame để
không làm sai temporal pointer encoding. Output sản phẩm fallback về SAM2 ảnh;
proposal video thô giữ riêng trong `video_proposal_masks/` và NPZ `video_probability`.

Lệnh đang là thí nghiệm riêng; chưa tự bật video bank trong Studio. Không ghép output
video trở lại donor LOVO vì sẽ tái đưa phụ thuộc của target qua lịch sử memory.

## 15. CUDA: nguyên nhân và kiểm chứng trên máy này

Đã xác nhận máy có RTX 3060 Laptop 6144 MiB, driver 595.99.02, PyTorch 2.14.1+cu130
(runtime CUDA 13.0). Trên máy chủ, tensor CUDA, autograd và renderer tự viết chạy được.
Trong sandbox của công cụ, `nvidia-smi` không truy cập driver, device_count=0; đây là
giới hạn truy cập GPU của tiến trình, không phải bằng chứng cài sai PyTorch/driver.

Chạy ở terminal máy chủ có quyền GPU:

```bash
.venv/bin/python project.py doctor --device cuda
.venv/bin/python project.py studio --device cuda --config configs/geotrans.yaml
```

`doctor` lưu chẩn đoán read-only ở `outputs/diagnostics/cuda_diagnostics.json`, gồm
torch runtime, device nodes, CUDA_VISIBLE_DEVICES, nvidia-smi và thử autograd. Nếu
tiến trình hiện tại không thấy GPU, chạy `doctor --device cpu` vẫn lưu được chẩn đoán
và kiểm tra CPU. Không tự hạ xuống CPU để che lỗi lựa chọn CUDA.

Nếu terminal máy chủ chạy CUDA được nhưng môi trường agent/container không được,
cần cấp GPU cho chính môi trường đó hoặc chạy lệnh trên host. Không cần cài lại
driver, đổi phiên bản Torch hoặc chạy `repair_cuda_uvm.sh` chỉ vì sandbox không thấy
GPU. Script UVM vẫn là công cụ phục hồi riêng khi có bằng chứng lỗi host thật.

Đã đo smoke training ở raster 128: peak allocated khoảng 1571 MiB; video gate khoảng
1407 MiB. Đây là bộ nhớ PyTorch cấp phát, không phải tổng VRAM nvidia-smi và không
đảm bảo cùng mức cho độ phân giải/batch lớn hơn. Geometry feedback NumPy hiện chạy
CPU, SAM2/adapter/video và SDF có thể chạy CUDA. Không tuyên bố mọi bước đã chuyển GPU.

## 16. Kết quả kiểm chứng và những phần còn lại

Trên 4 ảnh D455 cùng cảnh phát triển (0010/0020/0030/0040):

| Lượt | IoU trung bình | BF1@2px | Diễn giải |
|---|---:|---:|---|
| SAM2 ảnh ban đầu | 0.921750 | 0.708525 | Baseline cùng RGB/ROI |
| Geometry v1 tự áp dụng | 0.892079 | 0.558634 | Kết quả âm được bảo toàn |
| Geometry đã sửa consistency/aliasing/gate | 0.921750 | 0.708525 | Abstain hợp lý, 0 pixel bị sửa sai trong lượt này |
| SAM2 video với memory gate + fallback | 0.922250 | 0.708936 | Thay đổi nhỏ, cùng cảnh, không phải tổng quát theo vật |

Kết quả không chứng minh vượt baseline ổn định. Chưa có sai số 3D mm độc lập trên
phiên thật này. Lượt CUDA verification dùng base image cache đã ấm; thời gian khoảng
2.36 giây cho geometry 4 ảnh **không phải** thời gian toàn pipeline cold start.

Đã sửa thêm lỗi giới hạn `cv2.remap` khi lấy mẫu ≥32767 điểm lưới: dùng nội suy song
tuyến tính vector hóa và kiểm tra đủ bốn pixel quan sát. Có regression 40000 điểm;
khởi tạo SDF cũng dùng đường lấy mẫu này. Pose bảng được kiểm tra bằng render marker
và corner nhiễu tổng hợp; SDF mềm đã có test tối ưu/export một quả cầu tổng hợp.

Các bước nghiên cứu tiếp theo cần dữ liệu/thực nghiệm, chưa thể suy từ unit tests:

- Thu vài vật D455 độc lập với bảng ArUco đã đo kích thước, nhãn được xác nhận và
  split theo vật; kiểm tra board pose trên thật trước khi dùng làm nguồn hình học.
- Huấn luyện BR-TEM/ABR đủ ngân sách; chạy ablation BFE/RFE/ABR, calibration và
  geometry riêng, rồi mới lựa chọn artifact trên validation và chấm test.
- Đánh giá video memory theo thứ tự góc, occlusion và multi-object ID. Không lấy
  bốn ảnh thưa làm video 180 góc đã được kiểm chứng.
- Full joint optimization qua DMTet/SAM2 và DMTet leave-cluster-out mỗi vòng chưa
  được triển khai; hiện phản hồi dùng soft volume độc lập rồi fit SDF cuối. Tên báo
  cáo phải mô tả đúng phiên bản, không nhận đã tái lập full GeoTrans-SAM2.
- Chuẩn bị GT/CAD hoặc đo vật lý độc lập để đánh giá mặt 3D/kích thước. Giữ giới hạn
  silhouette đối với lòng sâu, phần khuất, độ dày kính và IOR.

Không tự tải thêm dataset ngoài hoặc sử dụng lại dữ liệu đã yêu cầu xóa. Toàn bộ
thí nghiệm mới nằm trong `outputs/experiments/`; báo cáo cục bộ tổng hợp ở
`outputs/reports/geotrans_transition_20261223.md`.
