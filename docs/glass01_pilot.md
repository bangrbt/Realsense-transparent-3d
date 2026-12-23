# Pilot glass01: thu, kiểm tra và so sánh có thể tái lập

Phạm vi: một vật cố định, D455 cầm tay, bàn đục có họa tiết, không marker,
không pretrained, chưa huấn luyện lại. Chưa có số đo glass01 thật.
`configs/glass01_pilot.yaml` là cấu hình riêng; bố cục ba tab không đổi.
Baseline chung của CLI và Tab 3 là learned SDF. Auto-router phải bật tường minh;
sector voting và round-slice stabilization vẫn opt-in. Tham số YAML/CLI đã xác
thực được giữ nguyên; không còn bị router âm thầm thay bằng 32→48/600/200.
Vì vậy không coi kết quả chạy cấu hình mới là tái hiện các số Canister lịch sử.

## Trước khi thu

- Cắm USB 3 trực tiếp, nguồn ổn định; chạy từ thư mục gốc repository.
- Đặt bàn phẳng, đục, có họa tiết không lặp quanh vùng vật. Tránh nắng, màn hình
  nhấp nháy và gương. Giữ nguyên bàn, họa tiết, ánh sáng trong hai pass.
- Dọn sạch vật trước khi đặt tâm world. Không khởi tạo origin trên kính.
- Sửa `capture_identity` trong bản sao YAML nếu đổi nền/đèn/scene; giữ ID vật lý
  `glass01` cho cùng một vật, kể cả chụp ở phiên khác. Mỗi phiên dùng đường dẫn mới.
- Chọn workspace bao trùm vật dự kiến và khoảng an toàn, không lấy từ CAD/mesh GT.
  Thước cặp/mesh chuẩn độc lập dành riêng bước score, không đưa vào fit baseline.
- Bắt đầu khoảng cách camera–vật khoảng 0,5–0,8 m; điều chỉnh để thấy trọn vật,
  đáy và nền đục xung quanh, ảnh đủ lớn, raw depth bàn còn hợp lệ. Đây là hướng
  dẫn thao tác, không phải cự ly D455 đã đo kiểm trong lượt này.
- Camera warm-up 240 frames; khóa AE/AWB/gain RGB, exposure/gain/emitter depth.
  Cấu hình pilot tắt spatial filter; không điền lỗ. Giá trị SDK/readback nằm trong
  intrinsics; không giả định đơn vị exposure là microsecond.

```bash
python project.py doctor --camera --device cpu
python project.py studio --config configs/glass01_pilot.yaml --device cuda
```

Nếu không có CUDA, chọn `--device cpu`. Nếu SDK không thấy camera hoặc không có
quyền udev, dừng và sửa kết nối/quyền; không dùng dữ liệu mô phỏng thay phiên thật.

## Thao tác Studio, theo đúng thứ tự

1. Tab 1: nhập **đường dẫn chưa tồn tại**, ví dụ `data/scans/glass01`.
   Giữ chế độ `D455 cầm tay · nền đục`, chọn workspace rồi kết nối D455.
2. Bàn đang trống: bấm `Chọn tâm trên bàn TRỐNG`, click đúng điểm đặt vật.
   World z=0 là bàn; camera pose là `T_cam_from_world`, đơn vị mét.
3. Bấm `Chụp nền trống` để bắt đầu **empty pass đa góc** trong cấu hình pilot.
   Di chuyển chậm và dừng ngắn tại từng góc; tracking chạy liên tục trong preview.
   Bấm lại cùng nút để kết thúc. Ở cấu hình cũ, nút vẫn giữ hành vi nền cùng pose.
4. Giữ camera nhìn nền có họa tiết trong khi đặt glass01 đúng tâm. Không ngắt
   kết nối, không đặt lại origin, không dịch nền. Camera không phải về đúng pose
   từng ảnh empty pass. Nếu mất tracking, quay lại góc nền đã thấy; không lưu pose cũ.
5. Space lưu góc vật đầu tiên rồi tự chọn keyframe khi ảnh nét, camera ổn định và
   góc mới. `A` tạm dừng/bật tự chọn. Thu các vòng theo bảng; quay lại góc đầu để
   có bằng chứng khép vòng. Chỉ keyframe được lưu RGB/depth; các frame SDK được
   xử lý giữa keyframe có log tracking, không phải tất cả raster đều được ghi.
6. Ngắt camera sau khi xong. Chạy capture-report bên dưới; xem ảnh overview,
   bad_frames, missing_views, timestamp và loop trước khi dựng hình.
7. Tab 2: bấm phân đoạn toàn bộ phiên; kiểm tra thân/miệng/đáy/vùng bóng. Nhãn tay
   chỉ trong manual/debug, không tự trở thành GT. Tab 3 dùng cùng service với CLI;
   automatic fitting bỏ qua labels.json. R0 reviewed chạy tường minh bằng công cụ pilot.
8. Tab 3: chạy tái tạo sau QC. Nếu chọn checkpoint tường minh, dùng đúng file đó
   ở CLI để đối chiếu. Không chọn Run B làm mặc định. Kết quả cũ được giữ; chạy
   lại tạo thư mục reconstruction có hậu tố thời gian nếu đã có output.

| Vòng | Elevation trên mặt bàn | Ô azimuth | Khoảng azimuth |
|---|---:|---:|---:|
| Thấp | 10–20° | 16 | 22,5° |
| Giữa | 30–45° | 16 | 22,5° |
| Cao | 55–70° | 16 | 22,5° |
| Trên | 75–85° | 4 | 90° |

Đây là 52 ô góc độc lập cấu hình được, không phải chỉ đủ 52 ảnh là đạt.
Elevation pilot tính từ world/table origin: atan2(camera_z, khoảng cách XY).
Góc trên: đưa camera gần trên vật ở cự ly quan sát tương tự, không giữ bán kính
XY lớn rồi nâng lên quá cao. Di chuyển liên tục qua các góc trung gian, giữ overlap
nền và dừng nhẹ ở keyframe. Không xoay vật để thay thế chuyển động camera.
Bộ cấu hình cũ vẫn dùng ba vòng/72 ô quanh tâm workspace.

## CLI hai pass thay thế Studio

CLI dùng cùng camera/metadata/frame-selection, một kết nối và một world frame.
Người thu phải chọn pixel origin trên bàn trống trong preview; không mặc định
640,360 là điểm đặt vật. Lệnh sau hỏi lại hai tọa độ đã quan sát:

```bash
read -r -p 'Origin u v đã chọn trên bàn trống: ' GLASS_U GLASS_V
.venv/bin/python -m transparent3d.capture_table_pair \
  --out data/scans/glass01_pair --object-id glass01 --scene-id glass01_scene01 \
  --background-id table01 --lighting-id light01 \
  --origin "$GLASS_U" "$GLASS_V" --config configs/glass01_pilot.yaml \
  --empty-seconds 180 --object-seconds 300 --interval 0.7 --radius 0.15 --height 0.30 --emitter 1
```

SPACE lần đầu khởi tạo bàn trống; SPACE lần hai bắt đầu pass vật. Vẫn giữ camera
nhìn nền khi đặt vật, tracker tiếp tục chạy trong lúc chờ SPACE. Thời gian chỉ là
ngân sách thu, không bảo đảm đủ ô góc. ESC dừng và giữ frame đã lưu.
Studio lưu object ở root, empty ở `root/empty`; CLI lưu hai thư mục `pair/object`
và `pair/empty`. Ví dụ bên dưới dùng phiên Studio. Với CLI, đổi hai biến SCENE/EMPTY.

## QC và subtraction có đăng ký

```bash
SCENE=data/scans/glass01
EMPTY=data/scans/glass01/empty
python project.py capture-report "$SCENE" --config configs/glass01_pilot.yaml \
  --out outputs/diagnostics/glass01_capture_qc
python project.py capture-report "$EMPTY" --config configs/glass01_pilot.yaml \
  --out outputs/diagnostics/glass01_empty_qc
read -r GLASS_W GLASS_H < <(.venv/bin/python -c \
  'import json,sys; d=json.load(open(sys.argv[1])); print(d["width"],d["height"])' "$SCENE/intrinsics.json")
.venv/bin/python -m transparent3d.table_dataset mask \
  --source "$SCENE" --reference "$EMPTY" --object-id glass01 --partition train \
  --table-box 0 0 "$GLASS_W" "$GLASS_H" --suppress-table-light \
  --out outputs/experiments/glass01_auto_masks
python project.py capture-report outputs/experiments/glass01_auto_masks \
  --config configs/glass01_pilot.yaml --out outputs/diagnostics/glass01_registered_qc
```

Dùng `--table-box` nhỏ hơn nếu toàn ảnh có nền ngoài mặt bàn; box phải mô tả phần
bàn phẳng có họa tiết, để lại đủ điểm ngoài ROI. Không dùng `--fixed` cho handheld.
Pipeline rectifies intrinsics, ORB/mutual matching ngoài ROI giãn, RANSAC homography
bàn, kiểm tra RMS/spatial support rồi SSIM/gradient/photometric residual. Đây là
đăng ký mặt phẳng bàn, không giả định hai pass cùng pose. Parallax ngoài bàn hoặc
đăng ký kém phải bị loại, không trừ thẳng ảnh.

Trong auto_masks: `masks/`, `confidence/`, `foreground/`, `background/`, `unknown/`,
`registration_valid/`, `shadow_caustic_suspect/`, `overlays/` và mỗi
`*_confidence.npz`. Vùng không biết không phải negative; nội thất kính không đổi
so với nền cũng không bị tự gán background. Training dùng target -1/valid mask;
geometry dùng valid_mask; evaluator loại pixel unknown. Shadow/caustic suppression
là heuristic có điều kiện chroma/structure, chưa chứng minh loại được mọi bóng thật.
Pseudo-mask chỉ là bằng chứng thay đổi, chưa phải silhouette đầy đủ hoặc GT.

Capture-report ghi JSON, Markdown, `overview.jpg`, `capture_plan.png`, `views.csv`,
`bad_frames.json`, `requested_views.json`. Nó không đọc nhãn/mesh/mô hình.

- `recapture_required`: thiếu/hỏng pose hoặc frame nghiêm trọng, sync sai, loop
  inconsistency; sửa nguyên nhân và thu phiên mới, giữ phiên cũ.
- `needs_review`: thiếu ô góc, blur/texture thấp, clipping, duplicate, metadata cũ,
  đăng ký/loop/body-bottom chưa có bằng chứng. Không coi unavailable là PASS.
- `ready`: chỉ khi các bằng chứng được kiểm tra đều đầy đủ, không phải chứng minh
  độ chính xác mm. Hiện body/bottom visibility chưa tự đo độc lập nên thường vẫn
  needs_review; người vận hành phải xem ảnh thân/đáy và overlay.

Trên ảnh cần thấy đáy tiếp xúc bàn, miệng trọn vẹn, thân không bị cắt; không yêu
cầu raw depth bên trong kính hợp lệ. Threshold QC là heuristic của dự án, không
phải thông số được hiệu chuẩn trên glass01. Pose jump keyframe thưa chỉ là cảnh báo.
Loop error chỉ báo khi tracker có anchor-vs-recent overlap; không bịa closure.

## R0–R3, chỉ chạy sau khi có dữ liệu

Bốn run dùng nguyên poses/frames, seed/grid/budget và workspace cố định từ protocol;
auto-bounds và pose optimization tắt. Nếu loader loại view khiến lệch danh sách
đã khóa, run dừng needs_review, không âm thầm so sánh các tập view khác nhau; không refine pose
khác nhau theo checkpoint. R3 chỉ thêm validated-depth weight .05, không dùng raw
kính trực tiếp làm GT. Bộ lọc depth hiện có kiểm tra support plane, tính liên tục
và xác nhận từ các **training views**; không dùng held-out để tối ưu.

R0 cần thư mục mask đã review và `review.json`, ví dụ:

```json
{"object_id":"glass01","human_reviewed":true,"frames":{"0000":{"human_reviewed":true,"sha256":"SHA256_CUA_FILE_0000_PNG"}}}
```

Khai báo mọi frame thực tế, không chỉ mẫu 0000. Không tự tạo review.json từ pseudo
mask. Reviewer cần xác nhận từng ảnh. Run B phải là checkpoint dự án có provenance;
không tải hoặc thay thế nếu file cũ đã không còn.

```bash
.venv/bin/python -m transparent3d.glass_pilot validate-split
.venv/bin/python -m transparent3d.glass_pilot prepare --scene data/scans/glass01 \
  --config configs/glass01_pilot.yaml --reviewed-masks data/reviewed/glass01 \
  --run-b outputs/experiments/real_edges/B/transparent3d_real.pt \
  --out outputs/experiments/glass01_comparison
.venv/bin/python -m transparent3d.glass_pilot run --protocol outputs/experiments/glass01_comparison/protocol.json --run R0 --device cuda
.venv/bin/python -m transparent3d.glass_pilot run --protocol outputs/experiments/glass01_comparison/protocol.json --run R1 --device cuda
.venv/bin/python -m transparent3d.glass_pilot run --protocol outputs/experiments/glass01_comparison/protocol.json --run R2 --device cuda
.venv/bin/python -m transparent3d.glass_pilot run --protocol outputs/experiments/glass01_comparison/protocol.json --run R3 --device cuda
```

Protocol thiếu dữ liệu sẽ ghi `insufficient_data` và không fit. Source/checkpoint/
review hash thay đổi phải prepare protocol mới. Output đã có không được ghi đè.
R0 là diagnostic dùng reviewed masks, không dùng kết quả đó để tuyên bố chất lượng
phân đoạn tự động. Mask inference/fitting R1–R3 không đọc GT masks/CAD.

CLI baseline tương đương Tab 3 (cùng config, checkpoint, steps và pose policy):

```bash
python project.py reconstruct data/scans/glass01 --config configs/glass01_pilot.yaml \
  --mask-model models/transparent3d_mask_multitask.pt --allow-estimated-poses \
  --device cuda --out outputs/experiments/glass01_cli
```

Tab 3 nếu đổi ô số bước thì CLI phải đổi `--iterations` tương ứng. Để dùng cùng
Run B, cả hai phía phải chỉ rõ đúng đường dẫn. `--geometry-mode auto` là opt-in;
`--consensus-mode sector_agreement` chỉ dành thí nghiệm, chưa dùng cho pilot baseline.

## Đánh giá độc lập, không căn scale

Chỉ bước score mới mở mesh chuẩn/thước cặp. Các mesh phải cùng world frame, mét;
không ICP hoặc free-scale để che sai pose. Đo chiều cao world z và đường kính
ngang cực đại bằng thước cặp; lặp đo và ghi sai số dụng cụ. Nếu chưa có mesh chuẩn,
mean/median/P95 surface phải để unavailable, không suy từ IoU hoặc thước cặp.

```bash
.venv/bin/python -m transparent3d.glass_pilot mask-score \
  --predicted outputs/experiments/glass01_cli/predicted_masks \
  --reviewed data/reviewed/glass01 --out outputs/diagnostics/glass01_mask_scores.json
.venv/bin/python -m transparent3d.glass_pilot score \
  --mesh outputs/experiments/glass01_comparison/R1/mesh.ply \
  --measurements data/measurements/glass01.json --out outputs/diagnostics/glass01_dimensions.json
# Chỉ khi có reference độc lập, đúng tọa độ và regions đã khai báo:
.venv/bin/python -m transparent3d.glass_pilot score \
  --mesh outputs/experiments/glass01_comparison/R1/mesh.ply \
  --reference data/references/glass01.ply --regions data/references/glass01_regions.json \
  --out outputs/diagnostics/glass01_surface.json
```

File measurements: `{"height_mm": số_đo, "diameter_mm": số_đo}`.
Regions dùng schema hiện có `evaluate --regions`: mỗi tên `body`, `mouth`, `bottom`,
`thin` chứa `prediction` và `reference`, mỗi bên có `min`/`max` XYZ theo mét hoặc
`face_ids`. Chỉ khai báo khi vùng tương ứng có bằng chứng; không đặt vùng dựa trên
sai số để loại chỗ khó. Surface score lấy 60.000 mẫu/mỗi chiều, seed 17, mean,
median, P95, F1@1/2/5mm; topology components/watertight/self-intersection riêng.
Mask-score có IoU/Dice/precision/recall/BF1@2/@4/worst-5%/top/bottom/FP/FN,
unknown coverage. Với vùng GT chưa biết, cung cấp `<stem>_valid.npy` bool cùng raster.
GT-only R0 không phải điểm so sánh phân đoạn tự động công bằng.

## Lưu dữ liệu và split

- RGB gốc: `color/`; depth Z16 đã SDK-align, chưa lọc: `depth_raw/`.
- Depth raster nguyên cảm biến: `depth_native_raw/`, với intrinsics depth và
  depth→color extrinsics riêng. Không đọc raster native như đã aligned.
- `intrinsics.json`, `workspace.json`, `frames.json`, `capture_manifest.json`,
  `keyframes.json`, observation logs và `initialization/` giữ provenance.
- `depth_filtered/` ở cấu hình cũ chỉ là bản xử lý riêng, không thay raw.
- Pose refinement, predictions, `service.json`, `routing.json`, `input_rejections.json`,
  mesh/report nằm ở vùng derived/output; service kiểm tra cache theo content.
- Split kế hoạch ở `configs/glass_pilot_split.json`: train glass01–04, val glass05–06,
  blind glass07–08. `sessions` hiện rỗng vì chưa thu; bổ sung physical ID/path/split
  khi có thật rồi validate. Không dùng blind trong chọn checkpoint/tham số.
- Không commit dữ liệu, cảnh phòng, checkpoint hay outputs. Không download bộ cũ.

## Kiểm tra phần mềm

```bash
QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=tests .venv/bin/python -m unittest test_core.CoreTests.test_custom_cuda_renderer_backpropagates -v
sha256sum models/transparent3d_mask_multitask.pt
```

CPU CI không cần ảnh cá nhân/checkpoint/camera/GPU, chạy toàn suite trên push/PR.
Workflow chỉ được thêm local, chưa push nên chưa có kết quả GitHub runner.
Tham khảo cấu hình chính thức: [setup-python](https://github.com/actions/setup-python),
[checkout](https://github.com/actions/checkout), [CPU PyTorch](https://pytorch.org/get-started/previous-versions/).
