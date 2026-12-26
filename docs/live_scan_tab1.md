# Tab 1: quét RGB-D, camera pose và coverage trực tiếp

Bản sửa giữ mốc nền và chống tích lũy trôi ROI ngày 24/12/2026:
[cách chạy, thuật toán và giới hạn kiểm chứng](ROI_STABILITY.md).

Tab 1 được nâng cấp bên trong Studio; Tab 2 phân đoạn và Tab 3 tái tạo vẫn giữ
chức năng/thứ tự. Không có ứng dụng hoặc cửa sổ Open3D riêng. Không chạy MaskNet
hay tối ưu SDF hàng nghìn bước trong vòng lặp streaming.

## Mở và chọn cấu hình

Chạy từ thư mục gốc:

```bash
python project.py studio --config configs/glass01_pilot.yaml --device cuda
```

Có thể dùng `--device cpu`. Live viewer/point sampling hiện chạy NumPy/OpenCV/Qt
trên CPU, không yêu cầu CUDA; lựa chọn device dành cho pipeline phân đoạn/tái tạo.
Cấu hình pilot là 4 vòng/52 ô; `default.yaml` vẫn giữ 3 vòng/72 ô để tương thích.
Không coi một số lượng ảnh cố định là bảo đảm hoàn tất tái tạo.

Chọn đường dẫn phiên **mới** trong thanh bên, ví dụ `data/scans/glass01_live01`.
Cập nhật `capture_identity` trong bản sao YAML nếu đổi vật/nền/đèn. Không nối thêm
một đoạn tracking mới vào phiên cũ sau khi đã ngắt camera.

## Thu background và glass01

1. Cắm D455 vào USB 3, đặt vật ra ngoài. Bàn đục phẳng và nền có họa tiết đứng
   yên, đủ sáng tản đều. Chọn workspace đủ rộng, không lấy từ CAD/GT.
2. Bấm **Kết nối**. Camera mở và warm-up trong worker. RGB/depth vẫn có thể xem
   trước khi có world pose: chọn **Raw frame · camera** trong viewer.
3. Chọn **Chọn tâm trên bàn TRỐNG** ở thanh bên rồi click đúng điểm đặt vật trên
   RGB. Tracker ORB nền/PnP hiện có khởi tạo world frame, table z=0. Đơn vị mét.
4. Bấm **Thu nền**. Đi chậm quanh vùng sẽ đặt vật, dừng nhẹ ở các góc; việc lưu
   do keyframe policy thực hiện, RGB-D/tracking chạy liên tục. Thumbnail chỉ xuất
   hiện sau khi ghi thành công. **Tạm dừng** chỉ dừng lưu, không ngắt tracking.
5. Khi đủ nền, bấm **Tạm dừng**, giữ camera nhìn nền có họa tiết trong lúc đặt
   glass01 vào tâm. Không thay bàn/đèn/origin, không disconnect. Bấm **Thu vật**.
   Chuyển pass giữ cùng world frame và environment map, reset coverage cho pass vật.
6. Di chuyển camera quanh vật cố định, đổi độ cao. Xem màu coverage, cảnh báo và
   chỉ dẫn. Khi ảnh mờ hoặc tracking yếu, sửa lỗi đó trước khi đi sang góc mới.
7. Quay về gần góc đầu để tracker có cơ hội so sánh anchor/recent. Bấm **Kết thúc**,
   đợi writer ghi hết và thông báo đường dẫn capture report. Camera vẫn preview;
   có thể ngắt camera sau đó. Kết thúc không tự khẳng định dữ liệu ready.
8. Mở Tab 2 và phân đoạn toàn bộ phiên; Studio yêu cầu kết thúc/ghi hết trước khi
   chuyển sang xử lý. Tab 3 dùng reconstruction service chung với CLI như lượt P0.

Nếu muốn chụp tay, dùng **Chụp tay** hoặc Space; **Thêm góc** cho phép thêm ảnh ở
ô đã đủ để kiểm tra/khép vòng. Các thao tác này vẫn phải qua pose/image/sync QC,
không cho phép lưu ảnh cũ hoặc tracking mất. Space ở live preview bắt đầu pass vật;
không bấm Space khi bàn đang trống để thay cho **Thu nền**.

Nút **Chụp nền trống** cũ ở thanh bên cũng điều khiển pass nền trong live pipeline.
Chế độ UR3/hand-eye cũ không được thay thuật toán; không xác nhận đã kiểm thử robot.

## Đọc màn hình

Tab 1 có splitter ngang khoảng 40% RGB/depth và 60% viewer 3D, kéo được. Khu vực
phía dưới là pose, guidance, coverage, replay timeline và thumbnail.

| Điều khiển | Tác dụng |
|---|---|
| RGB + Depth / Chỉ RGB / Chỉ Depth | Đổi hiển thị, không mở lại camera |
| Overlay RGB | Crosshair, workspace ROI, inlier nền thật và hướng đề xuất; không vẽ pose cũ lên RGB mới |
| Depth gần/xa | Chỉ đổi dải colormap; tím là invalid; di chuột để đọc pixel và mét |
| Môi trường tích lũy | World cloud từ keyframe đã lưu có pose/quality hợp lệ; loại ROI vật |
| Raw frame · camera | Cloud frame hiện tại theo camera; hoạt động cả khi chưa có world pose |
| Kéo trái | Orbit; góc quan sát không bị reset theo mỗi frame |
| Kéo phải hoặc Shift+kéo | Pan |
| Con lăn | Zoom |
| Đúp / Fit | Fit scene |
| Top / Front / Side / Perspective / Reset | Các preset quan sát |
| Bám camera | Đổi tâm nhìn theo camera; mặc định tắt để quan sát độc lập |
| Đóng băng 3D | Giữ hình 3D; acquisition/tracking/writer vẫn chạy |
| Điểm / Quỹ đạo / Camera / Góc / XYZ / ROI | Bật/tắt từng lớp |
| Phóng 3D / Phóng RGB | Dùng hết chiều rộng Tab 1 cho vùng đã chọn, không mở app ngoài |
| Chọn thumbnail | Live: xem ảnh/depth/pose keyframe đã lưu, sensor vẫn chạy; Live preview trở lại |
| Cần xem lại | Đánh dấu thumbnail, bỏ bằng chứng đó khỏi coverage đạt; giữ raw trên đĩa |
| Reset preview | Chỉ xóa map/trajectory trong RAM và reset góc nhìn, không xóa ảnh/keyframe hay đặt lại world tracker |

Camera frustum dùng K/distortion và kích thước ảnh thực. XYZ world: X đỏ, Y xanh
lá, Z xanh dương. Camera hiện tại xanh dương hoặc vàng khi QC yếu; keyframe đạt
xanh lá; ô yếu vàng, cần thu lại đỏ; next-view tím; chưa có thông tin xám.
Không vẽ trajectory khi không có pose và không nối qua đoạn tracking mất.
Inlier chấm xanh là pixel đo được của frame tracking, không phải feature giả.

Các lớp **điểm bề mặt kính đã kiểm chứng** và **hình học vật ước lượng** được ghi
rõ là chưa có/chưa bật. Không tự tạo object cloud từ depth nằm trong mask.
Inverse Brown–Conrady của D455 dùng `rs2_deproject_pixel_to_point` của SDK với ray cache hữu hạn; Brown/legacy dùng phép unproject OpenCV hiện có. Tham chiếu [RealSense SDK](https://github.com/IntelRealSense/librealsense/blob/master/src/rs.cpp).
Raw RGB-D cloud có thể chứa nền xuyên kính, lỗ và outlier; nó chỉ để quan sát.
Environment cloud cũng là sensor preview có pose ước lượng, không phải chuẩn mm.

## Coverage và hướng di chuyển

Pilot dùng elevation tính từ tâm bàn (world origin), không suy tâm bằng depth kính:

| Vòng | Elevation | Ô | Bước azimuth |
|---|---:|---:|---:|
| Thấp | 10–20° | 16 | 22,5° |
| Giữa | 30–45° | 16 | 22,5° |
| Cao | 55–70° | 16 | 22,5° |
| Gần trên | 75–85° | 4 | 90° |

Các vòng/số ô/dải góc chỉnh trong YAML. Azimuth coverage tương đối với keyframe đạt
đầu tiên; pose label hiển thị azimuth world. Với gần trên, giảm bán kính XY và nâng
camera vừa đủ để nhìn miệng; không nâng cao hàng mét chỉ để giữ bán kính XY lớn.
Giữ overlap nền trong lúc chuyển vòng, không xoay vật.

Một ô chỉ đạt khi có pose/ROI/ảnh phù hợp và keyframe **đã được writer xác nhận**.
Giữ camera một chỗ và stream 100 frame không làm coverage tăng thành 100 ô. Lưu
thêm góc cùng sector cũng không tăng số ô đạt. Ảnh mờ/cháy sáng/pose mất không được
coi là ô đạt. Ô hiện đang nhìn màu xanh dương khác ô đã lưu xanh lá.

Guidance ưu tiên tracking/blur/clipping trước gợi ý ô mới, có hysteresis 0,8 giây
cho chuyển hướng thông thường. Mũi tên RGB/đường tím chỉ xuất hiện khi có pose
hợp lệ. Chỉ dẫn phương vị world dùng quy ước bàn đã khởi tạo, không tự suy ra
trái/phải nếu hệ tọa độ chưa đủ bằng chứng. Các threshold là heuristic cần kiểm
tra trên camera thật, không phải chứng nhận chính xác hình học.

Phân biệt ba đại lượng:

- **Angular coverage**: các ô camera đã lưu đạt.
- **Depth valid raster**: tỷ lệ pixel depth >0, hữu hạn trong ảnh; không có nghĩa
  điểm đó là bề mặt kính hoặc tất cả vùng đã được quét.
- **Verified object surface coverage**: chưa có trong live preview này, hiển thị
  unavailable. Ngay cả 52/52 ô cũng không xác nhận lòng sâu/độ dày/sai số mm.

## Tracking mất, pause và khép vòng

Tracker online tái sử dụng `BackgroundTracker`: ORB/matching hai chiều, depth
landmark chỉ từ nền đục ngoài workspace, PnP/RANSAC, inlier count/distribution,
reprojection RMS và bước nhảy pose. So sánh anchor với recent khi có overlap để
phát hiện một số loop inconsistency. Đây là markerless pose ước lượng, có drift.

Khi mất tracking: map giữ nguyên, dừng world accumulation, trajectory ngắt đoạn;
RGB/depth/raw current cloud vẫn xem được. Quay lại vị trí nền đã thấy để tracker
relocalize; không reset identity để giả vờ nối map. Đổi world frame phải xóa map
hiển thị của world cũ, không ghép hai đoạn hệ tọa độ khác nhau.

**Tạm dừng/Tiếp tục** chỉ điều khiển lưu; không pause sensor/tracker. Không cần
nhấn Kết nối lại. **Kết nối** khi đang stream yêu cầu ngắt và drain writer; muốn
thu tiếp sau disconnect phải tạo phiên mới và khởi tạo origin mới.

Nếu pose graph được tối ưu offline, bấm **Pose hiệu chỉnh** trong Replay để chọn
file pose cùng frame IDs. Map/trajectory được dựng lại từ raster gốc và pose mới,
không tiếp tục dùng điểm world theo pose cũ. Live tracker hiện tại không tự chạy
pose-graph optimization; không tuyên bố có online loop optimization/SLAM đầy đủ.

## Replay Scan không cần D455

- Trong thanh Tab 1 bấm **Mở phiên**, chọn thư mục chứa `frames.json`,
  `intrinsics.json`, `color/` và `depth_raw/` nếu có.
- **Play**, **Pause replay**, **Stop replay**, ◀/▶, slider và tốc độ 0,25–4x.
  Đổi slider/seek về trước sẽ rebuild map của prefix, không giữ điểm từ tương lai.
- Thumbnail nạp dần có giới hạn; chọn một ảnh xem pose/depth/vị trí frustum.
- Mở phiên qua nút cũ ở thanh bên vẫn phục vụ Tab 2/3 như trước; bấm Play để bắt
  đầu replay. Replay không sửa RGB/depth/frames/labels đã có.
- Thiếu pose: RGB/depth vẫn phát, world cloud/trajectory/coverage đạt unavailable.
  Thiếu depth/scale: RGB/pose vẫn xem nhưng không bịa metric cloud. Thiếu dimensions
  cũ được đọc từ RGB thật; thiếu `depth_alignment` được ghi `legacy_assumed_color`,
  không coi là hiệu chuẩn sensor đã xác minh. Distortion không hỗ trợ bị từ chối.

## Luồng xử lý, giới hạn bộ nhớ và số đo hiệu năng

```text
D455 acquisition thread ── latest RGB-D ── GUI RGB/depth (~timer 33 ms)
            └──────────── latest RGB-D ── processing thread
                                      ├─ tracker nền + QC + CapturePolicy
                                      ├─ cloud camera + world map hữu hạn
                                      └─ FIFO writer (8 jobs) ── xác nhận saved
GUI thread: poll snapshot + render Qt; chỉ GUI thread chạm widget/QPixmap.
```

Acquisition/profile/SDK, tracking, QC, projection, ghi raw, báo cáo và đọc replay
không chạy trong GUI thread. QPainter raster điểm/đường và đổi ảnh cho widget chạy
ở GUI, với điểm render tối đa 12.000 và yêu cầu update 3D tối đa khoảng 8 Hz.
Map giữ tối đa 100 local clouds × 3.000 điểm, world preview tối đa 30.000 điểm;
trajectory 2.048 vị trí; RGB/depth handoff latest-only; event queue 256, command
queue 32, writer queue 8. Full raw chỉ giữ ở latest/current/pending job, không tích
lũy vô hạn vào RAM/VRAM. Không dùng GPU cho preview nên không tạo VRAM map.

Preview quá tải có thể bỏ frame cũ **trước xử lý**, bộ đếm riêng hiển thị rõ. SDK
frame-number gaps hiển thị riêng; đây không phải cùng loại dropped frame. Keyframe
chưa vào FIFO khi queue đầy được báo chưa nhận; keyframe đã nhận không bị thay bằng
preview mới. Shutdown chờ acquisition và drain toàn writer trong background; GUI
không được báo đóng xong khi worker còn ghi. Observation logs có bộ đếm dropped
nếu FIFO bận, không giả định log đầy đủ khi mất dòng.

FPS RGB/depth hiển thị, acquisition, render 3D, processing latency và writer time
được đo riêng. Latency hiện đo từ host nhận frame đến publish snapshot, không phải photon-to-display. Replay có acquisition/SDK drops unavailable. Render FPS chỉ dựa
các lần widget thực sự paint, không phải tốc độ D455. Đã đo smoke stream/current-cloud USB 2 ở mục cuối; chưa đo live FPS/latency
khi đồng thời tracking/ghi keyframe. Không cam kết 25–30 FPS từ benchmark offline.

Benchmark tái lập trên phiên đã có, không download:

```bash
QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/benchmark_live_scan.py \
  data/scans/scene_20261202_165314_333018 \
  --config configs/glass01_pilot.yaml --frames 50 --screenshot \
  --out outputs/diagnostics/live_scan_benchmark_new
```

Lượt đo release trước bản sửa latency 22/12/2026 với 50 ảnh 1280×720 và pose ghi sẵn: replay tổng hợp khoảng
12,78 frame/s; processing trung vị 65,3 ms (P95 76,9), render trung vị 14,1 ms
(P95 18,9); map tối đa 58.273 điểm. Đây là một lượt benchmark, không diễn giải thành giới hạn thông lượng phần cứng
hoặc so tốc độ giữa hai commit có kiểm soát. Đây là CPU/Qt offscreen, không gồm online
tracking, D455 acquisition, màn hình desktop thật hoặc kiểm chứng độ chính xác.
Log/artifact: `outputs/diagnostics/live_scan_delivery_benchmark_20261222/benchmark.json`.

## Lưu dữ liệu và Finish Scan

- Object pass ở thư mục phiên; empty pass ở `<phiên>/empty/`.
- RGB gốc `color/`, aligned raw Z16 `depth_raw/`, native sensor raster riêng
  `depth_native_raw/` nếu camera cung cấp. Không tô màu/voxel/filter đè vào raw.
- Intrinsics/extrinsics/depth scale/profile/controls ở `intrinsics.json`; pose
  convention và identity/source/config trong `capture_manifest.json`.
- `frames.json` và `keyframes.json` chỉ cập nhật sau khi ghi raster thành công;
  keyframe có timestamps, pose, QC, azimuth/elevation, sector, capture mode/reason.
- `capture_observations.jsonl` hoặc `object_observations/capture_observations.jsonl`
  ghi tracking/QC/lý do; `capture_review.json` là cờ operator riêng cho phiên mới.
- Finish đợi FIFO rồi xuất thư mục mới ở
  `outputs/diagnostics/scan_<tên_phiên>_<thời_gian>_<mã>/`.
- Có `live_scan_summary.json`, trajectory chia segment, angular coverage,
  `trajectory_coverage.png`, missing views; mỗi pass có capture-report JSON/MD,
  overview, capture_plan, bad_frames và requested_views như pipeline P0.

`ready` chỉ là kết quả các tiêu chí QC đã đo, không phải chứng nhận 3D chính xác.
Thiếu bằng chứng/metadata/registration/visibility là unknown/needs_review; dữ liệu
pose/sync hỏng nghiêm trọng là recapture_required. Finish không chạy reconstruction
để tạo mesh đẹp che lỗi dữ liệu. Review trong replay chỉ nằm trong trạng thái/
summary hiện tại, không ghi đè metadata phiên cũ.

## Kiểm tra D455 thật và những phần còn thiếu

D455 đã được SDK nhận trên USB 2.1. Lượt smoke live đã đo 60/60 snapshot có cloud
không rỗng, profile fallback 640×480 @15, acquisition khoảng 15,03 FPS, không có
SDK dropped hoặc preview skip; processing trung vị 2,55 ms, latency host→snapshot
2,72 ms. Không khởi tạo world pose, không lưu phiên scan. Đã ngắt sensor/worker sạch.
Artifact: `outputs/diagnostics/live_scan_D455_calibrated_20261222/hardware_smoke.json`.
Đây là kiểm stream/current-camera cloud, không phải thử quét vật hoặc tracking.
USB 2.1 không thể dùng các con số này để khẳng định RGB 1280×720 @30; kiểm tra
cáp/cổng USB 3 trực tiếp khi cần profile cao hơn.

Còn cần kiểm D455 profile USB 3/AE/AWB/emitter thực trong điều kiện thu pilot,
tracking khi cầm tay,
relocalization/loop trên nền thực, FPS/latency khi đồng thời ghi PNG, nhiệt và tải
laptop RTX 3060, trải nghiệm chuột trên display thật. Đã kiểm GUI bằng event loop
Qt offscreen và phiên D455 cũ; đó không thay thế thử quét cầm tay trên vật thật.
P2 coarse object geometry preview chưa triển khai: ưu tiên map môi trường, pose,
coverage và tính đúng đắn; không có mesh vật realtime được suy diễn từ raw kính.

## Khi preview lag hoặc dễ mất tracking

Bản sửa latency giữ nguyên raster RGB/depth được lưu. RGB/depth **hiển thị** giảm
mẫu tới 640 px; điểm click origin/ROI và giá trị depth vẫn theo raster gốc.
Tính cloud/map chạy trong worker visualization riêng, latest-only tối đa 8 Hz;
tracking/QC/writer không đợi dựng cloud. Raw current cloud giới hạn 6.000 điểm,
map preview 30.000 điểm, render 12.000 điểm. OpenCV dùng mặc định 2 worker threads.
`Chỉ RGB` bỏ qua tô màu depth đang ẩn. Trước origin chưa thể lưu keyframe nên không
chạy Laplacian/QC full-resolution ở mỗi frame; trạng thái capture vẫn unavailable,
không gán PASS. Pose/quality đầy đủ được kiểm trên ảnh gốc khi đã có world pose.

Online tracker dùng LK forward/backward để theo các landmark nền có metric world
coordinates từ ORB, rồi vẫn kiểm tra PnP/RANSAC, spatial support, ROI exclusion và
motion như cũ. ORB kiểm lại định kỳ và bắt dấu sau khi mất track; không dùng identity
hoặc pose cũ làm kết quả mới. Đây không phải optical-flow pose không có ràng buộc 3D.
Không tính loop closure PASS khi chỉ có LK; chỉ có kết quả anchor/recent mới báo
đã kiểm anchor. `live_scan.tracking.enabled: false` khôi phục nhánh ORB cũ khi cần
đối chiếu. Không thay đổi robot/hand-eye hoặc model/checkpoint.

Nếu đang mở Studio từ trước, mã Python trong tiến trình đó **chưa được cập nhật**.
Nếu đang ghi, bấm Kết thúc và đợi writer xong; sau đó đóng/mở lại:

```bash
python project.py studio --config configs/glass01_pilot.yaml --device cuda
```

Để nhẹ hơn ngay trong giao diện: chọn `Chỉ RGB` hoặc `Đóng băng 3D`; tracking và
lưu keyframe vẫn hoạt động. Kiểm tra profile thực: ở lượt test trước, USB 2.1 chỉ
chạy 640×480 @15 FPS; không thể dùng cấu hình render để biến stream đó thành 30 FPS.
Muốn profile cao hơn cần kiểm cáp/cổng USB 3. Giữ nền đục có họa tiết không lặp ở
ngoài workspace trong ảnh, di chuyển chậm và quay về góc vừa thấy khi mất dấu.
Không thu nhỏ workspace sai chỉ để lấy depth kính làm landmark nền.

## Khối bao và chờ chụp trong thu nền/thu vật

Tab 1 chiếu khối bao workspace 8 đỉnh/12 cạnh lên đúng ảnh RGB đã được tính pose,
đồng thời vẽ cùng khối trong cửa sổ 3D. Chọn tâm khi bàn trống; đặt bán kính/chiều
cao đủ chứa toàn bộ vật và giữ vật trong khối khi đi quanh. Đây là vùng làm việc
đã cấu hình, không phải kết quả nhận diện hình dáng kính. Pose vẫn bám landmark
nền đục bên ngoài workspace. Mất pose thì ẩn khối trên RGB, tiếp tục preview và
không lưu ảnh với pose suy đoán. Giữ nền có chi tiết xuất hiện ở nhiều góc liên tiếp.

Cập nhật pose/khối bao dùng kênh riêng với dựng point cloud 8 Hz; không đợi cloud
mới vẽ overlay. Khi có pose, RGB hiển thị đúng frame đã xử lý để khối không nhảy
sang ảnh khác thời điểm; tốc độ này vẫn phụ thuộc thời gian tracking thực tế.
Khi chưa có pose, preview tiếp tục hiển thị RGB mới nhất.

Live dùng `live_scan.capture_profile: handheld`: ngưỡng chuyển động 0,18 m/s,
20°/s, thời gian ổn định 0,08 s, khoảng cách tối thiểu giữa các lần lưu 0,45 s.
Không bắt dừng lại từ đầu sau mỗi ảnh đã ghi. Đây là điều kiện chấp nhận chuyển
động, không phải FPS cam kết; vẫn kiểm tra độ nét trên raster gốc, pose, exposure,
sync, workspace không bị cắt và góc còn thiếu. Các giới hạn này không chứng nhận
sai số pose nhỏ hơn; kiểm chứng trên pilot thật vẫn cần thiết. Đặt profile `strict`
để dùng nguyên ngưỡng `capture` cũ; override riêng tại `live_scan.capture_overrides`.
Các CLI CapturePolicy cũ không đổi mặc định.

Thu nền đo độ nét trên nền ngoài workspace vì vùng giữa bàn có thể trơn; Thu vật
vẫn kiểm độ nét trong ROI. Tính Laplacian dùng số nguyên 16 bit cho RGB uint8,
giữ giá trị phương sai như phép tính float64 cũ. Coverage dùng plan đã cache,
không dựng lại toàn bộ kế hoạch từ các pose đã lưu trên từng frame.

Dòng trạng thái dưới hướng dẫn báo đang ghi, ảnh mờ, mất pose, chuyển động nhanh,
ngoài vòng cao độ hoặc sector đã đủ. Sector đủ sẽ không tự chụp lặp; đi theo hướng
gợi ý tới sector thiếu, hoặc dùng `Thêm góc` khi cần bổ sung (vẫn qua QC ảnh/pose).
Chụp tay khi writer còn bận có thông báo rõ; chỉ thumbnail đã được xác nhận mới
là ảnh ghi thành công. Đóng Studio cũ sau khi Kết thúc/đợi writer xong và mở lại
bằng `.venv/bin/python project.py studio --config configs/glass01_pilot.yaml --device cuda`.

## Khi khối bao trôi khỏi vật

Khối bao lấy từ pose camera trong world frame đã chọn. Nếu khối lệch khỏi vật
đứng yên thì pose/workspace đã không còn phù hợp; không dùng số ô xanh để khẳng
định phiên đó đạt. Tạm dừng thu, Kết thúc để giữ raw và báo cáo. Bản sửa tracking
cần đóng/mở Studio; tạo phiên mới với tâm bàn trống đúng, không nối tiếp world
frame đã trôi. Reset preview chỉ xóa phần hiển thị, không sửa pose hoặc dữ liệu.

Live tracker hiện kiểm cả lỗi chiếu 2D và bằng chứng RGB-D:

- Đối chiếu vị trí 3D của landmark nền với aligned raw depth tại pixel đang bám;
  loại depth holes, biên depth không ổn định và toàn bộ workspace kính.
- Giữ cố định mẫu mặt đỡ thu lúc chọn tâm, kiểm tra độ nhất quán mặt phẳng `z=0`.
  Không tái tạo mặt đỡ tham chiếu từ các pose về sau. Cần thấy một phần mặt đỡ
  phẳng ngoài ROI trong các góc thu; nếu bị che hết, hệ thống chưa xác nhận pose.
- Pose bị từ chối có thể được hiệu chỉnh bằng rigid RGB-D alignment trên đúng
  các cặp landmark nền hiện có, giữ scale=1. Hiệu chỉnh bị chặn ở 3 cm/3° và vẫn
  phải qua reprojection ≤2 px cùng các phép kiểm depth/mặt đỡ. Không tự nhảy về
  tâm mới hoặc làm mượt khối để che lỗi.
- Khi chuyển động vượt ngưỡng tạo keyframe hiện có (3,5 cm/10°), kiểm ORB sớm
  để bổ sung ảnh tham chiếu; không đợi đủ chu kỳ 8 frame của nhánh LK.
- LK chỉ tiếp tục khi còn xác nhận ORB đủ mới: mặc định dưới 16 lần track và
  tối đa 1 s. ORB kiểm sớm hơn khi quá nửa thời gian này. Bất đồng giữa các tham
  chiếu hoặc không đủ bằng chứng sẽ báo mất pose, ẩn box trên RGB, ngắt trajectory,
  không tính coverage hoặc nhận ảnh manual/auto mới. Raw preview vẫn chạy.

Các phép kiểm trên phát hiện nhiều dạng trôi nhưng không chứng nhận pose ground
truth hoặc loại hết trôi song song mặt bàn/yaw trên nền lặp. Mặt đỡ/nền phải đứng
yên; lớp phủ rung, thay đổi vật đục xung quanh hoặc phản xạ có thể làm mất bám.
Chế độ tracker legacy ngoài live giữ API; bản sửa reference bank ngày 24/12/2026
cũng áp dụng cho nhánh này. Đối chiếu debug live có thể
tắt `metric_guard: false`; không diễn giải chế độ đó là kiểm chứng pose đầy đủ.
Không thêm model/trọng số, marker hoặc sửa UR3/tay–mắt.

Kiểm tra lại **pose đã lưu**, chỉ đọc phiên và xuất báo cáo mới:

```bash
.venv/bin/python scripts/audit_tracking_guard.py \
  --session data/scans/scene_20261222_202423_517364 \
  --out outputs/diagnostics/tracking_guard_review_new
```

`audit.json` tách `pass` (phù hợp mặt đỡ), `reject` (không phù hợp) và
`unavailable` (thiếu bằng chứng). `worst8_cached_poses.png` vẽ khối từ pose cũ;
không chỉnh pose hoặc ghi đè ảnh nguồn. Đây là kiểm tính nhất quán depth mặt đỡ,
không phải sai số pose tuyệt đối hoặc benchmark tracking live.
