# GeoTrans trên BTOGE Canister

Lượt regression mới dùng 104 ảnh RGB cảnh j_002 của dữ liệu B-TOGE đã có trên máy,
không tải lại. Camera robot/hand–eye nhà phát hành được đổi sang hệ bàn đã đo từ
depth nền. K pinhole lấy từ camera_d435.yaml; nguồn không cung cấp hệ số méo.
Tên sensor trong YAML là realsense_d415 trong khi mô tả dataset nêu D435; giữ
nguyên thông số nguồn và ghi khác biệt này, không tự thay K.

## Phạm vi

Cảnh Canister đã được dùng trong phát triển/thích nghi ở các lượt cũ nên đây là
regression cùng cảnh, không phải blind test vật chưa thấy. Lượt mới chỉ dùng
Grounding DINO Tiny + SAM2.1 Large pretrained đóng băng và Transparent3DSDF tự viết
học theo cảnh. Không dùng checkpoint MaskNet đã thích nghi Canister hoặc adapter
D455. Adapter D455 bị thu hồi validation sau khi chủ dự án đính chính mask chưa
được review thực.

## Phân tách tham chiếu

`session/` mới chỉ chứa RGB/depth/ROI symlink chỉ đọc và metadata camera sao chép;
không chứa labels.json, labels/ hoặc reference.ply. Mask được dự đoán bằng RGB/ROI,
ngưỡng 0.5, giữ đầy đủ cả 104 ảnh và lỗi nếu có. Geometry heldout khóa theo capture
index mod 5 = 4 (20 góc), không thay đổi khi lọc ảnh hoặc hướng camera gần trùng.

Mesh quét và mask chiếu nguồn chỉ đọc trong stage report, sau khi mesh final đã
được chọn bằng hình chiếu train/topology. Không ICP, không scale fit theo reference,
không dùng kích thước/nhãn tham chiếu tạo bounds hoặc prompt. Origin vật có hỗ trợ
từ pose nguồn và được chiếu lên bàn depth; không gọi đây là hoàn toàn không có
thông tin vị trí vật. Bounds ban đầu giữ bán kính 0.06 m, cao 0.20 m từ session cũ.

## Tái tạo

Cấu hình `configs/geotrans_btoge.yaml`: SDF 600 bước, grid 40→64, raster 160→256,
hidden width 128, bốn frequency bands, batch 3; hull initialization 180 bước;
normal/contour/EDT, cosine LR và clip gradient. Camera cố định, depth bề mặt kính
tắt. Raw checkpoint/mesh lưu riêng.

Hậu xử lý thử contour fusion native theo hạng và theo sector, prior SDF yếu. Chỉ
nhận candidate qua topology/reprojection train và không gặp vùng thiếu quan sát.
Retessellation chỉ chạy trên connectivity vốn kín/manifold, kiểm sai lệch bề mặt
lấy mẫu hai chiều tối đa 0.0005 m và silhouette train; đây là độ lệch so mesh đầu
vào, không phải sai số so vật thật. Không dùng heldout/reference chọn candidate.

## Lệnh tái lập

Dùng `--out` mới nhất quán cho mọi stage nếu đã có output. Thay số start/stop để
chạy từng phần; prediction cache được kiểm SHA trước khi tái sử dụng.

```bash
.venv/bin/python scripts/test_btoge_geotrans.py prepare
.venv/bin/python scripts/test_btoge_geotrans.py segment --start 0 --stop 26
.venv/bin/python scripts/test_btoge_geotrans.py segment --start 26 --stop 52
.venv/bin/python scripts/test_btoge_geotrans.py segment --start 52 --stop 78
.venv/bin/python scripts/test_btoge_geotrans.py segment --start 78 --stop 104
.venv/bin/python scripts/test_btoge_geotrans.py fit
.venv/bin/python scripts/test_btoge_geotrans.py postprocess
.venv/bin/python scripts/test_btoge_geotrans.py report --device cpu
```

Kết quả ở `outputs/experiments/btoge_geotrans_20261223/index.html`, mesh dự án ở
`mesh_final.ply`; `reconstruction/transparent3d_scene_sdf.pt` là checkpoint tự học.
Gallery giữ đủ 104 ảnh, có RGB, SAM2, tham chiếu chiếu và mesh chiếu lại.

## Phép đo và giới hạn

Surface: 60.000 mẫu mỗi chiều, mean/median/P95, Chamfer và F1@1/2/5 mm, cùng hệ tọa
độ nguồn. Nhãn mask chiếu từ cùng scanned reference; không phải manual silhouette
độc lập. Khoảng cách surface phụ thuộc độ đúng của đăng ký object/hand–eye nguồn.
Silhouette chủ yếu kiểm chứng vỏ bao ngoài, không đủ chứng minh bề dày hoặc hốc khuất.

Nguồn chính thức: [TU Wien B-TOGE](https://researchdata.tuwien.at/records/3b85h-y6t96),
DOI 10.48436/3b85h-y6t96. Scan nguồn được thu sau khi phủ mờ vật bằng Photoneo;
đây là reference để chấm, không phải một đầu ra của dự án.

## Một vòng mesh dẫn hướng prompt SAM2

Nhánh `btoge_geotrans_prompted_20261223` giữ nguyên lượt baseline phía trên. Mesh
baseline được fit chỉ từ geometry train rồi chiếu về raster cạnh dài 320 để tạo
box và ba điểm dương trên thân cho các ảnh bất đồng với mesh (IoU < 0.8). SAM2
đóng băng chọn lại candidate bằng 0.65 đồng thuận geometry + 0.25 predicted IoU +
0.10 stability; kiểm model quality, stability, diện tích và mức tăng agreement.
Nếu không đạt thì giữ prediction ban đầu. Không fill-hole hoặc thay prediction
bằng silhouette mesh. Có 37/104 mask được chọn lại trong lượt đã chạy.

Đây là một vòng **train-mesh-guided reprompt**, không phải LOVO nghiêm ngặt: ảnh
train có thể đã ảnh hưởng mesh qua mask ban đầu của chính nó. Heldout không vào
fit mesh dẫn hướng, không đọc scan chuẩn tạo prompt. Không gọi kết quả là đã tái
lập toàn bộ vòng lặp end-to-end GeoTrans. Dựng lại SDF dùng cùng camera/split và
600 bước để xem ảnh hưởng của prompt.

```bash
.venv/bin/python scripts/reprompt_btoge_sam2.py prepare
.venv/bin/python scripts/reprompt_btoge_sam2.py segment
.venv/bin/python scripts/test_btoge_geotrans.py fit \
  --out outputs/experiments/btoge_geotrans_prompted_20261223 --detach
.venv/bin/python scripts/test_btoge_geotrans.py postprocess \
  --out outputs/experiments/btoge_geotrans_prompted_20261223
.venv/bin/python scripts/test_btoge_geotrans.py report --device cpu \
  --out outputs/experiments/btoge_geotrans_prompted_20261223
```

`--detach` chỉ áp dụng fit dài: lưu PID, command và đường dẫn log trong fit_job.json;
worker tách khỏi vòng đời terminal, không tự khởi tạo tác vụ trùng. Hoàn tất khi có
reconstruction/report.json và mesh.ply. Đây không phải tiếp tục optimizer từ một
checkpoint giữa chừng; một lượt bị ngắt trước khi lưu cần khởi chạy lại và giữ log
lượt cũ. Chưa có optimizer-resume tổng quát trong core SDF.
