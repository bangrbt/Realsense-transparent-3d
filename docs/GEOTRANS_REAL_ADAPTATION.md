# GeoTrans trên dữ liệu thật: thích nghi cảnh và đối chiếu tái tạo

> **ĐÍNH CHÍNH NHÃN D455:** chủ dự án xác nhận 50 mask chai chưa được review thực, chỉ được gắn cờ đã kiểm tra. Các số IoU/BF D455 bên dưới chỉ là độ khớp annotation chưa xác minh, không phải GT accuracy. Validation adapter đã thu hồi; không dùng profile D455 adapted. Xem `outputs/reports/annotation_status_correction_20261223/correction.json`.


Ngày thực nghiệm: 23/12/2026. Kết quả đầy đủ ở
`outputs/experiments/geotrans_real_upgrade_20261223/index.html`;
`summary.json` và `verification.json` là số liệu máy đọc được.

**Kết quả đã chạy:** test cùng chai D455, IoU mask 0.906323 → 0.938403 và
BF@2px 0.706666 → 0.857236. Mesh so mask manual ở góc giữ lại chỉ tăng
0.761838 → 0.766887. TORM chuyển miền bị giảm nhất quán 0.859130 → 0.850494
với cùng prediction baseline (không GT), thành phần mesh 3 → 5; khuyến nghị giữ
baseline TORM theo `decision.json`. Xem [báo cáo kết quả và trường hợp sai](../outputs/reports/geotrans_real_upgrade_20261223.md).

## Phạm vi

D455: 50 ảnh cùng một chai, mỗi ảnh có mask manual đã xác nhận. Cố định split theo
`(capture_index // 5) % 5`: nhóm 2 validation, nhóm 3 test, còn lại train, tương ứng
30/10/10 ảnh. Cảnh này đã được xem trong phát triển trước đó. Test là kiểm tra các
khối góc giữ lại của cùng vật, không phải benchmark mù hoặc đánh giá vật chưa thấy.
Không đọc ảnh/mask test vào feature cache hay optimizer, không chọn checkpoint từ test.

TORM RW4: 49 ảnh, giữ tất cả đề xuất detector cho các vật trong cảnh. Không có mask
chuẩn hoặc CAD. Adapter chuyển từ chai D455 sang TORM không dùng nhãn TORM, chưa
được xác nhận là tổng quát tốt. IoU mesh với prediction chỉ là độ nhất quán hình chiếu.
Không báo độ chính xác phân đoạn với GT, Chamfer, kích thước hoặc sai số mm cho TORM.

## Ba nhánh phân đoạn

1. `baseline`: mask từ thí nghiệm SAM2 hiện tại, gồm mọi đề xuất detector cũ.
2. `crop`: SAM2.1 Large đóng băng trên crop vật ở raster gốc; D455 là tác vụ một chai
   nên chọn box detector có score cao nhất; TORM giữ nhiều box. Padding 30%, giữ
   offset pixel. Chọn một trong ba candidate bằng model quality, không bằng GT.
3. `improved`: cùng crop và candidate, thêm BR-TEM tại FPN stride 4/8 và ABR đã học.
   Backbone Hiera và decoder SAM2 đóng băng; gradient qua decoder vào adapter.
   Cue/ABR raster 384×384 ở cả train/infer; không chạy nhầm crop-adapter trên toàn ảnh.
   Boundary band cho phép sửa cả biên mà SAM2 tự tin nhưng sai; residual logit bị chặn
   ở ±6. Không dùng fill-hole để biến vỏ kính thành mask được coi là đúng.

AdamW lr 3e-4, 400 bước, seed 17; loss BCE + Dice + 0.2 boundary BCE + 0.02 weak
reflection BCE. Prior phản xạ không phải nhãn phản xạ. Mỗi 25 bước chọn bằng
`mean IoU + 0.25 BF@2px` trên validation. Chỉ lưu artifact tốt hơn SAM2 crop trên
validation. Artifact chỉ chứa adapter, không chép backbone pretrained hay ghi đè MaskNet.

Đây là hiện thực BR-TEM/ABR của dự án trên FPN sau Hiera, chưa phải tái lập mọi chi
 tiết bản thảo GeoTrans-SAM2. Chưa joint-train SAM2-memory và DMTet; không có checkpoint
GeoTrans chính thức của tác giả được dùng. Cal-UA chưa fit temperature cho adapter mới.

## Tái tạo

`Transparent3DSDF` tự viết học từ đầu, Marching Tetrahedra khả vi, silhouette loss,
contour/EDT và normal regularization. Đây là mô hình SDF theo hướng TORM của dự án;
không phải một checkpoint tái tạo pretrained mang tên Trans3D.

Hai nhánh baseline/improved dùng cùng camera, tập góc, seed và 400 bước, lưới 32→48,
raster fit 160→224. Pose không tối ưu theo mask để tách tác động của phân đoạn.
D455 dùng pose tracking nền RGB-D đã hiệu chỉnh, bỏ view 0029 không hợp lệ; TORM
kế thừa camera suy ra từ tương ứng ảnh, chưa hiệu chuẩn độc lập. Camera trước đó đã
ước lượng từ toàn bộ RGB: heldout chỉ độc lập với mask/gradient của tái tạo.

Nhánh sau thêm contour fusion trên lưới metric đẳng hướng:

- Chỉ các góc geometry-train độc lập; không dùng mask heldout hoặc nhãn manual.
- Signed distance pixel nội suy trên contour raster gốc, đổi sang mét theo Z/focal.
  Ngoài raster/không quan sát thì không bỏ phiếu; tối thiểu 6 góc và 45% donor.
- Đồng thuận hạng trên để giảm một số mask thiếu/nhô; SDF đã học làm prior yếu 5%
  quanh mặt. Không thể khôi phục hốc khuất hoặc bề dày bằng silhouette.
- Mở rộng thể tích tìm kiếm nếu vật chạm biên, từ chối nếu còn bị cắt hoặc mặt đi qua
  vùng thiếu quan sát. Không vá nắp giả ở biên tìm kiếm.
- Chỉ nhận candidate khi mesh kín, không tự cắt, giữ số thành phần và IoU train không
  giảm quá 0.01. Lưu cả candidate bị từ chối và lý do; không dùng heldout để chọn.

Ngoài cặp cố định pose, có ablation D455 `joint`: giữ prior RGB-D, neo camera đầu,
giới hạn dịch chuyển mỗi trục 8 mm, rotation vector mỗi trục 1,5°, thêm prior và
smoothness theo chuỗi. Heldout không cung cấp gradient silhouette, chỉ nhận prior
và smoothness. Lưu `optimized_frames.json` riêng. Nếu chọn nhánh này, vẫn đối chiếu
mesh bằng cùng camera nền ban đầu; chọn khi topology đạt và IoU train dưới camera
ban đầu tăng ít nhất 0.002. Không dùng GT/test chọn. Không gọi ablation có thêm pose
parameters là cùng ngân sách tính toán toàn hệ thống.

Candidate Taubin 1/3/5 vòng chỉ được nhận khi displacement đỉnh tối đa 0.0005 world
units danh định, cùng component, topology đạt và hình chiếu train không giảm quá
0.01. Không thay connectivity hoặc vá biên. Lượt này có cả candidate bị từ chối.

Retessellation quadric 80%/50% tam giác xử lý sliver ở mesh có connectivity vốn kín,
edge/vertex manifold. Không chạy để vá mesh mở. Kiểm tra kín, không tự cắt, số thành
phần, hình chiếu train và sai lệch bề mặt lấy mẫu hai chiều ≤0.0005 world units.
Mẫu gồm đỉnh, tâm tam giác, trung điểm cạnh; đây **không phải Hausdorff chính xác**
hay sai số với vật thật. Giới hạn này chỉ chặn biến dạng so với mesh SDF đầu vào.

Contour fusion là bước hậu xử lý có thể giải thích, không phải đầu ra trực tiếp của
MLP. Mesh raw, checkpoint SDF và mesh final được lưu riêng. Số liệu báo cả raw và final.
Mesh kín không đồng nghĩa đúng kích thước thật; world của D455 là mét danh định từ
RGB-D, TORM có scale chưa được xác nhận.

## Chạy lại theo giai đoạn

Dùng `--out outputs/experiments/TEN_MOI` cho toàn bộ lệnh để bảo toàn thí nghiệm cũ.
Model pretrained phải đã setup cục bộ; inference không tự tải hoặc gửi ảnh ra ngoài.

```bash
.venv/bin/python scripts/improve_geotrans.py prepare
.venv/bin/python scripts/improve_geotrans.py features --start 0 --stop 25
.venv/bin/python scripts/improve_geotrans.py features --start 25 --stop 50
# Mỗi lần tiếp tục 100 bước; gọi bốn lần để đủ 400.
.venv/bin/python scripts/improve_geotrans.py train --steps 400 --chunk 100
.venv/bin/python scripts/improve_geotrans.py infer-d455
.venv/bin/python scripts/improve_geotrans.py infer-torm --start 0 --stop 25
.venv/bin/python scripts/improve_geotrans.py infer-torm --start 25 --stop 49
.venv/bin/python scripts/improve_geotrans.py geometry --scene d455 --variant baseline
.venv/bin/python scripts/improve_geotrans.py geometry --scene d455 --variant improved
.venv/bin/python scripts/improve_geotrans.py geometry --scene torm --variant baseline
.venv/bin/python scripts/improve_geotrans.py geometry --scene torm --variant improved
.venv/bin/python scripts/improve_geotrans.py geometry --scene d455 --variant joint
# Các candidate bổ sung được lưu riêng, không ghi đè mesh/checkpoint raw.
.venv/bin/python scripts/improve_geotrans.py polish --scene d455 --device cpu
.venv/bin/python scripts/improve_geotrans.py polish --scene torm --device cpu
.venv/bin/python scripts/improve_geotrans.py retessellate --scene d455 --device cpu
.venv/bin/python scripts/improve_geotrans.py retessellate --scene d455 --variant joint --device cpu
.venv/bin/python scripts/improve_geotrans.py report --device cpu
```

Có thể tiếp tục feature/inference theo khoảng view. Optimizer lưu mỗi 25 bước. Fit SDF
hoàn tất được giữ lại nếu contour hậu xử lý cần chạy tiếp. Không thay `--steps` hoặc
checkpoint sau khi đã chấm test rồi tiếp tục gọi test là độc lập.

Feature cache ở `outputs/.cache/geotrans_native_features/`, vị trí được ghi trong
protocol. Trọng số adapter và lịch sử train nằm trong thư mục experiment riêng.

## Dùng adapter trong Studio hiện có

```bash
.venv/bin/python project.py studio --device cuda --config configs/geotrans_d455_adapted.yaml
```

Không thay bố cục ba tab. Profile này là opt-in cho đúng RGB của cảnh D455, so SHA-256
với artifact; cần sinh checkpoint bằng runner trước. `allow_unvalidated_adapter: true`
là khai báo nghiên cứu vì mới có validation cùng cảnh. Muốn thử ảnh cảnh khác phải
bật thêm `allow_cross_scene_adapter: true`; khi đó giữ nhiều box, không ép tác vụ một
chai. Profile mặc định vẫn dùng nhánh SAM2 an toàn đã có; checkpoint MaskNet chọn
 tường minh tiếp tục ưu tiên. Nhãn manual đã xác nhận không bị thay bằng prediction.

## Đọc kết quả

`d455/segmentation/evaluation.json`: IoU/BF@2px theo train/validation/test và từng ảnh.
`*/geometry_evaluation.json`: hình chiếu native với cùng mục tiêu, topology và nguồn camera.
`*/gallery/`: đầy đủ mọi ảnh, gồm cả trường hợp xấu. `*/mesh_reprojection.jpg` đối chiếu
trên RGB; `mesh_interactive.html`, GIF và PLY lấy từ chính mesh đã xuất, không từ CAD
hoặc hình minh họa sinh. Report ghi rõ candidate contour có được nhận hay không.
