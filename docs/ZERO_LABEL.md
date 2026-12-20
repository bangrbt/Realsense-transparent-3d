# Luồng D455 không nhãn tay

Các lệnh chạy từ thư mục gốc. Chỉ dùng thư viện nền tảng đã có; không tải model, checkpoint, asset hoặc dữ liệu bên ngoài. Phần robot/hiệu chuẩn tay–mắt giữ nguyên và không tham gia luồng này.

## Chức năng và giới hạn

- D455 tự chọn USB 3: 1280×720/30 fps, USB 2: 640×480/15 fps. `camera.lock_color_controls` warm-up rồi khóa exposure, gain và white balance RGB ở giá trị SDK đo được; khi ngắt khôi phục điều khiển cũ. Auto-gain RGB đi cùng auto-exposure, không giả định SDK có công tắc auto-gain riêng.
- MaskNet đa nhiệm nhận 7 kênh: RGB chuẩn hóa cục bộ, Sobel gradient, median homography NCC residual, depth hole, signed plane difference. Loss: BCE cân bằng foreground + Dice, BCE có trọng số cho boundary, masked cosine cho normal camera. Checkpoint cũ 5 kênh và đa nhiệm v1 vẫn nạp theo schema cũ. Bản context v2 và tiền xử lý theo pixel model được mô tả trong [cải thiện MaskNet](MASKNET_REFINEMENT.md); lượt này dùng thêm nhãn D455 đã xác nhận từ trước, không phải huấn luyện hoàn toàn không nhãn tay.
- Nguồn không nhãn tay: hình học procedural, script Blender Cycles độc lập, trừ bàn trống, pseudo-label chiếu từ SDF, căn coated/transparent. Nhãn tự động không trở thành nhãn người dùng xác nhận và không được coi là GT độc lập.
- ORB loại mask dự đoán giãn 12 px cùng toàn bộ thể tích vật. BA thưa tối ưu pose/landmark nền, cố định camera đầu và giữ prior metric/mặt bàn. Matching giữ lại không vào gradient BA. Solver không hội tụ hoặc làm matching dự trữ xấu đi thì giữ pose graph/PnP.
- SDF có EDT hai phía, normal dự đoán khi có, Eikonal, độ trơn, mặt bàn và hiệu chỉnh pose nhỏ. `allow_interior_depth: false` mặc định chặn depth trong vật làm surface target/carving. Depth anomaly chỉ phục vụ phân đoạn; depth nền đục neo bàn/pose/tỷ lệ.
- Xuất narrow-band tùy chọn lấy mẫu SDF đã học trên các ô mịn đồng mức quanh coarse zero-crossing; các ô dùng chung đỉnh, không có T-junction do trộn cấp lưới. Đây là bước chuẩn bị tăng chi tiết lúc xuất, chưa phải adaptive subdivision trong huấn luyện và không tự xác nhận độ dày thành kính. Snell loss chỉ có extension hook, mặc định tắt; bật trọng số mà không cung cấp implementation sẽ báo lỗi.
- Đánh giá có Chamfer L1/L2, F-score, sai số góc normal, bộ lọc vùng và rigid ICP giữ scale=1. Lõi Transparent3DSDF, Marching Tetrahedra và renderer không bị thay thế.

## Quy ước và đặc trưng hình học

Pose là **`T_cam_from_world`**, `X_cam = R @ X_world + t`, đơn vị **mét**. Camera OpenCV: x phải, y xuống, z trước. World: bàn z=0, +z lên. Tâm camera `C_world = -R.T @ t`. Trong camera, bàn có `n = R[:,2]`, `d = -n.T @ t`, phương trình `n.T @ X_cam + d = 0`. Với camera trên bàn, d thường dương. Phiên mới ghi phương trình trong metadata khởi tạo; plane đo ngoại tuyến lưu riêng trong `support_planes.json`.

```text
T_j_from_i = T_j_from_world @ inv(T_i_from_world)
H_i_to_j = K_j @ (R_ij - outer(t_ij,n_i)/d_i) @ inv(K_i)
```

H tính trên ảnh đã khử méo. Đưa ảnh j về i dùng H trên với `cv2.WARP_INVERSE_MAP`; lấy mẫu map về tọa độ RGB gốc để trùng mask. Bỏ qua |d| quá nhỏ, tia song song, điểm sau camera và vùng không có donor. Dùng NCC cửa sổ cục bộ, median tối đa 4 góc có baseline phù hợp; confidence giảm khi thiếu 3 quan sát, ít texture hoặc pose bị đánh dấu không nhất quán. Không diff RGB thô. Hệ số méo theo quy ước OpenCV đang dùng trong pipeline; hiệu chuẩn metric thực tế vẫn cần kiểm chứng riêng.

Depth đã align sang RGB. Với `r = K^-1 [u,v,1]`, `Z_plane = -d/(n.T @ r)`; `signed_plane_diff = clip(Z_meas-Z_plane, -0.3, 0.3)` theo mét. Điểm phía trên bàn gần camera thường có giá trị âm. Pixel thiếu depth có hole=1 và signed difference=0. **Các kênh anomaly không đo bề mặt kính.**

## Một lượt thử có thể tái hiện

Chọn output mới nếu đã chạy; generator không ghi đè dataset.

```bash
# Sinh hình học rỗng, RGB gần đúng, depth IR giả lập và nhãn tự động
.venv/bin/python project.py generate-synthetic \
  --out outputs/experiments/zero_label_demo/data \
  --scenes 6 --views 8 --size 64 --seed 17

# MaskNet từ khởi tạo ngẫu nhiên; chia train/validation theo cảnh
.venv/bin/python project.py train-multitask \
  outputs/experiments/zero_label_demo/data \
  --out outputs/experiments/zero_label_demo/transparent3d_mask.pt \
  --epochs 60 --batch-size 8 --device cpu --seed 17

# Tái tạo coarse bằng model tự huấn luyện; không đưa mesh GT vào fitting
.venv/bin/python project.py reconstruct \
  outputs/experiments/zero_label_demo/data/scenes/0000 \
  --mask-model outputs/experiments/zero_label_demo/transparent3d_mask.pt \
  --out outputs/experiments/zero_label_demo/coarse \
  --config configs/zero_label_smoke.yaml --device cpu

# Kiểm tra mask với mesh coarse; đọc safe_to_optimize và warnings
.venv/bin/python project.py auto-qc \
  outputs/experiments/zero_label_demo/data/scenes/0000 \
  --checkpoint outputs/experiments/zero_label_demo/transparent3d_mask.pt \
  --mesh outputs/experiments/zero_label_demo/coarse/mesh.ply \
  --out outputs/experiments/zero_label_demo/auto_qc.json \
  --config configs/zero_label_smoke.yaml

# Tối ưu cuối sau QC; tự dừng nếu độ phủ còn lại không an toàn
.venv/bin/python project.py reconstruct \
  outputs/experiments/zero_label_demo/data/scenes/0000 \
  --mask-model outputs/experiments/zero_label_demo/transparent3d_mask.pt \
  --qc-mesh outputs/experiments/zero_label_demo/coarse/mesh.ply \
  --out outputs/experiments/zero_label_demo/final \
  --config configs/zero_label_smoke.yaml --device cpu

# GT chỉ dùng chấm điểm, hai mesh cùng world và đơn vị mét
.venv/bin/python project.py evaluate \
  --mesh outputs/experiments/zero_label_demo/final/mesh.ply \
  --reference outputs/experiments/zero_label_demo/data/scenes/0000/reference.ply \
  --thresholds-mm 1 2 5 \
  --out outputs/experiments/zero_label_demo/evaluation.json \
  --session-report outputs/experiments/zero_label_demo/final/report.json
```

`zero_label_smoke.yaml` là cấu hình nhỏ để kiểm tra chức năng. Nó tắt pose refinement nền vì dùng synthetic GT pose, không là preset chất lượng cho D455 thật. Với D455 dùng cấu hình mặc định, `--allow-estimated-poses` và `--refine-background-poses`; lưu mỗi lượt vào output riêng, giữ nguyên nguồn RGB/depth/frames/nhãn.

Muốn mạng được tự chọn trong Studio, đặt `segmentation.automatic_checkpoint` trỏ tới checkpoint của dự án kèm report JSON cùng tên. Bộ chọn kiểm tra SHA-256, `public_validation_iou >= automatic_model_min_iou` (mặc định 0,8), danh sách object ID train/validation/test không giao nhau và `test_used_for_model_selection: false`. Điểm cùng chai hoặc tổng hợp không đủ để đăng ký model toàn cục. Model thử trong `outputs/experiments/` không tự được sao chép thành model mặc định. Nếu chưa có checkpoint qua ngưỡng, dùng đề xuất RGB-D đa góc không cần nhãn tay. Vẫn có thể chọn checkpoint của dự án tường minh, hoặc bật mạng riêng của phiên đã học từ nhãn xác nhận. Xem [quy trình phân đoạn với vật độc lập](MATERIAL_PIPELINE.md).

## Blender và tạo pseudo-label

Blender là công cụ tùy chọn, không thêm vào dependencies bắt buộc:

```bash
blender --background --python scripts/generate_blender_glass.py -- \
  --output outputs/experiments/blender_glass --scenes 8 --views 8 --size 128
.venv/bin/python project.py import-blender outputs/experiments/blender_glass \
  --out outputs/experiments/blender_dataset
```

Script dùng Cycles, cốc/chai/bát/lọ có thành, IOR 1,40–1,55, nền và đèn procedural; không tải asset. RGB path-traced, mask/boundary/normal và depth hình học tách khỏi IR giả lập. Generator Python nhẹ chỉ minh họa transparency; IOR điều chỉnh cường độ appearance, không giải Fresnel/Snell. Cần đủ độ phân giải để thành mỏng chiếm đủ pixel. Script Blender cần kiểm tra runtime ở máy có Blender.

Trừ bàn trống cố định hoặc cầm tay:

```bash
.venv/bin/python project.py auto-label-reference data/scans/scene_train \
  --reference path/to/empty_table.png \
  --partition train --out outputs/experiments/reference_labels
.venv/bin/python project.py auto-label-reference data/scans/scene_validation \
  --reference path/to/empty_table_scan --handheld \
  --partition validation --out outputs/experiments/reference_labels
```

Dùng SSIM + gradient + morphology. Cầm tay chọn ảnh bàn gần nhất theo pose, matching ORB ngoài vật rồi homography/RANSAC. Confidence loại vùng thiếu donor hoặc parallax nền; vùng không tin cậy không vào loss. Giới hạn: nền phẳng đủ overlap, không căn được mọi đồ đạc đứng cao. Hai phiên cần cùng nội tại/kích thước hoặc rectify trước. Một phiên không được vào cả train và validation.

Self-training từ mesh SDF đã có:

```bash
.venv/bin/python project.py pseudo-label data/scans/new_background \
  --mesh path/to/coarse_mesh_in_same_world.ply \
  --partition train --out outputs/experiments/pseudo_dataset
# Thêm phiên validation riêng bằng lệnh tương tự, --partition validation.
.venv/bin/python project.py train-multitask outputs/experiments/pseudo_dataset \
  --init-checkpoint path/to/transparent3d_mask_multitask.pt \
  --out models/transparent3d_mask_selftrained.pt --epochs 30 --device cuda
```

Mesh phải nằm trong world của ảnh; đổi vị trí vật/world cần căn trước. Normal từ SDF pseudo-label được giảm trọng số. Nó không phải GT: mặt khuất sai trong mesh có thể tiếp tục sai sau tự huấn luyện. Không dùng pseudo-label từ chính model để khẳng định độ chính xác độc lập.

Căn hai phiên coated/transparent cùng vật và nền bất động:

```bash
.venv/bin/python project.py align-coated \
  --coated data/scans/coated --transparent data/scans/transparent \
  --reference-mesh path/to/coated_mesh.ply \
  --out outputs/experiments/coated_alignment
.venv/bin/python project.py pseudo-label data/scans/transparent \
  --mesh outputs/experiments/coated_alignment/aligned_reference.ply \
  --source coated_reference_estimate \
  --out outputs/experiments/coated_labels --partition train
```

ORB nền khởi tạo transform hai world, rigid ICP dùng cloud ngoài toàn bộ thể tích vật. Từ chối khi overlap/độ nghiêng/chênh cao bàn không đạt. Công cụ không tự thu scan hay tạo mesh coated. Sai số lớp phủ, depth và đăng ký vẫn phải đo riêng.

## Studio và tương thích

Giữ nguyên ba tab. **Sửa tay / debug** trong tab 2 mở các nút tô/xóa/lưu nhãn, học từ nhãn đã sửa và danh sách map. Bật debug trước khi phân đoạn để xuất `<phiên>/processing/geometric_features/`; chọn residual/anomaly/confidence để xem. Không cho lưu map debug thành nhãn. GrabCut vẫn còn khi đặt `segmentation.rgb_refinement: grabcut` tường minh để đối chiếu; mặc định là `geometric`.

`predictions.json` và `predictions/auxiliary/*.npz` lưu context/SHA-256, nguồn model, boundary/normal. Cache hết hạn khi ảnh/depth/pose/đặc trưng đổi. Nhãn đã xác nhận được bảo toàn, vẫn ưu tiên cho phiên cũ. Model cũ không có metadata mới vẫn nạp được. `allow_interior_depth: false` là thay đổi an toàn có chủ đích; chỉ bật `true` để tái hiện thí nghiệm depth đa góc cũ và ghi rõ giới hạn.

Auto-QC dùng `--qc-mesh` hoặc mesh tại `<phiên>/reconstruction/mesh.ply`; phiên chưa có coarse chưa được chấm consistency SDF. IoU ≥0,90: auto-accept; <0,75: auto-drop khỏi tối ưu; khoảng giữa: cảnh báo. Các ngưỡng, tối thiểu 6 góc và gap tối đa 120° đều cấu hình được. Thiếu độ phủ sẽ dừng tối ưu cuối và ghi `<phiên>/processing/auto_qc.json`. Góc giữ lại đánh giá không bị xóa vì IoU thấp. Mesh fit từ chính mask chỉ kiểm tra consistency trong mẫu; auto-accept không có nghĩa human-reviewed hoặc đúng 3D.

## Đánh giá metric và vùng bề mặt

`evaluate --align` chỉ căn rigid, giữ scale=1. `--table-planes planes.json` tùy chọn:

```json
{"prediction": [0, 0, 1, 0], "reference": [0, 0, 1, 0]}
```

Nếu thiếu planes, giả thiết cả hai mesh đã có bàn z=0 và +z lên; không tự phát hiện bàn từ mesh vật. Căn normal/offset bàn, dịch ngang coarse rồi ICP; báo cả trước/sau vì ICP có thể che lỗi pose toàn cục. Vật đối xứng có yaw mơ hồ, cần kiểm tra đăng ký riêng.

`--regions regions.json` chọn mặt theo face ID hoặc bounds theo mét trên mesh đã căn:

```json
{
  "rim": {
    "prediction": {"min": [-0.06,-0.06,0.10], "max": [0.06,0.06,0.13]},
    "reference": {"min": [-0.06,-0.06,0.10], "max": [0.06,0.06,0.13]}
  },
  "inner": {
    "prediction": {"face_ids": [10,11]},
    "reference": {"face_ids": [20,21]}
  }
}
```

Face ID chỉ minh họa; bộ lọc bounds chọn theo tâm tam giác. Báo tỷ lệ diện tích từng vùng, không tự đoán outer/inner cho mọi vật. Chamfer L1 là trung bình hai chiều point-to-triangle theo mm; L2 theo mm². F-score theo ngưỡng point-to-surface; normal angular error có hướng và không hướng. `--session-report` thêm vào `evaluation_history`, không thay dữ liệu quét.

## Kiểm thử và kiểm chứng còn lại

```bash
QT_QPA_PLATFORM=offscreen MPLCONFIGDIR=outputs/.cache/matplotlib \
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python project.py export-features data/scans/scene_x \
  --out outputs/diagnostics/scene_x_geometric_features
```

Test tích hợp tự sinh và huấn luyện, không cần checkpoint trong repo. Nhánh 8 góc của cốc kiểm tra segmentation/SDF; nhánh 3 góc gần ở độ phân giải cao của cùng cốc kiểm tra ORB/PnP/BA riêng với full-orbit pose mô phỏng. Có backward normal+pose, xuất PLY/OBJ và nạp lại checkpoint. Đây là smoke chức năng, không là chứng nhận metrology.

Nền thiếu texture/overlap, ánh sáng khác mô phỏng và phản quang vẫn có thể làm sai pose/mask. Normal là prior học được; silhouette không xác định duy nhất mặt trong, hốc khuất hoặc thành kính. Cảnh báo góc cao 60–85° không thay cho mẫu đo chuẩn. Cần kiểm chứng orbit D455 thật, drift, full-surface GT, lớp phủ coated và Blender runtime trước khi khẳng định độ chính xác vật mới.

## Bản đồ tệp

| Tệp | Vai trò |
|---|---|
| `geometric_features.py` | Plane, homography/NCC, anomaly, confidence |
| `zero_label.py`, `zero_label_cli.py` | Sinh dữ liệu, augmentation, huấn luyện/fine-tuning, map debug, CLI |
| `auto_labels.py` | Trừ bàn, pseudo-label và căn coated |
| `bundle_adjustment.py`, `auto_qc.py` | BA nền và kiểm tra mask/mesh |
| `detail_losses.py`, `narrow_band.py` | Loss chi tiết và xuất vùng hẹp |
| `scripts/generate_blender_glass.py` | Generator Cycles độc lập |
| `configs/zero_label_smoke.yaml` | Cấu hình smoke |
| `camera.py`, `tracking.py`, `pose_refinement.py` | Gain lock, mask exclusion, nối BA |
| `networks.py`, `segmentation.py`, `annotations.py`, `scene.py` | Đa nhiệm, model cũ, metadata/cache |
| `reconstruction.py`, `evaluation.py`, `quality.py`, `capture_report.py` | Loss, đánh giá, độ phủ |
| `studio.py`, `cli.py`, `config.py`, `configs/default.yaml` | Tích hợp luồng hiện có |

Các tên module không có tiền tố thư mục trong bảng đều thuộc `transparent3d/`. Test cũ cho GrabCut/depth thực nghiệm bật chế độ cũ tường minh. `calibration.py`, `scripts/ur3_pose_bridge.py` và hàm/nhánh robot trong tệp dùng chung giữ nguyên.
