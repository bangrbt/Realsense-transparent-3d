# Học riêng cho một phiên dữ liệu công khai

Đây là huấn luyện có giám sát theo cảnh, không phải test vật chưa từng thấy. Giữ nguyên phép thử checkpoint đóng băng ban đầu; từ lúc dùng nhãn của cảnh để cải thiện model, đánh dấu cảnh đó là dữ liệu phát triển. Không thay nhãn `dataset_ground_truth` thành `manual` hoặc tự ghi `human_reviewed=true`.

Recipe nhận B-TOGE đã nhập, dùng nhãn silhouette chiếu từ mesh quét và camera của nguồn. Nó không chứng minh nhận mọi kính ngoài đời hoặc lòng/độ dày của Canister. Xem [nguồn và quy ước B-TOGE](BTOGE_SINGLE_OBJECT.md).

## Chia góc và huấn luyện

Nhóm ảnh theo phương vị camera trong world scan, chia 26 ô phủ 360°. Góc cùng ô ở mọi độ cao vào cùng nhóm: ô 5–9 giữ riêng; 17–20 validation; còn lại train. Split được ghi trước gradient. Crop theo ROI capture đã cố định, không nới theo GT. Chỉ nhãn train vào loss; validation chọn checkpoint ở ngưỡng cố định 0,5. Sau lựa chọn checkpoint mới nạp pixel/nhãn nhóm giữ riêng để chấm.

Ảnh của cảnh đã xem ở phép thử trước nên nhóm giữ riêng là regression cùng vật/cùng phòng, không gọi là benchmark độc lập mới. Không chọn ngưỡng hoặc tách thành phần dự đoán theo GT nhóm đó.

Model vẫn là Transparent3DMaskNet đa nhiệm tự viết, khởi tạo từ checkpoint của chính dự án. Recipe này học RGB với tiền xử lý canonical, auxiliary kênh 4–6 bằng 0. Metadata `geometric_schema: rgb_only_v1` được kiểm trong cả feature provider và predictor, nên live/offline không tự thêm depth vào model học RGB. Không có giám sát normal của phiên: đặt `normal_supervision_available: false`, không xuất đầu normal cũ để ép SDF theo normal chưa xác nhận.

```bash
.venv/bin/python scripts/adapt_public_scene.py \
  --source path/to/imported_btoge_session \
  --initial path/to/transparent3d_own_checkpoint.pt \
  --out outputs/experiments/scene_adaptation_run \
  --steps 800 --size 192 --device cpu
```

Trainer ghi protocol/hash nguồn/split, checkpoint chọn bằng validation, training report và `studio_session/` dẫn xuất. Phiên Studio không có nhãn chuẩn, chỉ RGB/depth/ROI/pose và model riêng. Không thay checkpoint mặc định toàn cục. Khi validation ≥0,85, manifest model riêng ghi SHA và `default_for_session: true`; Studio kiểm format/SHA rồi bật checkbox **Dùng mạng đã học của phiên**, báo rõ model đã học vật này. Checkpoint người dùng chọn tường minh vẫn có ưu tiên cao hơn manifest.

## Dùng trong Studio và tái tạo

Mở `studio_session` mới, không mở lại baseline rồi nhầm rằng đó là kết quả mới. Tab 2 là dự đoán, không tự thành nhãn xác nhận. Trong frames dẫn xuất, nhóm góc giữ riêng khóa `geometry_holdout=true`, không vào loss SDF. Pose vật lý không đổi; frames nguồn giữ riêng tại `frames_source_original.json`.

```bash
.venv/bin/python scripts/run_material_scan.py \
  outputs/experiments/scene_adaptation_run/studio_session \
  --checkpoint outputs/experiments/scene_adaptation_run/studio_session/segmentation_model/transparent3d_mask_public_scene.pt \
  --reference-labels path/to/original_imported_btoge_session \
  --config configs/btoge_adapted_cpu.yaml --iterations 300 --device cpu --prepare-only

# Cùng lệnh, thay --prepare-only bằng --fit-prepared.
```

Nhãn tham chiếu chỉ đọc sau dự đoán để chấm, không truyền vào SDF. `configs/btoge_adapted_cpu.yaml` fit lưới 24→32 và xuất field đã học ở narrow-band64. Lấy mẫu field mịn hơn giảm răng cưa của lưới, không tạo độ dày/chi tiết chưa quan sát. Ghi rõ cấu hình khi so với baseline lưới32; không quy mọi thay đổi 3D cho riêng phân đoạn.

Sau phân đoạn, 100% chỉ là tiến trình. Mesh tab3 vẫn thuộc lượt trước cho đến khi tái tạo mới. Studio thông báo điều đó trong vùng trạng thái hiện có; giữ nguyên bố cục/thứ tự ba tab. Report và mesh mới đã kiểm tra là bằng chứng lượt hoàn tất.

Bộ xem orthographic dùng ray intersection để lấy mặt gần nhất tại mỗi pixel, thay cách xếp tam giác theo độ sâu trung bình. Giữ camera, màu xanh và ánh sáng hiện tại; không làm trơn/sửa hình học. Ảnh xem được cache theo kích thước/góc xoay, raster hiển thị giới hạn cạnh dài 1000 px nhưng toàn bộ tam giác vẫn tham gia kiểm tra che khuất. Mesh PLY/OBJ và số đo không bị thay bởi bộ xem.

## Tinh chỉnh viền trên phiên B-TOGE đã hiệu chuẩn

Dùng các thư mục đầu ra mới. Ví dụ này cần phiên đã nhập ở `$scan` và kết quả học 192 px ở `$coarse` (gồm training_report.json, checkpoint và studio_session). Chỉ dùng dữ liệu có sẵn. Đặt hai biến đầu theo đường dẫn trên máy.

```bash
scan=outputs/experiments/btoge_single_canister_20261220/session
coarse=outputs/experiments/btoge_scene_adaptation_hd_20261220
run=outputs/experiments/contour_replay
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/adapt_public_scene.py --source "$scan" \
  --initial "$coarse/transparent3d_mask_public_scene.pt" --out "$run/detail" \
  --steps 500 --size 256 --detail --device cpu
.venv/bin/python scripts/combine_scene_masks.py "$coarse" "$run/detail" "$run/fused"
raw="$run/fused/studio_session"
.venv/bin/python scripts/run_material_scan.py "$raw" \
  --checkpoint "$raw/segmentation_model/transparent3d_mask_contour.pt" \
  --reference-labels "$scan" --iterations 300 --config configs/btoge_adapted_cpu.yaml \
  --device cpu --prepare-only
session="$run/refined/studio_session"
.venv/bin/python scripts/prepare_contour_support.py "$raw" "$session"
.venv/bin/python scripts/run_material_scan.py "$session" \
  --checkpoint "$session/segmentation_model/transparent3d_mask_contour.pt" \
  --reference-labels "$scan" --iterations 300 --config configs/btoge_adapted_cpu.yaml \
  --device cpu --prepare-only
.venv/bin/python scripts/run_material_scan.py "$session" \
  --checkpoint "$session/segmentation_model/transparent3d_mask_contour.pt" \
  --reference-labels "$scan" --iterations 300 --config configs/btoge_adapted_cpu.yaml \
  --device cpu --fit-prepared
.venv/bin/python project.py evaluate --mesh "$session/reconstruction/mesh.ply" \
  --reference "$scan/reference.ply" --out "$run/surface.json"
```

Mở thư mục `$session` trong Studio. Để trống đường dẫn checkpoint chọn tay để Studio dùng model của phiên. Tab 2 hiển thị dự đoán đã sửa theo nhiều góc, tab 3 đọc mesh đã lưu. Tệp `objects/object_01_points.ply` chỉ chứa mẫu điểm trên mặt. Dùng `mesh.ply` để xem đầy đủ tam giác. Tạo bản sao khi muốn so sánh lượt tối ưu khác.

### Các bước xử lý và giới hạn

1. MaskNet học tiếp với nhãn phủ theo diện tích pixel, tăng trọng số đều ở hai phía đường viền. Lượt kết hợp lấy trung bình xác suất từ hai độ phân giải và ảnh lật ngang sau khi đưa về cùng tọa độ. Chỉ đăng ký khi validation đạt ít nhất mức tốt hơn của hai model. Lưu hai bộ trọng số tự học cùng checkpoint của phiên. Nhãn train và validation có nguồn từ phép chiếu mẫu quét của nhà phát hành.
2. Tạo thể tích từ mask dự đoán ở các góc dùng cho hình học. Với điểm world X theo mét, tính (x,y,z) = R X + t, chiếu qua K, lấy khoảng cách có dấu tới viền theo pixel rồi nhân với z / sqrt(fx fy). Đây là xấp xỉ khoảng cách ngang tia. Dùng trung bình ba giá trị quanh phân vị 96% để hạn chế ảnh hưởng của góc nhận thiếu. Bỏ phiếu ngoài ảnh và pixel không quan sát được. Chiếu thể tích này về từng góc. Giữ dự đoán trong dải biên 3 pixel, bù vùng thiếu sâu bên trong và loại phần thừa ở xa. Hỗ trợ này chỉ áp dụng cho bản sao cùng nguồn, cùng pose, ROI và model. Khi thay đầu vào, tạo lại từ phiên dự đoán mới.
3. Tối ưu Transparent3DSDF từ mask đã sửa. Nếu bật `refine_calibrated_contours`, cần ít nhất 24 hướng train đã hiệu chuẩn, khoảng trống phương vị tối đa 90° với dung sai số 2°. Dùng biên thể tích từ SDF để tính lại trường đồng thuận trên lưới đẳng hướng. Khi mặt SDF tự giao, bỏ phần khoảng cách có dấu của mesh đó. Chỉ làm ổn định tiết diện nếu nhiều lát liên tiếp gần tròn quanh cùng trục đứng. Giả thiết này có thể làm mất gờ nhỏ. Kiểm tra riêng vật có quai, vòi và chi tiết bất đối xứng.
4. Marching Tetrahedra trích bề mặt trên các ô đổi dấu. Khi có trên 40.000 tam giác, dùng phép giảm tam giác theo sai số bậc hai của Open3D. Chỉ nhận kết quả kín, không tự giao, giữ số thành phần và tăng IoU chiếu lại trên góc train lấy mẫu cách hai pixel. Xem `contour_refinement` trong report.json để biết quyết định và bước lưới. Checkpoint lưu thêm bề mặt đã nhận để khôi phục đúng bằng mesh_from_checkpoint. Lưới học SDF và lưới tinh chỉnh có bước riêng.
5. Tập giữ riêng không góp phiếu tạo thể tích hay cập nhật SDF. Đã xem các góc này trong quá trình phát triển. IoU chiếu với chính mask đã sửa có phụ thuộc hình học giữa các góc. Cần so với nhãn tham chiếu và đo khoảng cách bề mặt độc lập với phép chiếu. Hình chiếu không quyết định được hốc khuất, bề dày hay mặt dưới. Pose D455 cầm tay không đủ điều kiện vào bước tinh chỉnh dành cho pose đã hiệu chuẩn.

Để tinh chỉnh lại từ một lần chạy đã lưu khi bản SDF gốc chưa qua bước tinh chỉnh, dùng lệnh sau. Lệnh xác minh đầu vào, trọng số, mesh khôi phục và cách chia góc trước khi ghi vào phiên mới. Nếu mesh mới không qua kiểm tra, lệnh dừng và giữ nguyên phiên gốc.

```bash
.venv/bin/python scripts/refine_calibrated_scan.py "$session" "$run/reexport/studio_session"
```

Bước này chỉ dành cho phiên hai model có hỗ trợ đa góc và không dùng điểm depth nội vật. Khi phát hiện tự giao nhưng các cạnh và đỉnh vẫn tạo đa tạp kín, bước tinh chỉnh lấy giới hạn tìm kiếm từ mesh cũ rồi dựng trường mới bằng các đường bao dự đoán. Với trường hợp này, tệp SDF lưu cả mạng đã học và mặt xuất riêng. Chỉ số số bước, đường cong loss và thời gian tối ưu thuộc lượt SDF ban đầu. Các lần tối ưu lại có thể khác do tính toán dấu phẩy động song song. Giữ nguyên checkpoint nếu cần đối chiếu đúng mesh đã báo cáo.
