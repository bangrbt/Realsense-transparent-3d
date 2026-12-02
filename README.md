# Transparent 3D — mô hình do nhóm tự xây

Dự án cho môn **Xử lý ảnh và Thị giác robot**, tái tạo hình học ngoài của vật trong suốt với RealSense D455/D435i. Phần mềm được viết lại trong `transparent3d/`. Không dùng mạng hoặc trọng số có sẵn. Không có tải checkpoint tự động.

**RGB + ArUco/PnP → phân đoạn tự viết / nhãn tay / mạng tự huấn luyện → ObjectSDF → Marching Tetrahedra → renderer PyTorch tự viết → tối ưu đa góc → mesh và đám mây điểm.** Raw depth được lưu để phân tích hiện tượng xuyên kính, không dùng làm bề mặt chuẩn.

## Những gì nhóm tự triển khai

| Thành phần | Cách thực hiện |
|---|---|
| Phân đoạn cổ điển | Trừ nền LAB có bù lệch phơi sáng, Canny, Sobel, ngưỡng, hình thái học, contour/hole và GrabCut ước lượng GMM từ chính ảnh đang xử lý |
| `GlassMaskNet` | Mạng encoder/decoder nhỏ tự viết với 5 kênh RGB+Canny+khác nền, Conv/ReLU/pooling/upsampling; mọi trọng số bắt đầu ngẫu nhiên |
| `ObjectSDF` | MLP 3 lớp tuyến tính, Fourier coordinates, dự đoán SDF và dịch chuyển lưới; học riêng cho từng cảnh từ mask đa góc |
| Marching Tetrahedra | Tự tạo lưới, bảng trường hợp từ dấu SDF, nội suy zero-crossing và định hướng mặt |
| Renderer | Tự raster hóa hợp tam giác, xác định contour và tính gradient qua khoảng cách đến cạnh, bằng tensor PyTorch trên CPU/CUDA |
| Thị giác robot | Bảng ArUco theo mét, PnP/RANSAC, lỗi chiếu lại, hệ tọa độ, chiếu phối cảnh và đánh giá hình học |

OpenCV, PyTorch, RealSense SDK và Open3D là **thư viện nền tảng**. Dự án không phụ thuộc thư viện model zoo hay renderer ngoài. Các mạng, trọng số tải sẵn và toàn bộ mã cũ đã chuyển vào `archive/before_scratch_20261202/` để khôi phục khi cần; bản đang chạy không import thư mục đó. `data/` và `outputs/` cũ được giữ. Thư mục lưu trữ, dữ liệu và checkpoint không đưa lên Git.

## Cài và chạy

Ubuntu 22.04/Python 3.10 là môi trường đã kiểm tra. CUDA dùng các phép toán có sẵn của PyTorch; không cần biên dịch renderer hay cài CUDA Toolkit cho dự án.

```bash
python3 project.py setup
python3 project.py doctor --device cuda --camera
python3 project.py studio
```

Nếu driver CUDA lỗi, có thể thử `sudo bash scripts/repair_cuda_uvm.sh` khi module UVM không có tác vụ sử dụng. Bộ kiểm tra phải xác nhận gradient renderer hoạt động. Chọn `--device cpu` tường minh khi muốn kiểm tra CPU. Không tự chuyển sang CPU khi đã yêu cầu CUDA.

Các thư viện hệ thống cần cho GUI có thể cài bằng `sudo apt-get install python3-venv libgl1 libegl1 libxcb-cursor0 libxkbcommon-x11-0`. `project.py` tự dùng `.venv` của dự án khi có.

## Quy trình với camera thật

1. Xuất bảng bằng `python3 project.py board`, in A4 **100% Actual size**, kiểm tra thanh 100 mm và cạnh marker 28 mm. Kích thước phải khớp `configs/default.yaml`.
2. Cố định camera hướng vào vật trên bàn. Với D455 bắt đầu ở khoảng 0,5–0,8 m và đảm bảo cả vật cùng các marker nằm trọn ảnh. Vật phải cố định cùng bảng khi quay.
3. Mở Studio, kết nối camera, chụp **nền trống** trước khi đặt vật. Giữ camera và ánh sáng ổn định. Khi nền trống có pose bảng, chương trình dùng homography `H = K[r1 r2 t]` để đăng ký phần bảng giấy khi quay, giữ nền phòng đứng yên; nền tham chiếu được lưu riêng theo view. Điều chỉnh ROI vật lý theo cm, khoanh ROI RGB nếu cần. Không đổi cấu hình camera giữa một phiên.
4. Quay vật cùng bảng khoảng 10–15° mỗi lần và bấm Space. Chỉ view có đủ marker và lỗi chiếu lại nhỏ mới được lưu. Cần ≥3 hướng độc lập; nên thu đủ vòng và thêm cao độ để giảm vùng khuất.
5. Ở tab phân đoạn, chọn từng ảnh, chạy **Tách bằng XLA**, dùng **Tô vật/Xóa nền** sửa thân kính, quai và lỗ thật rồi **Lưu nhãn đã kiểm tra**. Mask tự động có thể sai với kính yếu tương phản; kiểm tra trước khi đánh giá hình học.
6. Bấm tái tạo. Model SDF được khởi tạo lại và tự học từ các mask/pose của phiên này. Mesh hiện trong tab 3; kéo chuột để xoay. File nằm ở `PHIEN_QUET/reconstruction/`.

Nếu không có nền trống, XLA dùng tương phản cục bộ và contour; độ tin cậy thường thấp hơn. Trừ nền không giải được mọi trường hợp kính và nền biến đổi. Nhãn tay là nguồn kiểm chứng thiết yếu. Dùng **Phiên mới** trước khi đổi vật hoặc thư mục; dữ liệu cũ vẫn được giữ. Các ảnh/pose cũ vẫn mở được để gán nhãn lại; chương trình không tự dùng mask do các model cũ tạo ra.

## Huấn luyện mô hình phân đoạn riêng

Kiểm tra toàn bộ quy trình huấn luyện từ đầu bằng ảnh mô phỏng do chính dự án sinh, không tải dataset hay trọng số.

```bash
python3 project.py train --synthetic 512 --epochs 40 --device cuda \
  --out models/glassmask_procedural.pt
```

Ảnh mô phỏng chỉ dùng warp nền, tint và đường biên để minh họa trong suốt, chưa mô phỏng quang học đầy đủ. IoU validation trên ảnh mô phỏng **không phải** độ chính xác trên kính D455 thật. Checkpoint minh họa hiện tại được tạo từ trọng số ngẫu nhiên, không phải model tải sẵn.

Để huấn luyện với ảnh thật, gán nhãn bằng GUI trên nhiều vật/phiên. Chọn các phiên train và validation khác nhau, tốt hơn nữa là giữ riêng vật thể kiểm tra.

```bash
python3 project.py dataset \
  --train-scenes data/scans/PHIEN_A data/scans/PHIEN_B \
  --validation-scenes data/scans/PHIEN_C --out data/training
python3 project.py train --dataset data/training --epochs 100 --device cuda \
  --out models/glassmask_real.pt
```

Bộ gom dữ liệu chỉ nhận nhãn `manual` đã được người dùng kiểm tra, chặn trùng phiên và trùng ảnh giữa hai phần. `labels.json` lưu nguồn nhãn, `split.json` lưu danh sách train/validation. Nhãn tự tạo có nguồn `synthetic_ground_truth`. Kết quả cùng vật ở nhiều góc chưa chứng minh tổng quát hóa sang vật mới.

Mạng dùng BCE-with-logits + Dice, lưu checkpoint tốt nhất theo validation cùng CSV/report. Mọi lần `train` đều bắt đầu từ trọng số ngẫu nhiên. Có thể chọn checkpoint của nhóm trong Studio hoặc truyền `--mask-model` khi dựng. Nhãn tay được ưu tiên, không bị mạng tự ghi đè.

## Tái tạo, kiểm chứng và dùng lại model SDF

Chạy toàn quy trình không cần camera: tự tạo RGB có hiệu ứng trong suốt đơn giản, phân đoạn bằng XLA, học SDF và so với hai khối hộp chuẩn.

```bash
python3 project.py demo --device cuda --iterations 1500 --grid 20 \
  --image-size 96 --out outputs/demo_scratch
```

Thêm `--gt-masks` để chỉ kiểm tra hình học bằng mask chuẩn. Khi đó không đánh giá mạng phân đoạn. Tái tạo dữ liệu thật và xuất lại model đã học:

```bash
python3 project.py reconstruct data/scans/TEN_PHIEN --device cuda \
  --out outputs/ket_qua
python3 project.py reconstruct data/scans/TEN_PHIEN --device cuda \
  --mask-model models/glassmask_real.pt --out outputs/ket_qua_mang_rieng
python3 project.py export outputs/ket_qua/scene_sdf.pt --resolution 40 \
  --device cuda --out outputs/mesh_luoi_day_hon.ply
python3 project.py evaluate --mesh outputs/ket_qua/mesh.ply \
  --reference /DUONG_DAN/mau_chuan.ply --out outputs/ket_qua/evaluation.json
```

Pose từ ArUco, hiệu chuẩn robot hoặc dữ liệu chuẩn mới được nhận mặc định. `--allow-estimated-poses` chỉ dành cho thí nghiệm với pose ước lượng; không coi là hiệu chuẩn chuẩn. Không ghép nhiều world frame trong một lần dựng.

Để thử lưới dày hơn sau khi mask/pose đã đúng, thêm `--grid 40 --image-size 144 --iterations 3000`; đây là cấu hình đã chạy kiểm chứng trên CUDA với dữ liệu mô phỏng.

`--masks-dir` chỉ nhận mask được cung cấp tường minh. Người dùng phải kiểm tra nguồn; chương trình không khẳng định mask bên ngoài là nhãn chuẩn. Để đối chứng loss, lặp lại cùng dữ liệu với `--no-envelope`, `--no-eikonal`, giữ nguyên số bước, lưới, seed và nguồn mask. `contour_weight` trong YAML là thí nghiệm phụ của nhóm, mặc định 0 để giữ objective hình học theo bài báo.

File kết quả:

- `scene_sdf.pt`: model **ObjectSDF của cảnh này**, gồm trọng số tự học, tâm/tỉ lệ mét và cấu hình; có thể trích lưới mới bằng `export`.
- `mesh.ply`, `mesh.obj`, `points.ply`, `objects/`: mesh, đám mây điểm và các thành phần rời, mỗi thành phần 10000 điểm.
- `features/`: Canny, Sobel, khác nền, ngưỡng, mask và overlay để giải thích bước XLA.
- `reprojections/`: đường bao quan sát và mesh chiếu lại trên RGB.
- `loss.csv`, `iou.csv`, `optimization.png`, `report.json`: loss, envelope, IoU huấn luyện, nguồn mask, thiết bị, mesh kín/tự giao và cấu hình.
- `evaluation.json`: khoảng cách điểm–tam giác hai chiều theo mm, trung vị, P95, precision/recall/F-score ở 1/2/5 mm, không tự căn chỉnh hoặc đổi tỉ lệ để che sai hiệu chuẩn.

IoU đường bao cao chưa chứng minh đúng theo mm. Mẫu chuẩn phải độc lập và cùng hệ tọa độ/đơn vị, ví dụ CAD hoặc bản sao được phủ mờ để quét đối chứng. Raw depth đo xuyên kính không phải ground truth. Silhouette chưa xác định duy nhất chiều dày, lòng ly hoặc vùng lõm khuất. Tăng lưới chỉ tăng độ phân giải biểu diễn, không tự thêm thông tin quan sát.

## Liên hệ TORM và nội dung môn học

Tham khảo [TORM, Qiao và cộng sự, DOI 10.1109/LRA.2025.3632680](https://doi.org/10.1109/LRA.2025.3632680), PDF người dùng cung cấp. Phần hình học theo ý tưởng cầu bao → MLP dự đoán SDF/dịch chuyển → zero-crossing trên lưới tứ diện → render silhouette → tối ưu:

- Eq. 2: `mean((M_render - alpha(t) * M_target)^2)` không cân bằng/trọng số pixel.
- Eq. 3: alpha giảm tuyến tính từ 3 đến 1 trong 65% số bước; các con số là lựa chọn của nhóm vì bài báo không công bố đủ siêu tham số.
- Eq. 4: Eikonal lấy gradient **SDF liên tục của mạng** tại điểm zero-crossing bằng autograd, với `create_graph=True`.
- Eq. 5: tổng mask loss theo các view được chọn và Eikonal có hệ số.

**Khác với bài báo**: nhóm thay toàn bộ khối phân đoạn semantic bằng xử lý ảnh/mạng tự huấn luyện, tự viết renderer khoảng cách contour và không dùng bộ dự đoán gắp có sẵn. Renderer là surrogate có quyết định visibility rời rạc, không phải đạo hàm raster chính xác. Đây là dự án phát triển từ phương pháp TORM, không phải tuyên bố tái lập nguyên bản hay kết quả của tác giả. Không có lệnh điều khiển robot vật lý.

Khi báo cáo môn học, giải thích và đối chứng được từng bước: lọc/biên/ngưỡng/hình thái/đồ thị → dữ liệu gán nhãn → huấn luyện CNN từ đầu → camera/PnP/lỗi chiếu → hệ tọa độ mét → phép chiếu đa góc → trường SDF/gradient → trích mặt → sai số hình học. Ma trận `T_cam_from_world` biến đổi từ bàn/vật sang camera OpenCV; world có z hướng lên, camera có z hướng trước. Để liên hệ robot cần hiệu chuẩn riêng world→robot, không lấy trực tiếp tọa độ camera làm tọa độ robot.

## Kiểm thử và làm việc nhóm

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests -v
```

Các kiểm thử gồm: không import model zoo/tải pretrained, pose/PnP với marker tự dựng, union raster/gradient, tính kín của tứ diện, công thức loss, huấn luyện SDF cải thiện từ cầu, khôi phục model của nhóm, nhãn không rõ nguồn bị từ chối và thao tác gán nhãn/capture. Kiểm thử CUDA cần quyền truy cập GPU trên máy.

| Thành viên | Nhánh |
|---|---|
| Chủ repo `bangrbt` | `work/bangrbt` |
| Kiều Minh Dũng (`kieudung12`) | `work/kieu-minh-dung` |
| Đỗ Việt Anh | `work/do-viet-anh` |

Mỗi người sửa trên nhánh riêng, mở pull request vào `main`, có thành viên khác review. Chỉ đẩy mã, cấu hình và kiểm thử. Dữ liệu, checkpoint tự huấn luyện, kết quả và bản lưu mã cũ không đưa lên Git. Mã chính ở `transparent3d/`, chỉ một điểm chạy là `project.py`; `scripts/run_studio.py` là cầu nối ngắn cho shortcut desktop cũ.
