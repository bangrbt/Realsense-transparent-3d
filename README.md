# realsense-transparent-3d

Dự án dựng hình học ngoài từ nhiều ảnh RGB đã biết tư thế camera. Depth RealSense bổ sung số đo ở những vùng có tín hiệu bề mặt phù hợp. Chương trình xuất mesh PLY/OBJ và đám mây điểm lấy mẫu trên mesh.

## Làm việc trong nhóm

| Người phụ trách | Vai trò | Nhánh làm việc |
|---|---|---|
| Chủ repo `bangrbt` | Quản lý repo, phát triển và review | `work/bangrbt` |
| Kiều Minh Dũng | Phát triển và review | `work/kieu-minh-dung` |
| Đỗ Việt Anh | Phát triển và review | `work/do-viet-anh` |

`main` lưu phiên bản dùng chung. Mỗi người chỉnh sửa và đẩy code trên nhánh của mình, sau đó mở pull request vào `main`. Mỗi pull request cần ít nhất một thành viên khác có quyền ghi phê duyệt và hoàn tất các trao đổi review trước khi merge. Code thay đổi sau khi được duyệt cần được review lại. Quy tắc bảo vệ `main` áp dụng cho cả chủ repo và chặn force push cùng thao tác xóa nhánh.

Chủ repo mời hai thành viên bằng username GitHub tại **Settings → Collaborators**. Thành viên nhận lời mời trước khi push nhánh và phê duyệt pull request của nhóm.

Sau khi clone, chuyển sang nhánh của mình trước khi chỉnh sửa. Ví dụ dành cho Kiều Minh Dũng.

```bash
git clone https://github.com/bangrbt/Realsense-transparent-3d.git
cd Realsense-transparent-3d
git switch work/kieu-minh-dung
```

Trước mỗi lần làm việc, cập nhật nhánh và ghép thay đổi mới từ `main`.

```bash
git pull --ff-only
git fetch origin
git merge origin/main
```

Sau khi sửa và kiểm tra, commit các tệp liên quan rồi đẩy nhánh hiện tại.

```bash
git status
git add src/ configs/ tests/
git commit -m "Mo ta thay doi"
git push
```

Điều chỉnh danh sách tệp trong `git add` theo phần mình đã sửa. Trên GitHub, mở **Pull requests → New pull request**, chọn **base `main`** và **compare nhánh của mình**, mô tả thay đổi, ghi kết quả kiểm thử và chọn một người khác review. Người tạo pull request xử lý góp ý, xung đột và đẩy các bản sửa vào cùng nhánh. Khi đủ điều kiện, merge pull request. Các nhánh `work/` được giữ để tiếp tục làm việc và có thể nhận cập nhật bằng các lệnh đồng bộ ở trên.

## Cài đặt sau khi clone

Môi trường đã thử là Ubuntu 22.04 và Python 3.10. Chạy các lệnh dưới đây trong thư mục repo vừa clone.

```bash
sudo apt-get update
sudo apt-get install -y python3-venv libgl1 libegl1 libxcb-cursor0 libxkbcommon-x11-0
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

Repo gồm `src/`, `scripts/`, `configs/`, `tests/`, `requirements.txt`, `README.md` và `.gitignore`. Dữ liệu quét, ảnh kết quả, trọng số mô hình và thư viện bên thứ ba được lưu riêng trên máy người chạy. Các kiểm thử dùng phiên quét thật sẽ tự bỏ qua khi thiếu dữ liệu cục bộ.

Chạy kiểm thử và tạo một phiên quét mô phỏng bằng CPU, không cần camera hoặc tải trọng số.

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/test_synthetic_360.py --save-scan data/scans/demo_360_glass
.venv/bin/python scripts/10_reprocess_scan.py --scan-dir data/scans/demo_360_glass --classical-only
```

Mở Studio bằng lệnh dưới đây. Sau khi tạo dữ liệu mô phỏng, có thể mở `data/scans/demo_360_glass` từ giao diện để xem thử. Khi thử dựng bằng dữ liệu mô phỏng mà chưa tải mô hình, tắt **Tách đường bao bằng SAM 2.1**.

```bash
.venv/bin/python scripts/run_studio.py
```

Để phân đoạn ảnh thật bằng SAM 2.1, tải mô hình một lần khi có mạng. Trọng số được lưu tại `models/`. Có thể chạy bằng CPU hoặc GPU CUDA tùy máy.

```bash
.venv/bin/python scripts/download_sota_models.py --sam2-only
```

Với chế độ ước lượng từ một ảnh, tải thêm Depth Anything V2 bằng `.venv/bin/python scripts/00_download_models.py`. Nhánh stereo IR tùy chọn dùng `scripts/download_sota_models.py` để tải thêm mã Fast-FoundationStereo vào `third_party/` và trọng số vào `models/`; cài phụ thuộc theo hướng dẫn của thư viện đó trước khi dùng nhánh này.

Khi test với D455/D435i, kết nối camera qua USB 3 rồi chạy `.venv/bin/python scripts/01_check_d455.py`. Nếu hệ thống báo lỗi quyền USB, quản trị viên cần cài quyền udev RealSense. Các ảnh mẫu của phiên quét cũ cần được chia sẻ riêng trong nhóm.

## Quét bằng camera cố định và bàn xoay

```bash
.venv/bin/python scripts/run_studio.py
```

1. Mở phiên mô phỏng đã tạo hoặc kết nối camera và đặt trên chân máy. Bắt đầu với D455 ở khoảng **0,52–0,85 m** và D435i ở **0,28–0,55 m**, tính từ camera tới phần gần nhất của vật. Đây là khoảng thử cho thiết lập trong dự án. Kiểm tra cả vật và mã ArUco có nằm trọn trong ảnh. [Datasheet RealSense D400](https://realsenseai.com/wp-content/uploads/dlm_uploads/2025/08/Intel-RealSense-D400-Series-Datasheet-August-2025.pdf)
2. Chọn **Xoay vật cùng ArUco Ring 360°**. Xuất bảng A4 từ Studio hoặc chạy `.venv/bin/python scripts/02_generate_board.py`. In đúng tỷ lệ, đo cạnh ô 28 mm, rồi cố định bảng và vật trên cùng bàn xoay. Mã giúp tính trực tiếp tư thế và tỷ lệ ở từng góc. Với vật rộng hoặc cao, đo vật và chỉnh `board.roi_radius_m` và `board.roi_z_max_m` trước khi quét.
3. Đặt nền mờ cố định và chiếu sáng tán xạ để toàn bộ đường viền kính hiện rõ. Có thể **Chụp nền trống** trước khi đặt vật. Giữ phơi sáng, ánh sáng và bố cục ổn định trong mỗi vòng. Xoay khoảng **15° mỗi lần**, dừng rồi bấm **Space**. Có thể bật **Tự chụp** để lấy các hướng mới trong vòng đầu. Để thấy miệng và vai vật, có thể thu thêm một vòng từ vị trí camera cao hơn với cùng bảng và vị trí đặt vật. Dùng Space ở vòng bổ sung.
4. Nếu chưa có bảng, chọn **Cam cố định – Xoay vật theo nấc 360°**, khoanh vật trọn vẹn và căn trục bàn đi qua chân vật trước ảnh đầu. Chọn số góc và chiều xoay rồi xoay đúng mỗi nấc, chẳng hạn 24 ảnh ở 15°. Tư thế ở chế độ này dựa trên góc đặt trước. Chụp theo chu kỳ chỉ phù hợp khi chuyển động bàn xoay được đồng bộ.
5. Bấm **Chạy tái tạo mô hình 3D**. Chọn **Mây điểm Vật 3D** để xem hình học tái tạo. Chế độ **Mây điểm Ảnh chụp (Thô gốc)** hiện số đo của cảm biến, kể cả nền nhìn xuyên kính. Mở từng ảnh đã xử lý để xem mặt nạ và depth chiếu từ mesh. Ảnh mới được lưu trong `data/scans/` khi chụp bằng camera thật ở chế độ đa góc.

Chế độ một góc vẫn có thể xem nhanh ước lượng bề mặt hoặc dựng theo giả thiết tròn xoay. Dùng nó cho bản xem trước. Các phiên cũ có `pose_source: background_pnp` vẫn mở được để dựng lại từ lịch sử tư thế.

## Xử lý lại và đánh giá

```bash
.venv/bin/python scripts/10_reprocess_scan.py \
  --scan-dir data/scans/TEN_PHIEN_DA_QUET \
  --out-dir outputs/kiem_tra_chai
```

Công cụ dùng SAM 2.1 khi có trọng số, hoặc có thể dùng `--classical-only` để thử tách từ tín hiệu ảnh cổ điển. Với kính yếu tương phản, kiểm tra mask trước khi đánh giá mesh. `--masks-dir` nhận PNG nhị phân cùng kích thước ảnh, có tên theo `stem` trong `frames.json`. Chỉ cần cung cấp các mask muốn thay thế. Ảnh gốc và tư thế đã lưu vẫn giữ nguyên.

`report.json` ghi các góc đã dùng và lý do loại, khoảng trống phương vị lớn nhất, tỷ lệ giao trên hợp của đường bao chiếu lại (IoU), các pixel depth mất hoặc nằm sau bề mặt dự kiến, và số voxel được gọt nhờ depth có đối chứng. `frames_refined.json` lưu tư thế dựng. Trong phiên đa góc, ảnh trong `depth_restored/` chứa bề mặt mesh chiếu về hệ RGB ở vùng vật.

Để đánh giá kích thước thật, đo chiều cao, rộng, đường kính miệng và thành ở các cao độ bằng thước cặp. Với yêu cầu đo bề mặt, dùng mẫu chuẩn CAD hoặc một bản sao được phủ mờ để lấy mesh đối chứng, sau đó tính sai số bề mặt hai chiều (trung vị, P95 và độ phủ ở ngưỡng đã chọn). Nên đo riêng ba trường hợp cùng phiên bản dữ liệu gồm raw TSDF, visual hull và visual hull kèm depth. IoU dùng kiểm tra đường bao. Độ dày, lòng sâu, đáy khuất và độ chính xác theo mm cần số đo đối chứng.

## Thuật toán trong dự án

- Camera thu RGB, depth căn theo RGB và IR nếu thiết bị hỗ trợ. Tư thế được quản lý trong hệ bàn xoay hoặc hệ vật đã lưu. Với phiên camera di chuyển, chương trình chỉ chấp nhận tinh chỉnh tư thế khi sai số đối sánh trên tập kiểm tra giảm và đường bao chiếu của vật khớp hơn.
- SAM 2.1, đường biên RGB, ảnh nền trống hoặc mask đã chỉnh cung cấp đường bao. Bộ dựng xét độ méo ống kính, bỏ ảnh bị cắt hoặc hướng trùng, gộp các trường khoảng cách chiếu từ mặt nạ để dựng visual hull rồi trích mesh bằng Marching Cubes.
- Các điểm raw depth cần thuộc vùng có dấu hiệu đo bề mặt, ở trong đường bao và sát giao điểm đầu tiên với hull. Hai góc nhìn khác nhau phải cùng xác nhận một voxel là khoảng trống thì voxel đó mới bị gọt. Nếu việc tinh chỉnh làm lệch đường bao nhiều, chương trình dùng mesh RGB. Với kính không có số đo tin cậy, kết quả vẫn là visual hull. Chiều dày và lòng sâu của ly không được tự suy từ một giả thiết chung.

## Nghiên cứu và mã nguồn đối chiếu

| Phương pháp | Áp dụng vào dự án |
|---|---|
| Visual hull, Laurentini 1994 | Hình học ngoài từ đường bao đã hiệu chuẩn. Vùng lõm nằm bên trong tất cả đường bao cần thêm quan sát. [Bài báo](https://ieeexplore.ieee.org/document/273735) |
| Wu và cộng sự, *Full 3D Reconstruction of Transparent Objects*, SIGGRAPH 2018 | Gần nhất với bố trí bàn xoay. Bắt đầu từ space carving rồi tối ưu mesh bằng các đường tia khúc xạ đo với màn hình mẫu. Phù hợp thử với vật đặc và chỉ số khúc xạ đã biết. [Bài báo và thiết lập](https://vcc.tech/research/2018/FRT) |
| So sánh đo lường D415/D455/L515, Sensors 2021 | So sánh mesh hai mẫu chuẩn ở khoảng gần 0,5 m bằng cảm biến cố định và xoay mẫu. Đây là đối chứng cho cách bố trí và đo sai số trên mẫu đục. [Bài báo](https://www.mdpi.com/1424-8220/21/22/7770) |
| GW-Depth, TPAMI 2023 | Thu RGB-D của kính phẳng với D455 và Azure Kinect, dùng đường biên và mặt phẳng lân cận để suy depth kính. Dữ liệu và mã dùng cho kính phẳng; chai cong và lòng ly cần ràng buộc hình học khác. [Bài báo](https://orca.cardiff.ac.uk/id/eprint/161953/), [Mã nguồn](https://github.com/ViktorLiang/GW-Depth) |
| Cai và cộng sự, *Consistent Depth Prediction*, ICCV 2023 | Thử trên D435i, dự đoán depth nhất quán giữa nhiều ảnh rồi ghép bằng ElasticFusion. Bài báo cho thấy ghép các depth map đơn ảnh có thể lệch hình học dù từng ảnh trông hợp lý. [Bài báo](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Consistent_Depth_Prediction_for_Transparent_Object_Reconstruction_from_RGB-D_Camera_ICCV_2023_paper.pdf) |
| ClearGrasp và TransCG | Hai baseline bổ sung depth trên RGB-D. ClearGrasp dự đoán pháp tuyến và biên che khuất, TransCG có dữ liệu D435 và L515. Dùng để so sánh độ sâu mặt trước giữa các góc. [ClearGrasp](https://github.com/Shreeyak/cleargrasp), [TransCG](https://github.com/galaxies99/transcg), [Thông tin cảm biến TransCG](https://graspnet.net/transcg) |
| NeTO, ICCV 2023 | Dựng vật trong suốt **đặc** bằng mô hình SDF và tia khúc xạ có xét tự che khuất. Cần bộ ảnh và dữ liệu tia khúc xạ phù hợp. [Bài báo](https://arxiv.org/abs/2303.11219), [Mã nguồn](https://github.com/xxlong0/NeTO) |
| TNSR, CVPR 2024 | Tinh chỉnh một bề mặt khởi tạo từ RGB đa góc bằng mô hình phản xạ và khúc xạ. Mã nguồn chính thức dùng quy trình huấn luyện hai bước. Là phương án thử khi cần cải thiện vùng lõm. Với camera cố định và bàn xoay, cần kiểm soát nền và ánh sáng vì các thành phần này chuyển động tương đối trong hệ vật. [Bài báo và thiết lập](https://tnsr.rios.ai/), [Mã nguồn](https://github.com/rios/TNSR) |
| Neural SDF có tham số chiều dày, IEICE 2025 | Dành cho vật rỗng trong suốt, có thử trên kính thật. Mô hình giả sử chiều dày thành đồng đều. Phù hợp làm hướng thử riêng khi cần dựng cả mặt trong và ngoài của ly. [Bài báo](https://search.ieice.org/bin/summary.php?abst=j&category=D&id=j108-d_11_626&lang=E&year=2025) |

Các nghiên cứu khúc xạ ở trên dùng những thiết lập thu ảnh riêng. Để cải thiện lòng ly với D455 hiện có, phép thử đầu tiên là quét cùng hình học ở hai cao độ với bảng định vị và lấy bản đối chứng phủ mờ. Nếu cần dựng nguyên trạng kính, thu thêm ảnh màn hình họa tiết đã hiệu chuẩn để có quan sát về khúc xạ. D435i cho phép bố trí gần hơn cho vật nhỏ, nhưng đổi cảm biến stereo không loại bỏ hiện tượng đo xuyên kính. [Tài liệu RealSense](https://github.com/realsenseai/university-resources/blob/master/level-1-beginner/faq.md)

## Các công cụ kiểm tra

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/test_synthetic_360.py
.venv/bin/python scripts/01_check_d455.py
```

Các script `03_capture_rgbd.py`, `04_restore_depth.py` và `05_reconstruct_360.py` hỗ trợ quy trình ArUco chạy từng bước. `05_reconstruct_360.py --compare-raw` xuất thêm bản TSDF từ raw depth để đối chứng. Với phiên đã lưu từ Studio, dùng `10_reprocess_scan.py` để dựng và ghi báo cáo trong một lần chạy.
