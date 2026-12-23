# Hướng dẫn đầy đủ Transparent3D

Tab 1 live/replay cập nhật: [Live RGB-D scanning và coverage](live_scan_tab1.md). Ba tab giữ nguyên thứ tự; viewer 3D tích hợp trong Tab 1.

**Cập nhật phân đoạn 23/12/2026:** chủ dự án cho phép mô hình pretrained và yêu cầu giữ mạng tự viết. Đã bổ sung nhánh Grounding DINO Tiny + SAM 2.1 Large chạy cục bộ, crop chi tiết và kiểm tra đề xuất/mask. Sau khi setup, launcher Studio chọn cấu hình mới; cấu hình dự án cũ và checkpoint riêng vẫn dùng được. [Cài đặt, chạy và giới hạn](foundation_segmentation.md). Các mô tả “không dùng pretrained” trong kết quả lịch sử bên dưới chỉ áp dụng lượt thử cũ.

> Cập nhật pilot 22/12/2026: CLI và Tab 3 dùng `reconstruction_service`; baseline chung là learned SDF, auto-router opt-in. YAML/CLI được giữ đúng, không tự ghi đè lịch tối ưu. Hướng dẫn capture 52 góc, metadata/unknown/QC và R0–R3 hiện hành: [glass01_pilot.md](glass01_pilot.md). Các ví dụ cũ dùng ba vòng/72 góc và số liệu lịch sử bên dưới không phải kết quả pilot mới.


Các lệnh bên dưới chạy từ thư mục gốc dự án. Xem [bắt đầu nhanh](../README.md) và [cấu trúc thư mục](WORKSPACE.md).

**Luồng cầm tay cập nhật 19/12/2026:** xem [D455 không nhãn tay](ZERO_LABEL.md) để chạy MaskNet đa nhiệm, BA nền, Auto-QC và đánh giá GT. Mặc định hiện không dùng GrabCut; depth trong vật không tham gia ràng buộc bề mặt (`allow_interior_depth: false`). Các mô tả/số đo GrabCut và depth đa góc bên dưới ghi nhận nhánh thí nghiệm cũ, có thể bật tường minh để đối chiếu. Mô hình thử tổng hợp chưa xác nhận tổng quát trên mọi vật thật.

**Tình trạng dữ liệu ngày 14/12/2026:** các bản tải TransCG/ClearGrasp, dữ liệu đã nhập, checkpoint pilot học từ dữ liệu công khai và đầu ra thử nghiệm liên quan đã được xóa theo yêu cầu chủ dự án. Số liệu bên dưới là ghi chép lịch sử, không có nghĩa các tệp kết quả còn trên máy. Các lệnh tải/nhập dữ liệu chỉ mô tả phương pháp và không được tự thực hiện lại khi chưa có yêu cầu mới rõ ràng. Dữ liệu D455 tự thu, dữ liệu tự sinh và mô hình của các phiên riêng được giữ lại.

Tái tạo vật trong suốt từ **silhouette RGB đa góc, tư thế camera và các mẫu depth được kiểm tra đa góc**, phát triển theo TORM và hướng GeoTrans-SAM2. **Vật đặt cố định trên bàn, camera di chuyển quanh vật.** Ngày 23/12/2026 chủ dự án cho phép linh động dùng ArUco/ChArUco; hiện có [profile pose bảng ArUco và quy trình GeoTrans](GEOTRANS_SAM2.md#12-pose-bảng-aruco-tùy-chọn). Giữ nhánh D455 tracking nền và nguồn pose tay–mắt UR3. Độ chính xác cho vật bất kỳ vẫn cần kiểm chứng.

Đây là đồ án môn **Xử lý ảnh và Thị giác robot**. Trọng tâm là giải thích và kiểm chứng từng bước xử lý ảnh, hình học camera, hệ tọa độ và nguồn pose. Transparent3DMaskNet học từ khởi tạo ngẫu nhiên; Transparent3DSDF được tối ưu riêng cho từng cảnh. Nhánh pretrained lưu riêng nguồn, phiên bản và SHA-256, không ghi đè hai mạng của dự án. Nhãn có người xác nhận mới được dùng như nhãn đã duyệt; sự hỗ trợ của pretrained được ghi trong nguồn gốc nhãn.

```mermaid
flowchart LR
  A[D455: RGB và depth nền đục] --> B[ORB nền → matching → PnP/RANSAC]
  U[UR3: TCP pose + hiệu chuẩn tay–mắt] --> P[T_camera_from_world]
  B --> G[Pose graph + mặt bàn đo từ depth nền]
  G --> P
  A --> C[Depth lỗi + điểm nhô mặt bàn → đồng thuận đa góc → GrabCut RGB]
  C --> M[Silhouette từng góc]
  P --> S[Transparent3DSDF + biến dạng lưới tứ diện]
  M --> S
  S --> R[Renderer silhouette PyTorch tự viết]
  R --> L[Envelope MSE + Eikonal + ràng buộc bề mặt]
  L --> S
  S --> O[Mesh, điểm bề mặt, thành phần liên thông]
  O --> E[Chiếu kiểm tra ở góc giữ lại + đo với mẫu chuẩn]
```

Depth trên kính có thể xuyên đến nền, mất điểm hoặc cho điểm giả. Depth nền đục đặt hệ tọa độ và tạo landmark camera; phiên bản RGB-D còn chọn các mẫu nằm trên vật, ổn định cục bộ và khớp ít nhất hai góc train khác với baseline ≥5°. Những mẫu này bổ sung loss SDF, không ghép thẳng raw depth thành vật và không lấp depth thiếu. Kiểm tra nhất quán vẫn có thể nhận sai điểm; đây không phải ground truth. `points.ply` lấy mẫu trên mesh, `validated_depth_points.ply` chứa riêng bằng chứng sensor đã qua bộ lọc.

## Quan hệ với bài báo

Q. Qiao và cộng sự, **TORM: Transparent Objects Reconstruction and Manipulation With Multi-View Segmentation**, IEEE RA-L 11(1), 242–249; [DOI](https://doi.org/10.1109/LRA.2025.3632680). Tham chiếu: bản PDF người dùng cung cấp, mục III và IV-A.

| Thành phần | TORM | Triển khai của dự án |
|---|---|---|
| Cách đặt vật/camera | Vật cố định; D455 trên tay máy, camera chụp nhiều góc | Giữ bố trí này; hiện cầm tay, tương lai gắn UR3 |
| Pose thực nghiệm | Động học tay máy sau hand–eye | ORB/SIFT + depth **nền đục** + PnP/pose graph và mặt bàn; nguồn robot tay–mắt riêng |
| Phân đoạn | Grounding DINO → SAM | Mặc định RGB-D đa góc → GrabCut GMM tự đặt seed; nhãn kiểm tra và Transparent3DMaskNet tự huấn luyện là tùy chọn |
| Hình học | MLP ba lớp dự đoán SDF và biến dạng tứ diện | Transparent3DSDF ba lớp, Marching Tetrahedra và trọng số học từ đầu cho từng cảnh |
| Loss | Envelope theo thời gian + Eikonal, Eq. 2–5 | MSE `mean((M_render-alpha*M_target)^2)`, alpha giảm tuyến tính, Eikonal tại mặt zero; mặc định lấy mẫu vùng chứa lưới và nhân trọng số diện tích, có `--full-frame` đối chiếu |
| Renderer | Dựng silhouette khả vi | Mã PyTorch của dự án: raster union và gradient xấp xỉ khoảng cách biên |
| Đánh giá bổ sung | Các thí nghiệm của tác giả | Góc giữ lại không vào tối ưu SDF; mặt chuẩn CAD theo mm; phân tích chất lượng pose/phủ góc |

Bài báo thu **50 ảnh thật 1280×720/cảnh**. Bán cầu bán kính **0,5 m**, 100 góc thuộc bộ dữ liệu **tổng hợp** của tác giả. Khi chụp thật, chọn khoảng cách mà D455 đọc được nền đục ổn định và vật đủ lớn trong ảnh. Thu nhiều độ cao thay vì chỉ một vòng ngang.

Đây là mã dự án tự triển khai theo ý tưởng được trích dẫn; các kiến trúc chi tiết, tham số, renderer và phân đoạn có khác biệt như bảng trên. Phạm vi hiện tại là tái tạo và hệ tọa độ thị giác robot. Phần GraspNet và thực nghiệm gắp của TORM không được triển khai ở đây.

## Cài và chạy

```bash
git clone --branch work/bangrbt https://github.com/bangrbt/Realsense-transparent-3d.git
cd Realsense-transparent-3d
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python project.py doctor --device cuda --camera
.venv/bin/python project.py studio --device cuda
```

Lệnh clone trên lấy nhánh tích hợp của chủ dự án trong thời gian chờ review/merge về `main`. Thành viên chuyển sang nhánh riêng trước khi sửa mã.

Cần PyTorch có CUDA tương thích driver để chạy `--device cuda`. `doctor` kiểm tra phép tính GPU và backprop renderer; chương trình báo lỗi nếu CUDA không hoạt động. Khi cần kiểm tra CPU, chọn `--device cpu` tường minh. Cài đặt không tải checkpoint. OpenCV, PyTorch, SciPy, RealSense SDK, Open3D và Qt là thư viện nền tảng; mã model nằm trong repo.

Renderer tính khoảng cách biên theo các khối pixel/cạnh, chỉ giữ tọa độ pixel và cạnh cho backward rồi tính lại từng khối có giới hạn bộ nhớ. Cách này giữ nguyên giá trị và đạo hàm bậc một của phép tính dense, kể cả việc chia đều gradient khi nhiều cạnh cùng đạt cực tiểu; không lưu toàn bộ đồ thị cho mọi cặp pixel–cạnh. Đạo hàm renderer bậc cao hơn chưa được triển khai và không dùng trong tối ưu hiện tại. Các kiểm tra đối chiếu với phép tính dense, trường hợp đồng khoảng cách và lượng tensor được giữ cho backward.

Trên máy hiện tại có thể chạy trực tiếp:

```bash
cd /home/anhbang/XLA_ML
.venv/bin/python project.py studio
```

## Quét với D455 hiện có

Studio tự chọn cấu hình theo tốc độ USB thực tế mỗi lần kết nối: **USB 3.x → RGB-D 1280×720, 30 fps; USB 2.x → RGB-D 640×480, 15 fps**. Chỉ cần cắm dây và bấm **Kết nối / ngắt D455**, không đổi file cấu hình. Dây hoặc hub có thể khiến cổng USB 3 chỉ thương lượng được USB 2; chương trình dùng tốc độ camera báo về. Nếu cấu hình chính không được SDK hỗ trợ hoặc tốc độ USB không xác định, chương trình thử cấu hình thấp. Cấu hình được chọn hiện trong thông báo kết nối; nội tại, fps, tốc độ USB và nguồn chọn cấu hình được lưu trong `intrinsics.json` khi chụp. Tham số ở `camera.auto_usb_profile` và `camera.usb2_profile`; đặt `auto_usb_profile: false` để yêu cầu đúng `width/height/fps` khi làm thí nghiệm. Chế độ USB 2 có ít chi tiết ảnh hơn; muốn đổi dây/cổng sau khi đã thu ảnh, tạo phiên mới để không ghép các hệ tọa độ hoặc nội tại khác nhau.

1. Đặt bán kính/chiều cao vùng quét đủ chứa **toàn bộ** vật hoặc nhóm vật. Chuẩn bị bàn đục phẳng và nền tĩnh có họa tiết: sách, hộp, giấy có chữ ở ngoài vùng vật. Không cần bảng marker. Nền ít texture hoặc nền cũng bằng kính không phù hợp với chế độ cầm tay.
2. Chọn **D455 cầm tay · nền đục**, kết nối camera. Khi bàn còn trống, bấm **Chọn tâm trên bàn TRỐNG**, rồi bấm điểm sẽ đặt vật. RANSAC fit mặt bàn và đặt world frame theo mét. Không bấm tâm trên thân kính.
3. Đặt vật ở tâm. Từ lúc này giữ **vật và nền cố định**, di chuyển camera chậm quanh vật. Theo dõi trục tọa độ và vùng quét vàng. Nhấn **Space một lần** để lưu góc đầu và bật tự quét. Máy tự chọn ảnh rõ, pose ổn định và hướng mới; **A** bật/tạm dừng tự quét, Space vẫn chụp từng góc. Không đổi bán kính/chiều cao sau khởi tạo; cần phiên mới nếu đổi thể tích.
4. Thu khoảng **72 góc: ba vòng 20° / 40° / 60°, mỗi vòng 24 phương vị**, rồi bổ sung góc khó nếu cần. Di chuyển vị trí camera quanh vật, không chỉ xoay camera tại chỗ. Dừng nhẹ 0,3–0,5 giây mỗi góc. Quay lại vùng nhìn đầu để kiểm tra khép vòng; nếu mất dấu, quay về góc trước, không xoay vật để thay thế.
5. Có thể bấm thẳng **Tái tạo**: mặc định chương trình tự chọn vật trong ROI, đặt viền theo RGB-D đa góc rồi tối ưu 3D, **không yêu cầu đánh nhãn hoặc huấn luyện Transparent3DMaskNet trước**. Muốn xem viền trước, vào tab **Phân đoạn và gán nhãn**, bấm **Tự phân đoạn toàn bộ ảnh**. Các tác vụ chạy ở luồng nền. **Tô vật / Xóa nền → Lưu nhãn đã kiểm tra** là công cụ sửa tùy chọn; nhãn đã xác nhận được giữ nguyên.
6. Bấm tái tạo. GPU chạy Transparent3DSDF và renderer; ORB, PnP, thao tác ảnh OpenCV chạy CPU. Tab 3D xem mesh; kết quả nằm tại `<phiên>/reconstruction/`.

Mask tự động được lưu ở `predictions/`, ảnh phủ màu ở `predictions/overlays/`, thông tin nguồn ở `predictions.json`. Chúng không được tự đánh dấu đã kiểm tra hoặc đưa vào tập nhãn huấn luyện. Bấm thẳng **Tái tạo** cũng tự thực hiện bước phân đoạn và lưu mask trước khi tối ưu. Tái tạo dùng lại mask khi RGB, ROI, nền và phương pháp/trọng số vẫn khớp; thay đầu vào sẽ làm cache hết hiệu lực. Khi phân đoạn hoặc tái tạo, Studio dừng camera để thông báo mất tracking không che tiến trình.

Phân đoạn RGB-D mặc định không trừ trực tiếp ảnh phòng cũ khỏi ảnh có vật. Nhánh trừ/tái chiếu nền vẫn có để đối chiếu (`segmentation.automatic_rgbd: false`); ảnh nền ghép trực tiếp phải cùng góc camera. Không dùng lại ảnh có vật đã chuyển vị trí làm nền sạch. Khi khởi tạo bàn, đưa vật cần quét ra khỏi vùng nhìn rồi mới đặt vào tâm. Giữ vật và nền cố định trong phần chụp có vật.

## Tự chọn vật và đặt viền bằng RGB-D

`automatic_rgbd.py` thực hiện quy trình không đọc nhãn tay, CAD hay trọng số ngoài:

1. Hiệu chỉnh pose cầm tay bằng nền đục trước khi phân đoạn. Mặc định pose graph loại toàn bộ thể tích tìm vật đã chiếu ra ảnh, không cần mask hoặc nhãn tay để khởi động. Lọc nhiễu depth cục bộ, giữ riêng pixel mất depth gốc và pixel bị loại do nhiễu. Tín hiệu gồm vùng mất depth thực sự và các điểm đo nhô khỏi mặt bàn trong ROI; điểm xuyên xuống mặt bàn không được coi là bề mặt vật.
2. Chiếu lưới thô trong world frame vào các góc, giữ vùng được nhiều góc xác nhận để chọn vật. Thay đổi biểu hiện ảnh của kính giữa các góc không được ghép thành điểm đo 3D. Ngưỡng đồng thuận là heuristic, có nhánh chặt hơn khi tín hiệu đo dày để hạn chế ghép nhầm hai vật sát nhau.
3. Dùng vùng 3D đã chọn tạo seed tự động cho GrabCut GMM trên từng ảnh RGB. Các seed foreground còn cần tín hiệu RGB-D độc lập để tránh ép nền giữa hai vật thành foreground. Sau một vòng kiểm tra đa góc, đặt lại biên theo RGB và xuất mask/đường viền.
4. Transparent3DSDF học từ các mask này, K và pose. Mẫu depth bổ sung loss phải qua kiểm tra cục bộ, loại nền, xác nhận bởi ít nhất hai góc train khác và lọc outlier không gian. Thiếu depth hợp lệ thì giữ thiếu, không nội suy bề mặt kính để lấp lỗ.

Các góc giữ lại của bước tối ưu 3D không tham gia dựng đề xuất dùng chung, kể cả vòng tinh chỉnh RGB của đề xuất. Chúng chỉ truy vấn đề xuất và phân đoạn ảnh riêng của mình. Thay đổi RGB/depth/pose của một ảnh làm hết hiệu lực cache liên quan. Mask tự động vẫn ghi `human_reviewed: false`; không tự đưa dự đoán vào tập nhãn thật để huấn luyện mạng.

Trong GUI, vùng phủ màu kèm đường viền hiển thị vật đã chọn. Chức năng xem ảnh chỉ đọc mask đã lưu và kiểm tra tính toàn vẹn; nó không chạy tối ưu đa góc trên luồng giao diện. Khi bấm tái tạo, chương trình kiểm tra lại toàn bộ ngữ cảnh RGB-D và pose. Mặc định **Dùng mạng đã học của phiên** tắt; chỉ bật nếu chủ động muốn dùng model riêng đã huấn luyện từ nhãn của phiên. Mô hình này không bắt buộc cho quy trình RGB-D.

```bash
# Xuất mask, overlay có viền, tọa độ contour và danh sách vật; không thay ảnh/nhãn gốc.
.venv/bin/python project.py auto-segment data/scans/scene_x --device cuda \
  --out outputs/experiments/scene_x_auto
# CLI và GUI tự hiệu chỉnh pose nền cho phiên cầm tay có khởi tạo RGB-D.
# Dùng --pose-file đường_dẫn/refined_frames.json để chỉ định pose sẵn có.
```

`automatic_selection/report.json` ghi góc dùng để dựng đề xuất, nhóm vật và báo cáo lọc depth. Nhiều vật trong ROI có thể được giữ lại; proposal không dùng template chai hay giả định luôn có một vật đặc. Nếu không tìm được thể tích nhất quán, chương trình báo thiếu bằng chứng thay vì tạo một hình đoán và gắn nhãn thành công. Vật chạm biên vùng tìm kiếm cần tăng ROI và quét lại phần bị thiếu.

Khi đọc D455, SDK chạy disparity → spatial filter → depth; tắt lấp lỗ và không tái dùng frame cũ bằng temporal filter khi camera di chuyển. Ảnh `depth_raw/` giữ nguyên, bản lọc lưu riêng ở `depth_filtered/` và được dùng cho tracking. Các lựa chọn bộ lọc dựa trên [tài liệu RealSense](https://dev.realsenseai.com/docs/post-processing-filters/). Khi kết thúc xử lý, Studio giải phóng CUDA cache không còn dùng để tránh giữ gần hết VRAM giữa các phiên.

Kiểm chứng trên dữ liệu hiện có, **không dùng nhãn tay để sinh mask mới**: trên cùng 7 ảnh ly đã được sửa bằng tay, IoU mask tăng từ khoảng **38,5% lên 92,4%** sau quy trình pose nền và phân đoạn hoàn toàn tự động; trên 49 ảnh chai có pose hợp lệ, bản tự động dùng pose đã lưu đạt khoảng **85,6%**. Đây là hai cảnh dùng kiểm tra phát triển thuật toán, chưa xác nhận mọi vật mới hoặc mọi điều kiện ánh sáng. Số đo người dùng cung cấp (ly 118 mm, miệng 65 mm; chai 205 mm) chỉ dùng đánh giá sau tối ưu, không đưa vào loss hoặc scale mesh để khớp.

Các lần tái tạo 1200 bước đã chạy trên CUDA RTX 3060 Laptop, dùng pose nền được hiệu chỉnh rồi tối ưu SDF/pose. Kiểm tra kích thước sau tối ưu; phân biệt rõ nguồn pose và bản đang chọn:

| Vật | Chiều cao đo thật | Chiều cao mesh | Sai số chiều cao tuyệt đối |
|---|---:|---:|---:|
| Ly, bản đang chọn, pose đã lưu | 118 mm | 124,02 mm | 6,02 mm |
| Ly, pose và mask hoàn toàn tự động | 118 mm | 125,41 mm | 7,41 mm |
| Chai, mask tự động, pose đã lưu | 205 mm | 208,85 mm | 3,85 mm |

Đây là sai số **một kích thước**, chưa phải sai số toàn bộ bề mặt. Vùng 10% chiều cao trên cùng của ly có đường kính Feret lớn nhất 69,86 mm, nhưng đại lượng này không tương đương phép đo miệng ly 65 mm; đường kính miệng và độ dày thành chưa được xác nhận. Cùng 7 ảnh kiểm tra, IoU hình chiếu mesh ly tăng từ 35,3% lên 89,9%; kích thước bao giảm từ 183,2 × 191,3 × 126,0 xuống 68,1 × 68,5 × 124,0 mm. Đây là kiểm tra ảnh, không thay cho ground truth 3D.

Giữ riêng thí nghiệm chai tự động: tuy chiều cao tốt hơn, IoU hình chiếu so với 49 nhãn kiểm tra là 85,6%, thấp hơn 89,6% của bản dùng nhãn tay. Vì vậy bản chai đang được chọn không bị thay bằng thí nghiệm này. Phiên ly được cập nhật với bản mới; kết quả cũ và toàn bộ dự đoán cũ được lưu ở `outputs/experiments/automatic_rgbd/cup/baseline_selected_reconstruction/` và `baseline_predictions/`. `outputs/experiments/automatic_rgbd/validation_summary.json` ghi nguồn dữ liệu, phép đo, kiểm tra bảo toàn đầu vào và các hạn chế. Các tệp dữ liệu/thí nghiệm chỉ có trên máy thực nghiệm, không nằm trong Git.

Trong `cup/label_free_pipeline/`, cả pose nền, mask và 3D đều chạy không dùng nhãn tay. Bản này còn một mặt rời bên trong kích thước khoảng 9,2 × 5,5 × 8,6 mm; hệ thống báo `needs_review`, giữ đầy đủ hình học và không chọn thay mesh ly 124,02 mm. Không xóa phần đó bằng quy tắc giữ vật lớn nhất để che lỗi. IoU ở góc giữ lại là 85,3% đối với mask tự động; đây vẫn không xác nhận được mặt trong đúng. Pose đã lưu trong các thí nghiệm trước có thể dùng nhãn xác nhận để loại foreground khi tìm matching nền, nên chúng được ghi riêng khỏi quy trình hoàn toàn không nhãn. Trong lần thử chưa hiệu chỉnh pose, phân đoạn ly chỉ đạt 43,5% trên cùng 7 ảnh: pose nền là điều kiện quan trọng, không thể sửa bằng tăng số bước SDF.

`rim_constraints.py` bổ sung bằng chứng RGB tùy trường hợp: Canny → contour → ellipse gần đỉnh foreground, rồi giao tia camera với mặt phẳng và fit đường tròn 3D robust qua nhiều góc train. Cần ít nhất sáu quan sát, phủ góc đủ rộng, sai số fit trong ngưỡng và không có nhiều vật cần các mặt đỉnh khác nhau. Chỉ khi qua các kiểm tra này, giả thuyết vành trên nằm ngang mới giới hạn phần đỉnh visual hull. Thân vật vẫn do SDF học; không dùng mẫu hình trụ. Vật không có vành tròn phù hợp bỏ qua bước này. Báo cáo ghi rõ giả thiết, các ellipse, góc được nhận/loại và sai số fit; phép này chưa chứng minh hốc rỗng hoặc độ dày kính đúng.

Chỉ silhouette từ các camera nhìn xuống có thể cho phép một phần đỉnh hình nón cao hơn vành thật. Bằng chứng vành RGB giúp giảm phần hình học không được đường bao xác định. Đây vẫn là ước lượng phụ thuộc pose và chất lượng biên; `reconstruction.rgb_rim_constraints: false` dùng để đối chiếu. Checkpoint ghi mặt giới hạn đã dùng để xuất lại đúng mesh. Các benchmark chỉ kiểm tra hình học từ GT mask/pose tắt tín hiệu vành RGB để giữ đúng phạm vi đánh giá.

Tracker loại toàn bộ vùng chiếu của thể tích vật trước khi tạo landmark. Matching hai chiều, RANSAC, kiểm tra phân bố inlier, lỗi chiếu và bước nhảy pose lọc các nghiệm kém. So sánh anchor với keyframe gần nhất phát hiện một số trường hợp trôi khi khép vòng. Khi tái tạo có thể tối ưu pose graph ngoại tuyến trên nền đục: SIFT hai chiều, ORB bổ sung khi thiếu texture, RANSAC 3D/PnP và tối ưu SE(3) robust, cố định frame bàn trống. Các matching dự trữ dùng chọn/kiểm tra cạnh và quyết định chấp nhận; đây là validation nội bộ, không phải ground truth độc lập. Pose cầm tay vẫn có sai số và drift; độ chính xác phải đo bằng mẫu chuẩn độc lập.

Giao diện không lưu pose cũ khi tracking thất bại, không tiếp tục phiên cầm tay sau khi mất trạng thái tracker, không ghép camera khác nội tại hoặc hệ tọa độ robot khác. Có thể mở phiên cũ để gán nhãn/tái tạo; muốn chụp tiếp sau ngắt camera cầm tay, tạo phiên mới.

## Thu dữ liệu D455 để cải thiện hình dạng

Hình tham chiếu TransCG là dữ liệu máy quét, có cả gá marker; không phải sản phẩm D455 đã được khôi phục. Trong hai cảnh công khai đã thử, camera thiếu khoảng 170–203° phương vị; các mặt không nhìn thấy không được xác định duy nhất bởi silhouette. Chỉ tăng iterations không bù được mask thiếu, pose sai hoặc mặt khuất ([giới hạn visual hull](https://doi.org/10.1006/cviu.1996.0508)).

Quy trình nên bắt đầu bằng **một vật mỗi phiên**:

1. Đặt vật trên bàn phẳng, mờ, có giấy họa tiết cố định quanh ngoài ROI để tracker bám nền. Dọn vật chuyển động và giữ ánh sáng tản đều, không có nắng/đốm sáng gắt. Không cần bảng ArUco.
2. Bắt đầu với cự ly khoảng **0,6–0,8 m đến tâm vùng quét** và kiểm tra depth nền đục. D455 có Min-Z khoảng 52 cm ở độ phân giải lớn nhất; RGB tối đa 1280×800 ([thông số hãng](https://www.realsenseai.com/products/real-sense-depth-camera-d455f/)). Vật nhỏ có thể chỉ cao 120–150 pixel ở cự ly này: phóng to ảnh không sinh thêm chi tiết thật, không cam kết sai số 1 mm.
3. Chọn ROI đủ bao vật, chừa vài cm; tránh vùng quá rộng hút nền. Đặt ROI trước khi chọn tâm bàn trống. Bàn trống phải thật sự chưa có vật mục tiêu. Sau khi khởi tạo mới đặt vật vào tâm, giữ nguyên vật và nền.
4. Ba vòng elevation 20° / 40° / 60° là **nâng/hạ vị trí camera**, không chỉ cúi/ngửa ống kính. Mỗi vòng đi đủ 360°, khoảng 15° mỗi hướng. Ví dụ tâm vùng cao 10 cm, khoảng cách đến camera 65 cm: camera cao hơn bàn khoảng 32 / 52 / 66 cm. Luôn hướng camera về vật, giữ trọn ROI trong ảnh.
5. Bấm Space ở góc đầu rồi để tự quét chọn ảnh ổn định, nét trong ROI và ô góc mới. Thông báo hiện **phủ x/72** và góc còn thiếu. Bấm A để tạm dừng; có thể bổ sung ảnh miệng/quai/cổ bằng Space ở hướng khác. 72 ô là hướng dẫn phủ góc, không phải bảo đảm chính xác 3D.
6. Kết thúc bằng quay về góc đầu để kiểm tra khép vòng. Nếu đã ngắt tracker/camera, thu phiên mới; không ghép thêm ảnh vào hệ tọa độ cũ. Giữ RGB/raw depth/nhãn cũ để đối chiếu.
7. Đo độc lập chiều cao, đường kính ngoài và miệng/đáy để đánh giá. Không scale mesh theo số đo rồi gọi đó là độ chính xác. Phân biệt đường kính miệng với kích thước hộp bao. Silhouette chưa xác nhận hốc trong hoặc độ dày thành kính.

Camera mặc định warm-up 60 frame rồi khóa exposure/white balance RGB ở giá trị đo được; khôi phục điều khiển cũ khi ngắt. Exposure lưu theo **giá trị SDK gốc**, không giả định đơn vị microsecond. Tự quét đợi camera ổn định khoảng 0,25 giây và kiểm tra Laplacian trong ROI. Độ nét phụ thuộc texture nên đây vẫn là chỉ báo, không phải bộ chứng nhận ảnh/vật đúng.

Kiểm tra dữ liệu trước khi tối ưu (chỉ đọc; không cần nhãn):

```bash
.venv/bin/python project.py capture-report data/scans/TEN_PHIEN --out outputs/experiments/kiem_tra_thu_data
# Có pose hiệu chỉnh thì thêm --pose-file DUONG_DAN/refined_frames.json.
```

Output gồm `capture_report.json`, `views.csv` và `capture_plan.png`: thiếu phía/vòng nào, vùng quét bị cắt, ít nét hoặc ít depth nền. Phiên ly 54 ảnh hiện có phủ 17 / 20 / 4 ô ở ba vòng; ưu tiên bổ sung dữ liệu vòng cao trong **một phiên mới liên tục**.

Preset **thử nghiệm độ phân giải cao**, không dùng làm mặc định:

```bash
.venv/bin/python project.py studio --device cuda --config configs/quality.yaml
```

Preset kế thừa `default.yaml`, tăng lưới tinh lên 96 và ảnh loss lên 384, dùng learning rate giảm dần cùng giới hạn gradient. Nó cần thêm thời gian/VRAM; độ phân giải cao vẫn không sửa được pose/mask sai hoặc mặt chưa quan sát. Lưới dựng từ bảy hướng cạnh để giảm bộ nhớ, giữ nguyên thứ tự cạnh của phiên bản trước cho xuất checkpoint. Pixel được đánh dấu chưa biết/bị che có thể bỏ khỏi loss và bằng chứng depth thay vì bị coi là nền; thử tách lưới từng vật hiện chưa đủ cải thiện để làm mặc định.

Kiểm chứng TransCG scene9 với cùng mask tự động, cùng 600 bước, pose metric do nhà phát hành cung cấp, không ICP/scale theo mesh chuẩn:

| Thiết lập | Sai số bề mặt đối xứng trung bình | P95 | F-score tại 5 mm |
|---|---:|---:|---:|
| Mặc định, lưới tinh 64 | 7,54 mm | 23,89 mm | 50,07% |
| Thử nghiệm lưới tinh 96, giảm LR/clip gradient | 8,29 mm | 28,89 mm | 48,76% |
| Chẩn đoán dùng mask chuẩn nhà phát hành, lưới 64 | 5,87 mm | 17,19 mm | 58,30% |

Do sai số tăng, bản 96 **không được chọn thay bản đang dùng**. Thử nghiệm này đồng thời đổi lưới, ảnh loss và lịch learning rate; chưa tách được tác động từng tham số. Hàng mask chuẩn chỉ giúp chẩn đoán giới hạn hình học, **không phải kết quả tự phân đoạn**. Mesh chuẩn gồm cả gá, nên không coi đây là sai số riêng phần kính. Đầu vào nguồn của các lần chạy được hash và giữ nguyên; output đặt riêng trong `outputs/experiments/reconstruction_upgrade_20261203/`. Studio cũng yêu cầu kiểm tra hình học khi thiếu phủ quanh vật hoặc thiếu các độ cao, kể cả khi IoU cao.

Thu khoảng 72 ảnh của một vật là học **hình học theo phiên**, khác với huấn luyện Transparent3DMaskNet để phân đoạn vật mới. Huấn luyện mạng riêng cần nhiều vật/nền/ánh sáng và nhãn đúng; không tự biến mask chưa kiểm tra thành GT. Chia train/validation/test theo **vật thật**, không rải ảnh cùng vật sang hai tập. Không khẳng định tổng quát sang vật bất kỳ chỉ từ một chai.

## RGB, RGB-D và độ chính xác hình học

**Tối ưu bề mặt dùng silhouette đa góc + K + pose + loss depth đã kiểm tra, khi đủ mẫu đáng tin.** Không dùng TSDF cho raw depth kính. Chế độ cầm tay dùng RGB-D nền đục để đặt hệ tọa độ và ước lượng pose. Khi dùng robot đã hiệu chuẩn tay–mắt, nguồn pose được thay bằng động học robot.

Giữ nguyên bố cục, phong cách và thứ tự ba tab của Studio; các cải tiến bên dưới thuộc phần xử lý. Quy ước này được ghi trong `AGENTS.md`.

Cấu hình mặc định dùng lưới **48 → 64**, ảnh tối ưu **192 → 256**, MLP ba lớp rộng 128 với bốn dải Fourier, 1.200 bước và chọn trạng thái theo train IoU ở giai đoạn tinh. Nguồn pose robot/đã hiệu chuẩn được giữ cố định. Mở phiên đã lưu sẽ nạp mesh lần chạy trước trong `reconstruction/` vào tab 3; sau khi sửa nhãn cần tái tạo lại để cập nhật hình học.

Các tùy chọn backend trong `reconstruction` của YAML:

| Tham số | Công dụng |
|---|---|
| `fine_grid_resolution`, `fine_image_size` | Chuyển lưới/ảnh sang mức tinh sau `refine_after_fraction`; 0 giữ mức ban đầu |
| `focus_foreground` | Phóng vùng silhouette sau giai đoạn thô, vẫn có loss kiểm soát cả vùng chứa lưới |
| `normalize_mask_loss` | Chuẩn hóa theo diện tích vật, giảm việc vật nhỏ bị nền chi phối; khác loss nguyên bản của TORM |
| `workspace_bounds` | Lấy kích thước lưới theo bán kính/chiều cao vùng quét thay vì khối lập phương |
| `normal_weight` | Phạt gấp khúc pháp tuyến giữa mặt kề nhau trong lúc học; trọng số cao có thể xóa chi tiết thật |
| `frequency_bands`, `hidden_width` | Sức biểu diễn của MLP do dự án tự viết; tăng quá cao có thể khớp cả sai số pose |
| `select_best_training` | Lưu trạng thái có IoU train cao nhất ở nửa sau/giai đoạn tinh; không chọn bằng held-out |
| `optimise_estimated_poses` | Thử hiệu chỉnh pose cầm tay đồng thời với SDF; không áp dụng cho pose robot/ground truth |
| `pose_prior_weight` | Prior metric và độ biến thiên giữa lần chụp cho hiệu chỉnh pose; bắt buộc dương khi bật |
| `support_plane_weight` | Không xuyên mặt bàn và có điểm tiếp xúc với bàn tại world z=0; dùng khi vật đặt trên mặt bàn đã khởi tạo |
| `auto_bounds` | Thu hẹp thể tích từ các silhouette train; không dùng lớp vật, CAD hoặc chiều cao thật để ép hình |
| `hull_initialization_steps` | Học khởi tạo SDF theo visual hull của chính cảnh, hỗ trợ nhiều thành phần và lỗ xuyên; không xác định được hốc khuất |
| `depth_weight` | Loss robust trên mẫu raw depth qua kiểm tra không nằm trên bàn và nhất quán đa góc train; 0 tắt, thiếu mẫu tự bỏ qua |

Hiệu chỉnh đồng thời cố định camera đầu, giới hạn **từng trục** tịnh tiến 30 mm và từng thành phần vector quay 3°. Chỉ mask train cung cấp gradient ảnh; pose của góc giữ lại chỉ chịu prior và ràng buộc liên tiếp. Đây vẫn là ước lượng dựa trên giả thiết vật/nền bất động, không thay thế hiệu chuẩn tay–mắt.

Với phiên cầm tay trên bàn đục, RANSAC/SVD đo pháp tuyến và độ cao camera từ depth nền ở từng ảnh, loại vùng vật theo mask. Pose graph kết hợp các quan sát mặt bàn với cạnh matching nền. Khi ít nhất 80% view có quan sát bàn, bước tối ưu đồng thời khóa độ nghiêng/độ cao camera, chỉ cho sửa yaw và vị trí ngang; không dùng mask để thay đổi các đại lượng metric đã đo này. `pose_refinement.require_support_plane: true` yêu cầu đủ quan sát bàn trước khi tiếp tục. Các pháp tuyến, độ cao và độ phẳng được lưu trong `support_planes.json`.

Xuất mesh có thể hàn các khe số học với khoảng cách tối đa **0,05 mm**, chỉ nhận kết quả nếu mesh kín, hết tự giao và giữ các thành phần có kích thước phân giải được. Chỉ được bỏ đảo rời nhỏ hơn 0,05 mm theo cả ba chiều, có diện tích nhỏ hơn bình phương dung sai và dưới một phần triệu diện tích thành phần lớn nhất. Đây là xử lý lỗi số học dưới độ phân giải, không làm mịn hình hoặc sửa sai hình học lớn. `mesh_cleanup` ghi rõ ngưỡng và đảo đã bỏ; lỗi lớn hơn vẫn bị báo cần kiểm tra.

Khi bật ràng buộc mặt bàn, trường SDF mới còn được giao với nửa không gian trên bàn, dung sai 1 mm. Vì vậy mesh không được xuyên bàn sâu do chọn snapshot khớp mask nhưng sai đáy. Đây là ràng buộc hình học dựa vào mặt bàn đã đo, không phải phép đo độ chính xác 1 mm. Checkpoint mới lưu riêng `support_plane_clip_m` để xuất lại đúng mesh; checkpoint cũ giữ cách xuất cũ.

Chạy riêng hiệu chỉnh nền qua CLI, không thay `frames.json` gốc:

```bash
.venv/bin/python project.py reconstruct data/scans/scene_x --device cuda \
  --allow-estimated-poses --refine-background-poses --out outputs/experiments/scene_x
```

Hoặc đặt `pose_refinement: {enabled: true, feature_count: 2500}` trong YAML dùng cho Studio. Pose mới, matching validation và các frame bị loại nằm trong thư mục output `pose_refinement/`. Nếu bật hiệu chỉnh đồng thời, `optimized_frames.json` và `pose_corrections.json` ghi kết quả riêng. RGB, raw depth và nhãn đã xác nhận không bị thay đổi.

`report.json` ghi bước lưới theo mm, cấu hình thật, nguồn pose, trạng thái được chọn, IoU từng góc và `quality`. Góc giữ lại được chọn theo thứ tự chụp gốc trước khi lọc các hướng quá gần nhau, để hiệu chỉnh pose không vô tình đổi tập đánh giá. Khi đối chiếu báo cáo phiên bản trước, chỉ so sánh trực tiếp những ảnh được giữ lại ở cả hai lần chạy. Studio báo **Cần kiểm tra hình học** khi nhiều góc chiếu sai, held-out thấp hoặc mesh chạm biên thể tích. Các ngưỡng kiểm tra là heuristic của dự án. Bước lưới, IoU cao, mesh kín và số thành phần đều **không phải sai số bề mặt mm**.

Silhouette chỉ ràng buộc biên ngoài nhìn thấy. Hốc khuất, độ dày thành kính và hình học khúc xạ không được xác định đầy đủ bằng loss này. Cần so sánh với mẫu chuẩn CAD/bề mặt đo độc lập, giữ đúng tỷ lệ và hệ tọa độ, trước khi kết luận vật tái tạo gần vật thật đến mức nào. Tăng lưới hoặc làm mịn riêng hình hiển thị không giải quyết được pose sai.

`surface_evidence.ply` tô các vùng chỉ do prior hình học suy ra, có ràng buộc đường bao, hoặc gần mẫu depth đã kiểm tra. Đây là chẩn đoán sau tối ưu, không phải xác suất đúng hay bản đồ sai số chuẩn. Báo cáo chuyển sang cần kiểm tra nếu trên 35% diện tích thiếu ràng buộc quan sát theo heuristic này. Không được suy diễn hốc trong ly là đã đúng khi silhouette bên ngoài khớp.

Nếu mới có chiều cao đo thật, kiểm tra riêng một chiều theo trục z của bàn, không ép tỷ lệ mesh:

```bash
.venv/bin/python project.py evaluate --mesh outputs/experiments/scene_x/mesh.ply \
  --height-mm 205 --out outputs/experiments/scene_x/height_validation.json
```

Phép kiểm tra này không xác nhận đường kính hoặc toàn bộ bề mặt. Cảnh demo có mesh chuẩn tổng hợp dùng kiểm tra riêng hình học; ảnh mô phỏng không phải mô phỏng khúc xạ quang học chính xác của kính thật.

## Mô hình riêng và dữ liệu huấn luyện

- `segmentation.py`: Gaussian, Canny, Sobel, chênh nền khi cùng góc, hình thái học, contour và GrabCut GMM từng ảnh.
- `networks.py`: **Transparent3DMaskNet**, encoder–decoder nhỏ, 5 kênh RGB + Canny + chênh nền. Khởi tạo ngẫu nhiên; không dùng backbone tải sẵn.
- `networks.py`, `tetrahedra.py`, `rendering.py`: **Transparent3DSDF**, lưới và renderer tự viết. Học lại hình học cho mỗi cảnh, không lấy template CAD có sẵn để khớp.

Huấn luyện thử bằng dữ liệu mô phỏng tự sinh:

```bash
.venv/bin/python project.py train --device cuda --synthetic 512 --epochs 40 \
  --out models/transparent3d_mask_procedural.pt
```

Ảnh mô phỏng là phép sinh ảnh/thay đổi màu và biên trong chương trình, **không phải mô phỏng quang học khúc xạ đầy đủ**. Checkpoint này chỉ dùng thử, cần dữ liệu kính thật của nhóm trước khi kết luận chất lượng thực tế.

Tạo tập dữ liệu thật từ nhãn đã kiểm tra. Chia theo **phiên/vật/cảnh**, không lấy hai khung gần nhau của cùng video đưa sang train và validation:

```bash
.venv/bin/python project.py dataset \
  --train-scenes data/scans/train_ly data/scans/train_chai \
  --validation-scenes data/scans/val_vat_moi --out data/mask_dataset
.venv/bin/python project.py train --device cuda --dataset data/mask_dataset \
  --epochs 60 --out models/transparent3d_mask_real.pt
```

Chọn checkpoint tự huấn luyện trong GUI hoặc `--mask-model` ở CLI. Không chọn checkpoint thì mặc định dùng lựa chọn vật RGB-D tự động, có ưu tiên nhãn đã xác nhận nếu phiên đã có. Checkpoint không nằm trên Git; thành viên có thể tự tạo và huấn luyện từ code.

## Dữ liệu kính công khai và kiểm chứng vật mới

Chỉ tải **dữ liệu/nhãn/hiệu chuẩn**; không tải model của nhà phát hành:

| Nguồn chính thức | Phù hợp với dự án | Giới hạn |
|---|---|---|
| [TransCG](https://graspnet.net/transcg) | RGB-D D435, raw/GT depth, mask, object pose, nội tại và mesh chuẩn | Pose cần kiểm tra nhất quán; nhiều ảnh có vật bị cắt ở mép. Giữ license [CC BY-NC-SA 4.0](https://github.com/Galaxies99/TransCG) |
| [ClearGrasp](https://sites.google.com/view/cleargrasp/data) | Dữ liệu tổng hợp và ảnh kính thật với depth/mask chuẩn; tập mẫu D435 nhỏ có sẵn | Bốn mẫu được nhập ở đây không có pose camera chung đã xác nhận; chỉ đánh giá phân đoạn/depth |
| [Syn-TODD / MVTrans](https://ac-rad.github.io/MVTrans/) | Dữ liệu tổng hợp nhiều góc có hiệu chuẩn, phù hợp mở rộng huấn luyện | Chưa có bộ nhập tự động; cần kiểm tra metadata và điều khoản của bản phát hành |
| [Trans10K](https://github.com/xieenze/Segment_Transparent_Objects) | Ảnh kính thật có nhãn phân đoạn | Không phải lượt quét RGB-D nhiều góc đã hiệu chuẩn |

```bash
.venv/bin/python project.py data-sources
.venv/bin/python project.py fetch-data transcg --scenes 6 7 10 --views 20 --out data/public/transcg_subset
.venv/bin/python project.py fetch-data cleargrasp --out data/public/cleargrasp_samples
.venv/bin/python project.py import-data transcg data/public/transcg_subset --scene 6 --out data/datasets/transcg_scene6_train
.venv/bin/python project.py import-data transcg data/public/transcg_subset --scene 10 --out data/datasets/transcg_scene10_validation
.venv/bin/python project.py import-data transcg data/public/transcg_subset --scene 7 --out data/datasets/transcg_scene7_test
.venv/bin/python project.py import-data cleargrasp data/public/cleargrasp_samples --out data/datasets/cleargrasp_validation
.venv/bin/python project.py dataset --train-scenes data/datasets/transcg_scene6_train \
  --validation-scenes data/datasets/transcg_scene10_validation --out data/datasets/transcg_mask_pilot
.venv/bin/python project.py train --dataset data/datasets/transcg_mask_pilot --device cuda \
  --epochs 60 --out models/public_pilot/transparent3d_mask_transcg.pt
.venv/bin/python project.py evaluate-mask data/datasets/transcg_scene7_test \
  --checkpoint models/public_pilot/transparent3d_mask_transcg.pt --device cuda --out outputs/experiments/transcg_mask_test.json
```

Downloader đọc từng vùng byte ZIP, dừng nếu máy chủ không hỗ trợ Range; giới hạn 384 MiB cho archive cảnh và 128 MiB cho archive thông tin mỗi lần. Các block độc lập được tải bằng bốn luồng, dùng chung ngân sách byte; giải nén và kiểm tra CRC tuần tự. Không tải nguyên gói cảnh khoảng 14 GB. `provenance.json` lưu URL, split, danh sách file và SHA256; chạy lại kiểm CRC dữ liệu đã có và không ghi đè file khác nguồn. Tập con ba cảnh trên có **60 ảnh tải về** và 9 vật vật lý không trùng giữa train/validation/test; importer loại một số pose không nhất quán nên số ảnh đủ điều kiện ghép 3D ít hơn. Dữ liệu, checkpoint và kết quả đều nằm ngoài Git.

Thử quy trình RGB-D hiện tại trên các vật khác, không huấn luyện mạng phân đoạn hoặc tải trọng số:

```bash
.venv/bin/python project.py fetch-data transcg --scenes 8 9 --views 30 --out data/public/transcg_additional
.venv/bin/python project.py import-data transcg data/public/transcg_additional --scene 8 --out data/datasets/transcg_scene8_test
.venv/bin/python project.py import-data transcg data/public/transcg_additional --scene 9 --out data/datasets/transcg_scene9_train
.venv/bin/python scripts/run_public_benchmark.py data/datasets/transcg_scene8_test \
  data/datasets/transcg_scene9_train --device cuda --iterations 1200 --out outputs/experiments/public_rgbd_test
```

Script lưu mask/viền tự động, IoU so với nhãn nhà phát hành, mesh/đám mây điểm, hình so sánh cùng thang tọa độ và sai số bề mặt theo mm. RGB và **raw depth** là đầu vào; pose và workspace lấy từ bộ nhập đã hiệu chuẩn. GT depth và CAD không đưa vào tối ưu. Chạy `--gt-masks` với thư mục output khác chỉ để chẩn đoán riêng hình học từ mask chuẩn; không ghi kết quả này thành chất lượng quy trình tự động. Các cảnh thuộc official train vẫn được dùng làm lượt quét mới để tối ưu Transparent3DSDF từng cảnh, không dùng nhãn của chúng để huấn luyện Transparent3DMaskNet trong phép thử này. Output đã có `evaluation.json` không được ghi đè; chọn thư mục mới cho lượt tái tạo khác.

TransCG gắn gá marker IR lên vật rồi quét cả cụm để tạo mesh chuẩn ([mục III-B, III-E của bài báo](https://arxiv.org/pdf/2202.08471)). Ảnh, mask và CAD trong lượt thử có cả phần gá; IoU và sai số bề mặt theo CAD này chưa phải số đo riêng phần kính. Việc nhập pose có sẵn không thêm nhận diện ArUco vào quy trình D455 của dự án. Không đồng nhất thử nghiệm có pose nhà phát hành với độ chính xác tracking cầm tay.

Có thể thêm `--prepare-only --device cpu` để chuẩn bị mask khi GPU đang dùng cho tác vụ khác, rồi chạy lại cùng output bằng `--device cuda`. Cache được kiểm SHA256 của RGB/depth/pose/cấu hình và từng mask; dữ liệu thay đổi hoặc nhãn GT bị đưa nhầm vào cache sẽ bị từ chối. Lượt chuẩn bị không được báo thành kết quả tái tạo 3D.

Lượt thử ngày 03/12/2026: tải 60 góc, 431 tệp được kiểm SHA256, gồm 6 vật mới. Sau kiểm tra pose còn 54 góc. Hai lượt dưới đây dùng renderer cuối, **600 bước CUDA/cảnh**, không dùng mask GT để tối ưu và không tải trọng số có sẵn:

| Cảnh | Vật trong cảnh | Góc hợp lệ | IoU mask tự động | Sai số bề mặt TB | P95 |
|---|---|---:|---:|---:|---:|
| 8, official test | 3 chai | 28 | 82,84% | 6,33 mm | 15,80 mm |
| 9, official train | Cốc, ly, lọ đựng xà phòng | 26 | 77,68% | 7,54 mm | 23,89 mm |

Các sai số tính trên hợp các mesh chuẩn của cảnh, bao gồm gá marker, không căn chỉnh ICP hoặc scale theo GT. Đây là pilot 600 bước, chưa phải phép đo riêng bề mặt kính hay kết quả toàn bộ benchmark. Cả hai cảnh vẫn được đánh dấu `needs_review`; cảnh 9 có bốn thành phần mesh thay vì ba vùng vật đề xuất. Bộ nhớ PyTorch cấp phát cao nhất lần lượt khoảng 1162 và 1076 MiB. Báo cáo có ảnh nằm ở `outputs/experiments/public_data_trials_20261203/report.html`; dữ liệu đã tải ở `data/public/transcg_additional/`. Trên máy thực nghiệm, mở `data/datasets/transcg_scene8_test` hoặc `data/datasets/transcg_scene9_train` trong Studio để xem mask và mesh đã lưu; bố cục ba tab được giữ nguyên.

Nhãn nhà phát hành ghi `dataset_ground_truth`, không giả thành nhãn người dùng đã sửa. Bộ tạo dataset chặn official test/validation đưa vào train và chặn trùng object ID giữa các phần công khai. Scene 10 thuộc official train nhưng được giữ riêng cho validation của thí nghiệm nhỏ; scene 7 thuộc official test, không chọn checkpoint/ngưỡng bằng nó. Bộ con này không đại diện cho toàn bộ benchmark TransCG.

Pose camera được suy từ các pose của **vật bất động** do nhà phát hành cung cấp, yêu cầu nhiều vật xác nhận cùng chuyển động; không đặt một quỹ đạo camera giả theo số thứ tự ảnh. Mesh `reference.ply` và `ground_truth_depth_m/` chỉ dùng chấm điểm, không phải đầu vào Transparent3DSDF. Dùng `--masks-dir <dataset>/labels` tường minh để kiểm tra **riêng hình học bằng GT mask**. Những view bị cắt ở mép chỉ được chấp nhận khi có nguồn calibrated và cờ partial-view tường minh, cho cả mask tự động lẫn mask chuẩn; phần ngoài ảnh là chưa quan sát, không phải nền. Ảnh chụp thông thường vẫn bị báo thiếu góc khi vật chạm mép.

```bash
.venv/bin/python project.py reconstruct data/datasets/transcg_scene6_train --device cuda \
  --masks-dir data/datasets/transcg_scene6_train/labels --out outputs/experiments/transcg_geometry
.venv/bin/python project.py evaluate --mesh outputs/experiments/transcg_geometry/mesh.ply \
  --reference data/datasets/transcg_scene6_train/reference.ply --out outputs/experiments/transcg_geometry/surface_mm.json
.venv/bin/python project.py benchmark --device cuda --iterations 600 --grid 32 \
  --image-size 160 --views 20 --out outputs/experiments/shape_benchmark
```

Benchmark tự sinh gồm chai, bát rỗng, vòng có lỗ, khối bất đối xứng và hai vật rời; dùng GT mask/pose để tách lỗi hình học khỏi lỗi phân đoạn. Một lượt thử có IoU bát khoảng 0,973 nhưng sai số bề mặt trung bình khoảng 5,03 mm và p95 khoảng 27,13 mm do hốc trong chưa được quan sát đủ. Đây là ca chưa đạt, không được che bằng số IoU. Ảnh/depth mô phỏng không tương đương kính thật. Mô hình phân đoạn thử từ tập con nhỏ cũng chưa được tự đăng ký làm model chung; cần dữ liệu đa dạng và kết quả test độc lập trước khi sử dụng tự động cho vật bất kỳ.

Trong thử nghiệm nhỏ trên máy dự án, Transparent3DMaskNet học ngẫu nhiên với 18 ảnh scene 6, chọn checkpoint bằng 19 ảnh scene 10 (60 epoch, ảnh 192). Đánh giá ở độ phân giải ảnh gốc cho IoU trung bình **0,790 trên 7 góc scene 7** và **0,131 trên 4 mẫu ClearGrasp**, không cập nhật trọng số/ngưỡng khi test. Kết quả ClearGrasp cho thấy lỗi nền thừa còn nặng khi đổi miền ảnh. Thử hình học riêng scene 6 với **GT mask/pose**, raw depth D435, 600 bước và lưới 32 cho sai số bề mặt đối xứng trung bình **7,53 mm**, p95 **26,22 mm**, không ICP hoặc scale theo CAD. Những kết quả này chưa đạt mục tiêu tái tạo gần vật thật cho vật bất kỳ. Các lệnh trên dùng cấu hình mặc định khi chạy; ghi `settings` trong báo cáo để so sánh đúng điều kiện.

## Giảm nền thừa bằng nhãn thật của chính phiên

XLA cổ điển có thể nhận nhầm mạch gạch, bóng và mép đồ đạc thành vật trong suốt. Với cảnh khó, sửa và xác nhận ít nhất **6 ảnh ở nhiều góc**, rồi bấm **Học từ nhãn đã sửa** trong tab phân đoạn. Dự án khởi tạo Transparent3DMaskNet ngẫu nhiên, học từ RGB/nhãn thật của phiên, có tăng cường xoay, đổi sáng, tỷ lệ và các mẫu nền âm tính. Nhãn tự sinh không được dùng làm đích huấn luyện.

Một phần ảnh được giữ riêng khỏi cập nhật trọng số để chọn checkpoint và ngưỡng mask. Model chỉ được đăng ký tự động khi validation đạt IoU ≥0,80, precision ≥0,90 và recall ≥0,85. Đây là validation các góc của **cùng cảnh/vật**, chưa đo khả năng tổng quát sang vật khác. Model chưa đạt hoặc tác vụ bị hủy không thay thế model đang dùng.

Nếu các nhãn huấn luyện đều có một vật liền, không có lỗ xuyên, checkpoint ghi nhận điều đó để loại đốm rời nhỏ và lấp lỗ dự đoán sai. Với nhãn có quai/lỗ hoặc nhiều vật, hệ thống giữ topology và các thành phần. Không áp dụng giả định thân kín cho mọi vật.

Model của phiên được lưu trong `segmentation_model/`, đăng ký qua `segmentation_model.json`. Bật **Dùng mạng đã học của phiên** để dùng nó khi chưa chỉ định checkpoint khác; mặc định chương trình ưu tiên quy trình RGB-D không cần nhãn. Học xong, GUI có thể phân đoạn lại các ảnh chưa xác nhận. Mọi nhãn đã sửa được giữ nguyên.

```bash
.venv/bin/python project.py learn-scene data/scans/scene_x --device cuda \
  --steps 800 --image-size 192 --batch-size 8
```

Ở phiên chai hiện tại, lần học đầu dùng 9 ảnh train và 3 ảnh validation. Sau chọn ngưỡng và xử lý topology theo nhãn, validation IoU khoảng 0,857; precision 0,944; recall 0,909. Các ảnh validation được dùng chọn checkpoint/ngưỡng nên không phải tập test độc lập. Một số góc vẫn có thể mất phần nhựa trong hoặc dính biên nền; kiểm tra mask trước khi kết luận chất lượng hình 3D. Chất lượng pose cầm tay cũng cần kiểm chứng riêng.

## Tái tạo và kiểm chứng

```bash
# Phiên cầm tay: ghi rõ chấp nhận pose ước lượng
.venv/bin/python project.py reconstruct data/scans/scene_x \
  --device cuda --allow-estimated-poses --out outputs/experiments/scene_x

# Dùng mạng phân đoạn do nhóm huấn luyện
.venv/bin/python project.py reconstruct data/scans/scene_x \
  --device cuda --allow-estimated-poses --mask-model models/transparent3d_mask_real.pt \
  --grid 40 --image-size 160 --iterations 3000 --out outputs/experiments/scene_x_refined

# Tự sinh cảnh hai vật, phân đoạn và tái tạo; có CAD chuẩn độc lập
.venv/bin/python project.py demo --device cuda --out outputs/experiments/validation \
  --grid 32 --image-size 128 --iterations 2000

# Đối chiếu không crop: cùng ảnh tổng hợp và seed
.venv/bin/python project.py demo --device cuda --full-frame --out outputs/experiments/validation_full_frame \
  --grid 32 --image-size 128 --iterations 2000

# Kiểm tra riêng hình học với mask chuẩn
.venv/bin/python project.py demo --device cuda --gt-masks --out outputs/experiments/geometry_only

# Đo theo mm; hai mesh phải có cùng hệ tọa độ và đơn vị mét
.venv/bin/python project.py evaluate --mesh outputs/experiments/scene_x/mesh.ply \
  --reference data/reference.ply --out outputs/experiments/scene_x/metric.json
```

Mặc định, mạng phân đoạn nhận crop theo ROI; tập dữ liệu thật giữ lại ROI tương ứng khi huấn luyện. Phần SDF chiếu cả khối giới hạn của lưới (kể cả biên biến dạng), thêm margin rồi crop trước khi thu nhỏ. Nội tại được dịch principal point và scale đúng; MSE nhân tỷ lệ diện tích crop/toàn ảnh. Cách này giữ thêm pixel cho vật nhỏ. Do lấy mẫu và đuôi mềm của renderer, loss số học không hoàn toàn trùng loss toàn ảnh; dùng `--full-frame` để đối chiếu.

Mặc định, nếu có ít nhất 10 hướng độc lập, mỗi góc thứ 5 được **giữ lại và không đưa vào loss hình học**. Báo cáo tách IoU train và IoU ở góc giữ lại. Đây là kiểm tra góc mới của **cùng cảnh**, không phải khả năng tổng quát sang vật mới. `--holdout-stride 0` tắt bước này khi cần tái tạo bằng toàn bộ góc. `--no-envelope` và `--no-eikonal` dùng thí nghiệm loại từng loss cho báo cáo môn học.

Đầu ra gồm `mesh.ply`, `mesh.obj`, `points.ply`, các thành phần trong `objects/`, `transparent3d_scene_sdf.pt`, `loss.csv`, `iou.csv`, `optimization.png`, `reprojections/` và `report.json`. `capture_quality.json` trong phiên ghi khoảng trống góc, khoảng cách và độ phủ độ cao. Thành phần liên thông không nhất thiết tương ứng một vật nếu bề mặt các vật dính nhau.

Kiểm chứng trên RTX 3060 Laptop: cảnh tổng hợp hai vật, 12 ảnh **1280×720**, focal 640 px (FOV ngang 90°), **pose ground truth**, 10 góc tối ưu và 2 góc giữ lại, XLA cổ điển, G32/I128/2000 bước. Sai số pose cầm tay không nằm trong phép đo hình học này.

| Đại lượng | XLA, toàn ảnh thu nhỏ | XLA, crop vùng lưới | Transparent3DMaskNet, crop |
|---|---:|---:|---:|
| Median IoU train ở ảnh gốc | 0,8817 | 0,9088 | 0,9087 |
| Mean IoU hai góc giữ lại | 0,8653 | 0,8714 | 0,8503 |
| Khoảng cách mặt đối xứng trung bình với CAD | 3,250 mm | 3,453 mm | 3,071 mm |
| P95 khoảng cách mặt | 7,353 mm | 6,704 mm | 6,593 mm |
| Thành phần / mặt kín / tự giao | 2 / có / không | 2 / có / không | 3 / có / không |
| Thời gian tối ưu và xuất kết quả | 37,4 s | 43,7 s | 41,7 s |

Đây là một lần chạy seed 17, không phải trung bình nhiều cảnh. Crop giữ nhiều pixel hơn và giảm P95 ở cảnh này, nhưng khoảng cách trung bình của nhánh XLA chưa tốt hơn. Không kết luận crop cải thiện mọi thước đo; cần đối chiếu trên dữ liệu thật và mẫu chuẩn. Nhánh Transparent3DMaskNet dùng dữ liệu huấn luyện tự sinh, còn một mảnh thừa khoảng 2,2 mm. Báo cáo giữ diện tích/kích thước từng thành phần để phát hiện mảnh thừa, không tự xóa chúng.

Số đo trên **dữ liệu tổng hợp của dự án**, không phải số liệu TORM và không đại diện sai số kính thật. D455 đã kiểm tra đọc ba khung RGB-D khác nhau ở 1280×720 trên máy hiện tại; chưa có lần quét đa góc thật được xác nhận cho bố trí mới. Silhouette không quan sát được đầy đủ độ dày thành kính, lòng sâu và chỗ lõm khuất. IoU cao hoặc mesh kín không chứng minh đúng kích thước mm.

## Chuẩn bị gắn UR3

Giữ vật cố định. Gắn D455 cứng lên robot và hiệu chuẩn eye-in-hand. Quy ước mọi ma trận `T_a_from_b` đổi điểm từ hệ `b` sang hệ `a`; tịnh tiến theo **mét**, camera là hệ quang học RGB của D455, theo OpenCV: x phải, y xuống, z trước.

```text
T_base_from_camera = T_base_from_tcp @ T_tcp_from_camera
T_camera_from_world = inv(T_base_from_camera) @ T_base_from_world
```

`world` đặt ở tâm vùng vật trên bàn, z hướng lên. TCP dùng trong dữ liệu robot phải đúng TCP đã dùng khi hiệu chuẩn; không lẫn tool0/flange với TCP có offset.

Solver `hand-eye` nhận ít nhất 8 cặp `T_base_from_tcp` và `T_camera_from_target`, target cố định, robot quay quanh ít nhất hai trục. Pose target có thể lấy từ PnP bàn cờ thông thường trong bước hiệu chuẩn hoặc từ phép đo tương đương; không cần target xuất hiện trong quá trình quét vật. Script không tự thu dữ liệu hiệu chuẩn trên robot.

`samples.json` là danh sách các đối tượng có hai khóa ma trận trên. `world.json` là ma trận 4×4 `T_base_from_world` đo cho vùng vật:

```bash
.venv/bin/python project.py hand-eye --samples data/ur3/samples.json \
  --world data/ur3/world.json --tcp-frame camera_mount_tcp \
  --out data/ur3/calibration.json
```

File hiệu chuẩn chứa `format: transparent3d-eye-in-hand-v1`, `tcp_frame`, `T_tcp_from_camera`, `T_base_from_world` và sai số nhất quán target. Sai số nội bộ này chưa thay thế kiểm chứng bằng mẫu độc lập.

Bridge RTDE tùy chọn chỉ đọc trạng thái:

```bash
.venv/bin/python -m pip install ur_rtde
.venv/bin/python scripts/ur3_pose_bridge.py --host 192.168.1.10 \
  --tcp-frame camera_mount_tcp --out data/ur3/robot_pose.json
```

Trong GUI, chọn **UR3 · tay–mắt** và nhập hai đường dẫn JSON. Bridge ghi atomic packet gồm `actual_TCP_pose: [x,y,z,rx,ry,rz]`, vận tốc, `stationary`, `tcp_frame`, `timestamp_unix`. Rotation là **vector quay radian**, không phải Euler. GUI chỉ nhận robot đã dừng, pose mới và timestamp lệch ảnh ≤0,5 s. Chạy bridge trên cùng máy để dùng cùng đồng hồ host. Đây là chụp robot dừng bằng timestamp phần mềm, chưa phải đồng bộ phần cứng.

Bridge dùng API receive trong [tài liệu chính thức ur_rtde](https://sdurobotics.gitlab.io/ur_rtde/pages/getting_started/quick_start.html). Chưa thử với UR3 thật; hiện đã kiểm tra biến đổi SE(3), solver tay–mắt bằng dữ liệu có ground truth, kiểm tra freshness/TCP và điều kiện robot dừng. Dự án chưa phát lệnh chuyển động robot.

## Kiểm tra và cấu trúc

```bash
QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -m unittest discover -s tests -v
```

Các kiểm tra gồm PnP có outlier, tracking ORB/depth thực sự trên ảnh tổng hợp, mất dấu/tái định vị và một vòng camera 360°, mặt bàn/tâm, tay–mắt, dữ liệu UR, gradient renderer, lưới kín, học hình học, chia góc giữ lại, dữ liệu huấn luyện và hành vi giao diện. Test CUDA tự bỏ qua khi tiến trình không truy cập được GPU; `doctor --device cuda` kiểm tra GPU riêng.

```text
project.py                  Một entry point
configs/default.yaml        Cấu hình camera, XLA, huấn luyện, SDF
transparent3d/
  camera.py                 D455/D435i qua RealSense SDK
  calibration.py            Mặt bàn, hand–eye, hệ tọa độ UR
  tracking.py               Landmark nền và ORB/PnP
  quality.py                Độ phủ góc chụp
  segmentation.py           XLA cổ điển và inference mạng của nhóm
  networks.py, training.py  Mạng và huấn luyện từ đầu
  tetrahedra.py             Marching Tetrahedra
  rendering.py              Renderer PyTorch tự viết
  reconstruction.py         Loss, tối ưu CUDA và xuất kết quả
  evaluation.py             Đo mặt theo mm
  annotations.py            Phân đoạn hàng loạt, lưu mask dự đoán và trạng thái kiểm tra
  scene_training.py         Học và kiểm chứng mạng riêng từ nhãn thật của phiên
  scene.py, synthetic.py    Dữ liệu và thí nghiệm có ground truth
  studio.py, cli.py         GUI và CLI
scripts/ur3_pose_bridge.py   Đọc pose UR3 qua RTDE
scripts/repair_cuda_uvm.sh   Công cụ sửa UVM cho máy hiện tại
tests/                     Kiểm chứng hình học, tracking, GUI
```

Mã/model tải sẵn và thư mục archive của các phiên bản cũ đã xóa. Các output thử nghiệm cũ đã dọn; giữ lại các phiên ghi gốc trong `data/scans`, point cloud gốc còn lưu trong `data/raw_pointclouds`, model Transparent3DMaskNet hiện hành do nhóm tự huấn luyện và kết quả kiểm chứng mới. Git chỉ chứa code, cấu hình, kiểm tra và hướng dẫn; không chứa dữ liệu, checkpoint, môi trường hoặc output.

Nhóm làm trên nhánh riêng, mở pull request về `main`; xem [quy ước đóng góp](../.github/CONTRIBUTING.md).
