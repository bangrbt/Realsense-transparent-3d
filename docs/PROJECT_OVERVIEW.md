# Tổng thể Transparent3D / GeoTrans-SAM2

> **ĐÍNH CHÍNH NHÃN D455:** chủ dự án xác nhận 50 mask chai chưa được review thực, chỉ được gắn cờ đã kiểm tra. Các số IoU/BF D455 bên dưới chỉ là độ khớp annotation chưa xác minh, không phải GT accuracy. Validation adapter đã thu hồi; không dùng profile D455 adapted. Xem `outputs/reports/annotation_status_correction_20261223/correction.json`.


Trạng thái ngày 23/12/2026. Phân đoạn dùng SAM2.1 Large pretrained cục bộ và nhánh
BR-TEM/ABR học thêm của dự án. Tái tạo dùng **Transparent3DSDF tự viết + Marching
Tetrahedra**, theo hướng silhouette của TORM; không nạp một mạng pretrained Trans3D.
Transparent3DMaskNet và checkpoint riêng tiếp tục được giữ để đối chiếu.

```mermaid
flowchart LR
    RGB[RGB đa góc gốc] --> DET[Grounding DINO: box vật]
    DET --> CROP[Crop vật + offset pixel gốc]
    CROP --> SAM[SAM2.1 Hiera đóng băng]
    CROP --> BR[BR-TEM: biên và phản xạ học được]
    SAM --> FPN[FPN stride 4/8 + decoder đóng băng]
    BR --> FPN
    FPN --> ABR[ABR học residual biên]
    ABR --> MASK[Mask và xác suất raster gốc]
    LABELTRAIN[30 mask D455 train] -. gradient adapter .-> BR
    LABELTRAIN -. gradient adapter .-> ABR
    VAL[10 mask validation] -. chọn checkpoint .-> ABR
    BG[RGB-D nền D455 / pose robot TORM] --> POSE[Pose nền hiệu chỉnh / camera TORM suy ra]
    CAM[K + distortion] --> RECT[Rectification về pinhole]
    MASK --> RECT
    RECT --> SDF[Transparent3DSDF học từ đầu]
    POSE --> SDF
    SDF --> TET[Marching Tetrahedra]
    TET --> RENDER[Chiếu silhouette khả vi]
    RECT --> LOSS[Loss silhouette + contour/EDT]
    RENDER --> LOSS
    LOSS --> SDF
    TET --> RAW[Mesh SDF raw]
    RAW --> NATIVE[Contour đa góc train + SDF prior yếu]
    RECT --> NATIVE
    NATIVE --> GUARD[Kiểm tra hình chiếu train + topology]
    GUARD --> FINAL[Mesh final hoặc giữ raw khi từ chối]
    FINAL --> EVAL[Ảnh đối chiếu + PLY + mesh tương tác]
    TEST[10 mask D455 test chỉ đọc ở chấm điểm] --> EVAL
    OLD[Transparent3DMaskNet giữ riêng] -. chọn checkpoint tường minh .-> MASK
```

Sơ đồ thể hiện nhánh thích nghi cảnh opt-in. Profile mặc định vẫn dùng SAM2 và LOVO
chỉ tạo proposal; không tự áp dụng adapter một chai cho vật mới. SAM2 video memory
gate có CLI riêng, chưa joint-train với adapter và tái tạo trong thí nghiệm này.

## Kết quả phân đoạn thật hiện có

50 ảnh D455 của cùng một chai, chia cố định theo khối góc 30 train / 10 validation /
10 test. Cảnh đã được xem trong phát triển, không phải benchmark mù hoặc vật mới.
400 bước huấn luyện; chọn checkpoint bước 375 bằng validation, không bằng test.

| 10 góc test D455 | IoU | BF@2px |
|---|---:|---:|
| Pipeline SAM2 hiện tại | 0.906323 | 0.706666 |
| SAM2 crop, chưa adapter | 0.900835 | 0.657236 |
| BR-TEM + ABR đã học | **0.938403** | **0.857236** |

Crop đơn thuần không cải thiện trên test này. So sánh cùng crop/candidate tách được
tác dụng của adapter; so sánh với pipeline hiện tại còn bao gồm khác biệt chọn
đề xuất một chai. Toàn bộ 50 ảnh: IoU 0.914846 → 0.929599; BF@2px 0.726427 → 0.836167.
Không diễn giải những tỷ lệ này thành độ chính xác 3D hoặc sai số mm.

TORM RW4 dùng nhiều box cho nhiều vật, chuyển adapter từ D455 sang, không có mask
chuẩn/CAD. Chỉ đánh giá trực quan và nhất quán đa góc; không có số đo phân đoạn GT.
Pose TORM chưa hiệu chuẩn độc lập, scale chưa xác nhận. D455 dùng tracking nền
RGB-D; chưa dùng ArUco/UR3 cho các ảnh đã thu. Camera ước lượng trước đó có dùng toàn
bộ RGB, nên góc heldout chỉ độc lập với silhouette và gradient fit hình học.

Đã chấm mesh D455 dưới cùng camera và mask thủ công: IoU góc giữ lại chỉ tăng
0.761838 → 0.766887. Mesh sau retessellation có 17,344 tam giác, kín/không tự cắt;
vẫn chưa xác nhận chính xác kích thước. TORM chuyển miền bị giảm nhất quán
0.859130 → 0.850494 với cùng prediction baseline, tăng từ 3 lên 5 thành phần:
**giữ baseline TORM**, không tự triển khai adapter chai cho cảnh này.
[Báo cáo kết quả chi tiết](../outputs/reports/geotrans_real_upgrade_20261223.md).

## Mở bằng chứng thực nghiệm

[Báo cáo tương tác trước/sau](../outputs/experiments/geotrans_real_upgrade_20261223/index.html)
chứa đủ ảnh, hình chiếu mesh trên RGB, GIF, PLY và topology. Mỗi mesh final ghi rõ
contour candidate được nhận hay từ chối. Xem [quy trình tái lập và giới hạn](GEOTRANS_REAL_ADAPTATION.md).

[Sơ đồ PNG cũ](../outputs/reports/architecture_20261223/transparent3d_project_overview.png)
là minh họa kiến trúc baseline trước khi học adapter, được tạo bằng imagegen,
không phải kết quả tái tạo hoặc trạng thái nhánh học thật hiện tại.
[Prompt gốc](../outputs/reports/transparent3d_overview_20261223.prompt.txt).

Hướng dẫn toàn nhánh: [GEOTRANS_SAM2](GEOTRANS_SAM2.md). Bố cục ba tab Studio giữ nguyên.
