# Kiểm tra độ khớp mask–pose trước khi dựng hình

Mã nguồn: `transparent3d/pose_consistency.py`. Cấu hình: mục `pose_consistency` trong
`configs/default.yaml`, các profile khác kế thừa.

## Vì sao cần

Kiểm tra mặt bàn chỉ ràng buộc độ cao và độ nghiêng của camera. Pose trượt theo XY hoặc
xoay quanh pháp tuyến bàn vẫn cho mặt bàn đúng. Sai số tái chiếu marker thấp cũng chỉ
nói về marker, không nói vật có đứng yên hay mask có đúng không. Vật cứng thì kiểm tra
được: nếu pose và mask đều đúng, một khối 3D duy nhất phải chiếu khớp lên mọi mask.

## Thuật toán

Quy ước: `T_cam_from_world`, đơn vị mét, camera OpenCV (x phải, y xuống, z tới).

1. Bỏ mask rỗng hoặc chạm mép ảnh. Còn dưới 8 góc thì trả `unknown`.
2. Từ trọng tâm mỗi mask dựng một tia nhìn, có tính méo ống kính khi dùng ảnh gốc.
   Tìm điểm gần mọi tia nhất theo chuẩn L1 để vài góc hỏng không kéo lệch kết quả.
3. Quanh điểm đó đặt lưới 56³ voxel, kích thước suy từ mask. Giữ voxel nằm trong ít
   nhất 75% số mask nhìn thấy nó (voting hull).
4. Chiếu khối chung trở lại từng ảnh. Độ lệch là khoảng cách giữa trọng tâm khối chiếu
   và trọng tâm mask, đổi sang mm theo độ sâu của điểm chung. Tính thêm IoU của hai vùng.

Phép đo không đọc marker, mesh chuẩn hay depth trên kính, và không sửa pose hoặc mask.

## Kết luận và ngưỡng

| Trạng thái | Điều kiện | Nên làm |
|---|---|---|
| `consistent` | trung vị ≤ 3 mm, P90 ≤ 10 mm, IoU trung vị ≥ 0,80 | tiếp tục |
| `suspect_views` | trung vị đạt nhưng P90 > 10 mm | xem lại mask các góc được nêu tên |
| `inconsistent` | trung vị > 3 mm hoặc IoU trung vị < 0,80 | xem lại mask; nếu mask đúng thì thu lại |
| `unknown` | thiếu góc hoặc các tia gần song song | thu thêm góc; không coi là đạt |

`action: report` (mặc định) chỉ cảnh báo. `action: block` dừng trước tối ưu khi kết quả
là `inconsistent`; `suspect_views` và `unknown` không chặn.

## Nơi chạy

- Studio, sau khi phân đoạn mọi góc: cảnh báo hiện trong thông báo sẵn có, chi tiết ở
  `processing/pose_consistency.json` của phiên. Bố cục giao diện không đổi.
  Khi dùng SAM2, bước này đo pose lúc quét; tab 3 đo lại sau hiệu chỉnh pose, nên kết quả
  có thể tốt hơn.
- Tái tạo qua `run_reconstruction`: ghi `pose_consistency.json` cạnh mesh. Khi có cảnh
  báo, chất lượng là `needs_review` và cảnh báo là lý do đầu tiên.
- Dòng lệnh, chỉ đọc phiên quét:

```bash
.venv/bin/python project.py pose-check data/scans/<phiên> --out outputs/diagnostics/<tên>.json
```

Thêm `--pose-file` để đo pose đã hiệu chỉnh, `--masks-dir` để đo bộ mask khác. Mặc định
ưu tiên mask gắn nguồn `manual`, sau đó tới prediction; số lượng từng nguồn có trong báo cáo.

## Số liệu hiệu chuẩn (25/12/2026)

Dữ liệu thật, độ lệch trung vị / P90 tính bằng mm:

| Bộ | Độ lệch | IoU | Trạng thái |
|---|---|---|---|
| Cốc 23/12, pose trực tiếp | 16,4 / 24,8 | 0,55 | `inconsistent` |
| Cốc 23/12, pose hiệu chỉnh nền | 7,5 / 20,0 | 0,76 | `inconsistent` |
| Cốc 23/12, pose tối ưu chung với mask | 1,5 / 5,8 | 0,91 | `consistent` (không độc lập: pose đã khớp theo chính mask này) |
| Phiên 24/12 00:48 | 21,9 / 38,5 | 0,38 | `inconsistent` |
| Chai 02/12 (mask chưa xác minh) | 16,7 / 45,3 | 0,63 | `inconsistent` |
| BTOGE, pose robot, mask SAM2 | 2,6 / 13,5 | 0,89 | `suspect_views` |

Trên 104 góc BTOGE, IoU với khối chung tương quan 0,996 với IoU so với mesh chuẩn chiếu
vào ảnh. Số này chỉ xác nhận phép đo tìm đúng góc có mask xấu khi pose tốt.

Mô phỏng với quỹ đạo thật 72 góc của phiên cốc, bốn hình (cốc, cốc có quai, chai, hộp):

| Lỗi thêm vào | Độ lệch trung vị (mm) | Kết quả |
|---|---|---|
| Không | 0,6–0,9 | `consistent` |
| Pose lệch XY 3 mm mỗi góc | 2,6–2,7 | `consistent` |
| Pose lệch XY 6 mm mỗi góc | 5,1–5,4 | `inconsistent` |
| Pose lệch XY 10 mm mỗi góc | 8,8–9,0 | `inconsistent` |
| Cốc bị xê dịch 6 mm giữa chừng | 2,4 | **bỏ sót** |
| Cốc bị xê dịch 10 mm giữa chừng | 3,5 | `inconsistent`, sát ngưỡng |
| Cốc bị xê dịch 20 mm giữa chừng | 6,3 | `inconsistent` |

Ngưỡng được chọn trên chính các mẫu này, nên đây là heuristic, chưa phải tỉ lệ phát hiện
trên dữ liệu độc lập. Chưa có phiên D455 thật dùng bảng ArUco để thử.

## Giới hạn

- **Không phát hiện sai tỉ lệ đều.** Bảng in sai cỡ làm mọi khoảng cách phóng to cùng
  nhau nên các góc vẫn khớp. Phải đo thước 100 mm và cạnh marker trên bản in, rồi cập
  nhật layout nếu khác. `consistent` không xác nhận kích thước mm.
- Không phân biệt chắc chắn pose sai, mask sai hay vật bị dịch.
- Mask sai giống nhau ở mọi góc (ví dụ luôn mất miệng cốc) có thể vẫn nhất quán.
- Xê dịch nhỏ, khoảng 6 mm trở xuống, có thể không bị phát hiện.
- `scripts/run_geotrans_dataset.py --resume` gọi thẳng bộ tối ưu nên không qua bước này.

## Khi dùng bảng ArUco

Bảng làm giảm trôi pose nhưng vẫn cần bước này để phát hiện vật bị chạm khỏi vị trí,
bảng cong hoặc xê dịch, và mask lỗi. Marker nằm sau hoặc dưới thành kính có thể bị SAM2
gộp vào mask; ở 12 góc BTOGE bị cảnh báo đã xem bằng mắt, lỗi đều là gộp marker hoặc tay
robot. Đặt vật giữa vùng trống của bảng và xem lại các góc được nêu tên.
