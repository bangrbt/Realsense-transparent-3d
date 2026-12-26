# Khớp Transparent3DSDF bằng tia camera

Mã nguồn: `transparent3d/ray_fit.py`, `transparent3d/mesh_check.py`. Bật bằng
`reconstruction.ray_fit: true` trong `configs/geotrans.yaml` (các cấu hình ArUco kế thừa).
Mặc định của `FitConfig` là tắt; `configs/geotrans_btoge.yaml` giữ vòng tối ưu cũ.
Mạng, tên trọng số và định dạng checkpoint `transparent3d_scene_sdf.pt` không đổi.

## Vấn đề của vòng tối ưu cũ

1. Loss chỉ kéo vài đỉnh mesh đang nằm trên đường bao nhìn thấy, mỗi bước 3 góc. Một rãnh
   vòng bị hai vành rộng hơn che thì không góc nào phạt, nên nhiễu mỗi bước khoét dần rãnh.
2. Mỗi bước chỉ có 3 góc và learning rate không giảm, nên hình dao động tới cuối.
3. `is_self_intersecting` của Open3D báo cả những cặp tam giác không chạm nhau, và
   `is_watertight` dùng lại kết quả đó. Hai cảnh báo "tự giao", "chưa kín" trên hai cốc đã
   quét là báo nhầm: tính bằng số hữu tỉ thì không cặp nào cắt nhau.

## Đầu vào và quy ước

Mask, pose `T_cam_from_world`, nội tham số. Đơn vị mét, bàn z=0, z hướng lên. Chỉ mask của
góc huấn luyện đi vào loss và khối khởi tạo. Không dùng kích thước đo tay, mesh chuẩn hay loại vật.

## Các bước

1. Khối đồng thuận silhouette của góc huấn luyện trên lưới 2 mm khởi tạo mạng.
2. Với pixel u, `d(u)` là khoảng cách có dấu tới viền mask (dương ở ngoài). Tia qua u lướt
   cách vật một đoạn `d(u)·độ sâu/tiêu cự` mét.
3. Với trường khoảng cách f, đại lượng đó bằng giá trị nhỏ nhất của f dọc tia. Loss so hai
   số cùng đơn vị mét. Dải ±4 mm quanh viền được hồi quy; ngoài dải chỉ cần đúng phía.
4. Mỗi bước lấy 4096 tia trải trên mọi góc huấn luyện, nên không góc nào bị bỏ quên.
5. Silhouette chỉ xác định khối lớn nhất mà không mask nào bác bỏ. Chỗ trường lõm vào trong
   khối này mà không có bằng chứng thì bị kéo ra; phần sâu bên trong phải giữ dấu âm.
6. Điều kiện phụ: gradient dài 1; pháp tuyến cách nhau 2 mm không đổi đột ngột.
7. Sau 25% số vòng, pose được hiệu chỉnh cùng lúc trong giới hạn đã đặt, có phạt độ lệch. Pose gốc
   không bị sửa; bản hiệu chỉnh ở `optimized_frames.json`, số liệu ở `pose_corrections.json`.
8. Xuất mặt mức 0 trên lưới đều 1 mm, bỏ qua độ dời đỉnh (loss tia không ràng buộc nó), rồi giảm số tam giác. Nếu bước
   giảm làm mặt cắt nhau thật thì dùng bản nhiều tam giác hơn.
9. Khoang kín bên trong (thể tích âm) được lấp và ghi vào `ray_fit.export.filled_void_mm3`,
   vì silhouette không thể chứng minh khoang đó có thật.

## Kiểm tra lưới

`mesh_check` băm hộp bao vào lưới ô để tìm cặp tam giác gần nhau, xét dấu thể tích tứ diện
bằng float64 và chuyển sang số nguyên chính xác khi sai số làm tròn có thể đổi dấu. Cặp chung cạnh được
bỏ qua; cặp chung một đỉnh vẫn được xét.

## Kết quả đo

Số liệu và lệnh đo: `outputs/experiments/sdf_ray_fit_20261225/` (không đưa lên Git).

**Vật chuẩn mô phỏng, biết trước hình thật.** Cốc 67×67×118 mm có gân, 72 pose camera của phiên
quét ArUco, thêm trôi pose 1 mm/0,2° và nhiễu viền 1 px. Sai số mặt đo sau khi bỏ dịch chuyển
cứng chung (không chỉnh tỉ lệ):

| | Vòng cũ | Khớp tia, khóa pose | Khớp tia |
|---|---:|---:|---:|
| RMS (mm) | 1,32 | 1,26 | **0,46** |
| 95% điểm lệch dưới (mm) | 2,52 | 2,57 | **0,87** |
| Lõm nhất ở thành bên, percentile 1 (mm) | −6,2 | −3,1 | **−0,9** |
| RMS khi không căn chỉnh (mm) | 1,60 | 1,46 | **0,75** |
| IoU góc giữ lại | 0,947 | 0,900 | 0,949 |

IoU góc giữ lại gần như bằng nhau giữa vòng cũ và mới trong khi sai số mm khác gần 3 lần: IoU không thay
được phép đo hình học.

**Phiên quét thật.** Không có mesh chuẩn, nên đây không phải sai số 3D.

| | Vòng cũ | Khớp tia |
|---|---:|---:|
| Cốc trên bảng ArUco: IoU góc giữ lại | 0,965 | 0,970 |
| Cùng cốc: lõm so với khối contour, percentile 1 (mm) | −2,55 | −0,17 |
| Cùng cốc: RMS so với khối contour (mm) | 0,87 | 0,40 |
| Cốc 23/12/2026, pose nền: IoU góc giữ lại | 0,927 | 0,931 |
| Chai cầm tay, pose trôi nhiều: IoU góc giữ lại | 0,821 | 0,819 |

- Khối contour cũng là ước lượng từ cùng bộ mask, chỉ dùng để thấy vết lõm vô căn cứ.
- Cốc ArUco: mesh cao 119,1 mm, thước 119 ± 0,5 mm; ngang 67,3–67,5 mm, thước khoảng 67 mm. Người làm
  biết trước số thước, nên đây chưa phải phép kiểm mù.
- **Chai không cải thiện.** Lỗi của phiên đó nằm ở pose và mask (chiều cao 209,9 mm, thước 205 mm). Cần quét
  lại trên bảng ArUco, không sửa được bằng cách khớp mặt.

## Giới hạn

- Chỉ dựng mặt ngoài. Lòng cốc, độ dày thành và chỗ lõm không hiện trên đường bao đều không đo được.
- Mép bo nhỏ ở chân vật bị dựng vuông hơn thật, vì camera nhìn từ trên xuống.
- Viền mask lệch có hệ thống sẽ đi thẳng vào kích thước. IoU cao không chứng minh sai số mm.
- Vật chuẩn mô phỏng không có sai lệch phân đoạn của ảnh kính thật, nên số mm ở đó là cận lạc quan.

## Chạy lại

```bash
.venv/bin/python -m unittest tests.test_ray_fit tests.test_mesh_check
.venv/bin/python project.py reconstruct <phiên quét> --geometry-mode learned_sdf \
  --allow-estimated-poses --config configs/geotrans_aruco_a3_measured.yaml --device cuda --out <thư mục mới>
```

Đặt `ray_fit: false` và `iterations: 1200` để chạy lại vòng cũ.
