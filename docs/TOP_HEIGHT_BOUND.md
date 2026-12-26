# Chiều cao đỉnh vật: chặn chỏm giả của visual hull

Mã nguồn: `transparent3d/top_bound.py`. Bật bằng `reconstruction.silhouette_top_constraint`
trong `configs/default.yaml` và `configs/geotrans.yaml`; mặc định của `FitConfig` là tắt nên
các thí nghiệm cũ có cấu hình riêng không đổi.

## Vấn đề

Camera luôn nhìn từ trên xuống nên không góc nào nhìn dọc theo mặt miệng cốc. Silhouette
không loại được phần thể tích ngay trên miệng, và mesh có thêm một chỏm giả cao xấp xỉ
`R·tan(góc nhìn so với miệng)`. Lỗi này còn nguyên khi mask và pose hoàn hảo: hình trụ lý
tưởng đặt vào đúng quỹ đạo quét cốc cũng bị dôi 7,8–9 mm. IoU silhouette gần như không đổi
nên không phát hiện được.

## Đầu vào và quy ước

Mask, pose `T_cam_from_world`, nội tham số, mesh/hull hiện có. Đơn vị mét, bàn là z=0, z
hướng lên. Chỉ dùng góc huấn luyện. Không dùng kích thước đo, mesh chuẩn hay loại vật.

## Các bước

1. Mỗi pixel thuộc vật phải có vật chất đâu đó trên tia của nó. Trong hull, điểm thấp nhất
   tia đi qua là z_min, nên vật cao ít nhất z_min.
2. Với mỗi ảnh, lấy z_min lớn nhất (bỏ 0,25% pixel mép) làm cận dưới h_i.
3. So h_i của nhóm một phần tư góc thấp nhất và cao nhất. Đỉnh phẳng: h_i không đổi. Đỉnh
   tròn bán kính R: h_i giảm khoảng `R(cos e_thấp − cos e_cao)`.
   Tỉ số tròn = độ giảm đo được / độ giảm dự đoán.
4. Quyết định:

| Tỉ số tròn | Xử lý |
|---|---|
| ≤ 0,25 | coi là phẳng, cắt tại trung vị h_i nhóm góc thấp |
| 0,25–0,5 | chỉ cắt khi vành miệng thấy trong RGB lệch không quá 5 mm |
| > 0,5 | không phẳng, không cắt |
| không đo được (dải góc hẹp) | chỉ cắt khi RGB xác nhận |

5. Không cắt khi có dưới 12 góc, khi mesh phủ dưới 85% mask (pose/mask mâu thuẫn), khi phần
   dôi dưới 4 mm, hoặc khi vành RGB cao hơn cận quá 5 mm.
6. Khi không cắt vì chưa đủ bằng chứng, báo cáo ghi khoảng `[h, đỉnh hull]` và kết quả là
   `needs_review`.

Vành RGB đơn lẻ dễ nhầm vai chai, mép nhãn hoặc mực nước. Nhánh SDF vì vậy bỏ vành RGB nếu
silhouette đòi có vật chất cao hơn nó quá 5 mm.

## Kết quả (25/12/2026)

Cốc thật, 57 góc dựng hình. Thước đo 118 mm, chỉ dùng để đánh giá:

| Nhánh | Trước | Sau |
|---|---|---|
| Contour, cùng pose tối ưu chung | 125,5 mm (+7,5) | 118,7 mm (+0,7) |
| SDF có tối ưu pose | 128,4 mm (+10,4) | 117,3 mm (−0,7) |

Chiều cao tính từ mặt bàn tới đỉnh mesh. Ở nhánh SDF, trần 117,3 mm đến từ vành RGB đã qua
kiểm tra của silhouette. Kết quả ở `outputs/experiments/d455_cup_top_bound_20261225/`.

Chai thật, cao 205 mm, chạy cùng cấu hình SDF, không chỉnh gì, mask dự đoán: đỉnh mesh
210,2 mm (+5,2), khoảng báo cáo 204,2–210,2 mm. Không cắt vì các góc chỉ trải 21–38° và
không thấy vành RGB. Cận dưới lệch −0,8 mm so với thước.

Hình tổng hợp, vòng góc 22/45/68° hoặc 18/40/60°, sai số chiều cao (mm):

| Hình | Trước | Sau |
|---|---|---|
| bát | +15,7 | +0,4 |
| đĩa sâu | +12,4 | +0,4 |
| ly nhỏ | +6,9 | +0,4 |
| cốc loe | +4,5 | +0,2 |
| hộp cao, ly chân, lăng trụ (dôi dưới 4 mm) | +2,4 đến +4,0 | giữ nguyên |
| vòm nông, vòm vừa, bán cầu, nón, bậc | không cắt | không cắt |

Lần đầu thử, một vòm nông 12 mm bị cắt nhầm 4 mm. Mức 0,25 và yêu cầu vành RGB được thêm
sau lỗi đó, rồi kiểm lại bằng ba vòm khác.

## Giới hạn

- Mới có một vật thật được cắt (cốc), và cốc này đã được dùng khi thiết kế phương pháp.
- Không sửa pose. Pose trôi làm hull chỉ phủ 15% mask ở cốc và 8% ở chai; khi đó phép đo tự
  từ chối. Cần pose tốt trước, ví dụ quét lại có bảng ArUco.
- Mask lem sang nền làm sai cận dưới. Đặt vật ở vùng trắng giữa bảng, không đè lên ô đen.
- Vành miệng nghiêng hoặc lượn sóng không được mô hình hóa.
- Lòng cốc và độ dày thành không quan sát được từ silhouette; mesh vẫn là khối đặc.

## Cách quét để đo được chiều cao

Có cả vòng thấp (10–20°, gần ngang miệng) và vòng cao (45–65°). Vòng thấp làm chỏm giả nhỏ
đi, còn chênh lệch giữa hai vòng cho biết đỉnh phẳng hay tròn.

Kiểm tra: `tests/test_top_bound.py`.
