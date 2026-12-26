# Tự kiểm và tự sửa mask

Không cần sửa mask bằng tay để dựng 3D. Khi bấm **Tái tạo**, hệ thống tự nhận, tự sửa
hoặc tự bỏ từng mask. Lượt dựng hình tự động không đọc nhãn sửa tay ở Tab 2; các nhãn đó
chỉ dùng để huấn luyện mạng tự viết và để đánh giá.

## Vì sao không dùng điểm tin cậy của SAM2

SAM2 trả về `predicted_iou` và `stability`. Hai số này cho biết mạng chắc đến đâu về
**đường viền** nó vẽ, không cho biết nó có chọn **đúng vật** hay không. Đo trên 104 góc
BTOGE có nhãn chuẩn (45 góc có IoU < 0,85):

| Dấu hiệu | Tương quan hạng với IoU thật | AUC tìm mask xấu |
|---|---:|---:|
| `stability` của SAM2 | 0,47 | 0,857 |
| `predicted_iou` của SAM2 | 0,63 | 0,896 |
| Độ khớp với khối chung của các góc khác | 0,905 | 1,00 |

Có mask SAM2 tự chấm 0,94 trong khi IoU thật chỉ 0,50 (gộp cả tay robot).

## Các bước

Đầu vào: mask tự động, pose `T_cam_from_world` (mét), nội tham số; bàn là mặt z = 0.

1. **Bù trôi pose** (chỉ với pose ước lượng, không áp dụng cho robot hoặc calibration
   ngoài). Mỗi camera được dịch song song mặt bàn, tối đa 30 mm, để silhouette trùng
   khối chung. Chiều cao và độ nghiêng giữ nguyên. Chỉ áp dụng khi số góc đồng thuận tăng
   rõ (hơn 10% số góc huấn luyện); nếu không, pose được giữ y nguyên.
2. **Khối chung bỏ-một-góc.** Với mỗi góc, dựng khối voxel từ các góc huấn luyện *khác*.
   Có nhiều giả thuyết khối (ai được bỏ phiếu, ngưỡng phiếu 75/85/92%); giữ khối được
   nhiều góc đồng ý nhất, giống nguyên tắc của RANSAC.
3. **Nhận** nếu IoU ≥ 0,85 và tâm lệch ≤ 10 mm.
4. **Sửa** nếu không đạt: chọn lại instance SAM2 nằm trong khối chung, hoặc hỏi lại SAM2
   trên ảnh gốc bằng hộp và 3 điểm chiếu từ khối. Mask mới vẫn do SAM2 vẽ từ RGB, khối
   chung chỉ gợi ý và chấm điểm.
5. **Bỏ** góc vẫn không khớp. Nếu chưa tới một nửa số góc đồng thuận thì không đổi gì và
   báo nên quét lại.

Các góc giữ lại để đánh giá không bỏ phiếu, không được sửa, không bị bỏ. Pose của chúng
nội suy từ góc huấn luyện lân cận, không dùng mask của chính chúng.

Kết quả nằm trong `mask_reliability/` của lượt dựng: `report.json` (quyết định và lý do
từng góc), `masks/`, `overlays/` (các mask đã sửa), `aligned_frames.json`. RGB, depth,
`frames.json`, mask và nhãn trong phiên quét không bị thay đổi. Mask đã nhận hoặc sửa vẫn
ghi `automatic_prediction`, `human_reviewed: false`.

## Kết quả đo (25/12/2026)

**BTOGE, có nhãn chuẩn và pose robot, 84 góc dựng hình** (nhãn chỉ đọc sau khi chạy xong):

| | Trước | Sau |
|---|---:|---:|
| IoU trung bình với nhãn chuẩn | 0,817 | 0,936 |
| Số góc IoU < 0,85 | 37 | 0 |

47 góc được nhận, 37 góc được sửa, không bỏ góc nào.

**D455 cầm tay, dựng bằng đường viền** (thước chỉ dùng để chấm):

| | Cốc 23/12, tắt | Cốc 23/12, bật | Chai 02/12, tắt | Chai 02/12, bật |
|---|---:|---:|---:|---:|
| Góc đồng thuận | 2/58 | 52/58 | 7/40 | 37/40 |
| Nhận / sửa / bỏ | – | 52 / 5 / 1 | – | 37 / 3 / 0 |
| Chiều cao mesh (mm) | 124,5 | 117,0 | 177,5 | 207,6 |
| Chiều cao thước (mm) | 118 | 118 | 205 | 205 |
| Bề ngang mesh (mm) | 45 × 38 | 65 × 66 | 47 × 40 | 66 × 67 |
| IoU viền ở góc giữ lại | 0,54 | 0,92 | 0,53 | 0,83 |

"Góc đồng thuận" ở cột bật tính sau khi bù trôi pose, trước khi sửa mask. Đường kính cốc theo thước là 67 mm. Độ trôi pose đã bù (P90): cốc 22 mm,
chai 18 mm. IoU viền không phải độ chính xác 3D, và hai cột dùng pose khác nhau.

**Cốc 23/12 dựng bằng `Transparent3DSDF`** (mạng tự viết, cùng mask và pose đã tự kiểm):
cao 115,9 mm, ngang 68 × 69 mm, mất 437 giây. Mesh có mặt tự giao nhau nên không đạt kiểm
tra kín; nhánh đường viền (118 giây, mesh kín) là kết quả được chọn cho phiên này.

- Chai dùng lại pose đã hiệu chỉnh và được chấp nhận ngày 23/12. Chạy trọn quy trình từ
  đầu, phiên chai bị cổng kiểm tra mặt bàn từ chối (34/50 góc đo được bàn, cần 80%).
- Phiên cốc thứ hai (24/12): từ 0/29 lên 17 góc nhận, 2 sửa, 10 bỏ, nhưng cổng mặt bàn vẫn
  từ chối (15/36 góc), nên **không có mesh**.

Tái lập: `run.py` trong `outputs/experiments/d455_cup_auto_masks_20261225/` và
`d455_bottle_auto_masks_20261225/`.

## Cấu hình

Mục `mask_reliability` trong `configs/default.yaml`: `enabled`, `repair`, `accept_iou`,
`max_offset_mm`, `align`, `align_limit_mm`.

## Giới hạn

- Không thấy lỗi giống nhau ở đa số góc, và không thấy sai tỉ lệ đều.
- Mask đã sửa được gợi ý bằng khối chung, nên độ khớp *sau* sửa không phải bằng chứng độc
  lập. Bằng chứng độc lập là nhãn BTOGE, số đo thước và các góc giữ lại.
- Trôi dọc hướng nhìn chỉ được bù một phần, vì trên ảnh nó trông giống vật cao hơn. Sai
  góc quay và độ cao camera không được sửa ở bước này. Bảng ArUco vẫn là cách tốt hơn.
- Ngưỡng nhận/sửa chọn trên BTOGE. Bước bù trôi và quy tắc đồng thuận được thiết kế sau
  khi xem phiên cốc 23/12, nên phiên đó không phải phép thử độc lập.
