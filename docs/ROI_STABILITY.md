# Giữ ROI cố định khi di chuyển D455

ROI là phép chiếu của một thể tích cố định trong world frame. Chuyển động đúng của
ROI trong ảnh phải do camera di chuyển; không được kéo tâm world theo prediction
của vật, hoặc hiển thị pose cũ khi mất tracking.

## Bản sửa ngày 24/12/2026

Tracker cũ chỉ giữ origin và tối đa 11 ảnh mốc gần nhất. Sau một lượt đi quanh bàn,
nhiều ảnh mốc của nền ở các hướng khác bị bỏ. Mỗi keyframe mới dựng lại XYZ từ
depth và pose ước lượng, kể cả điểm đã từng bám, nên có đường tích lũy sai lệch.
Kiểm tra mặt phẳng đỡ chủ yếu phát hiện lệch độ cao/độ nghiêng; dịch XY hoặc yaw
trên mặt phẳng có thể vẫn qua kiểm tra đó và làm ROI lệch khỏi vật.

Đã thay đổi bên trong pipeline, giữ nguyên ba tab Studio:

- Giữ tối đa 96 reference keyframe, loại ảnh trùng góc trước thay vì FIFO bỏ các
  hướng cũ. Chọn reference bằng vị trí camera và retrieval ORB/LSH; retrieval chỉ
  đề xuất ảnh để matching, không tự tạo pose.
- Khi có lượt thu nền, khóa các keyframe nền lúc chuyển sang **Thu vật**. Tạm
  dừng vẫn tracking nhưng không thêm điểm mới trong lúc đặt vật. Các ảnh mốc bổ
  sung ở pass vật chỉ kế thừa XYZ đã có nếu ngân hàng nền có ít nhất ba mốc.
- Landmark đã matching giữ nguyên XYZ cũ nếu kiểm tra depth phù hợp; không dựng
  lại tọa độ cho cùng điểm ở mỗi keyframe. Các điểm mâu thuẫn bị loại.
- Gộp correspondence từ các reference đồng thuận. So sánh phép chiếu thể tích
  ROI giữa các nghiệm của **cùng một RGB frame**, thay vì chỉ dùng ngưỡng dịch
  chuyển camera 2 cm. Mặc định tối đa 6 px ở raster 1280, scale theo độ phân giải
  với sàn 3 px. Đây là ngưỡng heuristic, không phải mức chính xác được chứng nhận.
- Mất tracking thì bỏ pose và chặn lưu; không giữ ROI cũ để tạo cảm giác ổn định.
  Khôi phục sau chuyển góc lớn cần ít nhất hai mốc nền cố định đồng thuận và kiểm
  tra depth. Không đặt lại world origin khi reacquire.
- Phép chiếu/giải chiếu `inverse_brown_conrady` khớp quy ước SDK RealSense, có
  kiểm thử độc lập với `rs2_deproject_pixel_to_point`. Nguồn công thức:
  [librealsense rs.cpp](https://github.com/IntelRealSense/librealsense/blob/master/src/rs.cpp).
  Sai khác Brown gần đúng của tracker cũ nhỏ trong calibration D455 đang dùng;
  không quy toàn bộ lỗi trôi centimet cho méo camera. Phép chiếu GeoTrans trước
  sửa cũng được thay để thống nhất SDK; version GeoTrans tăng lên `v4-sdk` để
  không dùng lại cache phản hồi hình học theo phép chiếu cũ.

Không dùng RGB/depth kính hoặc nhãn vật để neo pose nền. Không sửa RGB, depth,
ROI, `frames.json`, nhãn hoặc checkpoint của phiên đã thu.

## Cách thử trên camera

Đóng Studio đang chạy để tiến trình Python nạp code mới, rồi mở lại:

```bash
.venv/bin/python project.py studio --device cuda --config configs/geotrans.yaml
```

1. Tạo phiên mới. Dọn vật khỏi bàn, chọn tâm bàn trống tại đúng vị trí đặt vật.
2. Thu nền quanh vị trí đó ở các góc và độ cao dự định thu vật; giữ mặt đỡ và các
   họa tiết đục cố định. Lượt nền chỉ nhìn một góc không cung cấp mốc cho mặt sau.
3. Bấm **Tạm dừng**, đặt vật đúng tâm, giữ camera tiếp tục nhìn nền. Bấm **Thu vật**.
4. Đi chậm vài góc đầu, nhìn khối bao và cảnh báo. Nếu không còn mốc phù hợp,
   chương trình phải báo mất tracking/chặn lưu, không tiếp tục lưu pose trôi.
5. Nếu cần đo độ lệch thực, đặt các điểm kiểm tra cố định trên mặt đỡ, ngoài ROI,
   hoặc dùng bảng ArUco có layout và kích thước đã đo. Không suy sai số mm chỉ từ
   việc khối bao nhìn ổn định. Profile ArUco hiện có là `configs/geotrans_aruco.yaml`;
   không chuyển nguồn pose giữa chừng trong cùng một phiên.

Nếu không thu nền riêng, tracker vẫn hoạt động với map tăng dần và kế thừa điểm,
nhưng không có ngân hàng nền đa góc đã khóa để đối chiếu. Nền trắng ít họa tiết,
camera đi quá nhanh, mặt đỡ mềm/di chuyển hoặc đặc trưng bị che vẫn có thể làm mất
tracking. Không khẳng định mọi nền đều hết trôi nếu chưa kiểm tra camera thật.

## Đối chiếu và giới hạn

Kiểm thử kiểm tra landmark không đổi XYZ, ngân hàng nền không bị loại khi đặt
vật, pause không học điểm mới, dịch XY qua được plane guard nhưng bị chặn bởi
kiểm tra ROI, và calibration khớp SDK. Các bài tracking, mất dấu/khôi phục,
coverage và writer tiếp tục chạy cùng bộ kiểm thử hiện có.

Phiên `scene_20261223_234001_293203` chỉ lưu keyframe thưa, không có RGB/depth của
tất cả frame trung gian. Phát lại các keyframe để chạy tracker không phải đo
hiệu năng live. Lượt thử dùng pose **ước lượng của pass nền** làm map cũng không
phải GT hoặc phép chứng minh pose của pass vật chính xác. Không dùng số lần
tracker trả pose làm bằng chứng về sai số bề mặt 3D.

Kết quả chẩn đoán, mã snapshot dùng cho A/B và log nằm ở
`outputs/diagnostics/roi_drift_20261224/`. Báo cáo cụ thể ở
`outputs/reports/roi_drift_fix_20261224.md`. Các file này chỉ lưu cục bộ.
