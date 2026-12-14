# Quy ước dự án Transparent3D

- Giữ nguyên bố cục, thứ tự ba tab, phong cách và cấu trúc giao diện Studio hiện tại. Đây là yêu cầu trực tiếp của chủ dự án. Phát triển thuật toán và chức năng phía sau; chỉ thay đổi bố cục khi người dùng yêu cầu.
- Dự án môn Xử lý ảnh và Thị giác robot: giải thích rõ hình học camera, nguồn pose, phân đoạn và đánh giá. Model do dự án tự viết/huấn luyện; không thêm mạng hoặc trọng số huấn luyện sẵn từ bên ngoài.
- Đây là yêu cầu lâu dài của chủ dự án: ưu tiên thuật toán xử lý ảnh và hình học thị giác robot có thể giải thích, tái hiện và kiểm chứng; trình bày rõ đầu vào, từng bước xử lý, hệ tọa độ, giả thiết và giới hạn. Không thay phần tự triển khai bằng mô hình tải sẵn.
- Không tải, tích hợp hoặc giữ lại mô hình/trọng số bên ngoài trong dự án. Chỉ giữ mô hình tự viết và checkpoint tự huấn luyện có nguồn gốc rõ ràng. Dữ liệu công khai dùng để huấn luyện/đánh giá không phải mô hình tải sẵn; phải ghi nguồn và tách dữ liệu khỏi trọng số.
- Dữ liệu TransCG/ClearGrasp đã tải và các đầu ra thử nghiệm liên quan đã được chủ dự án yêu cầu xóa. Không tự tải lại; chỉ thu nhận dữ liệu bên ngoài khi có yêu cầu mới rõ ràng. Giữ dữ liệu D455 tự thu, nhãn xác nhận, dữ liệu tự sinh và mô hình của các phiên riêng.
- Không dùng ArUco. Hiện D455 cầm tay quanh vật cố định; tương lai UR3 lấy pose qua hiệu chuẩn tay–mắt.
- Tên mô hình của dự án là `Transparent3DMaskNet` (phân đoạn) và `Transparent3DSDF` (hình học). File checkpoint mới dùng tiền tố `transparent3d_`; giữ định dạng serialization và cấu trúc trọng số tương thích với checkpoint cũ khi chỉ đổi tên.
- Bảo toàn RGB, depth gốc, frames.json và nhãn đã được người dùng xác nhận. Lưu pose hiệu chỉnh và kết quả thí nghiệm riêng, có nguồn gốc và số liệu trước/sau.
- Không đồng nhất IoU silhouette với độ chính xác 3D hoặc sai số mm. Chỉ kết luận cải thiện theo những phép đo đã thực hiện; dữ liệu thật cần mẫu chuẩn độc lập để xác nhận kích thước.
- Chỉ đưa code, cấu hình, kiểm tra và hướng dẫn lên Git. Không commit dữ liệu quét, ảnh phòng, checkpoint, môi trường hoặc output. Làm việc trên nhánh cá nhân; không đẩy trực tiếp main.
- Giữ README ngắn để bắt đầu nhanh; hướng dẫn chi tiết ở `docs/`. Kết quả thí nghiệm ở `outputs/experiments/`, kiểm tra máy ở `outputs/diagnostics/`, báo cáo ở `outputs/reports/`, cache ở `outputs/.cache/`. Không đổi tên hoặc xóa phiên quét gốc để dọn giao diện thư mục; giữ nguồn gốc khi di chuyển kết quả cũ.
