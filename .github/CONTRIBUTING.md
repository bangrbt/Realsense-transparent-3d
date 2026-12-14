# Làm việc nhóm

| Thành viên | Nhánh |
|---|---|
| Chủ dự án (bangrbt) | `work/bangrbt` |
| Kiều Minh Dũng (kieudung12) | `work/kieu-minh-dung` |
| Đỗ Việt Anh | `work/do-viet-anh` |

Mỗi thay đổi thực hiện trên nhánh cá nhân hoặc nhánh chức năng tách từ đó; mở pull request vào `main` và nhờ một thành viên khác review. Không đẩy trực tiếp lên `main`.

```bash
git fetch origin
git switch work/kieu-minh-dung
# Nếu chưa có nhánh trên remote:
# git switch -c work/kieu-minh-dung origin/main
git merge origin/main
# Trong giai đoạn bản mới chưa merge về main, lấy baseline đã viết lại:
git merge origin/work/bangrbt
# Sửa code và chạy kiểm tra theo README
git add transparent3d configs tests docs README.md
git commit -m "Describe the resulting behavior"
git push -u origin work/kieu-minh-dung
```

Chỉ đưa mã và hướng dẫn cần để clone/test lên Git. Không commit `.venv`, dữ liệu quét, checkpoint, thông tin thiết bị cá nhân hoặc output. Ghi rõ dữ liệu mô phỏng/thật và nguồn pose trong báo cáo; không dùng IoU train để kết luận độ chính xác vật thật.

README dành cho bắt đầu nhanh; hướng dẫn chi tiết ở [docs/GUIDE.md](../docs/GUIDE.md). Đặt output mới theo [cấu trúc thư mục](../docs/WORKSPACE.md), dùng thư mục riêng cho mỗi thí nghiệm và bảo toàn dữ liệu gốc.
