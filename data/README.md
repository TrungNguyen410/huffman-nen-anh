# Dữ liệu ảnh

## data/tong_hop/ — ảnh tổng hợp (tự sinh, không có vấn đề bản quyền)

Sinh bằng `python experiments/make_synthetic.py`, seed cố định trong `experiments/config.json`.

| Tệp | Chế độ | Kích thước | Dùng cho | Mô tả |
|---|---|---|---|---|
| bai3_100x100.png | L | 100×100 | TN1 | đúng 4500/2500/1400/600/550/450 điểm ảnh mức 5/6/4/1/2/3 (b_k = mức k) |
| mot_mau_256.png | L | 256×256 | TN3 | một mức xám 128 |
| nhi_phan_256.png | L | 256×256 | TN3 | ảnh nhị phân 0/255 (hình khối + chữ) |
| tam_muc_256.png | L | 256×256 | TN3 | ảnh trơn lượng tử 8 mức |
| nhieu_deu_256.png | L | 256×256 | TN3 | nhiễu đều 0..255 |
| gradient_256.png | L | 256×256 | TN4 | dải xám ngang 0..255 |
| anh_tron_512.png | L | 512×512 | TN5 (dự phòng) | mô phỏng ảnh chụp: trường trơn + nhiễu |
| man_hinh_tong_hop.png | RGB | 640×400 | TN2, TN4, TN6 | mô phỏng chụp màn hình |

## data/chuan/ — ảnh chuẩn

Đã có 6 ảnh (bảng cuối trang). Muốn thêm ảnh thì chép vào thư mục này (PNG/TIFF/BMP/PPM/PGM; không dùng JPEG vì đã mất thông tin). `run_benchmark.py`
tự nhận mọi ảnh ở đây cho TN2, TN4, TN6; TN5 ưu tiên `peppers*.png`.

| Ảnh gợi ý | Nguồn | Ghi chú giấy phép |
|---|---|---|
| Peppers (4.2.07), Mandrill (4.2.03) | USC-SIPI Image Database, https://sipi.usc.edu/database/ | xem điều khoản trên trang nguồn; dùng cho học tập/nghiên cứu |
| 3–4 ảnh kodim01…kodim24 | Kodak Lossless True Color Image Suite, https://r0k.us/graphics/kodak/ | trang nguồn ghi bộ ảnh được Kodak phát hành để dùng tự do; kiểm tra lại khi trích dẫn |
| 1–2 ảnh xám | Waterloo Image Repository (University of Waterloo) | xem điều khoản trên trang nguồn |
| 1 ảnh chụp màn hình thật | tự chụp | của sinh viên |

Ghi lại nguồn, giấy phép, kích thước của từng ảnh đã thêm vào bảng dưới (dùng cho Bảng 4.1 của báo cáo):

| Tệp | Nguồn | Giấy phép | M×N×C |
|---|---|---|---|
| airplane.png | tư liệu thực hành môn học: `color512bmp/airplane.bmp`, đổi sang PNG, điểm ảnh giữ nguyên | chưa xác định, cần kiểm tra trước khi trích dẫn | 512×512×3 |
| baboon.png | tư liệu thực hành môn học: `color512bmp/baboon.bmp`, đổi sang PNG, điểm ảnh giữ nguyên | chưa xác định, cần kiểm tra trước khi trích dẫn | 512×512×3 |
| barbara.png | tư liệu thực hành môn học: `dataImages/Babara512.bmp`, đổi sang PNG, điểm ảnh giữ nguyên | chưa xác định, cần kiểm tra trước khi trích dẫn | 512×512×1 |
| cameraman.png | tư liệu thực hành môn học: `dataImages/cameraman.tif`, đổi sang PNG, điểm ảnh giữ nguyên | chưa xác định, cần kiểm tra trước khi trích dẫn | 256×256×1 |
| peppers.png | tư liệu thực hành môn học: `color512bmp/peppers.bmp`, đổi sang PNG, điểm ảnh giữ nguyên | chưa xác định, cần kiểm tra trước khi trích dẫn | 512×512×3 |
| sailboat.png | tư liệu thực hành môn học: `color512bmp/sailboat512.bmp`, đổi sang PNG, điểm ảnh giữ nguyên | chưa xác định, cần kiểm tra trước khi trích dẫn | 512×512×3 |
