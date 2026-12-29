# huffman-nen-anh — Nén và giải nén ảnh bằng mã hóa Huffman

Đồ án học phần Xử lý ảnh. Chương trình nén ảnh **không mất thông tin** bằng mã Huffman tĩnh hai lượt,
cài đặt thuật toán **bảng giảm nguồn + cây gốc giả G** đúng như giáo trình (XLA.pdf, Chương 5, slide 24–25),
ghi ra tệp `.huf` thật và giải nén khôi phục đúng từng điểm ảnh (kiểm tra bằng `np.array_equal` + CRC32).

## 1. Cài đặt

Yêu cầu Python ≥ 3.10.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
python -m pip install -r requirements.txt
```

Không cần cài gói `huffimg`: chạy thẳng `python main.py ...` hoặc `python -m huffimg ...` tại thư mục này.

## 2. Chạy nhanh

```bash
python main.py demo --bang b                     # in từng bước như huffman.py (Bài thực hành Buổi 3)
python main.py demo --bang slide                 # ví dụ trên slide (độ dài 1,2,3,4,5,5; L = 2.2)
python main.py demo --anh data/tong_hop/bai3_100x100.png --bit 3

python main.py compress   anh.png -o anh.huf --predictor left --tables shared
python main.py decompress anh.huf -o anh_khoiphuc.png
python main.py verify     anh.png anh_khoiphuc.png        # "Khôi phục đúng 100%." (mã thoát 0)
python main.py stats      anh.png --top 20
```

| Lệnh | Tùy chọn | Ý nghĩa |
|---|---|---|
| `compress` | `--predictor none\|left\|up`, `--tables shared\|per-channel` | nén; in H, L_tb, η, n2, n1, r_lt, r_tt, d, bpp |
| `decompress` | `-o` | giải nén, kiểm tra CRC32, **luôn ghi PNG** |
| `verify` | | so sánh hai ảnh bằng `np.array_equal` + CRC32 |
| `stats` | `--top`, `--predictor`, `--bit` | lược đồ, entropy, bảng mã chuẩn tắc |
| `demo` | `--bang a\|b\|slide` hoặc `--anh <ảnh> --bit 3` | Tổng xác suất → bảng giảm nguồn → cây → bảng mã → kết quả |
| `bench` | `--config`, `--out`, `--tn` | chạy thực nghiệm TN1–TN6 |

Ảnh hỗ trợ: L (xám 8 bit), RGB, RGBA, P (ảnh chỉ số + palette). Ảnh '1' được đổi sang L; LA và ảnh
có màu trong suốt (tRNS) sang RGBA; ảnh hơn 8 bit/kênh (kể cả RGB 16 bit) bị từ chối.

## 3. Quy ước đo (bắt buộc)

- **r = n2/n1**, n2 = kích thước gốc, n1 = kích thước sau nén; **d = 1 − 1/r** (ký hiệu theo giáo trình;
  Gonzalez & Woods viết C_R = n1/n2 với n1 là bản gốc — nhãn ngược, giá trị như nhau).
- **n2 luôn là số byte điểm ảnh thô M×N×C**, không phải kích thước tệp PNG/JPG gốc.
- **r_lt** (lý thuyết, theo slide): n1 = M×N×C×L_tb, không header. **r_tt** (thực tế): n1 = kích thước tệp `.huf`.
- Bài tay ảnh 8 cấp xám dùng nền **3 bit/điểm ảnh** (`--bit 3`); ảnh thường dùng nền **8 bit**.

## 4. Tái lập thực nghiệm

```bash
python experiments/make_synthetic.py                                   # ảnh tổng hợp, seed cố định
# ảnh chuẩn nằm trong data/chuan/ (thêm ảnh PNG/TIFF/BMP khác nếu cần) — xem data/README.md
python main.py bench --config experiments/config.json --out results/tables/ket_qua.csv
python experiments/plot_results.py                                     # chỉ đọc CSV → hình + bảng Markdown
```

Kết quả: `results/tables/*.csv` (số đo), `results/tables/bang_*.md` (bảng cho báo cáo),
`results/figures/hinh_*.png`, `results/env.txt` (môi trường, phiên bản thư viện, CRC32 từng ảnh).
Thời gian là trung bình 5 lần. Chạy một phần: `--tn 1,3` (khi đó `ket_qua.csv` chỉ chứa các TN vừa chạy).

| TN | Luận điểm | CSV |
|---|---|---|
| TN1 | Chương trình đúng theo giáo trình (tính tay vs chương trình) | `tn1_chi_tiet.csv`, `tn1_tong_hop.csv` |
| TN2 | Huffman sát entropy nhưng bị chặn bởi entropy | `tn2.csv`, `tn2_luoc_do.csv` |
| TN3 | Giới hạn của Huffman, ca biên (+ RLC) | `tn3.csv` |
| TN4 | Dư thừa nội tại điểm ảnh (dự đoán hiệu trái/trên) | `tn4.csv` |
| TN5 | Chi phí header và bảng mã theo kích thước ảnh | `tn5.csv` |
| TN6 | Huffman so với RLC, LZW, zlib-9, PNG, JPEG | `tn6.csv` |

## 5. Kiểm thử

```bash
python -m pytest
```

Gồm: đáp án Buổi 3 và ví dụ slide; tối ưu trên 100 histogram ngẫu nhiên (so với heapq/bitarray, H ≤ L_tb < H+1,
Kraft = 1); mã chuẩn tắc (B=0, A=10, C=110, D=111); khứ hồi L/RGB/RGBA/P × 3 bộ dự đoán × 2 chế độ bảng;
ca biên (một màu, 1×1, hai mức, ảnh rỗng); tệp hỏng (sai magic, cắt cụt, lật bit ở payload/header/palette) phải báo lỗi rõ ràng.

## 6. Định dạng tệp `.huf` (phiên bản 2)

Header 22 byte little-endian: magic `89 48 55 46`, version, color_mode, predictor, table_mode, width, height,
channels, bit_depth, CRC32 (của 18 byte đầu header + palette + điểm ảnh gốc); palette (chỉ ảnh P); bảng mã chỉ lưu **độ dài mã chuẩn tắc**
(dày 256 byte hoặc thưa cặp kí hiệu–độ dài khi n_used < 128); khối dữ liệu: pad_bits, payload_len, payload
(MSB trước). Chế độ `per-channel`: C bảng mã rồi C khối dữ liệu, mỗi kênh một khối. Chi tiết: `huffimg/container.py`.
Tệp phiên bản 1 (cùng bố cục, CRC32 chỉ tính trên điểm ảnh) vẫn đọc được.

## 7. Cấu trúc

```
huffimg/      giam_nguon (thuật toán slide) · canonical · bitio · container · image_io · transforms
              codec · metrics · baselines · viz · cli
tests/        pytest
experiments/  config.json · make_synthetic.py · run_benchmark.py · plot_results.py
data/         chuan/ (ảnh chuẩn) · tong_hop/ (ảnh sinh bằng script)
results/      tables/ · figures/ · env.txt
docs/         bao_cao.md · bao_cao.docx · hinh/
```

## 8. Giả định đang dùng (cần đối chiếu tài liệu gốc)

- Bảng a (`huffman.py --vidu`) chưa có dữ liệu: điền vào `BANG_MAU["a"]` trong `huffimg/giam_nguon.py`
  (đáp án cần khớp L_tb = 2.19, r ≈ 1.37, d = 27.00%). Test tương ứng đang được bỏ qua.
- Ví dụ slide dùng M×N = 10×10 để tần số nguyên (r, d không phụ thuộc M×N).
- RLC: cặp (số lần lặp 1 byte, giá trị điểm ảnh); LZW: mã cố định 12 bit, từ điển 4096 mục, đầy thì đóng băng.
- Định dạng in của lệnh `demo` theo trình tự mô tả trong đề; sẽ chỉnh từng chữ khi có `huffman.py`.
