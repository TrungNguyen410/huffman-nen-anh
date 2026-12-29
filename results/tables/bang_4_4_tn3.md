**Bảng 4.4. Giới hạn của Huffman ở các ca biên (TN3)**

| Ảnh | Số mức | H | L_tb | η (%) | L_tb − H | n1 (byte) | r_lt | r_tt | d (%) | RLC (byte) | r_RLC | Khôi phục đúng |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mot_mau_256 | 1 | 0.0000 | 1.0000 | 0.00 | 1.0000 | 8224 | 8.00 | 7.97 | 87.45 | 516 | 127.01 | Có |
| nhi_phan_256 | 2 | 0.7543 | 1.0000 | 75.43 | 0.2457 | 8226 | 8.00 | 7.97 | 87.45 | 3282 | 19.97 | Có |
| tam_muc_256 | 8 | 2.4088 | 2.4374 | 98.83 | 0.0286 | 20014 | 3.28 | 3.27 | 69.46 | 23942 | 2.74 | Có |
| nhieu_deu_256 | 256 | 7.9972 | 8.0000 | 99.97 | 0.0028 | 65822 | 1.00 | 1.00 | -0.44 | 130596 | 0.50 | Có |

*Ghi chú:* n2 = số byte điểm ảnh thô M×N×C (8 bit/mẫu), không phải kích thước tệp PNG/JPG gốc; n1 = kích thước tệp .huf (gồm header, bảng mã, payload); r_lt = M·N·C·8 / Σ n_k·l(k) (không header); d = 1 − 1/r_tt. RLC: cặp (số lần lặp, giá trị), mỗi cặp 2 byte.
