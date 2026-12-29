**Bảng 4.5. Ảnh hưởng của bộ dự đoán (TN4)**

| Ảnh | H (không) | H (trái) | H (trên) | r_tt (không) | r_tt (trái) | r_tt (trên) |
|---|---|---|---|---|---|---|
| airplane | 6.6639 | 4.6891 | 4.7172 | 1.20 | 1.70 | 1.69 |
| baboon | 7.7624 | 6.5276 | 6.7886 | 1.03 | 1.22 | 1.17 |
| barbara | 7.6723 | 5.8954 | 5.5852 | 1.04 | 1.35 | 1.42 |
| cameraman | 7.0097 | 5.0290 | 5.0705 | 1.13 | 1.57 | 1.56 |
| peppers | 7.6612 | 4.5972 | 4.7261 | 1.04 | 1.73 | 1.68 |
| sailboat | 7.7622 | 5.8047 | 5.8303 | 1.03 | 1.37 | 1.36 |
| man_hinh_tong_hop | 4.2846 | 1.5810 | 1.4289 | 1.84 | 4.04 | 4.32 |
| gradient_256 | 8.0000 | 0.0369 | 0.0679 | 1.00 | 7.97 | 7.50 |

*Ghi chú:* n2 = số byte điểm ảnh thô M×N×C (8 bit/mẫu), không phải kích thước tệp PNG/JPG gốc; n1 = kích thước tệp .huf (gồm header, bảng mã, payload); r_lt = M·N·C·8 / Σ n_k·l(k) (không header); d = 1 − 1/r_tt. H tính trên ảnh hiệu (mod 256) khi có dự đoán.
