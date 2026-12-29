"""Huffman chuẩn tắc (canonical Huffman) – phần MỞ RỘNG, không có trong XLA.pdf.

Nguồn: Wikipedia "Canonical Huffman code"; RFC 1951 (DEFLATE) mục 3.2.2.
Tệp .huf chỉ lưu độ dài mã l(k). Từ độ dài, mã được dựng lại duy nhất:
  sắp xếp kí hiệu theo (l(k), k); mã đầu tiên = 0; mã kế tiếp = (mã trước + 1) << (l_mới − l_cũ).
Nhờ vậy bộ giải mã không cần cây hay tần số, và không phụ thuộc cách phá hòa khi dựng cây.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .bitio import BitReader

# Cửa sổ đọc 64 bit, lệch tối đa 7 bit trong byte → mã dài tối đa 57 bit.
# Một mã dài d bit cần tổng tần số ≥ Fibonacci(d+2); d = 58 cần ~1.5·10^12 mẫu → không xảy ra với ảnh thật.
DO_DAI_TOI_DA = 57
_KHOI_VI_TRI = 1 << 22  # số vị trí bit xử lý mỗi lượt khi giải mã (giới hạn bộ nhớ)


class LoiGiaiMa(ValueError):
    """Dòng bit không giải mã được (hỏng, cắt cụt, thừa bit)."""


def kraft(do_dai) -> Fraction:
    """Tổng Kraft Σ 2^(−l(k)) trên các kí hiệu được dùng (l > 0), tính chính xác bằng Fraction."""
    return sum((Fraction(1, 2 ** int(l)) for l in np.asarray(do_dai).ravel() if l > 0), Fraction(0))


def _kiem_tra(do_dai: np.ndarray) -> None:
    if do_dai.size and int(do_dai.max()) > DO_DAI_TOI_DA:
        raise ValueError(f"Độ dài mã {int(do_dai.max())} > {DO_DAI_TOI_DA} bit: không hỗ trợ")
    if kraft(do_dai) > 1:
        raise ValueError("Bộ độ dài mã vi phạm bất đẳng thức Kraft (Σ 2^-l > 1): không tồn tại mã tiền tố")


def ma_chuan_tac(do_dai) -> np.ndarray:
    """Độ dài mã → mã chuẩn tắc (uint64, cùng kích thước). Kí hiệu có l = 0 nhận mã 0 (không dùng)."""
    do_dai = np.asarray(do_dai, dtype=np.int64)
    _kiem_tra(do_dai)
    ma = np.zeros(do_dai.shape, dtype=np.uint64)
    gia_tri, l_truoc = 0, 0
    for k in sorted(np.flatnonzero(do_dai), key=lambda k: (do_dai[k], k)):
        gia_tri <<= int(do_dai[k]) - l_truoc
        ma[k] = gia_tri
        gia_tri += 1
        l_truoc = int(do_dai[k])
    return ma


@dataclass
class BangGiaiMa:
    """Bảng giải mã chuẩn tắc dựng từ độ dài mã.

    Với cửa sổ w gồm max_l bit, các mã độ dài l chiếm khoảng liên tiếp
    [dau_ma[l] << (max_l − l), (dau_ma[l] + dem[l]) << (max_l − l)), tăng dần theo l.
    Do đó độ dài mã ở đầu cửa sổ = phần tử đầu tiên của gioi_han lớn hơn w (searchsorted).
    """

    max_l: int
    cac_l: np.ndarray        # các độ dài có mặt, tăng dần
    gioi_han: np.ndarray     # cận trên (không lấy) của w cho từng độ dài, uint64
    dau_ma: np.ndarray       # mã đầu tiên của từng độ dài, uint64
    chi_so_dau: np.ndarray   # vị trí kí hiệu đầu tiên của từng độ dài trong ky_hieu
    ky_hieu: np.ndarray      # kí hiệu sắp theo (l, k)


def bang_giai_ma(do_dai) -> BangGiaiMa:
    """Dựng bảng giải mã từ độ dài mã (không cần cây, không cần tần số)."""
    do_dai = np.asarray(do_dai, dtype=np.int64)
    _kiem_tra(do_dai)
    ky_hieu = np.array(sorted(np.flatnonzero(do_dai), key=lambda k: (do_dai[k], k)), dtype=np.int64)
    ma = ma_chuan_tac(do_dai)
    max_l = int(do_dai.max()) if ky_hieu.size else 0
    cac_l, chi_so_dau, dem = np.unique(do_dai[ky_hieu], return_index=True, return_counts=True)
    dau_ma = ma[ky_hieu[chi_so_dau]] if ky_hieu.size else np.zeros(0, np.uint64)
    dich = (max_l - cac_l).astype(np.uint64)
    gioi_han = (dau_ma + dem.astype(np.uint64)) << dich
    return BangGiaiMa(max_l, cac_l.astype(np.int64), gioi_han, dau_ma, chi_so_dau.astype(np.int64), ky_hieu)


def _do_dai_tai(reader: BitReader, bang: BangGiaiMa, vi_tri: np.ndarray):
    """Với mỗi vị trí bit: (độ dài mã bắt đầu tại đó, chỉ số độ dài); 0 nếu không phải mã hợp lệ."""
    w = reader.cua_so(vi_tri, bang.max_l)
    j = np.searchsorted(bang.gioi_han, w, side="right")
    hop_le = j < bang.cac_l.size
    j_an_toan = np.minimum(j, bang.cac_l.size - 1)
    return np.where(hop_le, bang.cac_l[j_an_toan], 0), j_an_toan, w


def giai_ma(reader: BitReader, bang: BangGiaiMa, so_ky_hieu: int) -> np.ndarray:
    """Giải mã đúng `so_ky_hieu` kí hiệu (= M×N×C) từ dòng bit; bit đệm cuối phải bằng 0.

    Bước 1 (vector hóa): tính độ dài mã bắt đầu tại MỌI vị trí bit.
    Bước 2 (tuần tự nhưng rẻ): nhảy p ← p + l(p) để lấy vị trí bắt đầu của từng từ mã.
    Bước 3 (vector hóa): tra kí hiệu tại các vị trí đó.
    """
    if so_ky_hieu == 0:
        if reader.so_bit:
            raise LoiGiaiMa("Ảnh rỗng nhưng payload còn dữ liệu")
        return np.zeros(0, dtype=np.uint8)
    if bang.ky_hieu.size == 0:
        raise LoiGiaiMa("Bảng mã rỗng nhưng ảnh có điểm ảnh")
    n_bit = reader.so_bit
    do_dai_tai = np.empty(n_bit, dtype=np.uint8)
    for dau in range(0, n_bit, _KHOI_VI_TRI):
        vi_tri = np.arange(dau, min(dau + _KHOI_VI_TRI, n_bit), dtype=np.int64)
        do_dai_tai[dau:dau + vi_tri.size] = _do_dai_tai(reader, bang, vi_tri)[0]
    nhay = do_dai_tai.tobytes()  # tra bytes trong vòng lặp Python nhanh hơn tra mảng numpy

    vi_tri_ma = []
    them = vi_tri_ma.append
    p = 0
    for _ in range(so_ky_hieu):
        if p >= n_bit:
            raise LoiGiaiMa(f"Dòng bit hết sau {len(vi_tri_ma)} kí hiệu, cần {so_ky_hieu}")
        l = nhay[p]
        if l == 0:
            raise LoiGiaiMa(f"Chuỗi bit tại vị trí {p} không phải từ mã hợp lệ")
        them(p)
        p += l
    if p != n_bit:
        raise LoiGiaiMa(f"Số bit không khớp: đọc {p} bit, payload có {n_bit} bit dữ liệu")
    if not reader.bit_dem_bang_0():
        raise LoiGiaiMa("Bit đệm cuối payload khác 0")

    vi_tri_ma = np.asarray(vi_tri_ma, dtype=np.int64)
    l, j, w = _do_dai_tai(reader, bang, vi_tri_ma)
    chi_so = bang.chi_so_dau[j] + ((w >> (bang.max_l - l).astype(np.uint64)) - bang.dau_ma[j]).astype(np.int64)
    return bang.ky_hieu[chi_so].astype(np.uint8)
