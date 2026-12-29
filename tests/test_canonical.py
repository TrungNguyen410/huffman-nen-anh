"""Kiểm thử Huffman chuẩn tắc: ví dụ Wikipedia, tính tiền tố, Kraft, giải mã."""
from fractions import Fraction

import numpy as np
import pytest

from huffimg.bitio import BitReader, pack_vectorized
from huffimg.canonical import LoiGiaiMa, bang_giai_ma, giai_ma, kraft, ma_chuan_tac
from huffimg.giam_nguon import do_dai_tu_histogram


def _chuoi(ma, do_dai):
    return {k: format(int(ma[k]), f"0{int(do_dai[k])}b") for k in np.flatnonzero(do_dai)}


def test_vi_du_wikipedia():
    A, B, C, D = 0, 1, 2, 3
    do_dai = np.zeros(256, np.uint8)
    do_dai[[B, A, C, D]] = [1, 2, 3, 3]
    m = _chuoi(ma_chuan_tac(do_dai), do_dai)
    assert m == {B: "0", A: "10", C: "110", D: "111"}


def _khong_tien_to(ma_chuoi):
    cac_ma = sorted(ma_chuoi.values())
    return all(not cac_ma[i + 1].startswith(cac_ma[i]) for i in range(len(cac_ma) - 1))


@pytest.mark.parametrize("seed", range(20))
def test_tien_to_va_kraft_tren_histogram_ngau_nhien(seed):
    rng = np.random.default_rng(seed)
    hist = np.zeros(256, np.int64)
    dung = rng.choice(256, int(rng.integers(2, 257)), replace=False)
    hist[dung] = rng.integers(1, 10_000, dung.size)
    l = do_dai_tu_histogram(hist)
    m = _chuoi(ma_chuan_tac(l), l)
    assert all(len(m[k]) == l[k] for k in m)  # mã chuẩn tắc giữ nguyên độ dài Huffman
    assert _khong_tien_to(m)
    assert kraft(l) == 1


def test_kraft_va_tu_choi_do_dai_vo_ly():
    assert kraft([1, 2, 3, 3]) == 1
    assert kraft([1]) == Fraction(1, 2)
    assert kraft([0, 0]) == 0
    with pytest.raises(ValueError):
        ma_chuan_tac([1, 1, 1])  # Σ 2^-l = 1.5 > 1
    with pytest.raises(ValueError):
        bang_giai_ma([58, 1])    # vượt độ dài tối đa hỗ trợ


@pytest.mark.parametrize("seed", range(10))
def test_giai_ma_khop_ma_hoa(seed):
    rng = np.random.default_rng(seed)
    x = rng.geometric(0.2, 5000).clip(0, 255).astype(np.uint8)
    l = do_dai_tu_histogram(np.bincount(x, minlength=256))
    payload, pad, n_bit = pack_vectorized(x, ma_chuan_tac(l), l)
    y = giai_ma(BitReader(payload, n_bit), bang_giai_ma(l), x.size)
    assert np.array_equal(x, y)


def test_giai_ma_bao_loi_khi_thieu_hoac_thua_bit():
    l = np.zeros(256, np.uint8)
    l[[0, 1]] = 1  # mã 0 → kí hiệu 0, mã 1 → kí hiệu 1
    bang = bang_giai_ma(l)
    with pytest.raises(LoiGiaiMa):
        giai_ma(BitReader(b"\x00", 8), bang, 9)  # cần 9 kí hiệu, chỉ có 8 bit
    with pytest.raises(LoiGiaiMa):
        giai_ma(BitReader(b"\x00", 8), bang, 7)  # thừa 1 bit
    mot = np.zeros(256, np.uint8)
    mot[5] = 1  # một kí hiệu: chỉ mã "0" hợp lệ
    with pytest.raises(LoiGiaiMa):
        giai_ma(BitReader(b"\x80", 8), bang_giai_ma(mot), 8)
    assert list(giai_ma(BitReader(b"\x00", 8), bang_giai_ma(mot), 8)) == [5] * 8
