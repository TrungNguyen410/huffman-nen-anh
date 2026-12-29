"""Kiểm thử thuật toán giảm nguồn theo slide: đáp án Buổi 3, ví dụ slide, tính tối ưu, ca biên."""
import heapq
import itertools
from fractions import Fraction

import numpy as np
import pytest

from huffimg.canonical import kraft
from huffimg.giam_nguon import (BANG_MAU, bao_cao_demo, do_dai_ma, do_dai_tu_histogram, gan_ma,
                                giam_nguon, tan_so_tu_bang, tinh_ket_qua)
from huffimg.metrics import entropy


def do_dai_heapq(tan_so: dict) -> dict:
    """Huffman tham chiếu bằng heapq (CHỈ dùng trong test để đối chứng tổng số bit)."""
    dem = itertools.count()
    heap = [(n, next(dem), [k]) for k, n in tan_so.items() if n > 0]
    l = {k: 0 for _, _, (k,) in heap}
    heapq.heapify(heap)
    while len(heap) > 1:
        n1, _, a = heapq.heappop(heap)
        n2, _, b = heapq.heappop(heap)
        for k in a + b:
            l[k] += 1
        heapq.heappush(heap, (n1 + n2, next(dem), a + b))
    return l


def _chay_bang(ten):
    bang = BANG_MAU[ten]
    tan_so = tan_so_tu_bang(bang)
    kq = giam_nguon(tan_so)
    return bang, tan_so, kq, tinh_ket_qua(kq, bang["M"], bang["N"], bang["bit_nen"])


def test_dap_an_buoi3_bang_b():
    _, tan_so, kq, t = _chay_bang("b")
    assert dict(tan_so) == {"b5": 4500, "b6": 2500, "b4": 1400, "b1": 600, "b2": 550, "b3": 450}
    assert gan_ma(kq.goc) == {"b5": "1", "b6": "01", "b4": "001", "b1": "0001", "b2": "00000", "b3": "00001"}
    assert t["L_tb"] == Fraction(211, 100)
    assert (t["n2"], t["n1"]) == (30000, 21100)
    assert round(float(t["r"]), 4) == 1.4218
    assert round(float(t["d"]), 4) == 0.2967


@pytest.mark.skipif(BANG_MAU["a"] is None, reason="Chưa có bảng a (cần huffman.py --vidu)")
def test_vidu_bang_a():
    _, _, _, t = _chay_bang("a")
    assert round(float(t["L_tb"]), 2) == 2.19
    assert round(float(t["r"]), 2) == 1.37
    assert f"{float(t['d']) * 100:.2f}" == "27.00"


def test_vi_du_slide_do_dai():
    _, _, kq, t = _chay_bang("slide")
    l = do_dai_ma(kq.goc)
    assert [l[k] for k in ("a2", "a6", "a1", "a4", "a3", "a5")] == [1, 2, 3, 4, 5, 5]
    assert t["L_tb"] == Fraction(22, 10)
    assert round(float(t["r"]), 4) == 1.3636
    assert f"{float(t['d']) * 100:.2f}" == "26.67"


def test_heapq_lech_dap_an_slide_nhung_cung_tong_bit():
    """Minh chứng lý do không dùng heapq: độ dài khác (1,2,4,4,4,4) nhưng cùng L = 2.2."""
    tan_so = dict(tan_so_tu_bang(BANG_MAU["slide"]))
    l_heap = do_dai_heapq(tan_so)
    assert sorted(l_heap.values()) == [1, 2, 4, 4, 4, 4]
    l_slide = do_dai_ma(giam_nguon(tan_so).goc)
    assert sum(tan_so[k] * l_heap[k] for k in tan_so) == sum(tan_so[k] * l_slide[k] for k in tan_so) == 220


def test_phan_tu_moi_dung_duoi_phan_tu_cu():
    # a:2, b:1, c:1 → GN1: b+c = 2 đứng DƯỚI a → G: trái a (bit 0), phải N1 (bit 1).
    kq = giam_nguon([("a", 2), ("b", 1), ("c", 1)])
    assert [x.ten for x in kq.cac_cot[1]] == ["a", "N1"]
    assert gan_ma(kq.goc) == {"a": "0", "b": "10", "c": "11"}


def test_on_dinh_khi_bang_nhau_giu_thu_tu_nhap():
    # GN1: z+w = 10 lên đầu bảng; GN2: x+y = 10 bằng N1 nên đứng dưới N1 → G: N1 (0), N2 (1).
    kq = giam_nguon([("x", 5), ("y", 5), ("z", 5), ("w", 5)])
    assert [x.ten for x in kq.cac_cot[0]] == ["x", "y", "z", "w"]
    assert [x.ten for x in kq.cac_cot[2]] == ["N1", "N2"]
    assert gan_ma(kq.goc) == {"z": "00", "w": "01", "x": "10", "y": "11"}


def _histogram_ngau_nhien(rng, i):
    so_ky_hieu = int(rng.integers(2, 257))
    kieu = i % 4
    if kieu == 0:
        n = rng.integers(1, 1000, so_ky_hieu)
    elif kieu == 1:  # lệch mạnh (gần hình học)
        n = np.maximum(1, (1e6 * 0.7 ** np.arange(so_ky_hieu))).astype(np.int64)
    elif kieu == 2:  # nhiều giá trị bằng nhau
        n = rng.integers(1, 4, so_ky_hieu)
    else:  # giống ảnh: phân bố chuẩn quanh một mức
        n = (1e5 * np.exp(-((np.arange(so_ky_hieu) - so_ky_hieu / 2) / (so_ky_hieu / 6)) ** 2)).astype(np.int64) + 1
    return {int(k): int(v) for k, v in enumerate(rng.permutation(n))}


@pytest.mark.parametrize("i", range(100))
def test_toi_uu_100_histogram(i):
    rng = np.random.default_rng(1000 + i)
    tan_so = _histogram_ngau_nhien(rng, i)
    l = do_dai_ma(giam_nguon(tan_so).goc)
    l_heap = do_dai_heapq(tan_so)
    tong = sum(tan_so[k] * l[k] for k in tan_so)
    assert tong == sum(tan_so[k] * l_heap[k] for k in tan_so)
    n = sum(tan_so.values())
    H = entropy(np.array(list(tan_so.values())))
    L = tong / n
    assert H - 1e-12 <= L < H + 1
    assert kraft(list(l.values())) == 1


@pytest.mark.parametrize("i", range(0, 100, 10))
def test_doi_chung_bitarray(i):
    util = pytest.importorskip("bitarray.util")
    tan_so = _histogram_ngau_nhien(np.random.default_rng(1000 + i), i)
    ma_ba = util.huffman_code(tan_so)
    l = do_dai_ma(giam_nguon(tan_so).goc)
    assert sum(tan_so[k] * l[k] for k in tan_so) == sum(tan_so[k] * len(ma_ba[k]) for k in tan_so)


def test_ca_bien():
    assert giam_nguon({}).goc is None and gan_ma(None) == {}
    assert gan_ma(giam_nguon({"x": 7}).goc) == {"x": "0"}           # một kí hiệu: ép độ dài 1
    assert gan_ma(giam_nguon({"x": 7, "y": 3}).goc) == {"x": "0", "y": "1"}
    assert gan_ma(giam_nguon({"x": 7, "z": 0, "y": 3}).goc) == {"x": "0", "y": "1"}  # n_k = 0 bị bỏ
    with pytest.raises(ValueError):
        giam_nguon({"x": -1})


def test_do_dai_tu_histogram():
    hist = np.zeros(256, np.int64)
    hist[[1, 2, 3, 4, 5, 6]] = [600, 550, 450, 1400, 4500, 2500]
    l = do_dai_tu_histogram(hist)
    assert l.dtype == np.uint8 and l.shape == (256,)
    assert list(l[1:7]) == [4, 5, 5, 3, 1, 2] and l.sum() == 20
    assert do_dai_tu_histogram(np.zeros(256)).sum() == 0
    mot = np.zeros(256, np.int64)
    mot[9] = 100
    assert do_dai_tu_histogram(mot)[9] == 1


def test_tan_so_tu_bang_bao_loi():
    with pytest.raises(ValueError):
        tan_so_tu_bang({"M": 3, "N": 3, "xac_suat": [("x", ".5"), ("y", ".5")]})  # 4.5 không nguyên
    with pytest.raises(ValueError):
        tan_so_tu_bang({"M": 10, "N": 10, "xac_suat": [("x", ".5"), ("y", ".4")]})  # tổng ≠ 1


def test_demo_in_dung_trinh_tu():
    bang = BANG_MAU["b"]
    van_ban = bao_cao_demo(tan_so_tu_bang(bang), bang["M"], bang["N"], 3, bang["tieu_de"], in_ra=False)
    vi_tri = [van_ban.index(m) for m in ("Tổng xác suất", "BƯỚC 1", "GN1", "BƯỚC 2", "BẢNG MÃ", "KẾT QUẢ")]
    assert vi_tri == sorted(vi_tri)
    for dong in ("= 2.11 bit/điểm ảnh", "= 30000 bit", "= 21100 bit",
                 "r  = n2/n1 = 30000/21100 = 1.4218", "(29.67%)", "b3      |    0.045 | 00001 |      5"):
        assert dong in van_ban
