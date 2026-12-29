"""Kiểm thử các đại lượng: p(k), H, L_tb, η, r, d, bpp, PSNR, khôi phục đúng."""
import math

import numpy as np

from huffimg import metrics


def test_entropy_bang_b_va_hieu_suat():
    hist = np.array([4500, 2500, 1400, 600, 550, 450])
    H = metrics.entropy(hist)
    assert round(H, 4) == 2.0905
    L = metrics.l_tb(hist, [1, 2, 3, 4, 5, 5])
    assert math.isclose(L, 2.11)
    assert round(metrics.eta(H, L) * 100, 1) == 99.1


def test_entropy_bien():
    assert metrics.entropy(np.full(256, 7)) == 8.0
    assert metrics.entropy(np.array([0, 100, 0])) == 0.0
    assert metrics.entropy(np.zeros(256)) == 0.0


def test_mot_mau_khong_chia_cho_0():
    assert metrics.eta(0.0, 1.0) == 0.0    # ảnh một màu: H = 0, L_tb = 1
    assert math.isnan(metrics.eta(0.0, 0.0))  # ảnh rỗng
    assert math.isnan(metrics.r_tt(100, 0))
    assert math.isnan(metrics.d(math.nan))


def test_ty_le_va_du_thua_vi_du_slide():
    r = metrics.r_lt(300, 220)
    assert round(r, 4) == 1.3636 and f"{metrics.d(r) * 100:.2f}" == "26.67"
    r = metrics.r_tt(1000, 100)  # ví dụ 1000 byte → 100 byte
    assert r == 10 and math.isclose(metrics.d(r), 0.9)
    assert metrics.bpp(1000, 1000) == 8


def test_psnr_mse_va_khoi_phuc_dung():
    a = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert metrics.psnr(a, a) == math.inf and metrics.is_lossless(a, a.copy())
    b = a.copy()
    b[0, 0] ^= 1
    assert metrics.mse(a, b) == 1 / 256
    assert not metrics.is_lossless(a, b)
    assert not metrics.is_lossless(a, a.reshape(256))
    assert math.isclose(metrics.psnr(a, b), 10 * math.log10(255 ** 2 * 256))


def test_histogram_va_xac_suat():
    h = metrics.histogram(np.array([[0, 0], [255, 3]], np.uint8))
    assert h.shape == (256,) and h[0] == 2 and h[255] == 1 and h.sum() == 4
    assert math.isclose(metrics.xac_suat(h).sum(), 1.0)
