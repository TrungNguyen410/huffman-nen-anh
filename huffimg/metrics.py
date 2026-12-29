"""Các đại lượng đánh giá nén.

Theo giáo trình XLA.pdf: p(k) = n_k/n; L_tb = Σ l(k)·p(k); r = n2/n1 (n2 = gốc, n1 = sau nén);
d = 1 − 1/r. Lưu ý: Gonzalez & Woods viết C_R = n1/n2 với n1 là bản GỐC (nhãn ngược, giá trị như nhau);
trong code dùng tên n_goc, n_nen để tránh nhầm.
MỞ RỘNG (không có trong XLA.pdf): entropy H, hiệu suất η = H/L_tb, bpp, MSE, PSNR, CRC32.
"""
from __future__ import annotations

import math
import zlib

import numpy as np


def histogram(ky_hieu: np.ndarray) -> np.ndarray:
    """Lược đồ xám h(k) = n_k, k = 0..255."""
    return np.bincount(np.asarray(ky_hieu, dtype=np.uint8).ravel(), minlength=256).astype(np.int64)


def xac_suat(hist: np.ndarray) -> np.ndarray:
    """p(k) = n_k / n (mảng 0 nếu n = 0)."""
    hist = np.asarray(hist, dtype=np.float64)
    n = hist.sum()
    return hist / n if n else np.zeros_like(hist)


def entropy(hist: np.ndarray) -> float:
    """Entropy H = −Σ p(k)·log2 p(k) (bit/kí hiệu); ảnh một mức xám có H = 0."""
    p = xac_suat(hist)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum()) + 0.0  # + 0.0 để −0.0 thành 0.0


def l_tb(hist: np.ndarray, do_dai: np.ndarray) -> float:
    """Số bit trung bình L_tb = Σ l(k)·p(k)."""
    return float((xac_suat(hist) * np.asarray(do_dai, dtype=np.float64)).sum())


def eta(H: float, L: float) -> float:
    """Hiệu suất mã η = H / L_tb; L_tb = 0 (ảnh rỗng) → NaN thay vì chia cho 0."""
    return H / L if L > 0 else math.nan


def _ty_le(n_goc: float, n_nen: float) -> float:
    return n_goc / n_nen if n_nen > 0 else math.nan


def r_lt(n_goc_bit: float, n_nen_bit: float) -> float:
    """Tỉ lệ nén lý thuyết theo slide: n2 = M·N·C·bit_nen, n1 = M·N·C·L_tb (không header)."""
    return _ty_le(n_goc_bit, n_nen_bit)


def r_tt(n_goc_byte: float, n_nen_byte: float) -> float:
    """Tỉ lệ nén thực tế: n2 = byte điểm ảnh thô, n1 = kích thước tệp .huf (có header + bảng mã)."""
    return _ty_le(n_goc_byte, n_nen_byte)


def d(r: float) -> float:
    """Độ dư thừa dữ liệu d = 1 − 1/r."""
    return 1 - 1 / r if r and not math.isnan(r) else math.nan


def bpp(n_nen_byte: float, so_diem_anh: int) -> float:
    """Số bit trên một điểm ảnh của tệp nén (ảnh màu: tính trên điểm ảnh, không trên mẫu kênh)."""
    return 8 * n_nen_byte / so_diem_anh if so_diem_anh else math.nan


def crc32(pixels: np.ndarray) -> int:
    """CRC32 của byte điểm ảnh (thứ tự hàng, kênh xen kẽ)."""
    return zlib.crc32(np.ascontiguousarray(pixels, dtype=np.uint8).tobytes()) & 0xFFFFFFFF


def mse(a: np.ndarray, b: np.ndarray) -> float:
    """Sai số bình phương trung bình."""
    return float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))


def psnr(a: np.ndarray, b: np.ndarray, dinh: float = 255.0) -> float:
    """PSNR (dB) = 10·log10(đỉnh² / MSE); MSE = 0 → +∞."""
    e = mse(a, b)
    return math.inf if e == 0 else 10 * math.log10(dinh ** 2 / e)


def is_lossless(goc: np.ndarray, khoi_phuc: np.ndarray) -> bool:
    """"Khôi phục đúng" CHỈ khi cùng kích thước, np.array_equal và CRC32 trùng nhau."""
    goc, khoi_phuc = np.asarray(goc), np.asarray(khoi_phuc)
    return (goc.shape == khoi_phuc.shape and np.array_equal(goc, khoi_phuc)
            and crc32(goc) == crc32(khoi_phuc))
