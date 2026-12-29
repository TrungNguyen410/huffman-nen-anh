"""Mã hóa dự đoán trước Huffman (phần MỞ RỘNG): khai thác dư thừa nội tại điểm ảnh.

Hiệu trái: e(i, j) = (x(i, j) − x(i, j−1)) mod 256, cột đầu giữ nguyên x(i, 0).
Hiệu trên: e(i, j) = (x(i, j) − x(i−1, j)) mod 256, hàng đầu giữ nguyên x(0, j).
Phép ngược: x = tổng dồn của e theo cùng trục, mod 256 → khôi phục chính xác (không mất thông tin).
Ảnh nhiều kênh: tính riêng trên từng kênh (trục kênh không bị trộn).
"""
from __future__ import annotations

import numpy as np

_TRUC = {"left": 1, "up": 0}  # hiệu trái: theo cột (trục 1); hiệu trên: theo hàng (trục 0)


def _truc(mode: str) -> int | None:
    if mode == "none":
        return None
    if mode not in _TRUC:
        raise ValueError(f"Bộ dự đoán {mode!r} không hợp lệ (none|left|up)")
    return _TRUC[mode]


def forward(img: np.ndarray, mode: str) -> np.ndarray:
    """Ảnh → ảnh hiệu (uint8, mod 256)."""
    x = np.asarray(img, dtype=np.uint8)
    truc = _truc(mode)
    if truc is None:
        return x.copy()
    e = x.copy()
    sau = [slice(None)] * x.ndim
    truoc = [slice(None)] * x.ndim
    sau[truc], truoc[truc] = slice(1, None), slice(None, -1)
    np.subtract(x[tuple(sau)], x[tuple(truoc)], out=e[tuple(sau)])  # uint8: tự quấn mod 256
    return e


def inverse(res: np.ndarray, mode: str) -> np.ndarray:
    """Ảnh hiệu → ảnh gốc: cộng dồn mod 256 (np.cumsum với dtype uint8)."""
    e = np.asarray(res, dtype=np.uint8)
    truc = _truc(mode)
    if truc is None:
        return e.copy()
    return np.cumsum(e, axis=truc, dtype=np.uint8)
