"""Các phương pháp đối chứng cho TN3, TN6. n2 luôn là byte điểm ảnh thô M×N×C.

RLC và LZW thuộc giáo trình XLA.pdf (Chương 5). GIẢ ĐỊNH (cần đối chiếu slide khi có XLA.pdf):
  * RLC: quét theo hàng, mỗi loạt điểm ảnh giống nhau ghi thành cặp (số lần lặp 1 byte, giá trị
    điểm ảnh C byte); loạt dài hơn 255 được tách.
  * LZW: từ điển khởi tạo 256 mục (mọi byte), mã cố định 12 bit, tối đa 4096 mục; đầy thì
    ngừng thêm (từ điển đóng băng). Chạy trên dòng byte thô (hàng, kênh xen kẽ).
zlib-9 (DEFLATE, RFC 1951), PNG (optimize) và JPEG (ITU-T T.81) là phần MỞ RỘNG; JPEG mất thông tin.
"""
from __future__ import annotations

import io
import math
import zlib

import numpy as np
from PIL import Image

from . import metrics
from .image_io import AnhSo

LZW_BIT = 12
LZW_TOI_DA = 1 << LZW_BIT


# ---------------------------------------------------------------- RLC
def _diem_anh(pixels: np.ndarray) -> np.ndarray:
    """Mảng điểm ảnh dạng (số điểm, C) theo thứ tự quét hàng."""
    p = np.ascontiguousarray(pixels, dtype=np.uint8)
    return p.reshape(-1, 1) if p.ndim == 2 else p.reshape(-1, p.shape[2])


def rlc_encode(pixels: np.ndarray) -> bytes:
    """Mã hóa loạt dài: chuỗi cặp (số lần lặp, giá trị điểm ảnh)."""
    x = _diem_anh(pixels)
    if x.shape[0] == 0:
        return b""
    bien = np.flatnonzero(np.any(x[1:] != x[:-1], axis=1)) + 1
    dau = np.concatenate([[0], bien])
    dai = np.diff(np.concatenate([dau, [x.shape[0]]]))
    so_cap = (dai + 254) // 255                       # loạt > 255 tách thành nhiều cặp
    dem = np.full(int(so_cap.sum()), 255, dtype=np.uint8)
    dem[np.cumsum(so_cap) - 1] = dai - 255 * (so_cap - 1)
    gia_tri = np.repeat(x[dau], so_cap, axis=0)
    return np.column_stack([dem, gia_tri]).astype(np.uint8).tobytes()


def rlc_decode(du_lieu: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Giải mã RLC về mảng có kích thước `shape`."""
    C = 1 if len(shape) == 2 else shape[2]
    cap = np.frombuffer(du_lieu, dtype=np.uint8).reshape(-1, 1 + C)
    return np.repeat(cap[:, 1:], cap[:, 0], axis=0).reshape(shape)


def rlc_size(pixels: np.ndarray) -> int:
    return len(rlc_encode(pixels))


# ---------------------------------------------------------------- LZW
def lzw_encode(du_lieu: bytes) -> list[int]:
    """LZW: trả về dãy mã (mỗi mã ghi bằng LZW_BIT bit). Từ điển lưu (mã tiền tố, byte) → mã."""
    if not du_lieu:
        return []
    tu_dien: dict[tuple[int, int], int] = {}
    ma_moi = 256
    ra = []
    w = du_lieu[0]
    for c in du_lieu[1:]:
        k = (w, c)
        if k in tu_dien:
            w = tu_dien[k]
            continue
        ra.append(w)
        if ma_moi < LZW_TOI_DA:
            tu_dien[k] = ma_moi
            ma_moi += 1
        w = c
    ra.append(w)
    return ra


def lzw_decode(ma: list[int]) -> bytes:
    """Giải mã LZW (dùng trong test để chứng minh đối chứng không mất thông tin)."""
    if not ma:
        return b""
    tu_dien = {i: bytes([i]) for i in range(256)}
    w = tu_dien[ma[0]]
    ra = [w]
    for k in ma[1:]:
        if k in tu_dien:
            muc = tu_dien[k]
        elif k == len(tu_dien):  # trường hợp cScSc: mã vừa được tạo
            muc = w + w[:1]
        else:
            raise ValueError(f"Mã LZW không hợp lệ: {k}")
        ra.append(muc)
        if len(tu_dien) < LZW_TOI_DA:
            tu_dien[len(tu_dien)] = w + muc[:1]
        w = muc
    return b"".join(ra)


def lzw_size(pixels: np.ndarray) -> int:
    """Số byte của dòng mã LZW (mã cố định LZW_BIT bit, đệm tới byte)."""
    return math.ceil(len(lzw_encode(np.ascontiguousarray(pixels, np.uint8).tobytes())) * LZW_BIT / 8)


# ---------------------------------------------------------------- DEFLATE / PNG / JPEG (mở rộng)
def zlib_size(pixels: np.ndarray) -> int:
    return len(zlib.compress(np.ascontiguousarray(pixels, np.uint8).tobytes(), 9))


def _pil(anh: AnhSo) -> Image.Image:
    im = Image.frombytes(anh.mode, (anh.rong, anh.cao), anh.pixels.tobytes())
    if anh.mode == "P":
        im.putpalette(anh.palette, "RGB")
    return im


def png_size(anh: AnhSo) -> int:
    """Kích thước PNG với optimize=True (bộ lọc dự đoán + DEFLATE)."""
    buf = io.BytesIO()
    _pil(anh).save(buf, format="PNG", optimize=True)
    return buf.tell()


def jpeg_size_psnr(anh: AnhSo, chat_luong: int) -> tuple[int, float]:
    """(kích thước JPEG, PSNR so với ảnh gốc). RGBA/P được đổi sang RGB (JPEG không có alpha/palette)."""
    im = _pil(anh)
    if im.mode not in ("L", "RGB"):
        im = im.convert("RGB")
    goc = np.asarray(im)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=chat_luong)
    kich_thuoc = buf.tell()
    buf.seek(0)
    with Image.open(buf) as giai:
        return kich_thuoc, metrics.psnr(goc, np.asarray(giai.convert(im.mode)))
