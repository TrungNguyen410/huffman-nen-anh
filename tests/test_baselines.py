"""Kiểm thử các phương pháp đối chứng: RLC, LZW khôi phục đúng; zlib/PNG/JPEG đo được."""
import numpy as np
import pytest

from huffimg import baselines
from huffimg.image_io import tu_mang


@pytest.mark.parametrize("pixels", [
    np.full((20, 30), 9, np.uint8),
    np.random.default_rng(0).integers(0, 3, (17, 23)).astype(np.uint8),
    np.random.default_rng(1).integers(0, 2, (8, 9, 3)).astype(np.uint8) * 255,
    np.zeros((0, 0), np.uint8),
], ids=["mot_mau", "ba_muc", "rgb", "rong"])
def test_rlc_khu_hoi(pixels):
    du_lieu = baselines.rlc_encode(pixels)
    assert np.array_equal(baselines.rlc_decode(du_lieu, pixels.shape), pixels)


def test_rlc_tach_loat_dai_va_kich_thuoc():
    x = np.full((1, 600), 7, np.uint8)  # 600 = 255 + 255 + 90 → 3 cặp
    assert baselines.rlc_encode(x) == bytes([255, 7, 255, 7, 90, 7])
    assert baselines.rlc_size(np.array([[1, 2, 3]], np.uint8)) == 6  # không có loạt: gấp đôi


def test_lzw_vi_du_kinh_dien_va_khu_hoi():
    ma = baselines.lzw_encode(b"TOBEORNOTTOBEORTOBEORNOT")
    assert ma == [84, 79, 66, 69, 79, 82, 78, 79, 84, 256, 258, 260, 265, 259, 261, 263]  # ví dụ Wikipedia
    du_lieu = np.random.default_rng(2).integers(0, 4, 20000).astype(np.uint8).tobytes()
    assert baselines.lzw_decode(baselines.lzw_encode(du_lieu)) == du_lieu  # có cả lúc từ điển đầy
    assert baselines.lzw_encode(b"") == [] and baselines.lzw_decode([]) == b""


def test_zlib_png_jpeg():
    y, x = np.mgrid[0:64, 0:64]
    anh = tu_mang(((x + y) * 2).astype(np.uint8))
    assert baselines.zlib_size(anh.pixels) < anh.pixels.size
    assert baselines.png_size(anh) > 0
    kt, ps = baselines.jpeg_size_psnr(anh, 90)
    assert kt > 0 and 30 < ps < float("inf")
