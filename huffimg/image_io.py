"""Đọc ảnh bằng Pillow thành mảng numpy và ghi ảnh khôi phục (LUÔN là PNG, không bao giờ JPEG).

Hỗ trợ trực tiếp 4 chế độ: L (xám 8 bit), RGB (24 bit), RGBA (32 bit), P (ảnh chỉ số + palette).
Chế độ khác được đổi khi đọc: '1' → L (0/255), LA/PA → RGBA, ảnh có màu trong suốt (tRNS) → RGBA,
CMYK/YCbCr/LAB/HSV → RGB. Ảnh hơn 8 bit/kênh (I;16, I, F, RGB/RGBA/LA 16 bit) bị từ chối.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

SO_KENH = {"L": 1, "RGB": 3, "RGBA": 4, "P": 1}
_DOI_CHE_DO = {"1": "L", "LA": "RGBA", "PA": "RGBA", "CMYK": "RGB", "YCbCr": "RGB",
               "LAB": "RGB", "HSV": "RGB", "RGBX": "RGB"}


@dataclass
class AnhSo:
    """Ảnh số: mảng điểm ảnh uint8 (M×N hoặc M×N×C), chế độ màu, palette (chỉ khi P)."""

    pixels: np.ndarray
    mode: str
    palette: bytes | None = None

    def __post_init__(self) -> None:
        self.pixels = np.ascontiguousarray(self.pixels, dtype=np.uint8)
        if self.mode not in SO_KENH:
            raise ValueError(f"Chế độ màu {self.mode!r} không hỗ trợ")
        ky_vong = 2 if SO_KENH[self.mode] == 1 else 3
        if self.pixels.ndim != ky_vong or (ky_vong == 3 and self.pixels.shape[2] != SO_KENH[self.mode]):
            raise ValueError(f"Mảng {self.pixels.shape} không khớp chế độ {self.mode}")
        if self.mode == "P" and self.palette is None:
            raise ValueError("Ảnh P cần palette")

    @property
    def cao(self) -> int:  # M (số hàng)
        return int(self.pixels.shape[0])

    @property
    def rong(self) -> int:  # N (số cột)
        return int(self.pixels.shape[1])

    @property
    def kenh(self) -> int:  # C
        return SO_KENH[self.mode]


def tu_mang(pixels: np.ndarray, mode: str | None = None, palette: bytes | None = None) -> AnhSo:
    """Tạo AnhSo từ mảng numpy; tự suy chế độ L/RGB/RGBA theo số kênh nếu không chỉ định."""
    pixels = np.asarray(pixels)
    if mode is None:
        if pixels.ndim == 2:
            mode = "L"
        elif pixels.ndim == 3 and pixels.shape[2] in (3, 4):
            mode = "RGB" if pixels.shape[2] == 3 else "RGBA"
        else:
            raise ValueError(f"Không suy được chế độ màu từ mảng {pixels.shape}")
    return AnhSo(pixels, mode, palette)


def _hon_8_bit(im: Image.Image) -> bool:
    """Ảnh nguồn có hơn 8 bit/kênh? Phải gọi TRƯỚC im.load().

    Pillow mở ảnh RGB/RGBA/LA 16 bit với mode "RGB"/"RGBA" và âm thầm bỏ 8 bit thấp, nên không thể
    chỉ xem im.mode; độ sâu thật nằm ở rawmode của tile (";16B"), maxval (PPM) hoặc BitsPerSample (TIFF).
    """
    if im.mode == "F" or im.mode.startswith("I"):
        return True
    for o in getattr(im, "tile", None) or []:
        ts = o[3] if isinstance(o[3], tuple) else (o[3],)
        if any(isinstance(t, str) and ";16" in t for t in ts):
            return True
        if str(o[0]).startswith("ppm") and isinstance(ts[-1], int) and ts[-1] > 255:
            return True
    bit = getattr(im, "tag_v2", {}).get(258, 8)  # thẻ TIFF BitsPerSample
    return max(bit if isinstance(bit, tuple) else (bit,)) > 8


def load_image(duong_dan: str | Path) -> AnhSo:
    """Đọc ảnh từ tệp (PNG, BMP, TIFF, JPG, ...) thành AnhSo."""
    with Image.open(duong_dan) as im:
        if _hon_8_bit(im):
            raise ValueError(f"Ảnh {im.mode} hơn 8 bit/kênh: chỉ hỗ trợ 8 bit")
        im.load()
        if im.mode in ("P", "1", "L", "RGB") and "transparency" in im.info:
            im = im.convert("RGBA")  # .huf không lưu tRNS → đổi để không mất thông tin
        elif im.mode in _DOI_CHE_DO:
            im = im.convert(_DOI_CHE_DO[im.mode])
        if im.mode == "P":
            pal = im.getpalette("RGB") or []
            return AnhSo(np.asarray(im), "P", bytes(pal))
        if im.mode not in SO_KENH:
            im = im.convert("RGB")
        return AnhSo(np.asarray(im), im.mode)


def save_png(anh: AnhSo, duong_dan: str | Path) -> Path:
    """Ghi ảnh ra PNG (không mất thông tin). Đuôi khác .png được đổi thành .png. Trả về đường dẫn đã ghi."""
    duong_dan = Path(duong_dan)
    if duong_dan.suffix.lower() != ".png":
        duong_dan = duong_dan.with_suffix(".png")
    if anh.pixels.size == 0:
        raise ValueError("Ảnh rỗng (0 điểm ảnh): định dạng PNG không cho phép chiều bằng 0")
    im = Image.frombytes(anh.mode, (anh.rong, anh.cao), anh.pixels.tobytes())
    if anh.mode == "P":
        im.putpalette(anh.palette, "RGB")
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    im.save(duong_dan, format="PNG")
    return duong_dan
