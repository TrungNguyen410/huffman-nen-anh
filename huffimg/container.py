"""Định dạng tệp .huf phiên bản 2 (số nhiều byte: little-endian; payload: MSB trước).

Offset  Byte  Trường
0       4     magic 89 48 55 46 ("\\x89HUF")
4       1     version = 2 (vẫn đọc được phiên bản 1)
5       1     color_mode  0=L, 1=RGB, 2=RGBA, 3=P
6       1     predictor   0=không, 1=hiệu trái, 2=hiệu trên
7       1     table_mode  0=một bảng chung, 1=mỗi kênh một bảng
8       4     width  (uint32)
12      4     height (uint32)
16      1     channels 1/3/4
17      1     bit_depth = 8
18      4     crc32 của: 18 byte đầu header + palette + byte điểm ảnh gốc (thứ tự hàng, kênh xen kẽ)
22      2+3k  palette (chỉ khi color_mode = 3): uint16 k + k bộ RGB
tiếp    …     T bảng mã (T = 1 nếu dùng chung, T = channels nếu mỗi kênh một bảng), mỗi bảng:
              table_format (1 byte: 0 = dày, 256 byte độ dài; 1 = thưa, n_used cặp kí hiệu–độ dài),
              n_used (uint16, 0–256), dữ liệu bảng. Tự chọn thưa khi n_used < 128.
tiếp    …     T khối dữ liệu, mỗi khối: pad_bits (1 byte, 0–7), payload_len (uint32), payload.

Tệp chỉ lưu ĐỘ DÀI mã chuẩn tắc, không lưu cây hay tần số.
Phiên bản 1 có cùng bố cục nhưng crc32 chỉ tính trên điểm ảnh, nên không phát hiện được palette hỏng
hoặc width/height bị đổi chỗ; phiên bản 2 đưa cả các trường đó vào crc32.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field

import numpy as np

MAGIC = b"\x89HUF"
VERSION = 2
PHIEN_BAN_DOC_DUOC = (1, 2)
CHE_DO_MAU = {"L": 0, "RGB": 1, "RGBA": 2, "P": 3}
SO_KENH = {0: 1, 1: 3, 2: 4, 3: 1}
BO_DU_DOAN = {"none": 0, "left": 1, "up": 2}
CHE_DO_BANG = {"shared": 0, "per-channel": 1}
BANG_DAY, BANG_THUA = 0, 1

_HEADER = struct.Struct("<4sBBBBIIBBI")  # 22 byte cố định
assert _HEADER.size == 22


class LoiTepHuf(ValueError):
    """Tệp .huf sai định dạng, hỏng hoặc bị cắt cụt."""


@dataclass
class HeaderHuf:
    color_mode: int
    predictor: int
    table_mode: int
    width: int
    height: int
    channels: int
    crc32: int
    bit_depth: int = 8
    palette: bytes | None = None  # k×3 byte RGB, chỉ khi color_mode = 3
    version: int = VERSION


@dataclass
class KhoiDuLieu:
    pad_bits: int
    payload: bytes

    @property
    def so_bit(self) -> int:
        return len(self.payload) * 8 - self.pad_bits


@dataclass
class TepHuf:
    header: HeaderHuf
    bang_do_dai: list[np.ndarray] = field(default_factory=list)  # mỗi bảng: uint8[256]
    khoi: list[KhoiDuLieu] = field(default_factory=list)


# ---------------------------------------------------------------------------
def _ma_hoa_bang(do_dai: np.ndarray) -> bytes:
    do_dai = np.asarray(do_dai, dtype=np.uint8)
    dung = np.flatnonzero(do_dai)
    if dung.size < 128:  # 2·n_used < 256: dạng thưa gọn hơn
        cap = np.empty((dung.size, 2), dtype=np.uint8)
        cap[:, 0], cap[:, 1] = dung, do_dai[dung]
        return struct.pack("<BH", BANG_THUA, dung.size) + cap.tobytes()
    return struct.pack("<BH", BANG_DAY, dung.size) + do_dai.tobytes()


def kich_thuoc_thanh_phan(tep: TepHuf) -> dict[str, int]:
    """Số byte của từng phần: header (cả palette), bảng mã, dữ liệu (cả 5 byte khung mỗi khối)."""
    h = _HEADER.size + (2 + len(tep.header.palette) if tep.header.color_mode == 3 else 0)
    b = sum(len(_ma_hoa_bang(d)) for d in tep.bang_do_dai)
    p = sum(5 + len(k.payload) for k in tep.khoi)
    return {"header": h, "bang_ma": b, "du_lieu": p, "tong": h + b + p}


def _dong_goi_header(h: HeaderHuf, crc: int) -> bytes:
    return _HEADER.pack(MAGIC, h.version, h.color_mode, h.predictor, h.table_mode,
                        h.width, h.height, h.channels, h.bit_depth, crc & 0xFFFFFFFF)


def tinh_crc(h: HeaderHuf, pixels: np.ndarray) -> int:
    """CRC32 cần ghi trong header: v1 chỉ gồm điểm ảnh; v2 gồm cả 18 byte đầu header và palette."""
    crc = 0
    if h.version >= 2:
        crc = zlib.crc32(h.palette or b"", zlib.crc32(_dong_goi_header(h, 0)[:18]))
    return zlib.crc32(np.ascontiguousarray(pixels, dtype=np.uint8).tobytes(), crc) & 0xFFFFFFFF


def write_huf(tep: TepHuf) -> bytes:
    """Tuần tự hóa TepHuf thành nội dung tệp .huf (bytes)."""
    h = tep.header
    phan = [_dong_goi_header(h, h.crc32)]
    if h.color_mode == 3:
        pal = h.palette or b""
        if len(pal) % 3 or len(pal) > 3 * 65535:
            raise ValueError("Palette phải gồm k bộ RGB (k ≤ 65535)")
        phan.append(struct.pack("<H", len(pal) // 3) + pal)
    phan += [_ma_hoa_bang(d) for d in tep.bang_do_dai]
    for k in tep.khoi:
        phan.append(struct.pack("<BI", k.pad_bits, len(k.payload)) + k.payload)
    return b"".join(phan)


class _ConTro:
    """Đọc tuần tự có kiểm tra độ dài: thiếu byte → LoiTepHuf (không bao giờ đọc sai im lặng)."""

    def __init__(self, du_lieu: bytes) -> None:
        self.du_lieu, self.vi_tri = du_lieu, 0

    def lay(self, n: int, ten: str) -> bytes:
        if self.vi_tri + n > len(self.du_lieu):
            raise LoiTepHuf(f"Tệp bị cắt cụt: cần {n} byte cho '{ten}' tại offset {self.vi_tri}, "
                            f"chỉ còn {len(self.du_lieu) - self.vi_tri} byte")
        ket_qua = self.du_lieu[self.vi_tri:self.vi_tri + n]
        self.vi_tri += n
        return ket_qua

    def unpack(self, dinh_dang: str, ten: str):
        s = struct.Struct(dinh_dang)
        return s.unpack(self.lay(s.size, ten))


def read_huf(du_lieu: bytes) -> TepHuf:
    """Phân tích nội dung tệp .huf; kiểm tra mọi trường, báo LoiTepHuf rõ ràng khi sai/hỏng."""
    ct = _ConTro(bytes(du_lieu))
    if len(du_lieu) >= 4 and du_lieu[:4] != MAGIC:
        raise LoiTepHuf(f"Sai magic {bytes(du_lieu[:4])!r}: không phải tệp .huf (cần {MAGIC!r})")
    (magic, ver, color_mode, predictor, table_mode, width, height,
     channels, bit_depth, crc) = ct.unpack(_HEADER.format, "header")
    if ver not in PHIEN_BAN_DOC_DUOC:
        raise LoiTepHuf(f"Phiên bản .huf {ver} không được hỗ trợ (chỉ hỗ trợ {PHIEN_BAN_DOC_DUOC})")
    if color_mode not in SO_KENH:
        raise LoiTepHuf(f"color_mode không hợp lệ: {color_mode}")
    if channels != SO_KENH[color_mode]:
        raise LoiTepHuf(f"channels = {channels} không khớp color_mode = {color_mode}")
    if predictor not in BO_DU_DOAN.values():
        raise LoiTepHuf(f"predictor không hợp lệ: {predictor}")
    if table_mode not in CHE_DO_BANG.values():
        raise LoiTepHuf(f"table_mode không hợp lệ: {table_mode}")
    if bit_depth != 8:
        raise LoiTepHuf(f"bit_depth = {bit_depth}: định dạng .huf chỉ hỗ trợ 8 bit")

    palette = None
    if color_mode == 3:
        (k,) = ct.unpack("<H", "số màu palette")
        palette = ct.lay(3 * k, "palette")
    header = HeaderHuf(color_mode, predictor, table_mode, width, height, channels, crc, bit_depth, palette, ver)

    so_bang = channels if table_mode == 1 else 1
    bang = []
    for t in range(so_bang):
        dang, n_used = ct.unpack("<BH", f"đầu bảng mã {t}")
        if n_used > 256:
            raise LoiTepHuf(f"Bảng mã {t}: n_used = {n_used} > 256")
        if dang == BANG_DAY:
            do_dai = np.frombuffer(ct.lay(256, f"bảng mã dày {t}"), dtype=np.uint8).copy()
            if np.count_nonzero(do_dai) != n_used:
                raise LoiTepHuf(f"Bảng mã {t}: n_used = {n_used} khác số độ dài khác 0")
        elif dang == BANG_THUA:
            cap = np.frombuffer(ct.lay(2 * n_used, f"bảng mã thưa {t}"), dtype=np.uint8).reshape(-1, 2)
            if np.unique(cap[:, 0]).size != n_used or np.any(cap[:, 1] == 0):
                raise LoiTepHuf(f"Bảng mã thưa {t}: kí hiệu lặp hoặc độ dài bằng 0")
            do_dai = np.zeros(256, dtype=np.uint8)
            do_dai[cap[:, 0]] = cap[:, 1]
        else:
            raise LoiTepHuf(f"Bảng mã {t}: table_format = {dang} không hợp lệ")
        bang.append(do_dai)

    khoi = []
    for t in range(so_bang):
        pad_bits, n = ct.unpack("<BI", f"đầu khối dữ liệu {t}")
        if pad_bits > 7 or (n == 0 and pad_bits):
            raise LoiTepHuf(f"Khối dữ liệu {t}: pad_bits = {pad_bits} không hợp lệ")
        khoi.append(KhoiDuLieu(pad_bits, ct.lay(n, f"payload {t}")))
    if ct.vi_tri != len(du_lieu):
        raise LoiTepHuf(f"Thừa {len(du_lieu) - ct.vi_tri} byte sau khối dữ liệu cuối")
    return TepHuf(header, bang, khoi)
