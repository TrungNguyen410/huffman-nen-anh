"""Ghi/đọc dòng bit, thứ tự MSB trước (bit cao của byte là bit đầu tiên của dòng).

Không bao giờ biểu diễn dòng bit bằng chuỗi '0'/'1': bit được giữ trong mảng numpy uint8
(mỗi phần tử 0/1) rồi đóng gói 8 bit/byte bằng np.packbits. Byte cuối được đệm bit 0;
số bit đệm (0–7) ghi trong tệp để bộ giải mã bỏ qua.
"""
from __future__ import annotations

import numpy as np

_KHOI_KY_HIEU = 1 << 20  # số kí hiệu đóng gói mỗi lượt (giới hạn bộ nhớ trung gian)


class BitWriter:
    """Bộ ghi bit: nhận từng giá trị (ghi) hoặc cả mảng bit (ghi_mang_bit), đóng gói dần thành byte."""

    def __init__(self) -> None:
        self._cac_khoi: list[bytes] = []
        self._du = np.zeros(0, dtype=np.uint8)  # < 8 bit chưa đủ một byte
        self.so_bit = 0

    def ghi(self, gia_tri: int, so_bit: int) -> None:
        """Ghi `so_bit` bit thấp của `gia_tri`, bit cao trước."""
        bits = np.array([(gia_tri >> (so_bit - 1 - i)) & 1 for i in range(so_bit)], dtype=np.uint8)
        self.ghi_mang_bit(bits)

    def ghi_mang_bit(self, bits: np.ndarray) -> None:
        """Ghi một mảng bit (uint8 0/1). Phần đủ byte được đóng gói ngay, phần lẻ giữ lại."""
        self.so_bit += int(bits.size)
        bits = np.concatenate([self._du, bits.astype(np.uint8, copy=False)])
        du = bits.size % 8
        if bits.size - du:
            self._cac_khoi.append(np.packbits(bits[:bits.size - du]).tobytes())
        self._du = bits[bits.size - du:]

    def ket_thuc(self) -> tuple[bytes, int]:
        """Đóng dòng bit: trả về (bytes, số bit đệm 0–7 ở cuối byte cuối)."""
        pad_bits = (-self.so_bit) % 8
        if self._du.size:
            self._cac_khoi.append(np.packbits(self._du).tobytes())  # packbits tự đệm bit 0
            self._du = np.zeros(0, dtype=np.uint8)
        return b"".join(self._cac_khoi), pad_bits


class BitReader:
    """Bộ đọc bit: đọc tuần tự (doc_bit, doc) hoặc lấy cửa sổ k bit tại nhiều vị trí (cua_so)."""

    def __init__(self, du_lieu: bytes, so_bit: int | None = None) -> None:
        self.du_lieu = bytes(du_lieu)
        self.so_bit = len(self.du_lieu) * 8 if so_bit is None else int(so_bit)
        if not 0 <= self.so_bit <= len(self.du_lieu) * 8:
            raise ValueError("Số bit vượt quá độ dài dữ liệu")
        self.vi_tri = 0
        self._tu64: np.ndarray | None = None  # từ 64 bit bắt đầu tại mỗi byte (tính khi cần)

    def doc_bit(self) -> int:
        if self.vi_tri >= self.so_bit:
            raise EOFError("Hết dòng bit")
        b = (self.du_lieu[self.vi_tri >> 3] >> (7 - (self.vi_tri & 7))) & 1
        self.vi_tri += 1
        return b

    def doc(self, so_bit: int) -> int:
        """Đọc `so_bit` bit thành số nguyên (bit đầu là bit cao)."""
        gia_tri = 0
        for _ in range(so_bit):
            gia_tri = (gia_tri << 1) | self.doc_bit()
        return gia_tri

    def cua_so(self, vi_tri: np.ndarray, k: int) -> np.ndarray:
        """Giá trị k bit (k ≤ 57) bắt đầu tại từng vị trí trong `vi_tri` (uint64); bit ngoài dòng = 0."""
        vi_tri = np.asarray(vi_tri, dtype=np.int64)
        if k == 0:
            return np.zeros(vi_tri.shape, dtype=np.uint64)
        if self._tu64 is None:
            # Ghép 8 byte liên tiếp (big-endian) thành từ 64 bit cho mỗi vị trí byte; đệm 8 byte 0
            # để cửa sổ ở cuối dòng không đọc ra ngoài mảng.
            u8 = np.concatenate([np.frombuffer(self.du_lieu, dtype=np.uint8), np.zeros(8, np.uint8)])
            n = len(self.du_lieu) + 1
            self._tu64 = np.zeros(n, dtype=np.uint64)
            for i in range(8):
                self._tu64 |= u8[i:i + n].astype(np.uint64) << np.uint64(56 - 8 * i)
        tu = self._tu64[vi_tri >> 3]
        return (tu << (vi_tri & 7).astype(np.uint64)) >> np.uint64(64 - k)

    def bit_dem_bang_0(self) -> bool:
        """Kiểm tra các bit đệm sau `so_bit` (trong byte cuối) đều bằng 0."""
        du = len(self.du_lieu) * 8 - self.so_bit
        return du == 0 or (self.du_lieu[-1] & ((1 << du) - 1)) == 0


def pack_vectorized(ky_hieu: np.ndarray, ma: np.ndarray, do_dai: np.ndarray) -> tuple[bytes, int, int]:
    """Đóng gói dãy kí hiệu (uint8) bằng bảng mã (ma[256], do_dai[256]) hoàn toàn bằng numpy.

    Mỗi kí hiệu k có một hàng mẫu bit (max_l cột, căn trái) và mặt nạ l(k) cột hợp lệ;
    mau[s][mat_na[s]] nối các từ mã đúng thứ tự (duyệt theo hàng) mà không cần vòng lặp Python.
    Trả về (payload, pad_bits, số bit dữ liệu).
    """
    ky_hieu = np.asarray(ky_hieu, dtype=np.uint8).ravel()
    do_dai = np.asarray(do_dai, dtype=np.int64)
    ma = np.asarray(ma, dtype=np.uint64)
    max_l = int(do_dai.max()) if do_dai.size else 0
    cot = np.arange(max_l, dtype=np.int64)
    dich = np.maximum(do_dai[:, None] - 1 - cot, 0).astype(np.uint64)
    mau = ((ma[:, None] >> dich) & np.uint64(1)).astype(np.uint8)
    mat_na = cot < do_dai[:, None]
    w = BitWriter()
    for dau in range(0, ky_hieu.size, _KHOI_KY_HIEU):
        s = ky_hieu[dau:dau + _KHOI_KY_HIEU]
        w.ghi_mang_bit(mau[s][mat_na[s]])
    payload, pad_bits = w.ket_thuc()
    return payload, pad_bits, w.so_bit
