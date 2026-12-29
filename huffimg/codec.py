"""Bộ nén/giải nén ảnh Huffman tĩnh hai lượt.

Nén:     ảnh → (dự đoán, tùy chọn) → np.bincount(minlength=256) → giam_nguon lấy độ dài mã
         → ma_chuan_tac → đóng gói bit vector hóa → write_huf.
Giải nén: read_huf → bảng giải mã từ độ dài → đọc đúng M×N×C kí hiệu → phép ngược dự đoán
         → kiểm tra CRC32 → AnhSo (ghi PNG ở tầng CLI).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import metrics, transforms
from .bitio import BitReader, pack_vectorized
from .canonical import LoiGiaiMa, bang_giai_ma, giai_ma, ma_chuan_tac
from .container import (BO_DU_DOAN, CHE_DO_BANG, CHE_DO_MAU, HeaderHuf, KhoiDuLieu, LoiTepHuf,
                        TepHuf, kich_thuoc_thanh_phan, read_huf, tinh_crc, write_huf)
from .giam_nguon import do_dai_tu_histogram
from .image_io import AnhSo

_TEN_MAU = {v: k for k, v in CHE_DO_MAU.items()}
_TEN_DU_DOAN = {v: k for k, v in BO_DU_DOAN.items()}


@dataclass
class KetQuaNen:
    """Tệp nén cùng các số liệu trung gian (dùng cho analyze/stats/bench)."""

    du_lieu: bytes             # nội dung tệp .huf
    tep: TepHuf
    hist: list[np.ndarray]     # lược đồ của từng dòng kí hiệu được mã hóa (sau dự đoán)
    do_dai: list[np.ndarray]   # độ dài mã của từng bảng
    so_bit_ma: int             # Σ n_k·l(k): số bit payload (không header, không bit đệm)


def _cac_dong(e: np.ndarray, chung: bool) -> list[np.ndarray]:
    """Dòng kí hiệu cần mã hóa: bảng chung → 1 dòng (hàng, kênh xen kẽ); mỗi kênh → C dòng."""
    if e.ndim == 2 or chung:
        return [e.ravel()]
    return [np.ascontiguousarray(e[..., c]).ravel() for c in range(e.shape[2])]


def nen(anh: AnhSo, predictor: str = "none", tables: str = "shared") -> KetQuaNen:
    """Nén ảnh, trả về KetQuaNen (tệp + số liệu)."""
    if tables not in CHE_DO_BANG:
        raise ValueError(f"tables phải là shared|per-channel, nhận {tables!r}")
    e = transforms.forward(anh.pixels, predictor)
    hist, do_dai, khoi, so_bit = [], [], [], 0
    for dong in _cac_dong(e, tables == "shared"):
        h = metrics.histogram(dong)
        l = do_dai_tu_histogram(h)
        payload, pad_bits, n_bit = pack_vectorized(dong, ma_chuan_tac(l), l)
        hist.append(h)
        do_dai.append(l)
        khoi.append(KhoiDuLieu(pad_bits, payload))
        so_bit += n_bit
    header = HeaderHuf(color_mode=CHE_DO_MAU[anh.mode], predictor=BO_DU_DOAN[predictor],
                       table_mode=CHE_DO_BANG[tables] if anh.kenh > 1 else 0,
                       width=anh.rong, height=anh.cao, channels=anh.kenh,
                       crc32=0, palette=anh.palette)
    header.crc32 = tinh_crc(header, anh.pixels)
    tep = TepHuf(header, do_dai, khoi)
    return KetQuaNen(write_huf(tep), tep, hist, do_dai, so_bit)


def compress(anh: AnhSo, predictor: str = "none", tables: str = "shared") -> bytes:
    """Nén ảnh thành nội dung tệp .huf."""
    return nen(anh, predictor, tables).du_lieu


def decompress(du_lieu: bytes) -> AnhSo:
    """Giải nén nội dung tệp .huf; báo LoiTepHuf nếu tệp hỏng hoặc CRC32 không khớp."""
    tep = read_huf(du_lieu)
    h = tep.header
    so_diem = h.width * h.height
    so_mau = so_diem * (1 if h.table_mode == 1 else h.channels)  # số kí hiệu mỗi khối
    cac_dong = []
    for t, (l, k) in enumerate(zip(tep.bang_do_dai, tep.khoi)):
        try:
            cac_dong.append(giai_ma(BitReader(k.payload, k.so_bit), bang_giai_ma(l), so_mau))
        except (LoiGiaiMa, ValueError) as loi:
            raise LoiTepHuf(f"Khối dữ liệu {t}: {loi}") from loi
    if h.table_mode == 1 and h.channels > 1:
        e = np.stack([d.reshape(h.height, h.width) for d in cac_dong], axis=-1)
    else:
        e = cac_dong[0].reshape((h.height, h.width) + ((h.channels,) if h.channels > 1 else ()))
    pixels = transforms.inverse(e, _TEN_DU_DOAN[h.predictor])
    crc = tinh_crc(h, pixels)
    if crc != h.crc32:
        raise LoiTepHuf(f"CRC32 không khớp (tệp ghi {h.crc32:08X}, giải mã ra {crc:08X}): dữ liệu hỏng")
    return AnhSo(pixels, _TEN_MAU[h.color_mode], h.palette)


def so_lieu(anh: AnhSo, kq: KetQuaNen, bit_nen: int = 8) -> dict:
    """Các số đo của một lần nén.

    n2 luôn tính từ điểm ảnh thô: n2_bit = M·N·C·bit_nen (nền 8 bit với ảnh thường,
    3 bit khi tái hiện bài tay ảnh 8 cấp xám); n2 (byte) = n2_bit / 8 — KHÔNG phải cỡ tệp PNG/JPG.
    r_lt = n2_bit / Σ n_k·l(k)  (theo slide, không header);
    r_tt = n2 / kích thước tệp .huf (có header, bảng mã, khung khối).
    H = entropy của dòng được mã hóa (bình quân theo số mẫu nếu mỗi kênh một bảng).
    """
    h = kq.tep.header
    so_mau = anh.pixels.size
    so_diem = anh.cao * anh.rong
    n2_bit = so_mau * bit_nen
    H = sum(metrics.entropy(x) * x.sum() for x in kq.hist) / so_mau if so_mau else 0.0
    L = kq.so_bit_ma / so_mau if so_mau else 0.0
    n1 = len(kq.du_lieu)
    r_lt = metrics.r_lt(n2_bit, kq.so_bit_ma)
    r_tt = metrics.r_tt(n2_bit / 8, n1)
    return {
        "M": anh.cao, "N": anh.rong, "C": anh.kenh, "mode": anh.mode,
        "predictor": _TEN_DU_DOAN[h.predictor],
        "tables": "per-channel" if h.table_mode == 1 else "shared", "bit_nen": bit_nen,
        "so_ky_hieu_dung": [int(np.count_nonzero(x)) for x in kq.hist],
        "H": H, "L_tb": L, "eta": metrics.eta(H, L),
        "n2_bit": n2_bit, "n2": n2_bit / 8, "n1_bit_lt": kq.so_bit_ma, "n1": n1,
        "kich_thuoc": kich_thuoc_thanh_phan(kq.tep),
        "r_lt": r_lt, "r_tt": r_tt, "d_lt": metrics.d(r_lt), "d": metrics.d(r_tt),
        "bpp": metrics.bpp(n1, so_diem),
    }


def analyze(anh: AnhSo, predictor: str = "none", tables: str = "shared", bit_nen: int = 8) -> dict:
    """Nén (không ghi tệp) và trả về các số đo (xem so_lieu)."""
    return so_lieu(anh, nen(anh, predictor, tables), bit_nen)
