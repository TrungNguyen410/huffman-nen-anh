"""Kiểm thử định dạng .huf v1: bố cục byte, bảng dày/thưa, palette, tệp hỏng."""
import struct

import numpy as np
import pytest

from huffimg.container import (HeaderHuf, KhoiDuLieu, LoiTepHuf, TepHuf, kich_thuoc_thanh_phan,
                               read_huf, write_huf)


def _tep(n_used=6, color_mode=0, channels=1, table_mode=0, palette=None):
    l = np.zeros(256, np.uint8)
    l[:n_used] = 8 if n_used == 256 else 1  # độ dài chỉ cần hợp lệ về mặt định dạng
    so_bang = channels if table_mode else 1
    h = HeaderHuf(color_mode, 1, table_mode, 300, 200, channels, 0xDEADBEEF, palette=palette)
    return TepHuf(h, [l] * so_bang, [KhoiDuLieu(3, b"\xab\xcd")] * so_bang)


def test_bo_cuc_byte_header():
    du_lieu = write_huf(_tep())
    assert du_lieu[:4] == b"\x89HUF" and du_lieu[4] == 2
    assert du_lieu[5:8] == bytes([0, 1, 0])
    assert struct.unpack("<II", du_lieu[8:16]) == (300, 200)
    assert du_lieu[16:18] == bytes([1, 8])
    assert struct.unpack("<I", du_lieu[18:22]) == (0xDEADBEEF,)
    # bảng thưa (n_used = 6 < 128): format 1, n_used 6, 6 cặp
    assert du_lieu[22] == 1 and struct.unpack("<H", du_lieu[23:25]) == (6,)
    assert len(du_lieu) == 22 + 3 + 12 + 5 + 2


@pytest.mark.parametrize("n_used, dang, co_bang", [(0, 1, 3), (127, 1, 3 + 254), (128, 0, 3 + 256), (256, 0, 259)])
def test_tu_chon_bang_thua_khi_n_used_nho_hon_128(n_used, dang, co_bang):
    tep = _tep(n_used)
    du_lieu = write_huf(tep)
    assert du_lieu[22] == dang
    assert kich_thuoc_thanh_phan(tep)["bang_ma"] == co_bang
    doc = read_huf(du_lieu)
    assert np.array_equal(doc.bang_do_dai[0], tep.bang_do_dai[0])


def test_khu_hoi_palette_va_moi_kenh_mot_bang():
    pal = bytes(range(30))
    tep = _tep(color_mode=3, palette=pal)
    doc = read_huf(write_huf(tep))
    assert doc.header == tep.header and doc.header.palette == pal
    tep = _tep(color_mode=1, channels=3, table_mode=1)
    doc = read_huf(write_huf(tep))
    assert len(doc.bang_do_dai) == len(doc.khoi) == 3
    assert doc.khoi[2].payload == b"\xab\xcd" and doc.khoi[2].so_bit == 13
    assert kich_thuoc_thanh_phan(tep)["tong"] == len(write_huf(tep))


def test_sai_magic():
    du_lieu = bytearray(write_huf(_tep()))
    du_lieu[1:4] = b"PNG"
    with pytest.raises(LoiTepHuf, match="magic"):
        read_huf(bytes(du_lieu))


def test_cat_cut_moi_do_dai_deu_bao_loi_ro_rang():
    du_lieu = write_huf(_tep(color_mode=3, palette=bytes(9)))
    for n in range(len(du_lieu)):
        with pytest.raises(LoiTepHuf):
            read_huf(du_lieu[:n])


@pytest.mark.parametrize("offset, gia_tri, thong_bao", [
    (4, 9, "Phiên bản"), (5, 9, "color_mode"), (6, 7, "predictor"), (7, 5, "table_mode"),
    (16, 3, "channels"), (17, 16, "bit_depth"), (22, 9, "table_format")])
def test_truong_header_khong_hop_le(offset, gia_tri, thong_bao):
    du_lieu = bytearray(write_huf(_tep()))
    du_lieu[offset] = gia_tri
    with pytest.raises(LoiTepHuf, match=thong_bao):
        read_huf(bytes(du_lieu))


def test_du_lieu_thua_cuoi_tep():
    with pytest.raises(LoiTepHuf, match="Thừa"):
        read_huf(write_huf(_tep()) + b"\x00")
