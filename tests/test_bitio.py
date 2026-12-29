"""Kiểm thử ghi/đọc bit MSB trước, bit đệm, đóng gói vector hóa."""
import numpy as np
import pytest

from huffimg.bitio import BitReader, BitWriter, pack_vectorized
from huffimg.canonical import ma_chuan_tac
from huffimg.giam_nguon import do_dai_tu_histogram


def test_msb_truoc_va_bit_dem():
    w = BitWriter()
    w.ghi(0b1, 1)
    w.ghi(0b01, 2)
    w.ghi(0b00001, 5)
    assert w.ket_thuc() == (bytes([0b10100001]), 0)
    w = BitWriter()
    w.ghi(0b101, 3)
    assert w.ket_thuc() == (bytes([0b10100000]), 5)  # 5 bit đệm 0
    assert BitWriter().ket_thuc() == (b"", 0)


def test_ghi_mang_bit_nhieu_lan_khong_lech_byte():
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, 1001).astype(np.uint8)
    w = BitWriter()
    for dau in range(0, bits.size, 37):
        w.ghi_mang_bit(bits[dau:dau + 37])
    du_lieu, pad = w.ket_thuc()
    assert pad == (-1001) % 8 and w.so_bit == 1001
    assert np.array_equal(np.unpackbits(np.frombuffer(du_lieu, np.uint8))[:1001], bits)


def test_doc_tuan_tu():
    r = BitReader(bytes([0b10110010, 0b01000000]), 10)
    assert [r.doc_bit() for _ in range(3)] == [1, 0, 1]
    assert r.doc(7) == 0b1001001
    with pytest.raises(EOFError):
        r.doc_bit()


def test_cua_so_khop_cach_tinh_tung_bit():
    rng = np.random.default_rng(1)
    du_lieu = rng.integers(0, 256, 50, dtype=np.uint8).tobytes()
    bits = "".join(format(b, "08b") for b in du_lieu) + "0" * 64
    r = BitReader(du_lieu)
    vi_tri = np.arange(0, 400)
    for k in (1, 7, 16, 33, 57):
        ky_vong = [int(bits[p:p + k], 2) for p in vi_tri]
        assert r.cua_so(vi_tri, k).tolist() == ky_vong


def test_bit_dem_bang_0():
    assert BitReader(bytes([0b10100000]), 3).bit_dem_bang_0()
    assert not BitReader(bytes([0b10100001]), 3).bit_dem_bang_0()


@pytest.mark.parametrize("seed", range(5))
def test_pack_vectorized_khop_noi_chuoi(seed):
    """Đối chứng với cách ngây thơ nối chuỗi '0'/'1' (chỉ dùng trong test)."""
    rng = np.random.default_rng(seed)
    x = rng.poisson(20, 3000).clip(0, 255).astype(np.uint8)
    l = do_dai_tu_histogram(np.bincount(x, minlength=256))
    ma = ma_chuan_tac(l)
    payload, pad, n_bit = pack_vectorized(x, ma, l)
    chuoi = "".join(format(int(ma[s]), f"0{int(l[s])}b") for s in x)
    assert n_bit == len(chuoi) == sum(int(l[s]) for s in x)
    chuoi += "0" * pad
    assert payload == bytes(int(chuoi[i:i + 8], 2) for i in range(0, len(chuoi), 8))


def test_pack_vectorized_rong():
    assert pack_vectorized(np.zeros(0, np.uint8), np.zeros(256, np.uint64), np.zeros(256, np.uint8)) == (b"", 0, 0)
