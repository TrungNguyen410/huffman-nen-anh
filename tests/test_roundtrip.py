"""Kiểm thử khứ hồi nén → giải nén: đúng từng điểm ảnh (np.array_equal + CRC32), ca biên, tệp hỏng, CLI."""
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from huffimg import codec, metrics
from huffimg.cli import main
from huffimg.container import LoiTepHuf, read_huf, tinh_crc, write_huf
from huffimg.image_io import AnhSo, load_image, save_png, tu_mang

GOC_DU_AN = Path(__file__).resolve().parents[1]
ANH_CHUAN = sorted(p for p in (GOC_DU_AN / "data" / "chuan").glob("*") if p.suffix.lower() in
                   (".png", ".bmp", ".tif", ".tiff", ".ppm", ".pgm"))


def _anh_mau():
    rng = np.random.default_rng(42)
    y, x = np.mgrid[0:96, 0:128]
    tron = (128 + 60 * np.sin(x / 9) + 50 * np.cos(y / 13) + rng.normal(0, 4, x.shape)).clip(0, 255)
    tron = tron.astype(np.uint8)
    return {
        "nhieu_64x64": tu_mang(rng.integers(0, 256, (64, 64)).astype(np.uint8)),
        "gradient": tu_mang(np.tile(np.arange(256, dtype=np.uint8), (32, 1))),
        "giong_anh_chup": tu_mang(tron),
        "rgb": tu_mang(np.stack([tron, tron[::-1], 255 - tron], axis=-1)),
        "rgba": tu_mang(np.stack([tron, tron[:, ::-1], tron // 2,
                                  np.full_like(tron, 200)], axis=-1)),
        "p": AnhSo(rng.integers(0, 40, (50, 70)), "P", bytes(rng.integers(0, 256, 120, dtype=np.uint8))),
    }


def _khu_hoi(anh, predictor="none", tables="shared"):
    du_lieu = codec.compress(anh, predictor, tables)
    kp = codec.decompress(du_lieu)
    assert kp.mode == anh.mode and kp.palette == anh.palette
    assert np.array_equal(kp.pixels, anh.pixels)
    assert metrics.crc32(kp.pixels) == metrics.crc32(anh.pixels)
    return du_lieu, kp


@pytest.mark.parametrize("ten", list(_anh_mau()))
@pytest.mark.parametrize("predictor", ["none", "left", "up"])
@pytest.mark.parametrize("tables", ["shared", "per-channel"])
def test_khu_hoi_cac_loai_anh(ten, predictor, tables):
    _khu_hoi(_anh_mau()[ten], predictor, tables)


@pytest.mark.skipif(not ANH_CHUAN, reason="Chưa có ảnh chuẩn trong data/chuan/")
@pytest.mark.parametrize("duong_dan", ANH_CHUAN, ids=lambda p: p.name)
def test_khu_hoi_anh_that(duong_dan):
    _khu_hoi(load_image(duong_dan), "left")


@pytest.mark.parametrize("pixels", [
    np.full((40, 30), 77, np.uint8),          # một màu
    np.array([[5]], np.uint8),                # 1×1
    np.array([[0, 255], [255, 0]] * 8, np.uint8),  # hai mức
    np.zeros((0, 0), np.uint8),               # ảnh rỗng
    np.zeros((0, 6), np.uint8),
    np.full((3, 4, 3), 9, np.uint8),          # RGB một màu
], ids=["mot_mau", "1x1", "hai_muc", "rong_0x0", "rong_0x6", "rgb_mot_mau"])
def test_ca_bien(pixels):
    anh = tu_mang(pixels)
    du_lieu, _ = _khu_hoi(anh)
    s = codec.analyze(anh)
    if pixels.size and len(np.unique(pixels)) == 1:
        assert s["L_tb"] == 1.0 and s["H"] == 0.0 and s["eta"] == 0.0  # Huffman tốn 1 bit khi H = 0
        assert codec.nen(anh).tep.khoi[0].payload == bytes(len(codec.nen(anh).tep.khoi[0].payload))
    if pixels.size == 0:
        assert s["L_tb"] == 0.0 and s["n1_bit_lt"] == 0


def test_so_lieu_anh_tong_hop_100x100_bai_3():
    """Ảnh 100×100 đúng 4500/2500/1400/600/550/450 điểm ảnh mức 5/6/4/1/2/3 → r_lt = 1.4218 với nền 3 bit."""
    x = np.repeat(np.array([5, 6, 4, 1, 2, 3], np.uint8), [4500, 2500, 1400, 600, 550, 450])
    x = np.random.default_rng(3).permutation(x).reshape(100, 100)
    s = codec.analyze(tu_mang(x), bit_nen=3)
    assert s["n2_bit"] == 30000 and s["n1_bit_lt"] == 21100
    assert round(s["r_lt"], 4) == 1.4218 and round(s["d_lt"], 4) == 0.2967
    assert s["n1"] == s["kich_thuoc"]["tong"] and s["r_tt"] < s["r_lt"]  # header + bảng mã làm giảm r


def test_tep_hong_khong_giai_ma_sai_im_lang():
    du_lieu = codec.compress(_anh_mau()["giong_anh_chup"])
    with pytest.raises(LoiTepHuf, match="magic"):
        codec.decompress(b"\x89PNG" + du_lieu[4:])
    for n in (0, 10, 22, 30, len(du_lieu) // 2, len(du_lieu) - 1):
        with pytest.raises(LoiTepHuf):
            codec.decompress(du_lieu[:n])
    rng = np.random.default_rng(7)
    dau_payload = len(du_lieu) - len(codec.nen(_anh_mau()["giong_anh_chup"]).tep.khoi[0].payload)
    for _ in range(50):  # lật 1 bit ngẫu nhiên trong payload → phải báo lỗi (CRC32/mã sai/thừa thiếu bit)
        hong = bytearray(du_lieu)
        vt = int(rng.integers(dau_payload, len(du_lieu)))
        hong[vt] ^= 1 << int(rng.integers(0, 8))
        with pytest.raises(LoiTepHuf):
            codec.decompress(bytes(hong))


def test_hong_header_hoac_palette_deu_bi_phat_hien():
    """CRC32 v2 phủ cả header và palette: lật bất kỳ bit nào ở đó đều phải báo lỗi."""
    anh = _anh_mau()["p"]
    du_lieu = codec.compress(anh)
    for vt in range(22 + 2 + len(anh.palette)):
        for bit in range(8):
            hong = bytearray(du_lieu)
            hong[vt] ^= 1 << bit
            with pytest.raises(LoiTepHuf):
                codec.decompress(bytes(hong))


def test_doi_cho_rong_cao_bi_phat_hien():
    du_lieu = bytearray(codec.compress(_anh_mau()["giong_anh_chup"]))  # 96×128
    du_lieu[8:16] = du_lieu[12:16] + du_lieu[8:12]
    with pytest.raises(LoiTepHuf, match="CRC32"):
        codec.decompress(bytes(du_lieu))


def test_van_doc_duoc_tep_phien_ban_1():
    anh = _anh_mau()["p"]
    tep = read_huf(codec.compress(anh))
    tep.header.version = 1
    tep.header.crc32 = metrics.crc32(anh.pixels)  # quy ước CRC32 của v1
    assert tinh_crc(tep.header, anh.pixels) == tep.header.crc32
    kp = codec.decompress(write_huf(tep))
    assert np.array_equal(kp.pixels, anh.pixels) and kp.palette == anh.palette


def _png_tho(rong, cao, kieu_mau, so_bit, hang, trns=None):
    """Tự dựng tệp PNG (Pillow không ghi được RGB 16 bit)."""
    def khoi(ten, d):
        return struct.pack(">I", len(d)) + ten + d + struct.pack(">I", zlib.crc32(ten + d))
    return (b"\x89PNG\r\n\x1a\n" + khoi(b"IHDR", struct.pack(">IIBBBBB", rong, cao, so_bit, kieu_mau, 0, 0, 0))
            + (khoi(b"tRNS", trns) if trns else b"")
            + khoi(b"IDAT", zlib.compress(b"".join(b"\0" + h for h in hang))) + khoi(b"IEND", b""))


@pytest.mark.parametrize("kieu_mau, kenh", [(0, 1), (2, 3), (4, 2), (6, 4)], ids=["L", "RGB", "LA", "RGBA"])
def test_tu_choi_png_16_bit(tmp_path, kieu_mau, kenh):
    p = tmp_path / "16bit.png"
    p.write_bytes(_png_tho(5, 4, kieu_mau, 16, [bytes(range(5 * kenh * 2))] * 4))
    with pytest.raises(ValueError, match="hơn 8 bit"):
        load_image(p)


def test_tu_choi_ppm_16_bit(tmp_path):
    p = tmp_path / "16bit.ppm"
    p.write_bytes(b"P6 2 2 65535\n" + bytes(24))
    with pytest.raises(ValueError, match="hơn 8 bit"):
        load_image(p)
    p.write_bytes(b"P6 2 2 255\n" + bytes(range(12)))
    assert load_image(p).pixels.ravel().tolist() == list(range(12))


@pytest.mark.parametrize("kieu_mau, so_bit, hang, trns, alpha", [
    (2, 8, bytes([1, 2, 3, 9, 9, 9]), struct.pack(">HHH", 1, 2, 3), [0, 255]),
    (0, 8, bytes([7, 8]), struct.pack(">H", 7), [0, 255]),
    (0, 1, bytes([0b10000000]), struct.pack(">H", 1), [0, 255]),
], ids=["RGB", "L", "nhi_phan"])
def test_mau_trong_suot_trns_khong_bi_mat(tmp_path, kieu_mau, so_bit, hang, trns, alpha):
    p = tmp_path / "trns.png"
    p.write_bytes(_png_tho(2, 1, kieu_mau, so_bit, [hang], trns))
    anh = load_image(p)
    assert anh.mode == "RGBA" and anh.pixels[0, :, 3].tolist() == alpha
    _khu_hoi(anh)


def test_doc_ghi_file_png_va_cac_che_do(tmp_path):
    for ten, anh in _anh_mau().items():
        p = save_png(anh, tmp_path / f"{ten}.png")
        doc = load_image(p)
        assert doc.mode == anh.mode and np.array_equal(doc.pixels, anh.pixels)
    assert save_png(_anh_mau()["gradient"], tmp_path / "x.jpg").suffix == ".png"  # không bao giờ ghi JPEG
    with pytest.raises(ValueError):
        save_png(tu_mang(np.zeros((0, 0), np.uint8)), tmp_path / "rong.png")


def test_che_do_duoc_doi_khi_doc(tmp_path):
    Image.new("1", (8, 8), 1).save(tmp_path / "nhi_phan.png")
    assert load_image(tmp_path / "nhi_phan.png").mode == "L"
    im = Image.new("P", (4, 4), 0)
    im.putpalette([0, 0, 0, 255, 0, 0])
    im.info["transparency"] = 0
    im.save(tmp_path / "trong_suot.png", transparency=0)
    assert load_image(tmp_path / "trong_suot.png").mode == "RGBA"


def test_cli_compress_decompress_verify_stats(tmp_path, capsys):
    goc = save_png(_anh_mau()["rgb"], tmp_path / "goc.png")
    tep, kp = tmp_path / "goc.huf", tmp_path / "kp.png"
    assert main(["compress", str(goc), "-o", str(tep), "--predictor", "left", "--tables", "per-channel"]) == 0
    assert main(["decompress", str(tep), "-o", str(kp)]) == 0
    assert main(["verify", str(goc), str(kp)]) == 0
    assert "Khôi phục đúng 100%" in capsys.readouterr().out
    assert main(["stats", str(goc), "--top", "5"]) == 0
    out = capsys.readouterr().out
    assert "Top 5" in out and "H từng kênh" in out
    sai = tmp_path / "sai.png"
    Image.fromarray(np.zeros((96, 128, 3), np.uint8)).save(sai)
    assert main(["verify", str(goc), str(sai)]) == 1
    tep.write_bytes(tep.read_bytes()[:50])
    assert main(["decompress", str(tep), "-o", str(kp)]) == 2
    assert "Lỗi" in capsys.readouterr().err


def test_cli_demo_anh_bit_3(tmp_path, capsys):
    x = np.repeat(np.array([5, 6, 4, 1, 2, 3], np.uint8), [4500, 2500, 1400, 600, 550, 450]).reshape(100, 100)
    p = save_png(tu_mang(x), tmp_path / "tam_cap.png")
    assert main(["demo", "--anh", str(p), "--bit", "3"]) == 0
    out = capsys.readouterr().out
    assert "b5      |    0.450 | 1     |      1" in out and "(29.67%)" in out
    assert main(["demo", "--anh", str(save_png(_anh_mau()["gradient"], tmp_path / "g.png")), "--bit", "3"]) == 2


def test_chay_bang_python_m_huffimg():
    kq = subprocess.run([sys.executable, "-m", "huffimg", "demo", "--bang", "b"], cwd=GOC_DU_AN,
                        capture_output=True, timeout=60)
    out = kq.stdout.decode("utf-8")
    assert kq.returncode == 0 and "r  = n2/n1 = 30000/21100 = 1.4218" in out
