"""Sinh ảnh tổng hợp cho thực nghiệm (seed cố định trong experiments/config.json).

  bai3_100x100.png      ảnh 8 cấp xám 100×100: đúng 4500/2500/1400/600/550/450 điểm ảnh mức 5/6/4/1/2/3
                        (Bài thực hành Buổi 3; mức xám k = kí hiệu b_k) – TN1
  mot_mau_256.png       một mức xám (128) – TN3: Huffman tốn 1 bit/điểm ảnh trong khi H = 0
  nhi_phan_256.png      ảnh nhị phân 0/255 (hình khối + chữ) – TN3
  tam_muc_256.png       ảnh trơn lượng tử còn 8 mức – TN3
  nhieu_deu_256.png     nhiễu đều 0..255 – TN3: r ≤ 1
  gradient_256.png      dải xám ngang 0..255 – TN4: H = 8 nhưng dự đoán hiệu trái gần như triệt tiêu
  anh_tron_512.png      ảnh MÔ PHỎNG ảnh chụp (trường trơn + nhiễu) – dự phòng TN5 khi chưa có ảnh chuẩn
  man_hinh_tong_hop.png ảnh mô phỏng chụp màn hình (mảng màu phẳng, chữ, biểu đồ) – TN2

Chạy: python experiments/make_synthetic.py [--config experiments/config.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC))

from huffimg.cli import dung_utf8  # noqa: E402


def _truong_tron(rng: np.random.Generator, cao: int, rong: int, so_song: int = 12) -> np.ndarray:
    """Trường trơn ngẫu nhiên trong [0, 1]: tổng các sóng sin hướng/tần số ngẫu nhiên."""
    y, x = np.mgrid[0:cao, 0:rong].astype(np.float64)
    f = np.zeros((cao, rong))
    for _ in range(so_song):
        kx, ky = rng.normal(0, 0.03, 2)
        f += rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * (kx * x + ky * y) + rng.uniform(0, 2 * np.pi))
    return (f - f.min()) / (f.max() - f.min())


def bai3(rng):
    x = np.repeat(np.array([5, 6, 4, 1, 2, 3], np.uint8), [4500, 2500, 1400, 600, 550, 450])
    return Image.fromarray(rng.permutation(x).reshape(100, 100), "L")


def nhi_phan(rng):
    im = Image.new("L", (256, 256), 255)
    v = ImageDraw.Draw(im)
    for _ in range(14):
        x0, y0 = rng.integers(0, 220, 2)
        w, h = rng.integers(10, 60, 2)
        (v.rectangle if rng.random() < 0.5 else v.ellipse)([int(x0), int(y0), int(x0 + w), int(y0 + h)], fill=0)
    phong = ImageFont.load_default(size=22)
    v.text((12, 200), "HUFFMAN 1952", fill=0, font=phong)
    v.text((12, 228), "RLC  LZW", fill=0, font=phong)
    return im.point(lambda g: 255 if g >= 128 else 0)  # chữ khử răng cưa → ngưỡng về đúng 2 mức


def tam_muc(rng):
    return Image.fromarray((np.floor(_truong_tron(rng, 256, 256) * 7.999) * 36).astype(np.uint8), "L")


def anh_tron(rng):
    f = _truong_tron(rng, 512, 512, 20)
    vt = rng.normal(0, 1, (512, 512))
    return Image.fromarray((30 + 195 * f + 6 * vt).clip(0, 255).astype(np.uint8), "L")


def man_hinh(rng):
    im = Image.new("RGB", (640, 400), (245, 246, 248))
    v = ImageDraw.Draw(im)
    chu = ImageFont.load_default(size=14)
    v.rectangle([0, 0, 640, 32], fill=(38, 50, 72))
    v.text((12, 8), "Huffman Image Compressor - demo", fill=(255, 255, 255), font=chu)
    v.rectangle([0, 32, 150, 400], fill=(228, 231, 236))
    for i, muc in enumerate(["Open image", "Compress", "Decompress", "Verify", "Statistics"]):
        v.rounded_rectangle([12, 50 + 40 * i, 138, 80 + 40 * i], 6, fill=(255, 255, 255), outline=(200, 204, 210))
        v.text((22, 57 + 40 * i), muc, fill=(30, 30, 30), font=chu)
    for i in range(9):
        v.text((170, 50 + 18 * i), f"k={i * 31:3d}  n_k={int(rng.integers(100, 5000)):5d}  l(k)={int(rng.integers(3, 12))}",
               fill=(60, 60, 60), font=chu)
    cot = rng.integers(20, 150, 16)
    for i, h in enumerate(cot):
        v.rectangle([420 + 13 * i, 370 - int(h), 430 + 13 * i, 370], fill=(52, 120, 200))
    v.line([415, 370, 630, 370], fill=(80, 80, 80))
    o = (np.dstack([_truong_tron(rng, 120, 200)] * 3) * np.array([200, 160, 120]) + 30).astype(np.uint8)
    im.paste(Image.fromarray(o, "RGB"), (170, 230))
    return im


def main(argv=None) -> None:
    dung_utf8()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=str(GOC / "experiments" / "config.json"))
    a = p.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    ra = GOC / cfg["thu_muc_tong_hop"]
    ra.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    anh = {
        "bai3_100x100.png": bai3(np.random.default_rng(seed)),
        "mot_mau_256.png": Image.new("L", (256, 256), 128),
        "nhi_phan_256.png": nhi_phan(np.random.default_rng(seed + 1)),
        "tam_muc_256.png": tam_muc(np.random.default_rng(seed + 2)),
        "nhieu_deu_256.png": Image.fromarray(np.random.default_rng(seed + 3).integers(0, 256, (256, 256), dtype=np.uint8), "L"),
        "gradient_256.png": Image.fromarray(np.tile(np.arange(256, dtype=np.uint8), (256, 1)), "L"),
        "anh_tron_512.png": anh_tron(np.random.default_rng(seed + 4)),
        "man_hinh_tong_hop.png": man_hinh(np.random.default_rng(seed + 5)),
    }
    for ten, im in anh.items():
        im.save(ra / ten, format="PNG")
        print(f"  {ten:24} {im.mode:4} {im.size[0]}×{im.size[1]}")
    print(f"Đã sinh {len(anh)} ảnh vào {ra} (seed = {seed})")


if __name__ == "__main__":
    main()
