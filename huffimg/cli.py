"""Giao diện dòng lệnh: python -m huffimg <lệnh> ...

  compress   <anh> -o <tep.huf> --predictor none|left|up --tables shared|per-channel
  decompress <tep.huf> -o <anh_khoiphuc.png>
  verify     <anh_goc> <anh_khoiphuc.png>
  stats      <anh> --top 20
  demo       --bang a|b|slide        (in giống huffman.py)
  demo       --anh <anh> --bit 3
  bench      --config experiments/config.json --out results/tables/ket_qua.csv [--tn 1,2,3]
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import sys
import time
from pathlib import Path

import numpy as np

from . import codec, metrics, transforms
from .canonical import ma_chuan_tac
from .container import LoiTepHuf
from .giam_nguon import BANG_MAU, bao_cao_demo, tan_so_tu_bang
from .image_io import load_image, save_png


def dung_utf8() -> None:
    """Ép stdout/stderr dùng UTF-8 để in tiếng Việt khi chuyển hướng ra tệp trên Windows."""
    for luong in (sys.stdout, sys.stderr):
        try:
            luong.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError, io.UnsupportedOperation):
            pass


def _pt(x: float) -> str:
    return "—" if x != x else f"{x * 100:.2f}%"  # x != x: NaN


def _in_so_lieu(s: dict) -> None:
    k = s["kich_thuoc"]
    print(f"  Ảnh: M×N×C = {s['M']}×{s['N']}×{s['C']} ({s['mode']}); bộ dự đoán: {s['predictor']}; "
          f"bảng mã: {s['tables']}")
    print(f"  H = {s['H']:.4f} bit/kí hiệu; L_tb = {s['L_tb']:.4f}; η = H/L_tb = {_pt(s['eta'])}")
    print(f"  n2 = {s['n2']:.0f} byte (điểm ảnh thô M×N×C, nền {s['bit_nen']} bit) = {s['n2_bit']} bit")
    print(f"  n1 = {s['n1']} byte (header {k['header']} + bảng mã {k['bang_ma']} + dữ liệu {k['du_lieu']})")
    print(f"  r_lt = {s['r_lt']:.2f} (không header) ; r_tt = {s['r_tt']:.2f} (tệp .huf thật) ; "
          f"d = 1 − 1/r_tt = {_pt(s['d'])} ; bpp = {s['bpp']:.3f}")


def lenh_compress(a: argparse.Namespace) -> int:
    anh = load_image(a.anh)
    ra = Path(a.output) if a.output else Path(a.anh).with_suffix(".huf")
    t0 = time.perf_counter()
    kq = codec.nen(anh, a.predictor, a.tables)
    t = time.perf_counter() - t0
    ra.parent.mkdir(parents=True, exist_ok=True)
    ra.write_bytes(kq.du_lieu)
    print(f"Đã nén: {a.anh} → {ra}  ({t:.3f} s)")
    _in_so_lieu(codec.so_lieu(anh, kq))
    return 0


def lenh_decompress(a: argparse.Namespace) -> int:
    vao = Path(a.tep)
    t0 = time.perf_counter()
    anh = codec.decompress(vao.read_bytes())
    t = time.perf_counter() - t0
    ra = Path(a.output) if a.output else vao.with_name(vao.stem + "_khoiphuc.png")
    if anh.pixels.size == 0:
        print(f"Đã giải nén {vao} ({t:.3f} s): ảnh rỗng {anh.cao}×{anh.rong}, CRC32 khớp; "
              "không ghi PNG vì PNG không cho kích thước 0.")
        return 0
    ra = save_png(anh, ra)
    print(f"Đã giải nén: {vao} → {ra}  ({t:.3f} s); CRC32 trong tệp khớp; "
          f"CRC32 điểm ảnh = {metrics.crc32(anh.pixels):08X}")
    return 0


def lenh_verify(a: argparse.Namespace) -> int:
    goc, kp = load_image(a.anh_goc), load_image(a.anh_khoi_phuc)
    bang_nhau = np.array_equal(goc.pixels, kp.pixels) if goc.pixels.shape == kp.pixels.shape else False
    crc_goc, crc_kp = metrics.crc32(goc.pixels), metrics.crc32(kp.pixels)
    dung = (goc.mode == kp.mode and metrics.is_lossless(goc.pixels, kp.pixels)
            and (goc.mode != "P" or goc.palette == kp.palette))
    print(f"Ảnh gốc      : {a.anh_goc} ({goc.mode}, {goc.pixels.shape}), CRC32 = {crc_goc:08X}")
    print(f"Ảnh khôi phục: {a.anh_khoi_phuc} ({kp.mode}, {kp.pixels.shape}), CRC32 = {crc_kp:08X}")
    print(f"np.array_equal = {bang_nhau}; CRC32 trùng = {crc_goc == crc_kp}")
    if dung:
        print("Khôi phục đúng 100%.")
        return 0
    if goc.pixels.shape == kp.pixels.shape:
        khac = int(np.count_nonzero(goc.pixels != kp.pixels))
        print(f"KHÔNG khớp: {khac} giá trị khác; MSE = {metrics.mse(goc.pixels, kp.pixels):.4f}; "
              f"PSNR = {metrics.psnr(goc.pixels, kp.pixels):.2f} dB")
    else:
        print("KHÔNG khớp: khác kích thước hoặc chế độ màu.")
    return 1


def lenh_stats(a: argparse.Namespace) -> int:
    anh = load_image(a.anh)
    kq = codec.nen(anh, a.predictor, "shared")
    s = codec.so_lieu(anh, kq, a.bit)
    hist, l = kq.hist[0], kq.do_dai[0]
    ma = ma_chuan_tac(l)
    print(f"Thống kê: {a.anh}")
    _in_so_lieu(s)
    print(f"  Số mức dùng: {int(np.count_nonzero(hist))}/256; độ dư thừa mã L_tb − H = {s['L_tb'] - s['H']:.4f} bit")
    if anh.kenh > 1:
        e = transforms.forward(anh.pixels, a.predictor)
        print("  H từng kênh: " + ", ".join(f"{anh.mode[c]} = {metrics.entropy(metrics.histogram(e[..., c])):.4f}"
                                             for c in range(anh.kenh)))
    n = hist.sum()
    print(f"\n  Top {a.top} kí hiệu theo tần số (mã chuẩn tắc lưu trong tệp .huf):")
    print(f"  {'k':>4} | {'n_k':>10} | {'p(k)':>8} | {'l(k)':>4} | từ mã")
    for k in sorted(np.flatnonzero(hist), key=lambda k: (-hist[k], k))[:a.top]:
        print(f"  {k:>4} | {hist[k]:>10} | {hist[k] / n:>8.5f} | {l[k]:>4} | {int(ma[k]):0{int(l[k])}b}")
    return 0


def lenh_demo(a: argparse.Namespace) -> int:
    if a.anh:
        anh = load_image(a.anh)
        gioi_han = (1 << a.bit) - 1
        if int(anh.pixels.max(initial=0)) > gioi_han:
            print(f"Lỗi: ảnh có mức {int(anh.pixels.max())} > 2^{a.bit} − 1 = {gioi_han}; --bit {a.bit} không hợp lệ.",
                  file=sys.stderr)
            return 2
        hist = metrics.histogram(anh.pixels)
        nhan = (lambda k: f"b{k}") if a.bit < 8 else str  # Bài 3 ghi mức xám k là b_k
        tan_so = [(nhan(int(k)), int(hist[k])) for k in np.flatnonzero(hist)]
        bao_cao_demo(tan_so, anh.cao, anh.rong, a.bit, f"ảnh {Path(a.anh).name} ({anh.mode})",
                     kenh=anh.kenh, chu_so=3 if a.bit < 8 else 4, in_chi_tiet=len(tan_so) <= 16)
        return 0
    bang = BANG_MAU[a.bang]
    if bang is None:
        print(f"Bảng '{a.bang}' chưa có dữ liệu: cần chép bảng xác suất của huffman.py (--vidu) vào "
              "BANG_MAU['a'] trong huffimg/giam_nguon.py.", file=sys.stderr)
        return 2
    bao_cao_demo(tan_so_tu_bang(bang), bang["M"], bang["N"], bang["bit_nen"], bang["tieu_de"])
    return 0


def lenh_bench(a: argparse.Namespace) -> int:
    """Chạy experiments/run_benchmark.py (nằm ngoài gói huffimg, cạnh thư mục gói)."""
    tep = Path(__file__).resolve().parents[1] / "experiments" / "run_benchmark.py"
    if not tep.exists():
        raise OSError(f"Không tìm thấy {tep}")
    spec = importlib.util.spec_from_file_location("run_benchmark", tep)
    mo_dun = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mo_dun)
    return mo_dun.main(["--config", a.config, "--out", a.out, "--tn", a.tn])


def tao_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m huffimg",
                                description="Nén và giải nén ảnh bằng mã hóa Huffman (đồ án Xử lý ảnh).")
    sub = p.add_subparsers(dest="lenh", required=True)

    c = sub.add_parser("compress", help="nén ảnh thành tệp .huf")
    c.add_argument("anh")
    c.add_argument("-o", "--output", help="tệp .huf đầu ra (mặc định: cùng tên ảnh, đuôi .huf)")
    c.add_argument("--predictor", choices=["none", "left", "up"], default="none")
    c.add_argument("--tables", choices=["shared", "per-channel"], default="shared")
    c.set_defaults(ham=lenh_compress)

    d = sub.add_parser("decompress", help="giải nén tệp .huf ra ảnh PNG")
    d.add_argument("tep")
    d.add_argument("-o", "--output", help="ảnh PNG đầu ra (mặc định: <tên>_khoiphuc.png)")
    d.set_defaults(ham=lenh_decompress)

    v = sub.add_parser("verify", help="kiểm tra khôi phục đúng (np.array_equal + CRC32)")
    v.add_argument("anh_goc")
    v.add_argument("anh_khoi_phuc")
    v.set_defaults(ham=lenh_verify)

    s = sub.add_parser("stats", help="thống kê lược đồ, entropy, L_tb, tỉ lệ nén")
    s.add_argument("anh")
    s.add_argument("--top", type=int, default=20)
    s.add_argument("--predictor", choices=["none", "left", "up"], default="none")
    s.add_argument("--bit", type=int, default=8, help="số bit/điểm ảnh của nền so sánh (mặc định 8)")
    s.set_defaults(ham=lenh_stats)

    m = sub.add_parser("demo", help="in từng bước như huffman.py")
    nguon = m.add_mutually_exclusive_group(required=True)
    nguon.add_argument("--bang", choices=sorted(BANG_MAU), help="bảng xác suất mẫu: a, b (Buổi 3), slide")
    nguon.add_argument("--anh", help="ảnh đầu vào (nên là ảnh ít mức xám)")
    m.add_argument("--bit", type=int, default=8, help="nền so sánh, bit/điểm ảnh (bài tay 8 cấp xám: 3)")
    m.set_defaults(ham=lenh_demo)

    b = sub.add_parser("bench", help="chạy thực nghiệm TN1–TN6, ghi CSV")
    b.add_argument("--config", default="experiments/config.json")
    b.add_argument("--out", default="results/tables/ket_qua.csv")
    b.add_argument("--tn", default="1,2,3,4,5,6", help="ví dụ 1,2,3")
    b.set_defaults(ham=lenh_bench)
    return p


def main(argv: list[str] | None = None) -> int:
    dung_utf8()
    a = tao_parser().parse_args(argv)
    try:
        return a.ham(a)
    except (LoiTepHuf, ValueError, OSError) as loi:
        print(f"Lỗi: {loi}", file=sys.stderr)
        return 2
