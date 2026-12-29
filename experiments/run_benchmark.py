"""Chạy thực nghiệm TN1–TN6, ghi CSV vào results/tables/ và môi trường vào results/env.txt.

Script này CHỈ đo và ghi số; vẽ hình/sinh bảng báo cáo ở plot_results.py (chỉ đọc CSV).
  python experiments/run_benchmark.py --config experiments/config.json --out results/tables/ket_qua.csv [--tn 1,3]
  python -m huffimg bench             --config experiments/config.json --out results/tables/ket_qua.csv

Quy ước đo: n2 = byte điểm ảnh thô M×N×C (nền 8 bit; TN1 dùng nền 3 bit theo bài tay);
n1 = kích thước tệp .huf thật (r_tt) hoặc Σ n_k·l(k) (r_lt, không header).
Thời gian = trung bình `lap_thoi_gian` lần (perf_counter). Khôi phục đúng = np.array_equal + CRC32.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import json
import math
import platform
import sys
import time
import zlib
from importlib import metadata
from pathlib import Path

GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC))

import numpy as np  # noqa: E402

from huffimg import baselines, codec, metrics, transforms  # noqa: E402
from huffimg.canonical import ma_chuan_tac  # noqa: E402
from huffimg.cli import dung_utf8  # noqa: E402
from huffimg.giam_nguon import (BANG_MAU, do_dai_tu_histogram, gan_ma, giam_nguon,  # noqa: E402
                                tan_so_tu_bang, tinh_ket_qua)
from huffimg.image_io import AnhSo, load_image, save_png  # noqa: E402


# ---------------------------------------------------------------------------- tiện ích
def _mo_rong(mau: list[str]) -> list[Path]:
    """Mở rộng các mẫu glob (tương đối GOC), bỏ trùng, giữ thứ tự mẫu."""
    ket_qua: list[Path] = []
    for m in mau:
        for p in sorted(glob.glob(str(GOC / m))):
            p = Path(p)
            if p.is_file() and p not in ket_qua:
                ket_qua.append(p)
    return ket_qua


def _thoi_gian(ham, lap: int):
    """(thời gian trung bình s, kết quả lần chạy cuối)."""
    cac_lan, kq = [], None
    for _ in range(max(1, lap)):
        t0 = time.perf_counter()
        kq = ham()
        cac_lan.append(time.perf_counter() - t0)
    return sum(cac_lan) / len(cac_lan), kq


def _tron(x):
    if isinstance(x, float):
        return "" if math.isnan(x) else ("inf" if math.isinf(x) else round(x, 6))
    return x


def _ghi(duong_dan: Path, hang: list[dict]) -> None:
    if not hang:
        return
    cot: list[str] = []
    for h in hang:
        cot += [k for k in h if k not in cot]
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    with open(duong_dan, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cot)
        w.writeheader()
        for h in hang:
            w.writerow({k: _tron(v) for k, v in h.items()})
    print(f"  → {duong_dan.relative_to(GOC)} ({len(hang)} dòng)")


def _ten(p: Path) -> str:
    return p.stem


def do_huffman(anh: AnhSo, predictor: str = "none", tables: str = "shared", bit_nen: int = 8,
               lap: int = 5) -> dict:
    """Nén + giải nén `lap` lần; trả về một dòng số đo (cột của Bảng 4.3)."""
    t_nen, kq = _thoi_gian(lambda: codec.nen(anh, predictor, tables), lap)
    t_giai, kp = _thoi_gian(lambda: codec.decompress(kq.du_lieu), lap)
    s = codec.so_lieu(anh, kq, bit_nen)
    k = s["kich_thuoc"]
    dung = (kp.mode == anh.mode and kp.palette == anh.palette
            and metrics.is_lossless(anh.pixels, kp.pixels))  # decompress đã kiểm tra CRC32 trong tệp
    return {"M": s["M"], "N": s["N"], "C": s["C"], "mode": s["mode"], "predictor": predictor,
            "tables": s["tables"], "bit_nen": bit_nen, "so_muc_dung": "/".join(map(str, s["so_ky_hieu_dung"])),
            "H": s["H"], "L_tb": s["L_tb"], "eta_pct": 100 * s["eta"], "n2_byte": s["n2"], "n1_byte": s["n1"],
            "header_byte": k["header"], "bang_ma_byte": k["bang_ma"], "du_lieu_byte": k["du_lieu"],
            "n1_bit_lt": s["n1_bit_lt"], "r_lt": s["r_lt"], "r_tt": s["r_tt"], "d_lt_pct": 100 * s["d_lt"],
            "d_pct": 100 * s["d"], "bpp": s["bpp"], "t_nen_s": t_nen, "t_giai_nen_s": t_giai,
            "khoi_phuc_dung": dung, "crc32": f"{metrics.crc32(anh.pixels):08X}"}


# ---------------------------------------------------------------------------- TN1
def tn1(cfg: dict, ra: Path) -> list[dict]:
    """Chương trình đúng theo giáo trình: tính tay (đáp án) vs chương trình."""
    c = cfg["tn1"]
    dap_an = c["dap_an_tay"]
    chi_tiet, tong_hop = [], []

    def them(nguon, kq, da, ma_file=None):
        ma = gan_ma(kq.goc)
        for x in kq.cac_cot[0]:
            tay = da.get("tu_ma", {}).get(x.ten, "")
            l_tay = len(tay) if tay else da.get("do_dai", {}).get(x.ten, "")
            h = {"nguon": nguon, "ky_hieu": x.ten, "n_k": x.tan_so, "p_k": x.tan_so / kq.tong,
                 "tu_ma_tay": tay, "tu_ma_ct": ma[x.ky_hieu], "l_tay": l_tay, "l_ct": len(ma[x.ky_hieu]),
                 "khop": (tay == ma[x.ky_hieu]) if tay else (l_tay == len(ma[x.ky_hieu]) if l_tay != "" else "")}
            if ma_file is not None:
                h["tu_ma_chuan_tac_trong_tep"] = ma_file[x.ky_hieu]
            chi_tiet.append(h)

    def dong_tong(nguon, M, N, bit, t, da, them_cot=None):
        h = {"nguon": nguon, "M": M, "N": N, "bit_nen": bit,
             "L_tb_tay": da.get("L_tb", ""), "L_tb_ct": float(t["L_tb"]),
             "n2_tay_bit": da.get("n2", ""), "n2_ct_bit": t["n2"],
             "n1_tay_bit": da.get("n1", ""), "n1_ct_bit": t["n1"],
             "r_tay": da.get("r", ""), "r_ct": float(t["r"]),
             "d_tay_pct": da.get("d_pct", ""), "d_ct_pct": 100 * float(t["d"])}
        h.update(them_cot or {})
        tong_hop.append(h)

    for ten in c["bang"]:
        bang = BANG_MAU.get(ten)
        if bang is None:
            print(f"  ! Bỏ qua bảng '{ten}': chưa có dữ liệu (cần huffman.py)")
            continue
        kq = giam_nguon(tan_so_tu_bang(bang))
        them(f"bang_{ten}", kq, dap_an.get(ten, {}))
        dong_tong(f"bang_{ten}", bang["M"], bang["N"], bang["bit_nen"],
                  tinh_ket_qua(kq, bang["M"], bang["N"], bang["bit_nen"]), dap_an.get(ten, {}))

    duong = GOC / c["anh"]
    if duong.exists():
        anh = load_image(duong)
        hist = metrics.histogram(anh.pixels)
        kq = giam_nguon((f"b{k}", int(hist[k])) for k in np.flatnonzero(hist))
        l = do_dai_tu_histogram(hist)
        ma_tt = ma_chuan_tac(l)
        ma_file = {f"b{k}": format(int(ma_tt[k]), f"0{int(l[k])}b") for k in np.flatnonzero(hist)}
        them(f"anh_{duong.stem}", kq, dap_an.get("b", {}), ma_file)
        s = codec.analyze(anh, bit_nen=c["bit_nen"])
        dong_tong(f"anh_{duong.stem}", anh.cao, anh.rong, c["bit_nen"],
                  tinh_ket_qua(kq, anh.cao, anh.rong, c["bit_nen"]), dap_an.get("b", {}),
                  {"n1_tep_huf_byte": s["n1"], "n2_byte": s["n2"], "r_tt": s["r_tt"], "d_tt_pct": 100 * s["d"]})
    else:
        print(f"  ! Thiếu {duong.relative_to(GOC)}: chạy experiments/make_synthetic.py trước")
    _ghi(ra / "tn1_chi_tiet.csv", chi_tiet)
    _ghi(ra / "tn1_tong_hop.csv", tong_hop)
    return [dict(h, tn="TN1") for h in tong_hop]


# ---------------------------------------------------------------------------- TN2–TN6
def _anh_tn2(cfg: dict) -> list[Path]:
    ds = _mo_rong(cfg["tn2"]["anh"])
    if not any("chuan" in p.parts for p in ds):
        print("  ! Chưa có ảnh chuẩn trong data/chuan/ (USC-SIPI, Kodak, Waterloo): TN2/TN4/TN6 chỉ chạy trên ảnh tổng hợp")
    return ds


def tn2(cfg: dict, ra: Path) -> list[dict]:
    """Huffman sát entropy nhưng bị chặn bởi entropy."""
    hang, luoc_do = [], []
    for p in _anh_tn2(cfg):
        anh = load_image(p)
        for tables in cfg["tn2"]["tables"]:
            if tables == "per-channel" and anh.kenh == 1:
                continue
            hang.append({"anh": _ten(p), "duong_dan": p.relative_to(GOC).as_posix(),
                         **do_huffman(anh, "none", tables, 8, cfg["lap_thoi_gian"])})
            print(f"    {_ten(p):24} {tables:11} r_tt = {hang[-1]['r_tt']:.3f}")
        kq = codec.nen(anh)  # lược đồ + độ dài mã của bảng chung, để vẽ Hình 1.1 và 4.3 từ CSV
        luoc_do += [{"anh": _ten(p), "k": k, "n_k": int(kq.hist[0][k]), "l_k": int(kq.do_dai[0][k])}
                    for k in range(256)]
    _ghi(ra / "tn2.csv", hang)
    _ghi(ra / "tn2_luoc_do.csv", luoc_do)
    return [dict(h, tn="TN2") for h in hang]


def tn3(cfg: dict, ra: Path) -> list[dict]:
    """Giới hạn của Huffman và các ca biên (+ RLC)."""
    hang = []
    for p in _mo_rong(cfg["tn3"]["anh"]):
        anh = load_image(p)
        h = {"anh": _ten(p), **do_huffman(anh, "none", "shared", 8, cfg["lap_thoi_gian"])}
        rlc = baselines.rlc_encode(anh.pixels)
        h.update({"rlc_byte": len(rlc), "r_rlc": metrics.r_tt(h["n2_byte"], len(rlc)),
                  "rlc_khoi_phuc_dung": bool(np.array_equal(baselines.rlc_decode(rlc, anh.pixels.shape), anh.pixels))})
        hang.append(h)
        print(f"    {_ten(p):24} H = {h['H']:.3f}  L_tb = {h['L_tb']:.3f}  r_tt = {h['r_tt']:.3f}  r_rlc = {h['r_rlc']:.3f}")
    _ghi(ra / "tn3.csv", hang)
    return [dict(h, tn="TN3") for h in hang]


def tn4(cfg: dict, ra: Path) -> list[dict]:
    """Dư thừa nội tại điểm ảnh: không dự đoán / hiệu trái / hiệu trên."""
    hang = []
    thu_muc_hieu = GOC / "results" / "figures" / "du_lieu"
    thu_muc_hieu.mkdir(parents=True, exist_ok=True)
    for p in _anh_tn2(cfg) + _mo_rong(cfg["tn4"].get("them", [])):
        anh = load_image(p)
        for pred in cfg["tn4"]["predictor"]:
            h = {"anh": _ten(p), "duong_dan": p.relative_to(GOC).as_posix(),
                 **do_huffman(anh, pred, "shared", 8, cfg["lap_thoi_gian"])}
            if pred != "none":  # lưu ảnh hiệu thô (mod 256) để vẽ Hình 2.3/4.4
                tep = thu_muc_hieu / f"hieu_{_ten(p)}_{pred}.png"
                save_png(AnhSo(transforms.forward(anh.pixels, pred), anh.mode, anh.palette), tep)
                h["anh_hieu"] = tep.relative_to(GOC).as_posix()
            hang.append(h)
        print(f"    {_ten(p):24} " + "  ".join(f"{h['predictor']}: H={h['H']:.3f} r_tt={h['r_tt']:.3f}"
                                                for h in hang[-len(cfg['tn4']['predictor']):]))
    _ghi(ra / "tn4.csv", hang)
    return [dict(h, tn="TN4") for h in hang]


def tn5(cfg: dict, ra: Path) -> list[dict]:
    """Chi phí header và bảng mã: cắt một ảnh ở nhiều kích thước."""
    c = cfg["tn5"]
    ung_vien = _mo_rong(c["anh_uu_tien"])
    nguon = next((p for p in ung_vien if min(load_image(p).pixels.shape[:2]) >= max(c["kich_thuoc"])), None)
    nguon = nguon or GOC / c["anh_du_phong"]
    anh = load_image(nguon)
    print(f"    ảnh nguồn: {nguon.relative_to(GOC)}")
    hang = []
    for s in c["kich_thuoc"]:
        if s > min(anh.cao, anh.rong):
            print(f"  ! Bỏ {s}×{s}: lớn hơn ảnh nguồn")
            continue
        y0, x0 = (anh.cao - s) // 2, (anh.rong - s) // 2
        cat = AnhSo(anh.pixels[y0:y0 + s, x0:x0 + s].copy(), anh.mode, anh.palette)
        h = {"anh_nguon": _ten(nguon), "kich_thuoc": s, **do_huffman(cat, "none", "shared", 8, cfg["lap_thoi_gian"])}
        h["phu_phi_pct"] = 100 * (h["header_byte"] + h["bang_ma_byte"] + 5) / h["n1_byte"]
        hang.append(h)
        print(f"    {s:4}×{s:<4} r_lt = {h['r_lt']:.3f}  r_tt = {h['r_tt']:.3f}  phụ phí = {h['phu_phi_pct']:.2f}%")
    _ghi(ra / "tn5.csv", hang)
    return [dict(h, tn="TN5") for h in hang]


def tn6(cfg: dict, ra: Path) -> list[dict]:
    """Vị trí của Huffman giữa các phương pháp (n2 = byte thô cho mọi phương pháp)."""
    hang = []
    for p in _anh_tn2(cfg):
        anh = load_image(p)
        n2 = anh.pixels.size
        so_diem = anh.cao * anh.rong

        def dong(pp, kich_thuoc, khong_mat, psnr, ghi_chu=""):
            r = metrics.r_tt(n2, kich_thuoc)
            hang.append({"anh": _ten(p), "phuong_phap": pp, "n2_byte": n2, "kich_thuoc_byte": kich_thuoc,
                         "r": r, "d_pct": 100 * metrics.d(r), "bpp": metrics.bpp(kich_thuoc, so_diem),
                         "khong_mat_thong_tin": khong_mat, "psnr_db": psnr, "ghi_chu": ghi_chu})

        for pred, ten in (("none", "Huffman"), ("left", "Huffman+hieu_trai"), ("up", "Huffman+hieu_tren")):
            du_lieu = codec.compress(anh, pred)
            dung = metrics.is_lossless(anh.pixels, codec.decompress(du_lieu).pixels)
            dong(ten, len(du_lieu), dung, math.inf if dung else math.nan)
        rlc = baselines.rlc_encode(anh.pixels)
        dong("RLC", len(rlc), bool(np.array_equal(baselines.rlc_decode(rlc, anh.pixels.shape), anh.pixels)), math.inf)
        ma_lzw = baselines.lzw_encode(anh.pixels.tobytes())
        dong("LZW", math.ceil(len(ma_lzw) * baselines.LZW_BIT / 8),
             baselines.lzw_decode(ma_lzw) == anh.pixels.tobytes(), math.inf, f"mã cố định {baselines.LZW_BIT} bit")
        z = zlib.compress(anh.pixels.tobytes(), 9)
        dong("zlib-9", len(z), zlib.decompress(z) == anh.pixels.tobytes(), math.inf)
        dong("PNG optimize", baselines.png_size(anh), True, math.inf, "Pillow optimize=True")
        for q in cfg["tn6"]["jpeg_q"]:
            kt, ps = baselines.jpeg_size_psnr(anh, q)
            dong(f"JPEG Q{q}", kt, False, ps, "mất thông tin" + ("; bỏ kênh alpha" if anh.mode == "RGBA" else ""))
        print(f"    {_ten(p):24} " + "  ".join(f"{h['phuong_phap']}={h['r']:.2f}" for h in hang[-(7 + len(cfg['tn6']['jpeg_q'])):]))
    _ghi(ra / "tn6.csv", hang)
    return [dict(h, tn="TN6") for h in hang]


# ---------------------------------------------------------------------------- môi trường
def ghi_env(cfg: dict, duong_dan: Path, cac_tn: list[int]) -> None:
    def phien_ban(goi):
        try:
            return metadata.version(goi)
        except metadata.PackageNotFoundError:
            return "không cài"

    dong = [f"Thời điểm chạy: {dt.datetime.now().isoformat(timespec='seconds')}",
            f"Thực nghiệm: {', '.join(f'TN{i}' for i in cac_tn)}",
            f"Python: {sys.version.split()[0]} ({platform.python_implementation()})",
            f"Hệ điều hành: {platform.platform()}",
            f"CPU: {platform.processor() or platform.machine()}",
            *(f"{g}: {phien_ban(g)}" for g in ("numpy", "pillow", "matplotlib", "bitarray")),
            f"seed: {cfg['seed']}; số lần lặp đo thời gian: {cfg['lap_thoi_gian']}",
            "Ảnh dùng (đường dẫn, kích thước tệp, CRC32 tệp):"]
    cac_anh = set(_mo_rong(cfg["tn2"]["anh"]) + _mo_rong(cfg["tn3"]["anh"]) + _mo_rong(cfg["tn4"].get("them", []))
                  + _mo_rong([cfg["tn1"]["anh"], cfg["tn5"]["anh_du_phong"]]))
    for p in sorted(cac_anh):
        b = p.read_bytes()
        dong.append(f"  {p.relative_to(GOC).as_posix()}  {len(b)} byte  CRC32={zlib.crc32(b) & 0xFFFFFFFF:08X}")
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    duong_dan.write_text("\n".join(dong) + "\n", encoding="utf-8")
    print(f"  → {duong_dan.relative_to(GOC)}")


CAC_TN = {1: tn1, 2: tn2, 3: tn3, 4: tn4, 5: tn5, 6: tn6}


def main(argv: list[str] | None = None) -> int:
    dung_utf8()
    p = argparse.ArgumentParser(description="Chạy TN1–TN6 và ghi CSV.")
    p.add_argument("--config", default=str(GOC / "experiments" / "config.json"))
    p.add_argument("--out", default=str(GOC / "results" / "tables" / "ket_qua.csv"))
    p.add_argument("--tn", default="1,2,3,4,5,6", help="danh sách thực nghiệm, ví dụ 1,3")
    a = p.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    ra = Path(a.out).resolve()
    cac_tn = [int(x) for x in a.tn.split(",") if x.strip()]
    tat_ca = []
    for i in cac_tn:
        print(f"TN{i}: {CAC_TN[i].__doc__.strip()}")
        tat_ca += CAC_TN[i](cfg, ra.parent)
    _ghi(ra, tat_ca)
    ghi_env(cfg, GOC / "results" / "env.txt", cac_tn)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
