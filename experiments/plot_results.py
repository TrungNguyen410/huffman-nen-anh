"""Vẽ hình và sinh bảng Markdown cho báo cáo CHỈ từ kết quả trong results/ (không đo lại).

  python experiments/plot_results.py [--bang results/tables] [--hinh results/figures]

Đầu vào: tn1_*.csv, tn2.csv, tn2_luoc_do.csv, tn3.csv, tn4.csv (+ ảnh hiệu đã lưu), tn5.csv, tn6.csv.
Đầu ra:  results/figures/hinh_*.png và results/tables/bang_*.md (r 2 chữ số thập phân, d theo %).
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC))

import numpy as np  # noqa: E402

from huffimg.cli import dung_utf8  # noqa: E402
from huffimg.image_io import load_image  # noqa: E402
from huffimg.viz import MAU, diff_image, draw_tree, kieu_hinh, luu, plot_code_lengths, plot_histogram  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (viz đã chọn backend Agg)

GHI_CHU_N2 = ("n2 = số byte điểm ảnh thô M×N×C (8 bit/mẫu), không phải kích thước tệp PNG/JPG gốc; "
              "n1 = kích thước tệp .huf (gồm header, bảng mã, payload); "
              "r_lt = M·N·C·8 / Σ n_k·l(k) (không header); d = 1 − 1/r_tt.")
TEN_PP = {"none": "không dự đoán", "left": "hiệu trái", "up": "hiệu trên"}
TEN_PHUONG_PHAP = {"Huffman+hieu_trai": "Huffman + hiệu trái", "Huffman+hieu_tren": "Huffman + hiệu trên"}


# ---------------------------------------------------------------------------- đọc CSV
def doc(thu_muc: Path, ten: str) -> list[dict]:
    p = thu_muc / ten
    if not p.exists():
        print(f"  ! Thiếu {p.relative_to(GOC)}: chạy run_benchmark.py trước")
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def so(x: str) -> float:
    return float(x) if x not in ("", None) else float("nan")


def _r(x) -> str:
    return f"{so(x):.2f}" if x != "" else ""


def _pt(x) -> str:
    return f"{so(x):.2f}%" if x != "" else ""


def _bang_md(duong_dan: Path, tieu_de: str, cot: list[str], hang: list[list], ghi_chu: str = "") -> None:
    dong = [f"**{tieu_de}**", "", "| " + " | ".join(cot) + " |", "|" + "|".join("---" for _ in cot) + "|"]
    dong += ["| " + " | ".join(str(o) for o in h) + " |" for h in hang]
    if ghi_chu:
        dong += ["", f"*Ghi chú:* {ghi_chu}"]
    duong_dan.write_text("\n".join(dong) + "\n", encoding="utf-8")
    print(f"  → {duong_dan.relative_to(GOC)}")


# ---------------------------------------------------------------------------- bảng
def cac_bang(b: Path) -> None:
    t1 = doc(b, "tn1_tong_hop.csv")
    if t1:
        _bang_md(b / "bang_4_2_tn1.md", "Bảng 4.2. So sánh tính tay và chương trình (TN1)",
                 ["Nguồn", "L_tb tay", "L_tb CT", "n2 tay (bit)", "n2 CT (bit)", "n1 tay (bit)", "n1 CT (bit)",
                  "r tay", "r CT", "d tay", "d CT", "r_tt (tệp .huf)"],
                 [[h["nguon"], h["L_tb_tay"], f"{so(h['L_tb_ct']):.4g}", h["n2_tay_bit"], h["n2_ct_bit"],
                   h["n1_tay_bit"], h["n1_ct_bit"], h["r_tay"], f"{so(h['r_ct']):.4f}",
                   f"{h['d_tay_pct']}%" if h["d_tay_pct"] else "", _pt(h["d_ct_pct"]), _r(h.get("r_tt", ""))]
                  for h in t1],
                 "nền 3 bit/điểm ảnh (ảnh 8 cấp xám); n1 tay/CT theo slide = M×N×L_tb (bit, không header). "
                 "r_tt = (M×N×3/8 byte) / kích thước tệp .huf thật.")
    t2 = doc(b, "tn2.csv")
    if t2:
        _bang_md(b / "bang_4_3_tn2.md", "Bảng 4.3. Kết quả nén Huffman thuần trên bộ ảnh (TN2)",
                 ["Ảnh", "Bảng mã", "M×N×C", "H", "L_tb", "η (%)", "n2 (byte)", "n1 (byte)", "r_lt", "r_tt",
                  "d (%)", "bpp", "t_nén (s)", "t_giải nén (s)", "Khôi phục đúng"],
                 [[h["anh"], h["tables"], f"{h['M']}×{h['N']}×{h['C']}", f"{so(h['H']):.4f}", f"{so(h['L_tb']):.4f}",
                   f"{so(h['eta_pct']):.2f}", f"{so(h['n2_byte']):.0f}", h["n1_byte"], _r(h["r_lt"]), _r(h["r_tt"]),
                   f"{so(h['d_pct']):.2f}", f"{so(h['bpp']):.3f}", f"{so(h['t_nen_s']):.3f}",
                   f"{so(h['t_giai_nen_s']):.3f}", "Có" if h["khoi_phuc_dung"] == "True" else "KHÔNG"] for h in t2],
                 GHI_CHU_N2 + " Thời gian: trung bình 5 lần.")
    t3 = doc(b, "tn3.csv")
    if t3:
        _bang_md(b / "bang_4_4_tn3.md", "Bảng 4.4. Giới hạn của Huffman ở các ca biên (TN3)",
                 ["Ảnh", "Số mức", "H", "L_tb", "η (%)", "L_tb − H", "n1 (byte)", "r_lt", "r_tt", "d (%)",
                  "RLC (byte)", "r_RLC", "Khôi phục đúng"],
                 [[h["anh"], h["so_muc_dung"], f"{so(h['H']):.4f}", f"{so(h['L_tb']):.4f}",
                   f"{so(h['eta_pct']):.2f}" if h["eta_pct"] else "—", f"{so(h['L_tb']) - so(h['H']):.4f}",
                   h["n1_byte"], _r(h["r_lt"]), _r(h["r_tt"]), f"{so(h['d_pct']):.2f}", h["rlc_byte"],
                   _r(h["r_rlc"]), "Có" if h["khoi_phuc_dung"] == "True" else "KHÔNG"] for h in t3],
                 GHI_CHU_N2 + " RLC: cặp (số lần lặp, giá trị), mỗi cặp 2 byte.")
    t4 = doc(b, "tn4.csv")
    if t4:
        nhom = defaultdict(dict)
        for h in t4:
            nhom[h["anh"]][h["predictor"]] = h
        _bang_md(b / "bang_4_5_tn4.md", "Bảng 4.5. Ảnh hưởng của bộ dự đoán (TN4)",
                 ["Ảnh", "H (không)", "H (trái)", "H (trên)", "r_tt (không)", "r_tt (trái)", "r_tt (trên)"],
                 [[a] + [f"{so(g[p]['H']):.4f}" for p in ("none", "left", "up")] +
                  [_r(g[p]["r_tt"]) for p in ("none", "left", "up")] for a, g in nhom.items()],
                 GHI_CHU_N2 + " H tính trên ảnh hiệu (mod 256) khi có dự đoán.")
    t5 = doc(b, "tn5.csv")
    if t5:
        _bang_md(b / "bang_tn5.md", "Bảng phụ TN5. Chi phí header và bảng mã theo kích thước ảnh",
                 ["Kích thước", "n2 (byte)", "header", "bảng mã", "dữ liệu", "n1 (byte)", "r_lt", "r_tt", "phụ phí (%)"],
                 [[f"{h['kich_thuoc']}²", f"{so(h['n2_byte']):.0f}", h["header_byte"], h["bang_ma_byte"],
                   h["du_lieu_byte"], h["n1_byte"], _r(h["r_lt"]), _r(h["r_tt"]), f"{so(h['phu_phi_pct']):.2f}"]
                  for h in t5], f"ảnh nguồn: {t5[0]['anh_nguon']}. Phụ phí = (header + bảng mã + 5 byte khung) / n1.")
    t6 = doc(b, "tn6.csv")
    if t6:
        _bang_md(b / "bang_4_6_tn6.md", "Bảng 4.6. So sánh Huffman với các phương pháp khác (TN6)",
                 ["Ảnh", "Phương pháp", "Kích thước (byte)", "r", "d (%)", "bpp", "Không mất thông tin", "PSNR (dB)"],
                 [[h["anh"], h["phuong_phap"], h["kich_thuoc_byte"], _r(h["r"]), f"{so(h['d_pct']):.2f}",
                   f"{so(h['bpp']):.3f}", "Có" if h["khong_mat_thong_tin"] == "True" else "Không",
                   "∞" if h["psnr_db"] == "inf" else f"{so(h['psnr_db']):.2f}"] for h in t6],
                 "r = n2 / kích thước, n2 = byte điểm ảnh thô M×N×C cho MỌI phương pháp. JPEG mất thông tin.")


# ---------------------------------------------------------------------------- hình
def _nhan_cuoi_thanh(ax, thanh, dinh_dang="{:.2f}"):
    for t in thanh:
        ax.text(t.get_width(), t.get_y() + t.get_height() / 2, " " + dinh_dang.format(t.get_width()),
                va="center", ha="left", fontsize=9, color=MAU["chu"])


def cac_hinh(b: Path, h: Path) -> None:
    kieu_hinh()
    chi_tiet = [x for x in doc(b, "tn1_chi_tiet.csv") if x["nguon"] == "bang_b"]
    if chi_tiet:
        draw_tree({x["ky_hieu"]: x["tu_ma_ct"] for x in chi_tiet}, {x["ky_hieu"]: so(x["p_k"]) for x in chi_tiet},
                  h / "hinh_2_2_cay_bang_b.png")
        print(f"  → {(h / 'hinh_2_2_cay_bang_b.png').relative_to(GOC)}")

    luoc_do = defaultdict(lambda: (np.zeros(256), np.zeros(256)))
    for x in doc(b, "tn2_luoc_do.csv"):
        n, l = luoc_do[x["anh"]]
        n[int(x["k"])], l[int(x["k"])] = int(x["n_k"]), int(x["l_k"])
    if luoc_do:
        anh0 = next(iter(luoc_do))
        plot_histogram(luoc_do[anh0][0], h / "hinh_1_1_luoc_do.png")
        plot_code_lengths(*luoc_do[anh0], h / "hinh_4_3_do_dai_ma.png")
        print(f"  → hinh_1_1_luoc_do.png, hinh_4_3_do_dai_ma.png (ảnh {anh0})")

    t2 = [x for x in doc(b, "tn2.csv") if x["tables"] == "shared"]
    if t2:
        ten = [x["anh"] for x in t2]
        y = np.arange(len(t2))
        fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(t2) + 1.4))
        ax.grid(axis="x", color=MAU["xam_nhat"])
        ax.grid(axis="y", visible=False)
        for i, x in enumerate(t2):
            ax.plot([so(x["H"]), so(x["L_tb"])], [i, i], color=MAU["xam"], linewidth=1.5, zorder=1)
        ax.scatter([so(x["L_tb"]) for x in t2], y, s=64, color=MAU["chuoi"][0], label="L_tb (bit/kí hiệu)",
                   zorder=3, edgecolors=MAU["nen"], linewidths=2)
        ax.scatter([so(x["H"]) for x in t2], y, s=64, color=MAU["chuoi"][1], label="Entropy H",
                   zorder=3, edgecolors=MAU["nen"], linewidths=2)
        ax.set_yticks(y, ten)
        ax.set_xlabel("bit/kí hiệu")
        ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
        luu(fig, h / "hinh_4_1_H_va_Ltb.png")

        fig, ax = plt.subplots(figsize=(6.4, 0.6 * len(t2) + 1.4))
        ax.grid(axis="x", color=MAU["xam_nhat"])
        ax.grid(axis="y", visible=False)
        cao = 0.38
        t_lt = ax.barh(y - cao / 2, [so(x["r_lt"]) for x in t2], cao, color=MAU["chuoi"][0],
                       edgecolor=MAU["nen"], linewidth=1.5, label="r_lt (không header)")
        t_tt = ax.barh(y + cao / 2, [so(x["r_tt"]) for x in t2], cao, color=MAU["chuoi"][1],
                       edgecolor=MAU["nen"], linewidth=1.5, label="r_tt (tệp .huf thật)")
        _nhan_cuoi_thanh(ax, t_tt)
        ax.axvline(1, color=MAU["chu_phu"], linewidth=1, linestyle="--")
        ax.set_yticks(y, ten)
        ax.invert_yaxis()
        ax.set_xlabel("Tỉ lệ nén r = n2/n1")
        ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
        luu(fig, h / "hinh_4_2_ty_le_nen.png")
        print("  → hinh_4_1_H_va_Ltb.png, hinh_4_2_ty_le_nen.png")

    t4 = doc(b, "tn4.csv")
    if t4:
        nhom = defaultdict(dict)
        for x in t4:
            nhom[x["anh"]][x["predictor"]] = x
        ten = list(nhom)
        y = np.arange(len(ten))
        fig, cac_ax = plt.subplots(1, 2, figsize=(8.0, 0.55 * len(ten) + 1.6), sharey=True)
        cao = 0.26
        for ax, cot, nhan_x in ((cac_ax[0], "H", "Entropy H (bit/kí hiệu)"), (cac_ax[1], "r_tt", "r_tt")):
            ax.grid(axis="x", color=MAU["xam_nhat"])
            ax.grid(axis="y", visible=False)
            for j, p in enumerate(("none", "left", "up")):
                ax.barh(y + (j - 1) * cao, [so(nhom[a][p][cot]) for a in ten], cao, color=MAU["chuoi"][j],
                        edgecolor=MAU["nen"], linewidth=1.2, label=TEN_PP[p])
            ax.set_xlabel(nhan_x)
        cac_ax[0].set_yticks(y, ten)
        cac_ax[0].invert_yaxis()
        cac_ax[0].legend(loc="lower left", ncol=3, bbox_to_anchor=(0.0, 1.0))
        luu(fig, h / "hinh_4_4_du_doan.png")
        dau = next((x for x in t4 if x["predictor"] == "left" and x.get("anh_hieu")), None)
        if dau:
            goc = load_image(GOC / dau["duong_dan"]).pixels
            hieu = load_image(GOC / dau["anh_hieu"]).pixels
            diff_image(goc, hieu, h / "hinh_2_3_anh_hieu.png", "Ảnh hiệu trái (+128)")
        print("  → hinh_4_4_du_doan.png, hinh_2_3_anh_hieu.png")

    t5 = doc(b, "tn5.csv")
    if t5:
        s = [int(x["kich_thuoc"]) for x in t5]
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        ax.plot(s, [so(x["r_lt"]) for x in t5], color=MAU["chuoi"][0], marker="o", markersize=8,
                markeredgecolor=MAU["nen"], markeredgewidth=2)
        ax.plot(s, [so(x["r_tt"]) for x in t5], color=MAU["chuoi"][1], marker="o", markersize=8,
                markeredgecolor=MAU["nen"], markeredgewidth=2)
        ax.annotate("r_lt (không header)", (s[0], so(t5[0]["r_lt"])), xytext=(6, 8), textcoords="offset points",
                    color=MAU["chu"], fontsize=10)
        ax.annotate("r_tt (tệp .huf thật)", (s[0], so(t5[0]["r_tt"])), xytext=(10, -3),
                    textcoords="offset points", color=MAU["chu"], fontsize=10, va="center")
        ax.axhline(1, color=MAU["chu_phu"], linewidth=1, linestyle="--")
        ax.set_xscale("log", base=2)
        ax.set_xticks(s, [f"{v}²" for v in s])
        ax.set_xlabel("Kích thước ảnh cắt (điểm ảnh)")
        ax.set_ylabel("Tỉ lệ nén r")
        ax.legend(["r_lt (không header)", "r_tt (tệp .huf thật)"], loc="lower right")
        luu(fig, h / "hinh_4_5_phu_phi.png")
        print("  → hinh_4_5_phu_phi.png")

    t6 = doc(b, "tn6.csv")
    if t6:
        nhom = defaultdict(list)
        for x in t6:
            nhom[x["anh"]].append(x)
        so_o = len(nhom)
        cot = 2 if so_o > 1 else 1
        hang_o = (so_o + cot - 1) // cot
        fig, cac_ax = plt.subplots(hang_o, cot, figsize=(4.6 * cot, 3.2 * hang_o), squeeze=False)
        for ax, (a, ds) in zip(cac_ax.ravel(), nhom.items()):
            y = np.arange(len(ds))
            mau = [MAU["chuoi"][0] if x["phuong_phap"].startswith("Huffman") else
                   (MAU["chuoi"][1] if x["phuong_phap"].startswith("JPEG") else MAU["xam"]) for x in ds]
            thanh = ax.barh(y, [so(x["r"]) for x in ds], 0.7, color=mau, edgecolor=MAU["nen"], linewidth=1.5)
            for t, x in zip(thanh, ds):
                if x["phuong_phap"].startswith("JPEG"):
                    t.set_hatch("///")
            _nhan_cuoi_thanh(ax, thanh)
            ax.axvline(1, color=MAU["chu_phu"], linewidth=1, linestyle="--")
            ax.set_yticks(y, [TEN_PHUONG_PHAP.get(x["phuong_phap"], x["phuong_phap"]) for x in ds])
            ax.invert_yaxis()
            ax.grid(axis="x", color=MAU["xam_nhat"])
            ax.grid(axis="y", visible=False)
            ax.set_title(a, loc="left", fontsize=11)
            ax.set_xlabel("r = n2 / kích thước")
        for ax in cac_ax.ravel()[so_o:]:
            ax.set_visible(False)
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(color=MAU["chuoi"][0], label="Huffman (đồ án)"),
                            Patch(color=MAU["xam"], label="Không mất thông tin khác"),
                            Patch(facecolor=MAU["chuoi"][1], hatch="///", label="JPEG (mất thông tin)")],
                   loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0), frameon=False)
        fig.tight_layout()
        luu(fig, h / "hinh_4_6_so_sanh.png")
        print("  → hinh_4_6_so_sanh.png")


def main(argv=None) -> int:
    dung_utf8()
    p = argparse.ArgumentParser(description="Vẽ hình và sinh bảng từ CSV kết quả.")
    p.add_argument("--bang", default=str(GOC / "results" / "tables"))
    p.add_argument("--hinh", default=str(GOC / "results" / "figures"))
    a = p.parse_args(argv)
    b, h = Path(a.bang), Path(a.hinh)
    h.mkdir(parents=True, exist_ok=True)
    print("Bảng:")
    cac_bang(b)
    print("Hình:")
    cac_hinh(b, h)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
