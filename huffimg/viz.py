"""Hình minh họa cho báo cáo (PNG tĩnh, nền sáng để in): lược đồ xám, độ dài mã, cây Huffman, ảnh hiệu.

Quy ước màu (bảng màu tham chiếu đã kiểm tra mù màu; thứ tự cố định, không xoay vòng):
xanh = chuỗi 1, cam = chuỗi 2, ngọc = chuỗi 3; xám = tham chiếu/nền. Chữ luôn dùng màu chữ,
không dùng màu chuỗi. Mỗi hình trong báo cáo đều có bảng số liệu tương ứng.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MAU = {"chuoi": ["#2a78d6", "#eb6834", "#1baf7a"], "xam": "#9a9893", "xam_nhat": "#e4e3df",
       "chu": "#0b0b0b", "chu_phu": "#52514e", "nen": "#ffffff"}


def kieu_hinh() -> None:
    """Thiết lập kiểu chung: font có dấu tiếng Việt, lưới mờ, bỏ khung trên/phải."""
    plt.rcParams.update({
        "font.family": ["Times New Roman", "DejaVu Serif"], "font.size": 11,
        "axes.edgecolor": MAU["chu_phu"], "axes.labelcolor": MAU["chu"], "axes.titlesize": 12,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": MAU["xam_nhat"], "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": MAU["chu_phu"], "ytick.color": MAU["chu_phu"], "legend.frameon": False,
        "figure.facecolor": MAU["nen"], "axes.facecolor": MAU["nen"], "savefig.dpi": 200,
        "savefig.bbox": "tight", "lines.linewidth": 2,
    })


def luu(fig, duong_dan: str | Path) -> Path:
    duong_dan = Path(duong_dan)
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(duong_dan)
    plt.close(fig)
    return duong_dan


def plot_histogram(hist: np.ndarray, duong_dan, tieu_de: str = "") -> Path:
    """Lược đồ xám h(k) = n_k (k = 0..255)."""
    kieu_hinh()
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.bar(np.arange(256), hist, width=1.0, color=MAU["chuoi"][0], linewidth=0)
    ax.set_xlim(-1, 256)
    ax.set_xlabel("Mức xám k")
    ax.set_ylabel("Số điểm ảnh n_k")
    if tieu_de:
        ax.set_title(tieu_de, loc="left")
    return luu(fig, duong_dan)


def plot_code_lengths(hist: np.ndarray, do_dai: np.ndarray, duong_dan, tieu_de: str = "") -> Path:
    """Độ dài mã Huffman l(k) so với lượng tin lý tưởng −log2 p(k) trên các mức được dùng."""
    kieu_hinh()
    hist = np.asarray(hist, dtype=np.float64)
    k = np.flatnonzero(hist)
    ly_tuong = -np.log2(hist[k] / hist.sum())
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.step(k, np.asarray(do_dai)[k], where="mid", color=MAU["chuoi"][0], label="l(k) – độ dài mã Huffman")
    ax.plot(k, ly_tuong, color=MAU["chuoi"][1], linewidth=1.5, label="−log₂ p(k) – lượng tin")
    ax.set_xlabel("Mức xám k")
    ax.set_ylabel("bit")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.18))
    if tieu_de:
        ax.set_title(tieu_de, loc="left", pad=28)
    return luu(fig, duong_dan)


def draw_tree(ma: dict[str, str], xac_suat: dict[str, float], duong_dan, tieu_de: str = "") -> Path:
    """Vẽ cây Huffman từ bảng mã {kí hiệu: từ mã} (cây tiền tố; tối đa 32 lá). Gốc giả G ở trên."""
    if len(ma) > 32:
        raise ValueError("draw_tree chỉ vẽ cây tối đa 32 lá")
    kieu_hinh()
    nut: dict[str, float] = {}  # tiền tố → xác suất
    for kh, m in ma.items():
        for i in range(len(m) + 1):
            nut[m[:i]] = nut.get(m[:i], 0.0) + xac_suat[kh]
    la = sorted(ma.items(), key=lambda x: x[1])
    x_la = {m: i for i, (_, m) in enumerate(la)}
    x: dict[str, float] = {}

    def vi_tri(t: str) -> float:  # nút trong: trung điểm các con
        if t not in x:
            con = [vi_tri(t + b) for b in "01" if t + b in nut]
            x[t] = x_la[t] if t in x_la else sum(con) / len(con)
        return x[t]

    vi_tri("")
    sau = max(len(m) for m in ma.values())
    fig, ax = plt.subplots(figsize=(max(4.5, 0.9 * len(la)), 0.85 * sau + 1.4))
    ax.axis("off")
    ten_la = {m: kh for kh, m in ma.items()}
    for t in nut:
        for b in "01":
            if t + b in nut:
                ax.plot([x[t], x[t + b]], [-len(t), -len(t) - 1], color=MAU["xam"], linewidth=1.2, zorder=1)
                ax.text((x[t] + x[t + b]) / 2 + (-0.12 if b == "0" else 0.12), -len(t) - 0.45, b,
                        ha="center", va="center", color=MAU["chu"], fontsize=10, fontweight="bold")
    for t, p in nut.items():
        la_cuoi = t in ten_la
        nhan = f"{ten_la[t]}\n{p:.3f}" if la_cuoi else (f"G\n{p:.2f}" if t == "" else f"{p:.3f}")
        ax.text(x[t], -len(t), nhan, ha="center", va="center", fontsize=9, color=MAU["chu"], zorder=2,
                bbox=dict(boxstyle="round,pad=0.35", linewidth=1.2,
                          facecolor="#cde2fb" if la_cuoi else MAU["nen"],
                          edgecolor=MAU["chuoi"][0] if la_cuoi else MAU["xam"]))
        if la_cuoi:
            ax.text(x[t], -len(t) - 0.55, t, ha="center", va="top", fontsize=9, color=MAU["chu_phu"],
                    family="Courier New")
    ax.set_xlim(-0.7, len(la) - 0.3)
    ax.set_ylim(-sau - 1.0, 0.6)
    if tieu_de:
        ax.set_title(tieu_de, loc="left")
    return luu(fig, duong_dan)


def anh_hien_thi_hieu(e: np.ndarray) -> np.ndarray:
    """Ảnh hiệu mod 256 → ảnh xem được: e + 128 (mod 256), hiệu 0 thành xám trung tính."""
    return (np.asarray(e, dtype=np.uint8) + np.uint8(128)).astype(np.uint8)


def diff_image(goc: np.ndarray, hieu: np.ndarray, duong_dan, ten_hieu: str = "Ảnh hiệu trái",
               tieu_de: str = "") -> Path:
    """Ảnh gốc, ảnh hiệu (đã dời +128) và lược đồ của từng ảnh (hai ô nhỏ cùng trục)."""
    from .metrics import entropy, histogram

    kieu_hinh()
    ti_le = goc.shape[0] / goc.shape[1]  # cao/rộng để hàng ảnh không thừa khoảng trắng
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 3.5 * ti_le + 2.3), layout="constrained",
                           gridspec_kw={"height_ratios": [3.5 * ti_le, 1.7]})
    for cot, (anh, ten) in enumerate(((goc, "Ảnh gốc"), (anh_hien_thi_hieu(hieu), ten_hieu))):
        a = ax[0, cot]
        a.imshow(anh, cmap="gray" if anh.ndim == 2 else None, vmin=0, vmax=255, interpolation="nearest")
        a.set_axis_off()
        h = histogram(goc if cot == 0 else hieu)
        a.set_title(f"{ten} (H = {entropy(h):.2f} bit)", fontsize=11)
        b = ax[1, cot]
        truc_x = np.arange(256) if cot == 0 else np.arange(-128, 128)
        gia_tri = h if cot == 0 else np.roll(h, 128)  # hiệu: hiển thị theo giá trị có dấu −128..127
        b.bar(truc_x, gia_tri, width=1.0, color=MAU["chuoi"][0], linewidth=0)
        b.set_xlabel("Mức xám k" if cot == 0 else "Giá trị hiệu (có dấu)")
    ax[1, 0].set_ylabel("n_k" + (" (gộp các kênh)" if goc.ndim == 3 else ""))
    if tieu_de:
        fig.suptitle(tieu_de, x=0.02, ha="left")
    return luu(fig, duong_dan)
