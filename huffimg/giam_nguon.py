"""Thuật toán Huffman theo giáo trình XLA.pdf (slide 24–25): bảng giảm nguồn + cây gốc giả G.

Port từ huffman.py (Bài thực hành Buổi 3), giữ tên hàm tiếng Việt, nhưng:
  * chạy trên TẦN SỐ NGUYÊN n_k (không cộng xác suất số thực → không sai số làm tròn);
  * phá hòa xác định: sắp xếp ổn định, phần tử mới ghép đứng DƯỚI phần tử cũ cùng giá trị;
  * KHÔNG dùng heapq (heapq phá hòa khác → độ dài mã lệch đáp án mẫu dù vẫn tối ưu).

Bước 1 (bảng giảm nguồn): sắp xếp giảm dần, ghép hai phần tử nhỏ nhất ở cuối bảng,
lặp đến khi bảng còn hai phần tử.
Bước 2 (dựng cây): gốc giả G có hai con là hai phần tử còn lại; mỗi nút ghép tách về hai
thành phần: nhánh trái = phần tử xác suất lớn hơn (đứng trên trong bảng) mang bit 0,
nhánh phải mang bit 1.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Iterable, Mapping

import numpy as np


@dataclass(eq=False)
class Nut:
    """Một phần tử của bảng giảm nguồn, đồng thời là một nút của cây Huffman."""

    tan_so: int
    ten: str
    ky_hieu: object = None          # chỉ lá mới mang kí hiệu
    trai: "Nut | None" = None       # nhánh bit 0 (xác suất lớn hơn)
    phai: "Nut | None" = None       # nhánh bit 1

    @property
    def la_la(self) -> bool:
        return self.trai is None and self.phai is None


@dataclass
class KetQuaGiamNguon:
    """Kết quả của bước giảm nguồn: gốc G, các cột của bảng và tổng tần số n."""

    goc: Nut | None
    cac_cot: list[list[Nut]] = field(default_factory=list)  # cột "Ban đầu", GN1, GN2, ...
    cac_nut_ghep: list[Nut] = field(default_factory=list)   # N1, N2, ... theo thứ tự ghép
    tong: int = 0
    thu_tu_nhap: list[object] = field(default_factory=list)  # thứ tự kí hiệu như đầu vào


# ---------------------------------------------------------------------------
# Thuật toán chính
# ---------------------------------------------------------------------------
def _chuan_hoa_dau_vao(tan_so: Mapping | Iterable) -> list[tuple[object, int]]:
    cap = list(tan_so.items()) if isinstance(tan_so, Mapping) else list(tan_so)
    ket_qua = []
    for ky_hieu, n_k in cap:
        n_k = int(n_k)
        if n_k < 0:
            raise ValueError(f"Tần số âm cho kí hiệu {ky_hieu!r}: {n_k}")
        if n_k > 0:  # kí hiệu không xuất hiện thì không cần mã
            ket_qua.append((ky_hieu, n_k))
    return ket_qua


def giam_nguon(tan_so: Mapping | Iterable) -> KetQuaGiamNguon:
    """Lập bảng giảm nguồn và dựng cây Huffman từ tần số nguyên n_k.

    tan_so: dict {kí hiệu: n_k} hoặc dãy cặp (kí hiệu, n_k). Thứ tự đầu vào quyết định
    thứ tự giữa các kí hiệu bằng tần số (sắp xếp ổn định). Kí hiệu có n_k = 0 bị bỏ qua.

    Ca đặc biệt: 0 kí hiệu → goc = None; 1 kí hiệu → G chỉ có nhánh trái (độ dài mã ép = 1).
    """
    cap = _chuan_hoa_dau_vao(tan_so)
    la = [Nut(n_k, str(k), ky_hieu=k) for k, n_k in cap]
    bang = sorted(la, key=lambda nut: -nut.tan_so)  # sorted() của Python là ổn định
    kq = KetQuaGiamNguon(goc=None, cac_cot=[list(bang)], tong=sum(n for _, n in cap),
                         thu_tu_nhap=[k for k, _ in cap])

    buoc = 0
    while len(bang) > 2:
        buoc += 1
        lon, nho = bang[-2], bang[-1]               # hai phần tử nhỏ nhất ở cuối bảng
        moi = Nut(lon.tan_so + nho.tan_so, f"N{buoc}", trai=lon, phai=nho)
        bang = bang[:-2]
        # Chèn sau mọi phần tử >= moi: phần tử mới đứng dưới phần tử cũ cùng giá trị.
        vi_tri = next((i for i, x in enumerate(bang) if x.tan_so < moi.tan_so), len(bang))
        bang.insert(vi_tri, moi)
        kq.cac_cot.append(list(bang))
        kq.cac_nut_ghep.append(moi)

    if len(bang) == 1:
        kq.goc = Nut(bang[0].tan_so, "G", trai=bang[0])
    elif len(bang) == 2:
        kq.goc = Nut(bang[0].tan_so + bang[1].tan_so, "G", trai=bang[0], phai=bang[1])
    return kq


def _duyet_la(goc: Nut | None):
    """Sinh (lá, từ mã dạng chuỗi) theo thứ tự trái trước (bit 0 trước bit 1)."""
    if goc is None:
        return
    ngan_xep = [(goc, "")]
    while ngan_xep:
        nut, ma = ngan_xep.pop()
        if nut.la_la and nut is not goc:
            yield nut, ma
            continue
        if nut.phai is not None:
            ngan_xep.append((nut.phai, ma + "1"))
        if nut.trai is not None:
            ngan_xep.append((nut.trai, ma + "0"))


def gan_ma(goc: Nut | None) -> dict[object, str]:
    """Gán từ mã từ gốc G: trái = 0, phải = 1. Trả về {kí hiệu: từ mã dạng chuỗi '0'/'1'}.

    Chuỗi '0'/'1' chỉ dùng để HIỂN THỊ (bảng mã, báo cáo); tệp .huf dùng mã chuẩn tắc.
    """
    return {la.ky_hieu: ma for la, ma in _duyet_la(goc)}


def do_dai_ma(goc: Nut | None) -> dict[object, int]:
    """Độ dài từ mã l(k) của từng kí hiệu (= độ sâu của lá trong cây)."""
    return {la.ky_hieu: len(ma) for la, ma in _duyet_la(goc)}


def do_dai_tu_histogram(hist: np.ndarray) -> np.ndarray:
    """Từ lược đồ xám h(k) = n_k (k = 0..255) trả về mảng độ dài mã uint8[256] (0 = không dùng).

    Kí hiệu được đưa vào theo thứ tự k tăng dần, nên khi bằng tần số thì k nhỏ đứng trên.
    """
    hist = np.asarray(hist)
    do_dai = np.zeros(256, dtype=np.uint8)
    l = do_dai_ma(giam_nguon((int(k), int(hist[k])) for k in np.flatnonzero(hist)).goc)
    for k, l_k in l.items():
        do_dai[k] = l_k
    return do_dai


# ---------------------------------------------------------------------------
# Bảng xác suất mẫu cho lệnh demo
# ---------------------------------------------------------------------------
# Xác suất ghi dạng chuỗi để đổi chính xác sang tần số nguyên n_k = p(k)·M·N (Fraction).
BANG_MAU: dict[str, dict | None] = {
    "b": {
        "tieu_de": "Bài thực hành Buổi 3 – ảnh 8 cấp xám 100×100",
        "M": 100, "N": 100, "bit_nen": 3,
        "xac_suat": [("b5", ".45"), ("b6", ".25"), ("b4", ".14"),
                     ("b1", ".06"), ("b2", ".055"), ("b3", ".045")],
    },
    "slide": {
        # Giả định M×N = 10×10 để n_k nguyên (40, 30, 10, 10, 6, 4); r, d không phụ thuộc M×N.
        "tieu_de": "Ví dụ trên slide giáo trình (6 kí hiệu, nền 3 bit)",
        "M": 10, "N": 10, "bit_nen": 3,
        "xac_suat": [("a2", ".4"), ("a6", ".3"), ("a1", ".1"),
                     ("a4", ".1"), ("a3", ".06"), ("a5", ".04")],
    },
    # Bảng a = ví dụ "--vidu" của huffman.py. CHƯA CÓ huffman.py nên chưa điền.
    # Đáp án cần khớp: L_tb = 2.19; r ≈ 1.37; d = 27.00% (nền 3 bit).
    # Điền theo mẫu: {"tieu_de": ..., "M": ..., "N": ..., "bit_nen": 3, "xac_suat": [(tên, "p"), ...]}
    "a": None,
}


def tan_so_tu_bang(bang: dict) -> list[tuple[str, int]]:
    """Đổi bảng xác suất (chuỗi) sang tần số nguyên n_k = p(k)·M·N; báo lỗi nếu không nguyên."""
    so_diem = bang["M"] * bang["N"]
    ket_qua = []
    for ten, p in bang["xac_suat"]:
        n_k = Fraction(p) * so_diem
        if n_k.denominator != 1:
            raise ValueError(f"p({ten}) = {p} nhân M×N = {so_diem} không ra số nguyên")
        ket_qua.append((ten, int(n_k)))
    if sum(n for _, n in ket_qua) != so_diem:
        raise ValueError(f"Tổng xác suất khác 1 (Σ n_k = {sum(n for _, n in ket_qua)} ≠ {so_diem})")
    return ket_qua


# ---------------------------------------------------------------------------
# In từng bước (trình tự giống huffman.py) – trả về chuỗi để chép vào báo cáo
# ---------------------------------------------------------------------------
def _so(x: float, chu_so: int = 4) -> str:
    """Định dạng số thực: tối đa `chu_so` chữ số thập phân, bỏ số 0 thừa (2.1100 → 2.11)."""
    s = f"{x:.{chu_so}f}".rstrip("0").rstrip(".")
    return s if s not in ("-0", "") else "0"


def _xuat(dong: list[str], in_ra: bool) -> str:
    """Ghép các dòng; in ra stdout nếu in_ra (luôn trả về chuỗi để chép vào báo cáo / test)."""
    van_ban = "\n".join(dong)
    if in_ra:
        print(van_ban)
    return van_ban


def in_bang_giam_nguon(kq: KetQuaGiamNguon, chu_so: int = 3, in_ra: bool = True) -> str:
    """In BƯỚC 1: bảng giảm nguồn (cột Ban đầu, GN1, GN2, ...) và danh sách các lần ghép."""
    n = kq.tong
    tieu_de = ["Ban đầu"] + [f"GN{i}" for i in range(1, len(kq.cac_cot))]
    rong = max(chu_so + 4, 8)
    rong_ten = max([len("Kí hiệu")] + [len(x.ten) for x in kq.cac_cot[0]]) if kq.cac_cot[0] else 7
    dong = ["BƯỚC 1: BẢNG GIẢM NGUỒN (sắp xếp giảm dần, ghép hai phần tử nhỏ nhất ở cuối bảng)",
            (f"{'Kí hiệu':<{rong_ten}} | " + " | ".join(f"{t:^{rong}}" for t in tieu_de)).rstrip()]
    dong.append("-" * len(dong[-1]))
    for hang in range(len(kq.cac_cot[0])):
        o = []
        for j, cot in enumerate(kq.cac_cot):
            if hang < len(cot):
                nut = cot[hang]
                dau = "*" if j > 0 and nut is kq.cac_nut_ghep[j - 1] else " "
                o.append(f"{nut.tan_so / n:>{rong - 1}.{chu_so}f}{dau}")
            else:
                o.append(" " * rong)
        dong.append(f"{kq.cac_cot[0][hang].ten:<{rong_ten}} | " + " | ".join(o).rstrip())
    if kq.cac_nut_ghep:
        dong.append("(*) phần tử mới ghép ở bước đó; khi bằng nhau, phần tử mới đứng dưới phần tử cũ.")
        for i, nut in enumerate(kq.cac_nut_ghep, start=1):
            dong.append(f"  GN{i}: {nut.trai.ten} ({nut.trai.tan_so / n:.{chu_so}f}) + "
                        f"{nut.phai.ten} ({nut.phai.tan_so / n:.{chu_so}f}) = {nut.ten} "
                        f"({nut.tan_so / n:.{chu_so}f})")
    else:
        dong.append("(Bảng có ≤ 2 phần tử: không cần bước ghép.)")
    return _xuat(dong, in_ra)




def ve_cay(goc: Nut | None, tong: int, chu_so: int = 3, in_ra: bool = True) -> str:
    """In BƯỚC 2: cây Huffman dạng văn bản từ gốc giả G (nhánh 0 = trái, nhánh 1 = phải)."""
    dong = ["BƯỚC 2: CÂY HUFFMAN (gốc giả G; nhánh trái = xác suất lớn hơn, bit 0; nhánh phải bit 1)"]
    if goc is None:
        dong.append("(Không có kí hiệu nào.)")
        return _xuat(dong, in_ra)
    dong.append(f"G ({goc.tan_so / tong:.{chu_so}f})")

    def duyet(nut: Nut, tien_to: str, ma: str) -> None:
        con = [(b, c) for b, c in (("0", nut.trai), ("1", nut.phai)) if c is not None]
        for i, (bit, c) in enumerate(con):
            cuoi = i == len(con) - 1
            mo_ta = f"{bit}: {c.ten} ({c.tan_so / tong:.{chu_so}f})"
            dong.append(tien_to + ("└── " if cuoi else "├── ") + mo_ta + (f"  → {ma + bit}" if c.la_la else ""))
            if not c.la_la:
                duyet(c, tien_to + ("    " if cuoi else "│   "), ma + bit)

    duyet(goc, "", "")
    return _xuat(dong, in_ra)


def in_bang_ma(kq: KetQuaGiamNguon, chu_so: int = 3, in_ra: bool = True) -> str:
    """In bảng mã: Kí hiệu / Xác suất / Từ mã / Số bit (xác suất giảm dần như bảng giảm nguồn)."""
    ma = gan_ma(kq.goc)
    la = kq.cac_cot[0]
    rong_ma = max([len("Từ mã")] + [len(m) for m in ma.values()])
    rong_ten = max([len("Kí hiệu")] + [len(x.ten) for x in la])
    dong = ["BẢNG MÃ", f"{'Kí hiệu':<{rong_ten}} | {'Xác suất':>8} | {'Từ mã':<{rong_ma}} | Số bit"]
    dong.append("-" * len(dong[-1]))
    for x in la:
        m = ma[x.ky_hieu]
        dong.append(f"{x.ten:<{rong_ten}} | {x.tan_so / kq.tong:>8.{chu_so}f} | {m:<{rong_ma}} | {len(m):>6}")
    return _xuat(dong, in_ra)


def tinh_ket_qua(kq: KetQuaGiamNguon, M: int, N: int, bit_nen: int, kenh: int = 1) -> dict:
    """Tính L_tb, n2, n1, r, d theo công thức giáo trình (đơn vị bit, không tính header).

    n2 = M·N·C·bit_nen; n1 = Σ n_k·l(k) = M·N·C·L_tb (số nguyên, chính xác).
    Trả về Fraction để không sai số; khi in mới đổi sang số thực.
    """
    l = do_dai_ma(kq.goc)
    n1 = sum(x.tan_so * l[x.ky_hieu] for x in kq.cac_cot[0])
    n2 = M * N * kenh * bit_nen
    l_tb = Fraction(n1, kq.tong) if kq.tong else Fraction(0)
    r = Fraction(n2, n1) if n1 else None
    return {"L_tb": l_tb, "n2": n2, "n1": n1, "r": r, "d": (1 - 1 / r) if r else None}


def in_ket_qua(kq: KetQuaGiamNguon, M: int, N: int, bit_nen: int, kenh: int = 1,
               chu_so: int = 3, in_ra: bool = True) -> str:
    """In KẾT QUẢ: L_tb, n2, n1, r, d (kèm phép tính để chép thẳng vào báo cáo)."""
    t = tinh_ket_qua(kq, M, N, bit_nen, kenh)
    l = do_dai_ma(kq.goc)
    la = kq.cac_cot[0]
    C = f"×{kenh}" if kenh > 1 else ""
    l_tb = _so(float(t["L_tb"]))
    khai_trien = (" + ".join(f"{l[x.ky_hieu]}×{x.tan_so / kq.tong:.{chu_so}f}" for x in la)
                  if len(la) <= 16 else f"(tổng trên {len(la)} kí hiệu)")
    dong = ["KẾT QUẢ",
            f"  L_tb = Σ l(k)·p(k) = {khai_trien}",
            f"       = {l_tb} bit/điểm ảnh",
            f"  n2 = M×N{C}×{bit_nen} = {M}×{N}{C}×{bit_nen} = {t['n2']} bit   "
            f"(ảnh gốc, nền {bit_nen} bit/điểm ảnh)",
            f"  n1 = M×N{C}×L_tb = {M}×{N}{C}×{l_tb} = {t['n1']} bit"]
    if t["r"] is None:
        dong.append("  r, d: không xác định (n1 = 0, ảnh rỗng)")
    else:
        dong += [f"  r  = n2/n1 = {t['n2']}/{t['n1']} = {_so(float(t['r']))}",
                 f"  d  = 1 − 1/r = 1 − {t['n1']}/{t['n2']} = {_so(float(t['d']))} "
                 f"({float(t['d']) * 100:.2f}%)"]
    return _xuat(dong, in_ra)


def bao_cao_demo(tan_so: Iterable[tuple[object, int]], M: int, N: int, bit_nen: int,
                 tieu_de: str = "", kenh: int = 1, chu_so: int = 3,
                 in_ra: bool = True, in_chi_tiet: bool = True) -> str:
    """Chạy toàn bộ trình tự của huffman.py và in:

    Tổng xác suất → BƯỚC 1 bảng giảm nguồn → BƯỚC 2 cây → Bảng mã → KẾT QUẢ.
    in_chi_tiet=False bỏ bảng giảm nguồn và cây (dùng khi quá nhiều kí hiệu).
    """
    kq = giam_nguon(tan_so)
    so_mau = M * N * kenh
    ke = "=" * 78
    phan = [ke, " MÃ HÓA HUFFMAN" + (f" – {tieu_de}" if tieu_de else ""), ke,
            f"Tổng xác suất = Σ n_k/(M×N{'×C' if kenh > 1 else ''}) = "
            f"{kq.tong / so_mau if so_mau else 0:.{chu_so}f}   "
            f"(Σ n_k = {kq.tong}; số kí hiệu dùng = {len(kq.cac_cot[0])})", ""]
    if in_chi_tiet:
        phan += [in_bang_giam_nguon(kq, chu_so, in_ra=False), "", ve_cay(kq.goc, kq.tong, chu_so, in_ra=False), ""]
    else:
        phan += [f"(Có {len(kq.cac_cot[0])} kí hiệu > 16: bỏ qua bảng giảm nguồn và cây; xem lệnh stats.)", ""]
    phan += [in_bang_ma(kq, chu_so, in_ra=False), "", in_ket_qua(kq, M, N, bit_nen, kenh, chu_so, in_ra=False)]
    return _xuat(phan, in_ra)
