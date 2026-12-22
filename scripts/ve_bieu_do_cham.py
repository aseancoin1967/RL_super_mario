"""Vẽ biểu đồ chấm: mốc 0,9 của từng mã phần B (số lấy từ docs/THU_NGHIEM_MANG.md).

Chạy từ thư mục repo: python scripts/ve_bieu_do_cham.py docs/hinh/bieu-do-cham-phan-B.png
Số được nhập tay từ bảng B; khi bảng đổi thì sửa danh sách HANG.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

S1, S2, S3 = "#257de0", "#f47230", "#00b894"   # slot 1, 2, 3 của bảng màu tham chiếu (đã kiểm định)
TXT, TXT2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#efefef"

# (nhãn, nhóm, mốc 0,9 seed 1, seed 2, seed 3); None = không chạy seed đó
# Số tính bằng triệu bước.
HANG = [
    ("Bản gốc (E01, E02, E05)", "gốc", 1.249, 1.409, 0.934),
    ("K3  B16 + frame_diff + bỏ entropy", "ghep", 0.430, 0.578, 0.471),
    ("B16 IMPALA + SiLU", "ghep", 0.750, 0.520, 0.586),
    ("B5  IMPALA-CNN", "sâu", 0.836, 0.692, 0.688),
    ("B11 IMPALA rộng gấp 2", "sâu", 0.696, 0.823, None),
    ("B12 IMPALA, gain khối dư 0,2", "sâu", 0.795, None),
    ("B14 SiLU", "kh", 0.766, 1.024, 0.844),
    ("B8  GELU", "kh", 0.815, 1.196, 0.840),
    ("B15 LeakyReLU", "kh", 1.503, None),
    ("B4  2 thân riêng", "khac", 0.905, 1.094, None),
    ("B3  lớp ẩn 1024", "khac", 0.954, None),
    ("B7  LayerNorm", "khac", 1.004, None),
    ("B9  gain đầu policy 1,0", "khac", 1.065, None),
    ("B1  lớp ẩn 128", "khac", 1.458, None),
    ("B13 Self-Attention", "khac", 1.511, None),
    ("B2  lớp ẩn 256", "khac", 1.569, None),
    ("B10 CoordConv", "khac", 1.892, 1.159, None),
    ("B6  MLP (bỏ tích chập)", "mlp", None, None, None),
]
XMAX = 2.15
GOC = ((0.934, "E05"), (1.249, "E01"), (1.409, "E02"))


def main(out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5})
    fig, ax = plt.subplots(figsize=(10, 8.0), dpi=200)
    n = len(HANG)
    y = list(range(n))[::-1]

    ax.axvspan(0.95, 1.71, color=BAND, zorder=0)
    ax.text(1.45, n - 0.35, "ngưỡng luật 5, đặt theo E01, E02\n(0,95–1,71M)", ha="center", va="bottom",
            color=TXT2, fontsize=9, zorder=5, bbox=dict(facecolor=BAND, edgecolor="none", pad=1))
    for x, ten in GOC:
        ax.axvline(x, color="#9c9c9c", lw=1, ls=(0, (4, 3)), zorder=1)

    # đường phân nhóm
    nhom_truoc = None
    for yi, (nhan, nhom, *xs) in zip(y, HANG):
        if nhom_truoc is not None and nhom != nhom_truoc:
            ax.axhline(yi + 0.5, color=GRID, lw=1, zorder=0)
        nhom_truoc = nhom
        if nhom == "mlp":
            ax.annotate("", xy=(XMAX - 0.02, yi), xytext=(XMAX - 0.32, yi),
                        arrowprops=dict(arrowstyle="-|>", color=S1, lw=2), zorder=3)
            ax.text(XMAX - 0.34, yi, "không đạt trong 3M bước · 0/20", ha="right", va="center",
                    color=TXT, fontsize=9.5, zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
            continue
        co = [x for x in xs if x is not None]
        if len(co) > 1:
            ax.plot([min(co), max(co)], [yi, yi], color="#b3b3b3", lw=2, zorder=2, solid_capstyle="round")
        for x, c, dy in zip(xs, (S1, S2, S3), (0.14, 0.0, -0.14)):  # lệch nhẹ để chấm trùng vẫn thấy
            if x is not None:
                ax.scatter(x, yi + dy, s=70, color=c, edgecolor="white", linewidth=2, zorder=4)

    # vài nhãn trực tiếp, có chọn lọc
    hang = {h[0].split()[0]: yi for yi, h in zip(y, HANG)}
    ax.text(0.62, hang["K3"], "nhanh hơn cả 3 seed B5, p = 0,05", ha="left", va="center", color=TXT,
            fontsize=9, zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.text(0.79, hang["B16"], "so với B5: p = 0,20", ha="left", va="center", color=TXT, fontsize=9,
            zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.text(0.875, hang["B5"], "nhanh hơn cả 3 seed bản gốc, p = 0,05", ha="left", va="center", color=TXT,
            fontsize=9, zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.text(1.53, hang["B15"], "  dự đoán ~0,8M: sai", ha="left", va="center", color=TXT, fontsize=9)
    ax.text(1.92, hang["B10"] + 0.33, "seed 1 đánh lừa", ha="center", va="bottom", color=TXT, fontsize=9)

    ax.set_yticks(y)
    ax.set_yticklabels([h[0] for h in HANG], color=TXT)
    ax.set_ylim(-0.7, n - 0.3 + 0.9)
    ax.set_xlim(0.35, XMAX)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",") + "M"))
    ax.set_xlabel("Số bước huấn luyện đến khi flag_rate khi học đạt 0,9 (càng trái càng nhanh)",
                  color=TXT2)
    ax.tick_params(colors=TXT2, length=0)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)

    # nhãn E01, E02, E05 ở trên cùng
    for x, ten in GOC:
        ax.text(x, y[0] - 0.42, ten, ha="center", va="center", color=TXT2, fontsize=8.5, zorder=5,
                bbox=dict(facecolor=BAND, edgecolor="none", pad=1))

    ax.scatter([], [], s=70, color=S1, edgecolor="white", linewidth=2, label="seed 1")
    ax.scatter([], [], s=70, color=S2, edgecolor="white", linewidth=2, label="seed 2")
    ax.scatter([], [], s=70, color=S3, edgecolor="white", linewidth=2, label="seed 3")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.0), frameon=False, ncol=3,
              labelcolor=TXT, handletextpad=0.3)

    fig.suptitle("Phần B: 15 kiến trúc mạng và 2 tổ hợp trên màn 1-1, mốc 0,9",
                 x=0.02, ha="left", fontsize=13.5, color=TXT, fontweight="bold")
    fig.text(0.02, 0.925, "Mỗi chấm là 1 lần chạy 3M bước. B1–B15 chỉ đổi 1 thứ so với bản gốc "
             "(Nature-CNN, ReLU, lớp ẩn 512, 1 thân chung); B16, K3 ghép thêm lên B5.", fontsize=9.5, color=TXT2)
    fig.text(0.02, 0.015, "Nguồn: docs/THU_NGHIEM_MANG.md. Mã có 1 seed thì chưa phân biệt được "
             "với dao động giữa các seed (3 seed bản gốc lệch nhau tới 0,48M).", fontsize=8.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.savefig(out, facecolor="white")
    print("da luu", out)


if __name__ == "__main__":
    main(sys.argv[1])
