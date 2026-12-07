# -*- coding: utf-8 -*-
r"""alt_sweep_collar.py 的說明圖：長方形羅紋領的四個部件（縫線、領座、翻折、翻領）分顏色畫出來。
  圖 1：四個角度，部件分顏色；最右邊把翻領拿掉，看底下的領座和翻折
  圖 2：剖面（後中心、側面、領尖附近三欄）＋攤平的長方形（每一段沿領子多寬）
另外印出幾個檢查數字（縫線離衣服領口多遠、翻領有沒有鑽到衣服底下、頂點數）。
執行（newfashion_VT 根目錄）：.venv\Scripts\python tools\polo_collar\alt_parts_figure.py [--size=M]
輸出 output/polo_collar/alt_parts_<號>_3d.png、alt_parts_<號>_section.png
"""
import sys
from pathlib import Path

import igl
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alt_sweep_collar as m  # noqa: E402
rt = m.rt
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
SEAM_C, STAND_C, ROLL_C, FALL_C = "#D62728", "#F28E2B", "#2CA02C", "#1F5FBF"
RGB = {k: tuple(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)) for k, c in
       dict(stand=STAND_C, roll=ROLL_C, fall=FALL_C).items()}

# 網格的列：0～NS−1 領座（第 0 列＝縫線）、NS～NS+NR−1 翻折、之後翻領
NS, NR = m.NS, m.NR
nrow = m.grid.shape[1]
rows = np.arange(nrow - 1)
part_of_row = np.where(rows < NS - 1, "stand", np.where(rows < NS - 1 + NR, "roll", "fall"))
F = m.collar_F
row_of_face = F[:, 0] % nrow
faces = {p: F[part_of_row[np.minimum(row_of_face, nrow - 2)] == p] for p in ("stand", "roll", "fall")}
V = m.collar_V
# 縫線畫成一條紅色細帶（貼在領座最下面、往外 0.08 cm），被擋住的地方就看不到
SEAM = m.strip(m.C + m.B * 0.08, m.B, w=0.35, lift=0.0)
RGB["seam"] = tuple(int(SEAM_C[i:i + 2], 16) / 255 for i in (1, 3, 5))


def draw(cam, hide_fall=False):
    sc = rt.Scene(cam)
    sc.add_body()
    sc.add_mesh(m.gv / 100, m.plain, color=(0.93, 0.93, 0.91))
    sc.add_mesh(m.placket[0] / 100, m.placket[1], color=(0.75, 0.75, 0.78))
    for p in ("stand", "roll") + (() if hide_fall else ("fall",)):
        sc.add_mesh(V / 100, faces[p], color=RGB[p])
    sc.add_mesh(SEAM[0] / 100, SEAM[1], color=RGB["seam"])
    return sc.image(ao=0.6)


def fig_3d():
    c0 = m.C[0] / 100 + np.array([0, -0.01, 0])
    cb = m.C.mean(0) / 100
    views = [("正面", 0, 4, c0, 0.10, False), ("側面", -90, 5, cb, 0.11, False), ("背面", 180, 10, cb, 0.12, False),
             ("側面，翻領拿掉：領座從前面 0 升到後面 3 cm", -90, 5, cb, 0.11, True), ("斜後方，翻領拿掉", 135, 25, cb, 0.11, True)]
    fig = plt.figure(figsize=(26, 6.8))
    for j, (vn, yaw, pitch, cc, half, hide) in enumerate(views):
        ax = fig.add_axes([j * 0.2, 0.02, 0.195, 0.80])
        ax.imshow(draw(m.cam_at(cc, yaw, pitch, half, 1600), hide))
        ax.set_title(vn, fontsize=14)
        ax.axis("off")
    hs = [plt.Line2D([], [], c=SEAM_C, lw=3, label="① 縫線（縫在衣身領口上）"),
          plt.Rectangle((0, 0), 1, 1, fc=STAND_C, label="② 領座（立起來貼脖子）"),
          plt.Rectangle((0, 0), 1, 1, fc=ROLL_C, label="③ 翻折（翻過去的半圈）"),
          plt.Rectangle((0, 0), 1, 1, fc=FALL_C, label="④ 翻領（往外往下蓋在肩上）")]
    fig.legend(handles=hs, loc="upper center", ncol=4, fontsize=14, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(" ", fontsize=4)
    png = m.OUT / f"alt_parts_{m.SZ}_3d.png"
    fig.savefig(png, dpi=75)
    print("圖：", png)


def fig_section():
    fig = plt.figure(figsize=(20, 7.2))
    mid = int(np.argmax(m.tt))
    side_i = int(np.argmin(np.abs(m.tt[:mid] - 0.5)))
    tip_i = int(np.argmin(np.abs(m.d_end[:mid] - 2.0)))
    cols = [("後中心", mid), ("側面（領座一半高）", side_i), ("領尖附近（離端點 2 cm）", tip_i)]
    for k, (name, i) in enumerate(cols):
        ax = fig.add_axes([0.04 + k * 0.215, 0.12, 0.19, 0.74])
        g = m.grid[i]
        out_dir = m.B[i] * np.array([1, 0, 1.0])
        out_dir /= np.linalg.norm(out_dir)
        x = (g - m.C[i]) @ out_dir
        y = g[:, 1] - m.C[i, 1]
        seg = {"stand": slice(0, NS), "roll": slice(NS - 1, NS + NR), "fall": slice(NS + NR - 1, nrow)}
        for p, sl in seg.items():
            ax.plot(x[sl], y[sl], c=RGB[p], lw=4)
        ax.scatter([0], [0], s=90, c=SEAM_C, zorder=5)
        ax.annotate("① 縫線", (0, 0), (0.6, -1.0), fontsize=12, color=SEAM_C)
        ax.set_title(f"{name}\n領座 {m.hs[i]:.1f}｜翻折半徑 {m.rr[i]:.2f}｜翻領 {m.Lf[i]:.1f} cm", fontsize=12)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_xlim(-2, 8)
        ax.set_ylim(-6, 4.5)
        ax.set_xlabel("往外（cm）")
        if k == 0:
            ax.set_ylabel("往上（cm，0＝縫線）")
    # 攤平的長方形：沿領子（u）每一段多寬
    ax = fig.add_axes([0.70, 0.12, 0.28, 0.74])
    uu = m.u - m.u[0]
    a = m.hs
    b = a + np.pi * m.rr
    c = b + m.Lf
    ax.fill_between(uu, 0, a, color=STAND_C, label="② 領座 hs")
    ax.fill_between(uu, a, b, color=ROLL_C, label="③ 翻折 π·rr")
    ax.fill_between(uu, b, c, color=FALL_C, label="④ 翻領（剩下的布寬）")
    ax.plot(uu, np.zeros_like(uu), c=SEAM_C, lw=4, label="① 縫線")
    ax.set_title("攤平的長方形羅紋：每一段沿領子多寬\n（上緣＝布寬 WC，後中心 8.5、兩端 7.5 cm）", fontsize=12)
    ax.set_xlabel("沿領子（cm，左端 → 後中心 → 右端）")
    ax.set_ylabel("從縫線往外（cm）")
    ax.legend(fontsize=10, loc="upper right", framealpha=0.95)
    ax.grid(alpha=0.3)
    fig.suptitle("長方形羅紋領的四段：剖面（左三張，同一欄羅紋從縫線往外走）、攤平（右）", fontsize=15)
    png = m.OUT / f"alt_parts_{m.SZ}_section.png"
    fig.savefig(png, dpi=80)
    print("圖：", png)


def checks():
    # 縫線離衣服的領口邊多遠（削角、低通濾波造成的空隙）
    P = m.gv[m.loop]
    segs = np.stack([P, np.roll(P, -1, 0)], 1)
    def dist_to_loop(X):
        a, b = segs[:, 0], segs[:, 1]
        ab = b - a
        t = np.clip(((X[:, None] - a[None]) * ab[None]).sum(2) / (ab * ab).sum(1)[None], 0, 1)
        return np.linalg.norm(X[:, None] - (a[None] + t[..., None] * ab[None]), axis=2).min(1)
    dl = dist_to_loop(m.C)
    print(f"縫線離衣服領口邊：中位數 {np.median(dl):.2f} cm、最多 {dl.max():.2f} cm（在離左端 {m.u[np.argmax(dl)] - m.u[0]:.1f} cm）")
    # 翻領有沒有鑽到衣服底下
    fallp = m.grid[:, NS + NR:].reshape(-1, 3)
    _, fi, c = igl.point_mesh_squared_distance(fallp, m.gv, m.gf)
    h = ((fallp - c) * m.gn[fi]).sum(1)
    tang = np.linalg.norm((fallp - c) - h[:, None] * m.gn[fi], axis=1)
    under = (h < 0) & (tang < 0.3)
    print(f"翻領的點在衣服底下：{under.sum()} / {len(fallp)}（{under.mean():.1%}）")
    _, fi, c = igl.point_mesh_squared_distance(V, m.bv, m.bf)
    hb = ((V - c) * m.bn[fi]).sum(1)
    print(f"領子在身體裡：{(hb < 0).sum()} 點")
    print(f"前中心平移：衣服領口前中心原本在 x＝{m.gv[m.loop[0], 0]:.2f} cm，程式把整條縫線移到前中心 x＝0（衣服沒移）")
    print(f"頂點數：衣身 {len(m.gv)}、領子 {len(V)}、門襟 {len(m.placket[0])}、車縫線 {len(m.stitch[0])}、扣子 {len(m.buttons[0])}＋{len(m.holes[0])}")


if __name__ == "__main__":
    fig_3d()
    fig_section()
    checks()
