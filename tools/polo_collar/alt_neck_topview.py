# -*- coding: utf-8 -*-
r"""alt_sweep_collar.py 的分析圖：從頭頂往下看領口、脖子、縫線、翻折線（找出肩線那兩個角的圖）。

  ① 衣服從頭頂往下看（頭、脖子拿掉）  ② 衣服領口離脖子中心多遠（後中心 vs 肩線的角）
  ③ 現在的縫線（削角）、翻折線（照脖子）和每一欄領座
執行（ASCII 路徑的 repo 副本根目錄）：
  .venv\Scripts\python tools\polo_collar\alt_neck_topview.py [--size=M] [alt_sweep_collar 的參數 …]
輸出 output/polo_collar/alt_neck_topview_<號>.png
"""
import sys
from pathlib import Path

import igl
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alt_sweep_collar as m  # noqa: E402
rt = m.rt
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def slice_body(y):
    """身體在高度 y 的水平剖面（脖子附近的線段，x–z）。"""
    v, f = m.bv, m.bf
    d = v[:, 1] - y
    segs = []
    for tri in f:
        s = d[tri]
        if (s > 0).all() or (s < 0).all():
            continue
        pts = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if (s[a] > 0) != (s[b] > 0):
                t = s[a] / (s[a] - s[b])
                pts.append((v[tri[a]] + t * (v[tri[b]] - v[tri[a]]))[[0, 2]])
        if len(pts) == 2:
            segs.append(pts)
    segs = np.array(segs)
    keep = (np.abs(segs[:, :, 0]).max(1) < 12) & (np.abs(segs[:, :, 1] - m.ctr[2]).max(1) < 12)
    return segs[keep]


C0 = np.stack([np.interp(m.u, m.s[:-1], m.R0[:, k], period=m.Ltot) for k in range(3)], 1)   # 衣服原本的領口
C = m.C
nc = m.neck_center(C0[:, 1].max(), (0.0, m.ctr[2]))
rC = np.linalg.norm(C0[:, [0, 2]] - nc, axis=1)
ib = int(np.argmin(C0[:, 2]))
back = np.where(C0[:, 2] < nc[1])[0]
iL = back[np.argmax(np.where(C0[back, 0] > 0, rC[back], 0))]
iR = back[np.argmax(np.where(C0[back, 0] < 0, rC[back], 0))]

# ① 衣服從頭頂往下看（身體只畫到領口下 1 cm）
keep = m.bv[m.bf].max(1)[:, 1] < C0[:, 1].min() - 1.0
cam = rt.Camera(yaw=0, pitch=90)
q = cam.R @ (np.array([0, C0[:, 1].mean(), nc[1]]) / 100)
h = 0.13
cam = rt.Camera(yaw=0, pitch=90, window=(q[0] - h, q[0] + h, q[1] - h, q[1] + h), px_per_m=2600)
sc = rt.Scene(cam)
sc.add_mesh(m.bv[m.bf[keep]].reshape(-1, 3) / 100, np.arange(keep.sum() * 3).reshape(-1, 3), color=(0.85, 0.76, 0.68))
plain, _ = igl.bfs_orient(m.gf)
sc.add_mesh(m.gv / 100, plain, color=m.WHITE)
img = sc.image(ao=0.6)
P = cam.project(np.c_[C0[:, 0], C0[:, 1] + 0.3, C0[:, 2]] / 100)

fig = plt.figure(figsize=(22, 8.2))
ax0 = fig.add_axes([0.0, 0.04, 0.31, 0.86])
ax0.imshow(img)
ax0.axis("off")
ax0.plot(P[:, 0], P[:, 1], color="tab:blue", lw=1.5, alpha=0.8)
for i in (iL, iR):
    ax0.add_patch(plt.Circle(P[i, :2], 22, fill=False, ec="r", lw=2.5))
ax0.set_title("① 衣服從頭頂往下看（頭、脖子拿掉；上＝背、下＝胸前）\n紅圈：前後片在肩線縫起來的地方，領口凸出一個角", fontsize=13.5)

ax = fig.add_axes([0.34, 0.07, 0.31, 0.83])
ax.add_collection(LineCollection(slice_body(C0[ib, 1]), colors="0.55", lw=1.2))
ax.plot(C0[:, 0], C0[:, 2], color="tab:blue", lw=2.5, label="衣服領口線")
ax.plot(*nc, "k+", ms=14, mew=2)
for i, lab in ((ib, "後中心"), (iL, "肩線那個角"), (iR, "肩線那個角")):
    ax.plot([nc[0], C0[i, 0]], [nc[1], C0[i, 2]], "r-", lw=1.3)
    ax.text(*(nc + 1.13 * (C0[i, [0, 2]] - nc)), f"{lab}\n{rC[i]:.1f} cm", color="r", ha="center", va="center", fontsize=12)
ax.set_title("② 灰線＝脖子剖面、＋＝脖子中心\n後中心離脖子中心 %.1f cm，肩線的角 %.1f cm（多凸 %.1f cm）"
             % (rC[ib], rC[iL], rC[iL] - rC[ib]), fontsize=13.5)

ax2 = fig.add_axes([0.69, 0.07, 0.30, 0.83])
ax2.add_collection(LineCollection(slice_body(C0[ib, 1]), colors="0.55", lw=1.2))
ax2.plot(C0[:, 0], C0[:, 2], "--", color="tab:blue", lw=1.8, label="衣服領口（有角）")
ax2.plot(C[:, 0], C[:, 2], color="tab:blue", lw=2.5, label="縫線（削角，SEAM_CUT）")
ax2.plot(m.Fold[:, 0], m.Fold[:, 2], color="tab:red", lw=2.2, label="翻折線（照脖子，NECK_RING）")
for i in range(0, len(C), 6):
    ax2.plot([C[i, 0], m.Fold[i, 0]], [C[i, 2], m.Fold[i, 2]], color="tab:purple", lw=0.8, alpha=0.7)
ax2.set_title("③ 領座＝縫線到翻折線之間的布（紫線＝每一欄）", fontsize=13.5)
for a in (ax, ax2):
    a.set_aspect("equal")
    a.grid(alpha=.3)
    a.set_xlim(-10.5, 10.5)
    a.set_ylim(nc[1] + 10.5, nc[1] - 9.5)
    a.set_xlabel("左右（cm）")
    a.legend(loc="lower center", fontsize=11)
png = m.OUT / f"alt_neck_topview_{m.SZ}.png"
fig.savefig(png, dpi=80)
print("圖：", png)
