# -*- coding: utf-8 -*-
"""亨利領的羅紋、門襟是怎麼畫的（2026-12-23）：用 i37 M 的成品網格 alt_attach_i37_M_nocut.obj 畫。
執行（newfashion_VT 根目錄，先跑過 run_polo.py --code=i37）：.venv\\Scripts\\python docs/驗證_貼圖/fig_rib_placket.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
import render_textured as rt  # noqa: E402

plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
v, _, f, _, objs = rt.read_obj(ROOT / "output" / "polo_collar" / "alt_attach_i37_M_nocut.obj")
g = {k: f[a:b] for k, (a, b) in objs.items()}
CLOTH, DK, ORG, WHITE, INK = (.50, .64, .86), (.36, .48, .70), (.96, .62, .30), (.96, .96, .93), (.2, .2, .28)
nc = (len(g["rib"]) + len(g["rib_groove"])) // 16     # 一圈幾欄（8 段 × 2 個三角形）
o = g["garment"].max() + 1                            # 羅紋的點接在衣身後面
rib = v[o:o + 9 * nc].reshape(9, nc, 3)             # 9 列（每 0.25 cm）× 一圈的欄
pk = v[np.unique(g["placket"])].reshape(40, 7, 3)   # 40 列 × 7 欄
c = pk[0, 3]


def scene(ax, layers, cen, yaw, half, ppm):
    cam = rt.Camera(yaw, 6, (-1, 1, -1, 1), 1)
    o = cam.R @ cen
    cam = rt.Camera(yaw, 6, (o[0] - half, o[0] + half, o[1] - half, o[1] + half), ppm)
    sc = rt.Scene(cam)
    for F, col in layers:
        sc.add_mesh(v, F, color=col)
    ax.imshow(sc.image())
    ax.axis("off")
    return cam


fig, ax = plt.subplots(2, 3, figsize=(19, 12.6))
G = (g["garment"], CLOTH)
cr = rib[4, int(np.argmin(np.linalg.norm(rib[4] - (c + [-5.0, 1.0, -1.0]), axis=1)))]
cam = scene(ax[0, 0], [G], cr, -20, 3.2, 170)
for j in range(0, rib.shape[1], 6):                 # 只畫每條凸紋最高的那一欄
    p = cam.project(rib[:, j])
    if cam.view @ (rib[0, j] - rib[0].mean(0)) > 0:
        ax[0, 0].plot(p[:, 0], p[:, 1], "-o", color="#c2410c", lw=1.2, ms=3.5)
ax[0, 0].set_xlim(0, cam.W); ax[0, 0].set_ylim(cam.H, 0)
ax[0, 0].set_title("羅紋 ①：從領口沿布面往下走 2 cm，每 0.25 cm 一點", fontsize=15, loc="left")
a = ax[0, 1]
x = np.arange(0, 0.9 + 1e-6, 0.05)
y = 0.08 + 0.025 * np.cos(2 * np.pi * x / 0.3)
a.fill_between(x, -0.03, 0, color=CLOTH); a.text(0.02, -0.021, "衣服的布", fontsize=14)
a.plot(x, y, "-o", color="#c2410c", lw=2.5, ms=7)
a.annotate("", (0.3, 0.115), (0, 0.115), arrowprops=dict(arrowstyle="<->")); a.text(0.15, 0.118, "一條 0.3 cm", ha="center", fontsize=14)
for q, t, h in ((0.6, "凸：離布 0.105 cm", 0.105), (0.45, "凹：離布 0.055 cm", 0.055)):
    a.annotate("", (q, h), (q, 0), arrowprops=dict(arrowstyle="<->", color="#555")); a.text(q + 0.015, h * 0.4 if h > .1 else h * .15, t, fontsize=13)
a.set_xlim(0, 0.9); a.set_ylim(-0.03, 0.14); a.set_xlabel("沿領口的方向（cm）", fontsize=13); a.set_ylabel("離布的高度（cm，已放大）", fontsize=13)
a.spines[["top", "right"]].set_visible(False)
a.set_title("羅紋 ②：高度照波浪起伏，每條 6 個點", fontsize=15, loc="left")
scene(ax[0, 2], [G, (g["rib"], CLOTH), (g["rib_groove"], DK), (g["stitch"], INK)], cr, -20, 3.2, 170)
ax[0, 2].set_title("羅紋 ③：接成面，凹溝塗深一點，下緣加車縫線", fontsize=15, loc="left")
cp = pk[19, 3]
cam = scene(ax[1, 0], [G, (g["rib"], CLOTH), (g["rib_groove"], DK)], cp, 0, 9, 60)
p = cam.project(pk.reshape(-1, 3))
ax[1, 0].plot(p[:, 0], p[:, 1], "o", color="#c2410c", ms=3)
ax[1, 0].set_title("門襟 ①：從正前方把 7 × 40 個點打到布上", fontsize=15, loc="left")
scene(ax[1, 1], [G, (g["rib"], CLOTH), (g["rib_groove"], DK), (g["placket"], ORG)], cp, 0, 9, 60)
ax[1, 1].set_title("門襟 ②：接成一條長帶子，浮在布上 0.12 cm", fontsize=15, loc="left")
scene(ax[1, 2], [G, (g["rib"], CLOTH), (g["rib_groove"], DK), (g["placket"], CLOTH), (g["stitch"], INK), (g["buttons"], WHITE),
                 (g["button_holes"], INK)], cp, 0, 9, 60)
ax[1, 2].set_title("門襟 ③：加車縫線（細帶子）和扣子（扁圓柱）", fontsize=15, loc="left")
fig.tight_layout()
fig.savefig(ROOT / "docs" / "images" / "羅紋門襟_怎麼畫.png", dpi=75)
