# -*- coding: utf-8 -*-
r"""sew_gravity_neck.py 的結果圖：各重力值的 z04 M 正面、側面、背面並排（灰＝衣服），標前後領深。
執行（newfashion_VT 根目錄）：.venv\Scripts\python flows\size_chart\experiments\sew_gravity_neck_figure.py"""
import sys
from pathlib import Path

import igl
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
import render_textured as rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
SP = ROOT / "output" / "spec_to_pattern"
OUT = SP / "_gravity_neck_try"
CASES = [("現在（版片前領 6.2、無重力）", SP / "_batch"), ("版片前領 8.5、重力 0", OUT / "g0.0"),
         ("版片前領 8.5、重力 0.03", OUT / "g0.03"), ("版片前領 8.5、重力 0.1", OUT / "g0.1"),
         ("版片前領 8.5、重力 0.3", OUT / "g0.3")]
VIEWS = [("正面", 0), ("側面", -90), ("背面", 180)]
fig, axes = plt.subplots(len(VIEWS), len(CASES), figsize=(4 * len(CASES), 4.3 * len(VIEWS)))
for j, (name, d) in enumerate(CASES):
    x, f = igl.read_triangle_mesh(str(d / "z04" / "M" / "z04_M.obj"))
    for i, (vn, yaw) in enumerate(VIEWS):
        cam = rt.Camera(yaw=yaw, pitch=5, window=(-0.45, 0.45, 0.85, 1.62), px_per_m=420)
        sc = rt.Scene(cam)
        sc.add_body()
        sc.add_mesh(x / 100, f, color=(0.62, 0.64, 0.70))
        ax = axes[i, j]
        ax.imshow(sc.image())
        ax.axis("off")
        if i == 0:
            ax.set_title(name, fontsize=13)
        if j == 0:
            ax.text(-10, 160, vn, fontsize=14, ha="right", va="center")
fig.suptitle("z04 POLO M：縫合加重力＋版片前領加深（灰＝衣服）", fontsize=16)
fig.tight_layout()
fig.savefig(OUT / "比較.png", dpi=80)
print("圖：", OUT / "比較.png")
