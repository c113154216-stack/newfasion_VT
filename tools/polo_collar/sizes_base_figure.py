# -*- coding: utf-8 -*-
r"""S／M／L 的 POLO 衣身（領口改窄 u＝−0.35、還沒裁前領口）並排：上排整件正面、下排領口特寫（紅線＝領口一圈）。
執行（newfashion_VT 根目錄）：
  .venv\Scripts\python tools\polo_collar\sizes_base_figure.py
"""
import sys
from pathlib import Path

import igl
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from neck import ROOT, neck_loop  # noqa: E402
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
import render_textured as rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
BATCH = "_polo_base/u-0.35"
OUT = ROOT / "output" / "polo_collar" / "sizes"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(15, 12), gridspec_kw=dict(height_ratios=[1.25, 1]))
    for j, z in enumerate("SML"):
        d = ROOT / "output" / "spec_to_pattern" / BATCH / "z04" / z
        x, f = igl.read_triangle_mesh(str(d / f"z04_{z}.obj"))
        _, loop, _, L, _ = neck_loop("z04", z, BATCH)
        lo, hi = x.min(0) / 100, x.max(0) / 100
        c = x[loop].mean(0) / 100   # 領口特寫：以領口中心為準
        for i, (win, ppm) in enumerate([((lo[0] - 0.03, hi[0] + 0.03, lo[1] - 0.03, hi[1] + 0.03), 700),
                                        ((c[0] - 0.14, c[0] + 0.14, c[1] - 0.12, c[1] + 0.10), 1400)]):
            cam = rt.Camera(yaw=0, pitch=5 if i else 0, window=win, px_per_m=ppm)
            sc = rt.Scene(cam)
            sc.add_body()
            sc.add_mesh(x / 100, f, color=(0.62, 0.64, 0.70))
            ax = axes[i, j]
            ax.imshow(sc.image(ao=0.6))
            if i:
                q = cam.project(x[np.r_[loop, loop[0]]] / 100 + cam.view * 0.003)
                ax.plot(q[:, 0], q[:, 1], c="#d7191c", lw=1.6)
            ax.set_title(f"{z}：整件正面" if i == 0 else f"{z}：領口一圈 {L:.1f} cm（紅線）", fontsize=14)
            ax.axis("off")
    fig.suptitle("z04 POLO S／M／L 衣身（領口改窄、還沒裁前領口）：衣服跟著尺碼變大，領口幾乎一樣", fontsize=16)
    fig.tight_layout()
    png = OUT / "step1_bases_SML.png"
    fig.savefig(png, dpi=80)
    print("圖：", png)
