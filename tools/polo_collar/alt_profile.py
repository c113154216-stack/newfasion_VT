# -*- coding: utf-8 -*-
r"""alt_sweep_collar.py 的分析圖：沿領子（u，從左端到右端，cm）看縫線／翻折線高度、翻折離脖子多遠、領座傾斜幾度。
  領座傾角突然跳高的地方，翻折就會折出尖（2026-12-06 肩線那兩個角就是這樣找到的）。
執行：.venv\Scripts\python tools\polo_collar\alt_profile.py [--size=M] [--tag=名字] [參數=值 …]
輸出 output/polo_collar/alt_profile_<號><tag>.png
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alt_sweep_collar as m  # noqa: E402
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

ry = m.roll[:, :, 1].max(1)
rr_out = np.linalg.norm((m.roll[:, m.NR // 2] - m.ctr)[:, [0, 2]], axis=1)
tilt = np.degrees(np.arccos(np.clip(m.A2[:, 1], -1, 1)))
fig, ax = plt.subplots(1, 3, figsize=(18, 4.4))
ax[0].plot(m.u, m.C[:, 1], label="縫線高度")
ax[0].plot(m.u, m.Fold[:, 1], label="翻折線高度")
ax[0].plot(m.u, ry, label="翻折最高點")
ax[1].plot(m.u, rr_out, label="翻折離領子中心（水平，cm）")
ax[2].plot(m.u, tilt, label="領座和垂直線的夾角（度）")
for a in ax:
    a.grid(alpha=.3)
    a.legend()
    a.set_xlabel("沿領子 u（cm）")
fig.tight_layout()
png = m.OUT / f"alt_profile_{m.SZ}{m.TAG}.png"
fig.savefig(png, dpi=70)
print("圖：", png, f"｜領座傾角 {tilt.min():.0f}～{tilt.max():.0f}°")
