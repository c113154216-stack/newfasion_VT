# -*- coding: utf-8 -*-
"""襯衫領、亨利領的分步圖（2026-12-23）：用 z02 M、i37 M 真的做出來的網格畫。
執行（newfashion_VT 根目錄，先跑過 run_polo.py）：.venv\\Scripts\\python docs/驗證_貼圖/fig_collar_steps.py shirt｜henley"""
import sys
from pathlib import Path

import numpy as np

STYLE = sys.argv[1]
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "docs" / "驗證_貼圖"), str(ROOT / "tools" / "polo_collar")]
import run_polo as rp  # noqa: E402
CODE = {"shirt": "z02", "henley": "i37"}[STYLE]
sys.argv = ["x", "--batch=_polo_nocut", f"--code={CODE}", "--size=M", "--tag=stepfig"] + \
    {"shirt": rp.PRESET_SHIRT, "henley": rp.PRESET_HENLEY}[STYLE] + rp.PRESET_CODE.get(CODE, [])
sys.argv = [a for a in sys.argv if not a.startswith("RIB_W=")]
import alt_sweep_collar as m  # noqa: E402
import render_textured as rt  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
v, _, f, _, objs = rt.read_obj(ROOT / "output" / "polo_collar" / f"alt_attach_{CODE}_M_nocut.obj")
grp = {k: f[a:b] for k, (a, b) in objs.items()}
CLOTH, NEW, SKIN = (.50, .64, .86), (.96, .62, .30), (.88, .80, .73)
WHITE, DARK = (.96, .96, .93), (.25, .25, .3)
c = m.gv[m.loop].mean(0)


def shot(ax, layers, title, line=None, below=17, half=14):
    cam = rt.Camera(28, 14, (-1, 1, -1, 1), 1)
    o = cam.R @ c
    cam = rt.Camera(28, 14, (o[0] - half, o[0] + half, o[1] - below, o[1] + 11), 20)
    sc = rt.Scene(cam)
    sc.add_mesh(m.bv, m.bf, color=SKIN)
    for V, F, col in layers:
        if len(F):
            sc.add_mesh(V, F, color=col)
    ax.imshow(sc.image())
    if line is not None:
        p = cam.project(np.vstack([line, line[:1]]))
        z = sc.zbuf[np.clip(p[:, 1].astype(int), 0, cam.H - 1), np.clip(p[:, 0].astype(int), 0, cam.W - 1)]
        p[p[:, 2] < z - 0.8] = np.nan
        ax.plot(p[:, 0], p[:, 1], color="#d62828", lw=3.5)
    ax.set_title(title, fontsize=15, loc="left")
    ax.axis("off")


g0 = (m.gv, m.gf, CLOTH)
g1 = (v, grp["garment"], CLOTH)
fig, ax = plt.subplots(1, 4, figsize=(20, 5.7))
if STYLE == "shirt":
    n = m.grid.shape[1]
    idx = np.arange(m.grid.shape[0] * n).reshape(-1, n)

    def strip(a, b):
        q = idx[:, a:b]
        A, B, C, D = q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]
        return np.vstack([np.stack([A, B, C], -1).reshape(-1, 3), np.stack([A, C, D], -1).reshape(-1, 3)])
    G = m.grid.reshape(-1, 3)
    shot(ax[0], [g0], "① 找出衣服的領口（紅線）", m.gv[m.loop])
    shot(ax[1], [g0, (G, strip(0, m.NS), NEW)], "② 沿領口往上立一圈領座")
    shot(ax[2], [g0, (G, strip(0, m.NS), CLOTH), (G, strip(m.NS - 1, n), NEW)], "③ 頂端翻折，翻領往下蓋")
    shot(ax[3], [g1, (v, grp["collar"], CLOTH), (v, grp["placket"], CLOTH), (v, grp["stitch"], DARK), (v, grp["buttons"], WHITE)],
         "④ 接到衣服上，貼門襟和扣子")
else:
    lp = v[m.loop]
    shot(ax[0], [g0], "① 找出衣服的領口（紅線）", m.gv[m.loop])
    shot(ax[1], [g1], "② 把領口邊順成平滑曲線", lp)
    shot(ax[2], [g1, (v, grp["rib"], NEW), (v, grp["rib_groove"], (.75, .42, .15))], "③ 沿領口貼 2 cm 羅紋")
    shot(ax[3], [g1, (v, grp["rib"], CLOTH), (v, grp["rib_groove"], (.38, .50, .70)), (v, grp["placket"], NEW), (v, grp["stitch"], DARK),
                 (v, grp["buttons"], WHITE)], "④ 貼半門襟、車縫線、扣子")
fig.tight_layout()
out = ROOT / "docs" / "images" / f"領子流程_{'襯衫' if STYLE == 'shirt' else '亨利領'}.png"
fig.savefig(out, dpi=75)
print(out)
