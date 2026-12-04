# -*- coding: utf-8 -*-
"""比較 sew_gravity_back.py 的結果：沒重力（_batch）vs 各個重力值。
輸出 output/spec_to_pattern/_gravity_try/比較.png，並印出表格：
  後領最遠離身、後中心比頸側點高多少（版片上應該低 2 cm）、肩寬／胸寬／衣長／袖長（3D 量到的）。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import igl
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spec_measure import _pairs  # noqa: E402
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
ROOT = Path(__file__).resolve().parents[3]
TRY = ROOT / "output" / "spec_to_pattern" / "_gravity_try"
BV, _, _, BF, _, _ = igl.read_obj(str(ROOT / "output" / "physics_export" / "_bodies" / "smplx_neutral_theta0_feet0.obj"))
BV = BV * 100
RUNS = [("沒有重力（現在）", ROOT / "output" / "spec_to_pattern" / "_batch" / "z04" / "M")]
RUNS += [(f"重力 {d.name[1:]}", d / "z04" / "M") for d in sorted(TRY.glob("g*"), key=lambda p: float(p.name[1:]))]


STITCH = json.loads((ROOT / "output" / "chatgarment" / "specb_z04_M" / "specb_z04_M_specification.json").read_text(encoding="utf-8"))["pattern"]["stitches"]
NECK_IDS = {f"stitch_{i}" for i, p, q in _pairs(STITCH) if ("collar" in p) != ("collar" in q) and "torso" in p + q}


def neck_info(x, seg, lm):
    """領口＝領子和衣身之間那幾條縫線上的頂點；回傳 (領口頂點, 後中心, 兩個頸側點)。
    頸側點用量測時已經找好的「肩頸點」（spec_measure.landmarks：肩線和領口交會的縫線點）。"""
    loop = np.array([v for v, s in enumerate(seg) if set(s.split(",")) & NECK_IDS])
    back = loop[x[loop, 2] < np.median(x[loop, 2])]
    cb = back[np.argmin(np.abs(x[back, 0]))]  # 後半圈裡最靠近背中線（x＝0）的點
    snp = [lm["肩頸點"]["left"], lm["肩頸點"]["right"]]
    return loop, cb, snp


def section(v, f, x0=0.0):
    segs = []
    for t in f:
        p = v[t]
        s = p[:, 0] - x0
        pts = [p[a] + s[a] / (s[a] - s[b]) * (p[b] - p[a]) for a, b in ((0, 1), (1, 2), (2, 0)) if (s[a] > 0) != (s[b] > 0)]
        if len(pts) == 2:
            segs.append(pts)
    return np.array(segs)


fig, axes = plt.subplots(1, len(RUNS), figsize=(4.6 * len(RUNS), 6.2), squeeze=False)
body_sec = section(BV, BF)
print(f"{'':16s} 後領最遠離身  後中心−頸側點  肩寬  胸寬  衣長  袖長")
for ax, (name, d) in zip(axes[0], RUNS):
    x, f = igl.read_triangle_mesh(str(next(d.glob("*.obj"))))
    seg = (d / "segmentation.txt").read_text().splitlines()
    m = json.loads((d / "量測.json").read_text(encoding="utf-8"))
    loop, cb, snp = neck_info(x, seg, m["量測點"])
    gap = np.sqrt(igl.point_mesh_squared_distance(x[loop], BV, BF)[0])
    back = x[loop, 2] < np.median(x[loop, 2])
    rise = x[cb, 1] - x[snp, 1].mean()
    s3 = m["縫好量到"]
    print(f"{name:16s} {gap[back].max():8.1f} cm  {rise:+9.1f} cm   " + "  ".join(f"{s3[k]:4.1f}" for k in ("shoulder", "chest", "length", "sleeve")))
    # 領子的三角形（有頂點標著 collar，或在領子自己的縫線上）用橘色畫，衣身用藍色
    col_ids = {f"stitch_{i}" for i, p, q in _pairs(STITCH) if "collar" in p and "collar" in q}
    is_col = np.array([any("collar" in seg[v] or set(seg[v].split(",")) & col_ids for v in t) for t in f])
    for S, c in ((body_sec, "#c9a98f"), (section(x, f[~is_col]), "#2f6fd6"), (section(x, f[is_col]), "#f28e2b")):
        for a, b in S:
            if a[1] > 118:
                ax.plot([a[2], b[2]], [a[1], b[1]], c=c, lw=2.2)
    ax.scatter(x[cb, 2], x[cb, 1], s=70, c="#d7191c", zorder=5)
    ax.set_title(f"{name}\n後領離身 {gap[back].max():.1f} cm｜後中心比頸側點 {rise:+.1f} cm", fontsize=13)
    ax.set_aspect("equal")
    ax.set_xlim(-26, 22)
    ax.set_ylim(118, 160)
    ax.grid(alpha=.3)
t = m["尺寸表"]
print(f"{'尺寸表':16s} {'':24s}" + "  ".join(f"{t[k]:4.1f}" for k in ("shoulder", "chest", "length", "sleeve")))
axes[0][0].plot([], [], c="#c9a98f", label="身體")
axes[0][0].plot([], [], c="#2f6fd6", label="衣身（留下）")
axes[0][0].plot([], [], c="#f28e2b", label="舊領子（要拿掉）")
axes[0][0].scatter([], [], c="#d7191c", label="後領中心")
axes[0][0].legend(fontsize=11, loc="lower left")
fig.suptitle("z04 POLO M 正中剖面（左＝背後）：縫合時加不同的重力", fontsize=15)
fig.tight_layout()
fig.savefig(TRY / "比較.png", dpi=100)
print("圖：", TRY / "比較.png")
