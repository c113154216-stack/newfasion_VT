# -*- coding: utf-8 -*-
"""POLO 領口 第 1 步：在衣服 3D 網格上找出「領口那一圈邊」。

做法：
  1. 讀 z04 POLO M（落肩版）的網格和 segmentation（每個頂點屬於哪片版片）。
  2. 把原本的領子（collar）三角形拿掉，只留衣身和袖子。
  3. 拿掉以後，衣身上原本縫領子的地方就變成一圈「邊界」：
     邊界邊＝只被 1 個三角形用到的邊（網格內部的邊都被 2 個三角形共用）。
  4. 把邊界邊串成一圈一圈，最高的那圈就是領口（其他圈是下襬、袖口）。
  5. 量這圈的長度，畫圖存起來。

執行（newfashion_VT 根目錄）：
  .venv\\Scripts\\python tools\\polo_collar\\step1_neckline.py
"""
import sys
from collections import defaultdict
from pathlib import Path

import igl
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "output" / "spec_to_pattern" / "_batch" / "z04" / "M"
OUT = ROOT / "output" / "polo_collar"
OUT.mkdir(parents=True, exist_ok=True)

# 1. 讀網格（單位 cm）和每個頂點的版片標籤
x, f = igl.read_triangle_mesh(str(SRC / "z04_M.obj"))
seg = (SRC / "segmentation.txt").read_text().splitlines()

# 2. 每個三角形屬於哪片：看它不在縫線上的頂點；三個都在縫線上就看旁邊的三角形
def face_kind(t):
    labs = [seg[v] for v in t if not seg[v].startswith("stitch")]
    return labs[0] if labs else None

kind = [face_kind(t) for t in f]
for _ in range(5):
    for i, k in enumerate(kind):
        if k is None:
            nb = [kind[j] for j in np.flatnonzero(np.isin(f, f[i]).any(axis=1)) if kind[j]]
            if nb:
                kind[i] = max(sorted(set(nb)), key=nb.count)
is_collar = np.array(["collar" in (k or "") for k in kind])
body_f = f[~is_collar]
print(f"三角形：全部 {len(f)}，領子 {is_collar.sum()}，留下 {len(body_f)}")

# 3. 邊界邊：只出現一次的邊
count = defaultdict(int)
for t in body_f:
    for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
        count[(min(a, b), max(a, b))] += 1
border = [e for e, c in count.items() if c == 1]

# 4. 串成一圈一圈
nbr = defaultdict(list)
for a, b in border:
    nbr[a].append(b)
    nbr[b].append(a)
loops, seen = [], set()
for start in nbr:
    if start in seen:
        continue
    loop, prev, cur = [start], None, start
    seen.add(start)
    while True:
        nxt = [n for n in nbr[cur] if n != prev and n not in seen]
        if not nxt:
            break
        prev, cur = cur, nxt[0]
        loop.append(cur)
        seen.add(cur)
    loops.append(np.array(loop))

def length(loop):
    p = x[loop]
    return float(np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1).sum())

print(f"找到 {len(loops)} 圈邊界：")
for lp in sorted(loops, key=lambda lp: -x[lp, 1].mean()):
    print(f"  {len(lp):4d} 個點　平均高度 {x[lp, 1].mean():6.1f} cm　周長 {length(lp):6.1f} cm")
neck = max(loops, key=lambda lp: x[lp, 1].mean())

# 從後中心開始、讓方向一致（從上往下看逆時針），之後套領子才好對齊
p = x[neck]
back_mid = np.argmin(p[:, 2] + 100 * (np.abs(p[:, 0]) > 3))  # x≈0 且最後面（z 最小）
neck = np.roll(neck, -back_mid)
p = x[neck]
ang = np.arctan2(p[:, 2] - p[:, 2].mean(), p[:, 0] - p[:, 0].mean())
if np.sum(np.diff(np.unwrap(ang))) < 0:
    neck = np.r_[neck[0], neck[1:][::-1]]
p = x[neck]
L = length(neck)
front = p[np.argmax(p[:, 2])]
print(f"\n領口：{len(neck)} 個點，周長 {L:.1f} cm")
print(f"  寬（左右）{np.ptp(p[:, 0]):.1f} cm　前後 {np.ptp(p[:, 2]):.1f} cm")
print(f"  後中心高 {p[0, 1]:.1f} cm，前中心高 {front[1]:.1f} cm（前面低 {p[0, 1] - front[1]:.1f} cm）")
np.save(OUT / "step1_neck_loop.npy", neck)

# 5. 畫圖：正面、側面、上面三個角度
fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
views = [("正面", 0, 1), ("側面（左＝背後）", 2, 1), ("從上往下看（上＝前面）", 0, 2)]
for ax, (title, i, j) in zip(axes, views):
    ax.triplot(x[:, i], x[:, j], body_f, lw=0.15, color="#9aa4ad")
    ax.plot(*np.c_[p[:, [i, j]].T, p[0, [i, j]]], c="#d7191c", lw=2.5)
    ax.scatter(*p[0, [i, j]], s=60, c="#1a9641", zorder=5, label="後中心（起點）")
    ax.set_title(title, fontsize=15)
    ax.set_aspect("equal")
    ax.axis("off")
    if j == 1:  # 只看上半身
        ax.set_ylim(p[:, 1].min() - 25, p[:, 1].max() + 5)
        ax.set_xlim(p[:, i].mean() - 30, p[:, i].mean() + 30)
axes[2].set_xlim(p[:, 0].mean() - 22, p[:, 0].mean() + 22)
axes[2].set_ylim(p[:, 2].mean() - 18, p[:, 2].mean() + 18)
axes[0].legend(loc="lower center", fontsize=12)
fig.suptitle(f"z04 POLO M：拿掉原本的領子後，衣身的領口邊（紅）　周長 {L:.1f} cm", fontsize=16)
fig.tight_layout()
fig.savefig(OUT / "step1_neckline.png", dpi=110)
print("圖：", OUT / "step1_neckline.png")
