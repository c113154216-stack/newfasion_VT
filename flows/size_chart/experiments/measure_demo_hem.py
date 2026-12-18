"""示範：下襬一圈怎麼量（z01 M，2026-12-17）。水平面切衣身＋羅紋 → 小線段串成一圈 → 加總。
注意要包含碰到縫線點的三角形，否則一圈會在側縫斷開。圖存在 output/spec_to_pattern/_measure_demo/。"""
import sys
from pathlib import Path
import numpy as np, igl, trimesh
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
R = Path(__file__).resolve().parents[3]
OUT = R / "output" / "spec_to_pattern" / "_measure_demo"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(R / "flows/size_chart")); import spec_measure as sm
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
D = R / "output/spec_to_pattern/_batch_v3_fix/z01/M"
x, f = igl.read_triangle_mesh(str(D / "z01_M.obj"))
seg = np.array((D / "segmentation.txt").read_text(encoding="utf-8").split())
rib = np.char.startswith(seg, "wb_")
print("頂點數", len(x), " y 範圍", x[:, 1].min().round(1), x[:, 1].max().round(1))
ylo, yhi = x[rib, 1].min(), x[rib, 1].max()
print(f"步驟1 找羅紋：標成 wb_ 的點 {rib.sum()} 個，高度 {ylo:.1f} ~ {yhi:.1f} cm（高 {yhi-ylo:.1f}）")
torso_or_rib = np.char.find(seg, "torso") >= 0
torso_or_rib |= rib
fm = np.any(torso_or_rib[f], axis=1)  # 衣身＋羅紋的三角形（含碰到縫線點的，否則一圈會在縫線斷開）
M = trimesh.Trimesh(x, f[fm], process=False)
cuts = [("衣身（羅紋上方 20）", yhi + 20), ("衣身（羅紋上方 3）", yhi + 3), ("羅紋最上緣 −0.5", yhi - 0.5),
        ("羅紋中間", (ylo + yhi) / 2), ("羅紋下緣 +1", ylo + 1)]
res = []
for name, y in cuts:
    ss = trimesh.intersections.mesh_plane(M, [0, 1, 0], [0, y, 0])  # 步驟2 用水平面切
    ch = sm._chains(ss)                                                # 步驟3 小線段串成一圈
    L = max(c[0] for c in ch)
    gap = np.linalg.norm(max(ch, key=lambda c: c[0])[1] - max(ch, key=lambda c: c[0])[2])
    print(f"步驟2-4 {name:12s} y={y:6.1f}  切到 {len(ss):3d} 段小線段 → {len(ch)} 條  最長 {L:6.1f} cm  頭尾距離 {gap:.1f}")
    res.append((name, y, ss, L, gap))
fig, ax = plt.subplots(1, 2, figsize=(15, 9), gridspec_kw={"width_ratios": [1, 1.15]})
cols = ["#7a7a7a", "#2F62D8", "#E08A1E", "#C0392B", "#8E44AD"]
tri = x[f[fm]][:, :, [0, 1]]
isrib = rib[f[fm]].sum(1) >= 2
ax[0].add_collection(PolyCollection(tri[~isrib], facecolor="#dde3ee", edgecolor="#9aa6bb", lw=0.3))
ax[0].add_collection(PolyCollection(tri[isrib], facecolor="#f6d9b0", edgecolor="#c79a5a", lw=0.3))
for (name, y, ss, L, gap), c in zip(res, cols):
    ax[0].axhline(y, color=c, lw=2); ax[0].text(x[fm.nonzero()[0]].min() if False else -40, y + 0.6, f"{name}", color=c, fontsize=10)
ax[0].set_xlim(-42, 42); ax[0].set_ylim(ylo - 4, yhi + 25); ax[0].set_ylabel("高度 y (cm)"); ax[0].set_aspect("equal")
ax[0].set_title("正面看（只畫衣身＋羅紋；橘色＝羅紋）\n每條線＝一個水平切面", fontsize=13)
for (name, y, ss, L, gap), c in zip(res, cols):
    for s in ss:
        ax[1].plot(s[:, 0], s[:, 2], color=c, lw=2)
    ax[1].plot([], [], color=c, lw=3, label=f"{name}：{L:.1f} cm" + ("（沒切成完整一圈）" if gap > 2 else ""))
s0 = res[3][2]
ax[1].scatter(s0[:, :, 0].ravel(), s0[:, :, 2].ravel(), s=8, color="k", zorder=5, label="羅紋中間那圈的小線段端點")
ax[1].set_aspect("equal"); ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), fontsize=11, ncol=1)
ax[1].set_title("從上往下看（俯視）：切出來的一圈\n把每一小段的長度加起來 = 一圈", fontsize=13)
ax[1].set_xlabel("左右 x (cm)"); ax[1].set_ylabel("前後 z (cm)")
fig.tight_layout(); p = OUT / "下襬量法示範.png"; fig.savefig(p, dpi=80); print(p)
