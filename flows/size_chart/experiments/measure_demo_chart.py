"""示範：尺寸表四項（胸寬、肩寬、衣長、袖長）怎麼量（z01 M，2026-12-17），畫出每項實際量的那條路。
路線和 spec_measure.surface_dist 同一套圖（多回傳 Dijkstra 走過的點）；數字和正式函式一致。"""
import sys, json
from pathlib import Path
import numpy as np, igl, trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
R = Path(__file__).resolve().parents[3]
OUT = R / "output" / "spec_to_pattern" / "_measure_demo"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(R / "flows/size_chart")); import spec_measure as sm
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
D = R / "output/spec_to_pattern/_batch_v3_fix/z01/M"
x, f = igl.read_triangle_mesh(str(D / "z01_M.obj")); f = f.astype(np.int64)
seg = np.array((D / "segmentation.txt").read_text(encoding="utf-8").split())
rec = json.loads((D / "量測.json").read_text(encoding="utf-8"))
lm = {k: {s: int(v) for s, v in d.items()} for k, d in rec["量測點"].items()}
table = rec["尺寸表"]

def path(src, dsts, mask, k=sm.STEINER_K):
    """和 sm.surface_dist 同一套圖（每條邊加 k 點、三角形內兩兩相連、Dijkstra），多回傳走過的路線。"""
    ff = f[mask]; n = len(x)
    e = np.sort(np.vstack([ff[:, [0, 1]], ff[:, [1, 2]], ff[:, [2, 0]]]), axis=1)
    uniq, inv = np.unique(e, axis=0, return_inverse=True); inv = inv.reshape(3, -1).T
    t = np.arange(1, k + 1) / (k + 1)
    pts = np.vstack([x, (x[uniq[:, 0]][:, None] * (1 - t)[None, :, None] + x[uniq[:, 1]][:, None] * t[None, :, None]).reshape(-1, 3)])
    on = n + np.arange(len(uniq) * k).reshape(-1, k)
    fp = np.hstack([ff, on[inv[:, 0]], on[inv[:, 1]], on[inv[:, 2]]])
    i, j = np.triu_indices(fp.shape[1], 1); a, b = fp[:, i].ravel(), fp[:, j].ravel()
    w = np.linalg.norm(pts[a] - pts[b], axis=1); ok = w > 1e-9
    g = coo_matrix((w[ok], (a[ok], b[ok])), shape=(len(pts),) * 2).tocsr()
    d, pr = dijkstra(g, directed=False, indices=src, return_predecessors=True)
    dsts = np.atleast_1d(dsts); end = dsts[d[dsts].argmin()]
    p = [end]
    while p[-1] != src: p.append(pr[p[-1]])
    return float(d[end]), pts[p[::-1]], end

# ── 量 ──
ap = sm.armpit(x, seg)
chest, ych = sm.chest(x, f, seg, ap)
torso_faces = sm.region(f, seg, "torso")
ss = trimesh.intersections.mesh_plane(trimesh.Trimesh(x, f[torso_faces], process=False), [0, 1, 0], [0, ych, 0])
sh, sh_p, _ = path(lm["肩點"]["left"], lm["肩點"]["right"], sm.region(f, seg, "btorso"))
bnc = sm.back_neck_center(x, f, seg, lm)
hem = min(igl.all_boundary_loop(f), key=lambda lp: x[lp, 1].mean())
back = (np.char.find(seg, "btorso") >= 0) | (seg == "wb_back"); st = np.char.startswith(seg, "stitch")
hb = np.array([v for v in hem if back[v] or st[v]]); hb = hb[x[hb, 1] < x[back, 1].min() + 5.0]
ln, ln_p, ln_end = path(bnc, hb, sm.region(f, seg, "btorso") | sm.region(f, seg, "wb_back"))
loops = igl.all_boundary_loop(f); sl = {}
for side, c in lm["肩點"].items():
    arm = np.array([s.startswith((f"{side}_sleeve", f"sl_{side}")) for s in seg])
    mask = np.any(arm[f], axis=1) | np.all(st[f], axis=1)
    cand = [lp for lp in loops if np.mean(arm[lp] | st[lp]) > 0.8 and np.sign(x[lp, 0].mean()) == np.sign(x[c, 0])]
    cuff = np.asarray(max(cand, key=lambda lp: abs(x[lp, 0].mean())))
    sl[side] = path(c, cuff, mask) + (cuff,)
sleeve = (sl["left"][0] + sl["right"][0]) / 2
print(f"腋下高度 {ap:.1f}  胸寬切在 {ych:.1f}")
print(f"胸寬 {chest:.2f}  肩寬 {sh:.2f}  衣長 {ln:.2f}  袖長 左 {sl['left'][0]:.2f} 右 {sl['right'][0]:.2f} 平均 {sleeve:.2f}")
print("對照官方函式：", round(sm.shoulder(x, f, seg, lm), 2), round(sm.length(x, f, seg, lm), 2), round(sm.sleeve(x, f, seg, lm), 2))

# ── 畫 ──
bt_z = x[np.char.find(seg, "btorso") >= 0, 2].mean(); ft_z = x[np.char.find(seg, "ftorso") >= 0, 2].mean()
front_sign = np.sign(ft_z - bt_z)  # 正面在 z 的哪一邊
def col(s):
    if s.startswith("wb_"): return "#f6d9b0"
    if "sleeve" in s or s.startswith("sl_"): return "#d5ead8"
    if "hood" in s: return "#e3e3e3"
    return "#dde3ee"
fcol = []
for tri in f:
    labs = [seg[v] for v in tri if not seg[v].startswith("stitch")]
    fcol.append(col(labs[0]) if labs else "#dde3ee")
fcol = np.array(fcol)
def draw(ax, view, title):
    s = 1 if view == "front" else -1  # 背面看：左右翻過來
    depth = x[f][:, :, 2].mean(1) * front_sign * (1 if view == "front" else -1)
    o = np.argsort(depth)  # 遠的先畫
    tri = x[f[o]][:, :, [0, 1]] * [s, 1]
    ax.add_collection(PolyCollection(tri, facecolor=fcol[o], edgecolor="#8f9bb0", lw=0.15))
    ax.set_xlim(-92, 92); ax.set_ylim(80, 182); ax.set_aspect("equal"); ax.set_title(title, fontsize=13); ax.axis("off")
    return s
fig, axs = plt.subplots(2, 3, figsize=(19, 13))
# 1 胸寬 正面
s = draw(axs[0, 0], "front", "① 胸寬：腋下往下 1 cm 橫切一刀")
axs[0, 0].axhline(ap, color="#888", ls="--", lw=1); axs[0, 0].text(-90, ap + 1, f"腋下 y={ap:.1f}", color="#666")
axs[0, 0].axhline(ych, color="#C0392B", lw=2.5); axs[0, 0].text(-90, ych - 4, f"切在 y={ych:.1f}", color="#C0392B")
# 2 胸寬 俯視
a = axs[0, 1]
for q in ss: a.plot(q[:, 0], q[:, 2] * front_sign, color="#C0392B", lw=2)
a.set_aspect("equal"); a.set_title(f"① 從上往下看切出來那一圈\n布繞一圈 {chest*2:.1f} cm ÷ 2 = 胸寬 {chest:.1f} cm", fontsize=13)
a.text(0, (ss[:, :, 2] * front_sign).max() - 3, "前（胸）", ha="center", fontsize=12)
a.text(0, (ss[:, :, 2] * front_sign).min() + 1.5, "後（背）", ha="center", fontsize=12); a.set_xlabel("cm"); a.grid(alpha=0.3)
# 3 肩寬 背面
s = draw(axs[0, 2], "back", f"② 肩寬（背面看）：左肩點 → 右肩點\n貼著後片布面走最短路 = {sh:.1f} cm")
axs[0, 2].plot(sh_p[:, 0] * s, sh_p[:, 1], color="#2F62D8", lw=3)
for v in lm["肩點"].values(): axs[0, 2].plot(x[v, 0] * s, x[v, 1], "o", ms=10, color="#2F62D8", mec="k")
# 4 衣長 背面
s = draw(axs[1, 0], "back", f"③ 衣長（背面看）：後領中心 → 下襬\n貼著後片布面走最短路 = {ln:.1f} cm")
axs[1, 0].plot(ln_p[:, 0] * s, ln_p[:, 1], color="#E08A1E", lw=3)
axs[1, 0].plot(x[bnc, 0] * s, x[bnc, 1], "o", ms=10, color="#E08A1E", mec="k"); axs[1, 0].text(x[bnc, 0] * s + 3, x[bnc, 1] + 2, "後領中心")
axs[1, 0].plot(x[hb, 0] * s, x[hb, 1], ".", color="#8E44AD", ms=5); axs[1, 0].text(30, x[hb, 1].min() - 3, "下襬（後片那段布邊）", color="#8E44AD")
# 5 袖長 正面
s = draw(axs[1, 1], "front", f"④ 袖長：肩點 → 袖口那圈布邊最近的點\n左 {sl['left'][0]:.1f}／右 {sl['right'][0]:.1f}，平均 = {sleeve:.1f} cm")
for side in ("left", "right"):
    _, p, _, cuff = sl[side]
    axs[1, 1].plot(p[:, 0] * s, p[:, 1], color="#27AE60", lw=3)
    axs[1, 1].plot(x[cuff, 0] * s, x[cuff, 1], ".", color="#8E44AD", ms=4)
    v = lm["肩點"][side]; axs[1, 1].plot(x[v, 0] * s, x[v, 1], "o", ms=10, color="#27AE60", mec="k")

# 6 表
a = axs[1, 2]; a.axis("off")
rows = [["胸寬", "腋下下 1 cm 切一圈 ÷ 2", table["chest"], chest], ["肩寬", "肩點→肩點，沿後片布面", table["shoulder"], sh],
        ["衣長", "後領中心→下襬，沿後片布面", table["length"], ln], ["袖長", "肩點→袖口，沿袖子布面，左右平均", table["sleeve"], sleeve]]
tb = a.table(cellText=[[r[0], r[1], f"{r[2]:.1f}", f"{r[3]:.1f}", "±0.0" if abs(r[3]-r[2]) < 0.05 else f"{r[3]-r[2]:+.1f}"] for r in rows],
             colLabels=["項目", "量法", "尺寸表", "網格量到", "差"], loc="center", colWidths=[0.12, 0.5, 0.13, 0.15, 0.1], cellLoc="center")
tb.auto_set_font_size(False); tb.set_fontsize(12); tb.scale(1, 2.6)
a.set_title("z01 帽T  M 號", fontsize=14)
fig.tight_layout(); p = OUT / "尺寸表四項量法示範.png"; fig.savefig(p, dpi=70); print(p)
