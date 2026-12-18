"""engine_fit_sim.py 的結果畫成圖（背面看、依拉長倍數上色）：原本網格／T 字靜置／A 字靜置（2026-12-17）。
需要同一個資料夾底下有 eng/（A 字）和 engT/（TPOSE=1）兩次模擬。
用法：.venv/Scripts/python engine_fit_figure.py <資料夾> z06Mgr,z04Mgr
"""
import sys, json; from pathlib import Path; import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
NF = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(NF / "flows/size_chart")); import spec_measure as sm
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
S = Path(sys.argv[1]); codes = sys.argv[2].split(",")
fig, axs = plt.subplots(len(codes), 3, figsize=(18, 6.2 * len(codes)), squeeze=False)
for row, code in enumerate(codes):
    g, size = code[:3], code[3:-2]
    D = NF / "output/spec_to_pattern/_batch_v3_fix" / g / size
    seg = np.array((D / "segmentation.txt").read_text(encoding="utf-8").split())
    lm = {k: {s: int(v) for s, v in d.items()} for k, d in json.loads((D / "量測.json").read_text(encoding="utf-8"))["量測點"].items()}
    zA = np.load(S / "eng" / f"{code}.npz"); zT = np.load(S / "engT" / f"{code}.npz"); f = zA["faces"]
    def stretch(X, R):
        e = lambda Y: np.linalg.norm(Y[f[:, [0, 1, 2]]] - Y[f[:, [1, 2, 0]]], axis=2)
        return (e(X) / e(R)).max(1)
    for col, (X, title, B, bf) in enumerate([(zA["rest"], "原本網格（T 字）", zT["body"], zT["body_faces"]),
                                            (zT["settled"], "引擎：T 字靜置", zT["body"], zT["body_faces"]),
                                            (zA["settled"], "引擎：手臂放下（A 字）靜置", zA["body"], zA["body_faces"])]):
        ax = axs[row, col]; x = X * 100; b = B * 100
        # 背面看：x 翻轉，遠的先畫
        o = np.argsort(b[bf][:, :, 2].mean(1)); ax.add_collection(PolyCollection(b[bf[o]][:, :, :2] * [-1, 1], facecolor="#e9dccf", edgecolor="none"))
        st = stretch(X, zA["rest"]); o = np.argsort(x[f][:, :, 2].mean(1))
        pc = PolyCollection(x[f[o]][:, :, :2] * [-1, 1], array=np.clip(st[o], 0.9, 1.4), cmap="RdYlBu_r", edgecolor="#555", lw=0.08)
        pc.set_clim(0.9, 1.4); ax.add_collection(pc)
        p = sm.shoulder(x, f, seg, lm); ap = sm.armpit(x, seg); c = sm.chest(x, f, seg, ap)[0]
        for v in lm["肩點"].values(): ax.plot(-x[v, 0], x[v, 1], "o", ms=9, color="k", mfc="lime")
        ax.set_xlim(-95, 95); ax.set_ylim(b[:, 1].max() - 95, b[:, 1].max() + 3); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"{code}｜{title}\n肩寬 {p:.1f}　胸寬 {c:.1f}", fontsize=13)
cb = fig.colorbar(pc, ax=axs, fraction=0.015, pad=0.01); cb.set_label("布被拉長幾倍（每個三角形最長邊 ÷ 原本）", fontsize=12)
p = S / "引擎肩寬變大.png"; fig.savefig(p, dpi=60, bbox_inches="tight"); print(p)
