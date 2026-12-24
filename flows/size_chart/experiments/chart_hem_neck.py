"""替 VTO_PROJ garment/size_charts.json 補 hem_cm、neck_cm、closure、hem_rib（趙丞章 2026-12-23 要的「穿不下」資料）。
量 output/spec_to_pattern/_batch_v3_fix 的衣服（跟匯出的 gr 版同一份網格）：
  hem_cm   下襬邊界一圈的長度；開襟的 z05 只取下襬那段（左前襟到右前襟）
  neck_cm  衣身領口一圈（帽子、領子拿掉後的那圈）。縫線有鋸齒，直接加總會多 2～8 cm，所以先套 5 階傅立葉曲線再量；
           沒縫領子的 z03/z06/z07 兩種量法只差 0.1～0.6 cm。z05 前面是開的，不量
用法：.venv/Scripts/python flows/size_chart/experiments/chart_hem_neck.py [--write]
"""
import json, sys
from pathlib import Path
import numpy as np, igl
NF = Path(__file__).resolve().parents[3]; SRC = NF / "output/spec_to_pattern/_batch_v3_fix"
CHART = NF.parent / "VTO_PROJ/garment/size_charts.json"

def boundary(f):
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    u, c = np.unique(e, axis=0, return_counts=True); return u[c == 1]

def pieces(b):
    """邊界邊 → 每一段連在一起的頂點，照順序排。"""
    adj = {}
    for a, d in b: adj.setdefault(a, []).append(d); adj.setdefault(d, []).append(a)
    left, out = set(adj), []
    while left:
        comp, st = set(), [next(iter(left))]
        while st:
            k = st.pop()
            if k not in comp: comp.add(k); st += adj[k]
        left -= comp; ends = [k for k in comp if len(adj[k]) == 1]; o = [ends[0] if ends else min(comp)]
        while True:
            n = [k for k in adj[o[-1]] if k not in o]
            if not n: break
            o.append(n[0])
        assert len(o) == len(comp); out.append((np.array(o), not ends))
    return out

def length(x, closed): return np.linalg.norm(np.diff(np.vstack([x, x[:1]]) if closed else x, axis=0), axis=1).sum()

def smooth_ring(x, order=5):
    d = x - x.mean(0); t = np.unwrap(np.arctan2(d[:, 2], d[:, 0])); t = t * np.sign(t[-1] - t[0])
    A = lambda t: np.column_stack([np.ones_like(t)] + [g(k * t) for k in range(1, order + 1) for g in (np.cos, np.sin)])
    return length(A(np.linspace(0, 2 * np.pi, 2000, endpoint=False)) @ np.linalg.lstsq(A(t), x, rcond=None)[0], True)

def measure(g, s):
    D = SRC / g / s; v, f = igl.read_triangle_mesh(str(D / f"{g}_{s}.obj")); seg = (D / "segmentation.txt").read_text(encoding="utf-8").split()
    P = [(v[o], c) for o, c in pieces(boundary(f))]; rib = any(q.startswith("wb_") for q in seg)
    if g == "z05":
        b = boundary(f); d = np.abs(v[b[:, 0]] - v[b[:, 1]]); y = v[b].mean(1)[:, 1]
        low = (d[:, 1] < np.maximum(d[:, 0], d[:, 2])) & (y < v[:, 1].min() + 9)
        x, c = max(((v[o], c) for o, c in pieces(b[low])), key=lambda q: length(*q)); return length(x, c), None, rib
    col = np.array(["hood" in q or "collar" in q for q in seg])
    neck = [v[o] for o, c in pieces(boundary(f[~col[f].any(1)])) if abs(v[o].mean(0)[0]) < 6 and v[o].mean(0)[1] > 140]; assert len(neck) == 1
    x, c = min(P, key=lambda q: q[0].mean(0)[1]); assert c
    return length(x, c), smooth_ring(neck[0]), rib

raw = CHART.read_text(encoding="utf-8"); J = json.loads(raw); ribs = {}
for g, it in J["衣服"].items():
    for s, row in it["sizes"].items():
        h, n, r = measure(g, s); ribs.setdefault(g, set()).add(r); row["hem_cm"] = round(float(h), 1)
        if n is not None: row["neck_cm"] = round(float(n), 1)
    assert len(ribs[g]) == 1; keys = list(it); new = {}
    for k in keys:
        if k == "sizes": new["closure"] = "open" if g == "z05" else "pullover"; new["hem_rib"] = ribs[g].pop()
        if k not in ("closure", "hem_rib"): new[k] = it[k]
    J["衣服"][g] = new; print(g, new["closure"], new["hem_rib"], {s: (r["hem_cm"], r.get("neck_cm")) for s, r in new["sizes"].items()})
J["欄位"].update({
    "hem_cm": "下襬一圈（量網格，沒撐開時的長度；z05 是前襟對齊扣起來的一圈）",
    "neck_cm": "領口一圈（量網格：帽子、領子跟衣身接的那一圈，沒撐開）。z05 前面是開的，沒有這欄",
    "closure": "pullover＝套頭或扣起來穿；open＝開襟，可以敞開穿",
    "hem_rib": "下襬是不是羅紋（true＝羅紋，會收緊也比較能撐）"})
N = ["2026-12-23：hem_cm、neck_cm 量的是「照尺寸表」版（gr）的網格。z02、z04 的新領子版（nc）領口另外改窄過，不是這組數字",
     "neck_cm 不要直接跟頭圍比：每件都比頭圍（中性身體約 60）小，套頭款靠布的彈性、z02 和 z04 靠解開扣子才過得了頭",
     "z02 是整排扣子的襯衫，closure 照扣起來穿標 pullover；z04 是半開襟 POLO"]
J["注意"] = [x for x in J["注意"] if x not in N] + N
if "--write" in sys.argv:
    indent = len(raw.split("\n")[1]) - len(raw.split("\n")[1].lstrip())
    CHART.write_text(json.dumps(J, ensure_ascii=False, indent=indent) + ("\n" if raw.endswith("\n") else ""), encoding="utf-8", newline="\r\n" if b"\r\n" in CHART.read_bytes() else "\n"); print("寫入", CHART.name)
