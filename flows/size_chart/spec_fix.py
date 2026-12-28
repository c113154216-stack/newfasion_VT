# -*- coding: utf-8 -*-
r"""縫好的衣服直接改到尺寸表（2026-12-15）：量縫好的 3D，差多少就直接搬網格的點補回去，三角形不動。

縫的時候布會皺、會被身體壓，縫好量到的和尺寸表差 ±1 cm 左右；engine 把匯出時的邊長當布的原長（布不會伸縮），
所以在這裡改對，穿到使用者身上尺寸才對。每個修正只沿一個方向、只動一個區域，量 → 改，重複 ITERS 輪：
  衣長：腋下 −5 cm 以下的衣身往下拉長／往上縮（整段等比例）
  肩寬：肩頸點 → 肩點之間往外漸推，袖子整隻平移；衣身只動腋下 −4 以上
  袖長：過了袖籠以後沿手臂方向拉長，左右各算
  胸寬：胸線（腋下 −1）那一帶的衣身前後左右等比例收放，往上 11 cm、往下 15 cm 漸變到不動；袖子只跟著側縫平移
  下襬圍：下襬往上 12 cm 內的衣身前後左右等比例收放
量法和 spec_batch.measure_3d 一樣（照實量，spec_measure）：衣長從後領中心量、胸寬＝腋下往下 1 cm 布實際繞的長度 ÷ 2
（2026-12-16 改，照 ZOZO／NET 尺寸表的量法；之前衣長從肩頸點、胸寬用腋下 2.5 cm 的凸包，開襟款才用布長）。
領口、袖口、袖子粗細不會被改到（放碼 --grade 做出來的尺碼差異會留著）。

跑法（在 newfashion_VT 根目錄，先跑過 spec_batch.py）：
    .venv\Scripts\python flows\size_chart\spec_fix.py --batch _batch_grade [z01 z06 …]
輸出：output/spec_to_pattern/<批次>_fix/<衣服>/<尺碼>/  格式和 spec_batch 一樣（.obj、segmentation.txt、量測.json），
      量測.json 的「縫好量到」換成改完的數字，原本的放在「改長度前」，檢查數字在「改長度檢查」；
      spec_batch_export.py --batch <批次>_fix 直接匯出。<批次>_fix/結果.json 是每一輪的數字。
"""
import json
import shutil
import sys
from pathlib import Path

import igl
import numpy as np
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spec_measure as sm  # noqa: E402

R = HERE.parents[1]
SP = R / "output" / "spec_to_pattern"
ORDER = ["XXS", "XS", "S", "M", "L", "XL", "2XL", "XXL"]
ITERS = 5
# 胸寬修正往上漸變到不動的距離（cm，從量的那一圈 +1 起算）。T-pose 的袖子是橫的，太短（12-16 先試 2.5）會讓袖子下半跟著收、
# 上半不動，整隻袖子被剪切，單條邊最多變 20%；拉長到 10，剪切分散到整個袖子高度
CHEST_TAPER_UP = 10.0
B0 = R / "output" / "physics_export" / "_bodies" / "smplx_neutral_theta0_feet0.obj"


def smooth(t):
    t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


def groups(seg, f):
    """每個頂點：0 衣身（含領子、帽子、羅紋）、1 左袖、2 右袖。縫線點看鄰居多數決。"""
    seg = np.asarray(seg); n = len(seg)
    g = np.full(n, -1)
    for k, side in ((1, "left"), (2, "right")):
        g[np.char.startswith(seg, f"{side}_sleeve") | np.char.startswith(seg, f"sl_{side}") | (np.char.find(seg, f"{side}_cuff") >= 0)] = k
    g[(g == -1) & ~np.char.startswith(seg, "stitch")] = 0
    E = igl.edges(f)
    for _ in range(6):
        un = np.flatnonzero(g == -1)
        if not len(un): break
        votes = np.zeros((n, 3))
        for a, b in ((E[:, 0], E[:, 1]), (E[:, 1], E[:, 0])):
            ok = g[b] >= 0
            np.add.at(votes, (a[ok], g[b][ok]), 1)
        has = votes[un].sum(1) > 0
        g[un[has]] = votes[un[has]].argmax(1)
    g[g == -1] = 0
    return g


def hem_loop(x, f):
    return min(igl.all_boundary_loop(f), key=lambda lp: x[lp, 1].mean())


def neck_loop(x, f):
    return max(igl.all_boundary_loop(f), key=lambda lp: x[lp, 1].mean())


def perim(p):
    return float(np.linalg.norm(p - np.roll(p, 1, 0), axis=1).sum())




def measure(x, f, seg, lm, ap=None):
    """ap：腋下高度（cm）。給了就用它（fix 第一輪量到後固定住）：腋下＝靠近衣身的袖子最低點，改胸寬會左右推袖子，
    「靠近衣身」的點換了一個，腋下就跳 0.45 cm、量胸的高度跟著跳，胸寬來回震盪（2026-12-16 z04 S：56.35／55.65 交替）。"""
    torso = np.array(["torso" in s for s in seg])
    if ap is None:
        ap = sm.armpit(x, seg)
    band = torso & (np.abs(x[:, 1] - (ap - sm.CHEST_BELOW_ARMPIT)) < 1.0)
    p = x[band][:, [0, 2]]
    segn = np.asarray(seg); st = np.char.startswith(segn, "stitch")
    loops = igl.all_boundary_loop(f); sl_ = {}
    for side, c in lm["肩點"].items():
        arm = np.array([s.startswith((f"{side}_sleeve", f"sl_{side}")) for s in segn])
        msk = np.any(arm[f], axis=1) | np.all(st[f], axis=1)
        cand = [lp for lp in loops if np.mean(arm[lp] | st[lp]) > 0.8 and np.sign(x[lp, 0].mean()) == np.sign(x[c, 0])]
        cuff = np.asarray(max(cand, key=lambda lp: abs(x[lp, 0].mean())))
        sl_[side] = (float(sm.surface_dist(x, f, c, cuff, msk).min()), cuff)
    # 胸寬：腋下往下 1 cm、布實際繞的長度 ÷ 2（皺褶攤平也算；開襟衫＝扣起來前襟對齊平放）。2026-12-16 前是 2.5 cm 的凸包，開襟款才用布長
    m = {"chest": sm.chest(x, f, seg, ap)[0], "chest_hull": ConvexHull(p).area / 2,
         "shoulder": sm.shoulder(x, f, seg, lm), "length": sm.length(x, f, seg, lm),
         "sleeve_left": sl_["left"][0], "sleeve_right": sl_["right"][0], "hem": perim(x[hem_loop(x, f)])}
    m["sleeve"] = (m["sleeve_left"] + m["sleeve_right"]) / 2
    ctr = (p.min(0) + p.max(0)) / 2
    return m, {k: v[1] for k, v in sl_.items()}, ap, ctr, float(np.ptp(p[:, 0]) / 2)


def fix(x, f, seg, lm, table, g, fields):
    x = x.copy(); log = []; ap0 = None
    for it in range(ITERS):
        m, cuffs, ap, ctr, hw = measure(x, f, seg, lm, ap0)
        ap0 = ap
        log.append({k: round(v, 2) for k, v in m.items()})
        if "length" in fields:
            d = table["length"] - m["length"]
            ytop = ap - 5.0; low = (g == 0) & (x[:, 1] < ytop); yh = x[g == 0, 1].min()
            x[low, 1] -= d * (ytop - x[low, 1]) / (ytop - yh)
        if "shoulder" in fields:
            d = table["shoulder"] - m["shoulder"]
            xn = np.mean([abs(x[v, 0]) for v in lm["肩頸點"].values()]); xs = np.mean([abs(x[v, 0]) for v in lm["肩點"].values()])
            wx = smooth((np.abs(x[:, 0]) - xn) / (xs - xn))
            wy = np.where(g == 0, smooth((x[:, 1] - (ap - 4)) / 3.0), 1.0)
            x[:, 0] += np.sign(x[:, 0]) * d / 2 * wx * wy
        if "sleeve" in fields:
            for k, side in ((1, "left"), (2, "right")):
                c = lm["肩點"][side]; cuff = x[cuffs[side]].mean(0)
                ax = cuff - x[c]; ax /= np.linalg.norm(ax)
                t = (x - x[c]) @ ax
                sidev = np.sign(x[:, 0]) == np.sign(x[c, 0])
                tA = t[(g == 0) & sidev].max(); tC = t[cuffs[side]].mean()
                if tC - tA < 6.0:   # 短袖＋長衣身：下襬在袖子方向上比袖口還遠，分母≈0 會越修越大（2026-12-28 i35 L）→ 只看腋下以上的衣身
                    tA = t[(g == 0) & sidev & (x[:, 1] > ap)].max()
                d = table["sleeve"] - m[f"sleeve_{side}"]
                mv = g == k
                x[mv] += (d * np.clip((t[mv] - tA) / (tC - tA), 0, None))[:, None] * ax
        if "chest" in fields:
            k = table["chest"] / m["chest"]; y0 = ap - sm.CHEST_BELOW_ARMPIT
            dy = x[:, 1] - y0
            # 量的那一圈上下 1 cm 內整段等比例；往上 CHEST_TAPER_UP、往下 14 cm 漸變到不動
            w = np.where(dy > 0, 1 - smooth((dy - 1.0) / CHEST_TAPER_UP), 1 - smooth((-dy - 1.0) / 14.0))
            t = g == 0
            x[t, 0] += (k - 1) * (x[t, 0] - ctr[0]) * w[t]
            x[t, 2] += (k - 1) * (x[t, 2] - ctr[1]) * w[t]
            s = g > 0
            x[s, 0] += (k - 1) * np.sign(x[s, 0]) * hw * w[s]
        if "hem" in fields:
            k = table["hem"] / m["hem"]; yh = x[g == 0, 1].min()
            w = 1 - smooth((x[:, 1] - yh - 2.0) / 10.0)
            hl = hem_loop(x, f); c = x[hl][:, [0, 2]].mean(0)
            t = g == 0
            x[t, 0] += (k - 1) * (x[t, 0] - c[0]) * w[t]
            x[t, 2] += (k - 1) * (x[t, 2] - c[1]) * w[t]
    m, _, _, _, _ = measure(x, f, seg, lm, ap0); log.append({k: round(v, 2) for k, v in m.items()})
    return x, m, log


def face_normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def run(batch, garments=None):
    src = SP / batch
    out = SP / f"{batch}_fix"
    bodyp = next(iter(sorted((src / "_bodies").glob("smplx_neutral_betas*_feet0.obj"))), B0)  # 這批縫衣服用的身體（只拿來查穿模）
    bv, bf = igl.read_triangle_mesh(str(bodyp))
    bv = bv * 100
    res_path = out / "結果.json"
    allres = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
    gdirs = sorted(d for d in src.iterdir() if d.is_dir() and (d.name in garments if garments else d.name.startswith("z")))
    for gdir in gdirs:
        gname = gdir.name
        for sdir in sorted((d for d in gdir.iterdir() if (d / "量測.json").exists()), key=lambda d: ORDER.index(d.name)):
            rec = json.loads((sdir / "量測.json").read_text(encoding="utf-8"))
            x, f = igl.read_triangle_mesh(str(sdir / f"{gname}_{sdir.name}.obj"))
            seg = (sdir / "segmentation.txt").read_text(encoding="utf-8").splitlines()
            lm = {k: {s: int(v) for s, v in d.items()} for k, d in rec["量測點"].items()}
            table = rec["尺寸表"]
            fields = [k for k in ("length", "shoulder", "sleeve", "chest", "hem") if table.get(k) is not None]
            g = groups(seg, f)
            x1, m1, log = fix(x, f, seg, lm, table, g, fields)
            m0 = log[0]
            E = igl.edges(f)
            l0 = np.linalg.norm(x[E[:, 0]] - x[E[:, 1]], axis=1)
            l1 = np.linalg.norm(x1[E[:, 0]] - x1[E[:, 1]], axis=1)
            r = (l1 / l0 - 1) * 100
            flip = int((np.einsum("ij,ij->i", face_normals(x, f), face_normals(x1, f)) < 0).sum())
            inside = lambda p: float(100 * (igl.fast_winding_number_for_meshes(bv, bf, p) > 0.5).mean())  # noqa: E731
            nl = neck_loop(x, f)
            stat = {"邊長變化 95%": round(float(np.percentile(np.abs(r), 95)), 2), "邊長變化最大%": round(float(np.abs(r).max()), 1),
                    "變化>5%的邊": int((np.abs(r) > 5).sum()), "翻面的三角形": flip,
                    "穿進身體%": [round(inside(x), 2), round(inside(x1), 2)],
                    "最上面那圈邊界（領口／帽緣）": [round(perim(x[nl]), 1), round(perim(x1[nl]), 1)],
                    "最大位移cm": round(float(np.linalg.norm(x1 - x, axis=1).max()), 2)}
            dst = out / gname / sdir.name
            dst.mkdir(parents=True, exist_ok=True)
            igl.write_triangle_mesh(str(dst / f"{gname}_{sdir.name}.obj"), x1, f)
            shutil.copy(sdir / "segmentation.txt", dst / "segmentation.txt")
            if (sdir / "_spec.json").exists():   # 指定領口寬（--neck-u）那批自己帶的縫線表
                shutil.copy(sdir / "_spec.json", dst / "_spec.json")
            rec["改長度前"] = rec["縫好量到"]
            rec["縫好量到"] = {**rec["縫好量到"], **{k: round(m1[k], 1) for k in ("chest", "shoulder", "length", "sleeve", "hem")}}
            rec["改長度檢查"] = stat
            (dst / "量測.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            allres[f"{gname} {sdir.name}"] = {"尺寸表": table, "改前": m0, "改後": {k: round(v, 2) for k, v in m1.items()},
                                              "每輪": log, "檢查": stat}
            err0 = "  ".join(f"{k} {m0[k] - table[k]:+.1f}" for k in fields)
            err1 = "  ".join(f"{k} {m1[k] - table[k]:+.1f}" for k in fields)
            print(f"[{gname} {sdir.name}] 改前 {err0}｜改後 {err1}｜邊長變化 95% {stat['邊長變化 95%']}%、"
                  f"最大 {stat['邊長變化最大%']}%、翻面 {flip}、穿進身體 {stat['穿進身體%'][1]}%", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(allres, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    args = sys.argv[1:]
    batch = "_batch"
    if "--batch" in args:
        i = args.index("--batch")
        batch = args[i + 1]
        del args[i:i + 2]
    run(batch, set(args) or None)
