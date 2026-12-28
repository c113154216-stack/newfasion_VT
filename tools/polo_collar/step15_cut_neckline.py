# -*- coding: utf-8 -*-
r"""POLO 第 15 步：在衣身上裁出前領口（照真實做法：先裁好領口、做門襟，最後才上領子）。

為什麼要裁：縫合沒有重力，縫的時候整件被帶上肩膀，前領口跟著被帶到喉嚨上（z04 M 前中心 147.6 cm，
  鎖骨中間約 142.5 cm）。真的衣服前領口裁得比較低，加上重力，會停在鎖骨中間（參考照片）。
  試過整件重力、固定肩線只垂衣身、拿掉舊領子再縫，前領都只降 1～3 cm（flows/size_chart/experiments/、drape_neck.py）。
  裁出來的是「版型夠深＋重力垂下來」最後停的位置；下垂的弧度、小皺褶要等物理模擬。
做法：
  1. 拿掉 GarmentCode 的舊領子（之後上我們自己的 POLO 領）。
  2. 鎖骨中間的高度：身體正中線前緣，下巴和胸口之間最凹的地方（不寫死）。
  3. 新的前領口線：兩側從頸側點附近開始、像圓領一樣往前中心彎下去（拋物線），前中心落在鎖骨中間；
     只在前半（頸側點的前面）、而且只會比原本的領口低。後領和兩側不動。
  4. 沿這條線剪開：每個頂點算「在線的上面還是下面」，被線穿過的三角形在交點切開，線以上的布拿掉。
     切點的標籤：兩端共有的縫線標籤（前中心縫線上的切點還是前中心縫線），沒有就用留下那端的。
  5. 新的領口順序存成 neck_loop.json，衣身放在 output/spec_to_pattern/_polo_cut/z04/M/，
     之後的步驟把 neck.BATCH 設成 "_polo_cut" 就會讀這件。量測檔照抄（量測是 _batch 那件，這裡只改外觀）。

執行（newfashion_VT 根目錄）：
  .venv\Scripts\python tools\polo_collar\step15_cut_neckline.py
"""
import json
import shutil
import sys
from pathlib import Path

import igl
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from neck import ROOT, clean_neck_faces, snp_points, fix_flat_triangles, load_garment, neck_loop, old_collar_faces, spec_path, stitch_pairs  # noqa: E402
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
import render_textured as rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
CODE, SIZE = "z04", "M"
SRC, DST = "_batch", "_polo_cut"
CF_ABOVE_ARG = WIDEN_ARG = None
NO_CUT = False
V_Y = None
for _a in sys.argv[1:]:   # 例：--src=_polo_base/u0.0 --dst=_polo_cut（POLO 用的衣身可以換成領口改窄重縫的那件）
    if _a.startswith("--src="):
        SRC = _a.split("=", 1)[1]
    elif _a.startswith("--dst="):
        DST = _a.split("=", 1)[1]
    elif _a.startswith("--cf-above-notch="):   # 前中心比鎖骨中間高幾公分（預設 2）
        CF_ABOVE_ARG = float(_a.split("=", 1)[1])
    elif _a == "--no-cut":   # 2026-12-08（使用者）：不往下剪，只拿掉舊領子、找出領口（前領口留在縫好的高度）
        NO_CUT = True
    elif _a.startswith("--code="):     # 2026-12-08：別件 POLO，例：--code=h04（衣身要先放在 <src>/<code>/<號>/）
        CODE = _a.split("=", 1)[1]
    elif _a.startswith("--size="):     # 例：--size=S（預設 M）
        SIZE = _a.split("=", 1)[1]
    elif _a.startswith("--v="):        # 2026-12-28：古巴領：前面剪成 V 口，數字＝V 尖的高度（cm，例 136.5＝鎖骨中間往下 6 公分）
        V_Y = float(_a.split("=", 1)[1])
    elif _a.startswith("--widen="):
        WIDEN_ARG = float(_a.split("=", 1)[1])
FIT_CF = "--fit-cf" in sys.argv
CF_BELOW_NOTCH = -2.0  # 前中心比鎖骨中間低多少（cm）；負的＝比較高。綠色 POLO 照片：兩個領座在第一顆扣子上方碰在一起，比鎖骨中間高一點
SNAP = 0.2             # 離線不到這麼近的頂點直接當成在線上（避免切出很細的三角形）
BODY_F = None
BLEND_CM = 0.6          # 新裁的線接回原本領口的圓角大小（平滑取最小值的寬度，cm）
MIN_SEG = 0.6          # 領口上相鄰兩點至少隔多遠（太近的切點合併）
SHAPE_P = 2.0          # 領口底的形狀：2＝圓底（拋物線）、1＝尖底（V）。試過 1.15：兩端領座從兩側斜著往前中心靠，撞得更厲害、纏成一團
WIDEN = 1.6            # 新領口線往兩側延伸到頸側點的幾倍：越大 U 越緩（太陡的話領座在兩側會往前中心橫著長、兩端撞在一起）
MIN_CUT = 0.3          # 新線比原本領口低不到這麼多的地方不剪（頸側點附近）


def jugular_notch(bv):
    """身體正中線（|x|＜0.8 cm）前緣：每個高度最前面的 z；下巴和胸口之間最凹的地方。回傳 (高度, z)。"""
    # 從正前方（x＝0）水平往後射線，第一個碰到身體的點＝那個高度的前緣（網格的點在正中線上很稀疏，直接挑點會挑到背面）
    bf = BODY_F
    ys = np.arange(136.0, 150.0, 0.25)
    zs = []
    for y in ys:
        hits = igl.ray_mesh_intersect(np.array([0.0, y, 60.0]), np.array([0.0, 0.0, -1.0]), bv, bf)
        zs.append(60.0 - min(h[4] for h in hits) if hits else np.nan)
    zs = np.array(zs)
    k = int(np.nanargmin(zs))
    return float(ys[k]), float(zs[k])


def cut_levelset(x, f, s, seg):
    """留下 s ≥ 0 的那一側。被 0 等值線穿過的三角形在交點切開（交點同一條邊共用一個新頂點）。
    回傳 (新頂點, 新三角形, 新標籤)；舊的頂點都保留（沒用到的就沒有三角形）。"""
    pts, labels = [x], list(seg)
    new_id, n = {}, len(x)

    def split(a, b):
        nonlocal n
        # 留下那端剛好在線上（s＝0）時，交點就是它自己，不要再多切一個疊在同一位置的新點
        if s[a] == 0:
            return a
        if s[b] == 0:
            return b
        key = (min(a, b), max(a, b))
        if key not in new_id:
            t = s[a] / (s[a] - s[b])
            pts.append((x[a] + t * (x[b] - x[a]))[None])
            common = set(seg[a].split(",")) & set(seg[b].split(","))
            keep = a if s[a] >= 0 else b
            labels.append(",".join(sorted(common)) if common else seg[keep])
            new_id[key] = n
            n += 1
        return new_id[key]

    out = []
    for tri in f:
        inside = s[tri] >= 0
        if inside.all():
            out.append(tri)
            continue
        if not inside.any():
            continue
        poly = []
        for i in range(3):
            a, b = tri[i], tri[(i + 1) % 3]
            if s[a] >= 0:
                poly.append(a)
            if (s[a] >= 0) != (s[b] >= 0):
                poly.append(split(a, b))
        poly = [v for i, v in enumerate(poly) if v != poly[i - 1]]   # 去掉重複的點（在線上的頂點會被加兩次）
        for i in range(1, len(poly) - 1):
            out.append([poly[0], poly[i], poly[i + 1]])
    return np.vstack(pts), np.array(out, dtype=np.int64), labels


def walk_boundary(x, f, pts):
    """沿開口邊走一圈：只走兩端都在 pts 裡的開口邊。遇到岔路（捏在一點）選轉彎最小的；回傳頂點順序。"""
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    bnd = [tuple(r) for r in u[c == 1] if r[0] in pts and r[1] in pts]
    nb = {}
    for a, b in bnd:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    start = max(nb, key=lambda v: x[v, 2])        # 最前面的點開始（前中心附近）
    order, used = [start], set()
    prev, cur = None, start
    while True:
        cand = [w for w in nb[cur] if (min(cur, w), max(cur, w)) not in used]
        if not cand:
            break
        if prev is None or len(cand) == 1:
            nxt = cand[0]
        else:
            d0 = x[cur] - x[prev]
            d0 /= np.linalg.norm(d0) + 1e-12
            nxt = max(cand, key=lambda w: float(np.dot(d0, (x[w] - x[cur]) / (np.linalg.norm(x[w] - x[cur]) + 1e-12))))
        used.add((min(cur, nxt), max(cur, nxt)))
        if nxt == start:
            break
        order.append(nxt)
        prev, cur = cur, nxt
    return np.array(order)


def main():
    global CF_BELOW_NOTCH, WIDEN
    if CF_ABOVE_ARG is not None:
        CF_BELOW_NOTCH = -CF_ABOVE_ARG
    if WIDEN_ARG is not None:
        WIDEN = WIDEN_ARG
    x, f, seg, stitches = load_garment(CODE, SIZE, SRC)
    f = f[~old_collar_faces(f, seg, stitches)]
    f, n_clean = clean_neck_faces(x, f)   # 領口邊界捏在一點上的三角形（尖刺、蝴蝶結）
    _, loop, _, _, cb = neck_loop(CODE, SIZE, SRC)
    src = ROOT / "output" / "spec_to_pattern" / SRC / CODE / SIZE
    if (src / "量測.json").exists():
        m = json.loads((src / "量測.json").read_text(encoding="utf-8"))
        snp = [m["量測點"]["肩頸點"][k] for k in ("left", "right")]
    else:   # 沒有尺寸表量測的衣服（2026-12-08 h04）：頸側點＝前後片領口縫線交會的點（neck.snp_points）
        snp = snp_points(CODE, SIZE, SRC)
        print(f"沒有量測檔：頸側點用前後片領口縫線交會點 {snp}（高 {x[snp[0], 1]:.1f}／{x[snp[1], 1]:.1f} cm、"
              f"離前中心 {x[snp[0], 0] - x[loop[0], 0]:+.1f}／{x[snp[1], 0] - x[loop[0], 0]:+.1f} cm）")
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    bv = BV * 100
    global BODY_F
    BODY_F = np.asarray(BF, dtype=np.int64)
    notch_y, notch_z = jugular_notch(bv)
    cfx = x[loop[0], 0]
    x_snp = float(np.mean(np.abs(x[snp, 0] - cfx)))
    y_snp = float(np.mean(x[snp, 1]))
    z_snp = float(np.mean(x[snp, 2]))
    y_cf = notch_y - CF_BELOW_NOTCH if V_Y is None else V_Y
    if FIT_CF:   # 高領：裁線最低點就放在前中心縫線上最接近的頂點（不然那點比兩旁高 0.7 cm，筒子前面會翹一個尖）
        cid = next(f"stitch_{i}" for i, p, q in stitch_pairs(stitches) if {p, q} == {"left_ftorso", "right_ftorso"})
        used_ = np.unique(f)
        sm_ = np.array([v for v in used_ if cid in seg[v].split(",")])
        y_cf = float(x[sm_[np.argmin(np.abs(x[sm_, 1] - y_cf))], 1])
    H = y_snp - y_cf
    # 原本前領口的高度（照 x 內插），新的線＝min(原本, 橢圓)
    fr = loop[x[loop, 2] > z_snp]
    order = np.argsort(x[fr, 0])
    fx_, fy_ = x[fr[order], 0], x[fr[order], 1]

    def y_new(px):
        if V_Y is not None:   # V 口：照 MUJI 開領襯衫穿著照量的翻折線（V 尖往上 2.9／5.1／7.6／10.3 cm 處，離中心 2.1／3.7／5.3／5.9 cm）
            u = np.abs(px - cfx) / 6.0
            orig = np.interp(px, fx_, fy_)
            return np.minimum(orig, V_Y + (y_snp + 0.5 - V_Y) * u ** 1.5), orig
        # 拋物線：前中心最低、到 WIDEN×頸側點的地方回到頸側點高度；接近兩側時是斜的（橢圓在兩側會變垂直、接回原本領口時有折角）
        u = np.clip((px - cfx) / (WIDEN * x_snp), -1, 1)
        par = y_snp - H * (1 - np.abs(u) ** SHAPE_P)
        orig = np.interp(px, fx_, fy_)
        # 平滑的取最小值：新裁的線和原本領口交會的地方磨成圓角（硬取 min 會留一個尖角，
        # 翻領外緣離領口還有幾公分，尖角那裡會擠出折角）。結果一樣只會比原本低。
        k = BLEND_CM
        sm = -k * np.logaddexp(-orig / k, -par / k)
        return sm, orig

    s = np.full(len(x), 1e3)
    front = (x[:, 2] > z_snp) & (np.abs(x[:, 0] - cfx) < WIDEN * x_snp)
    yn, yc = y_new(x[front, 0])
    val = yn - x[front, 1]
    val[(yc - yn) < MIN_CUT] = 1e3
    s[front] = val
    s[np.abs(s) < SNAP] = 0.0
    if NO_CUT:
        s[:] = 1e3   # 全部留著
    # 裁線一定要通過前中心縫線上的一個點：不然切點可能落在斜邊上、沒有前中心縫線的標籤，
    # 後面「剪開口」找不到前中心（領口改窄重縫的衣身就遇到）。取縫線上最接近目標高度的點，讓它剛好在線上。
    cf_id = next(f"stitch_{i}" for i, p, q in stitch_pairs(stitches) if {p, q} == {"left_ftorso", "right_ftorso"})
    cb_id = next(f"stitch_{i}" for i, p, q in stitch_pairs(stitches) if {p, q} == {"left_btorso", "right_btorso"})
    used = np.zeros(len(x), bool)
    used[np.unique(f)] = True
    seam = np.flatnonzero(used & np.array([cf_id in t.split(",") for t in seg]))
    if s[seam].min() < 0:   # 前中心有被裁到
        y_target = float(y_new(np.array([cfx]))[0][0])
        k = seam[np.argmin(np.abs(x[seam, 1] - y_target))]
        s[k] = 0.0
        s[seam[x[seam, 1] > x[k, 1]]] = np.minimum(s[seam[x[seam, 1] > x[k, 1]]], -SNAP)
        s[seam[x[seam, 1] < x[k, 1]]] = np.maximum(s[seam[x[seam, 1] < x[k, 1]]], SNAP)
    x2, f2, seg2 = cut_levelset(x, f, s, seg)

    # 新的領口：含後中心那點的邊界圈；從前中心（前中心縫線上、最前面那點）出發往 +x
    # 領口：沿著領口附近的開口邊一條一條走成一圈（邊界可能在交會點「捏」在一點，igl 的邊界圈會被拆成好幾小段）。
    # 不用「從上往下看依角度排序」：前面有些點從上面看角度幾乎一樣、高度不同，會被排成上下來回的鋸齒，領子跟著折
    loops = [np.array(l) for l in igl.all_boundary_loop(f2)]
    top = x2[np.unique(f2), 1].max()
    neck_pts = np.unique(np.concatenate([l for l in loops if x2[l, 1].mean() > top - 15 and abs(x2[l, 0].mean() - cfx) < 20]))
    lp = walk_boundary(x2, f2, set(neck_pts.tolist()))
    on_cf = [k for k, v in enumerate(lp) if cf_id in seg2[v].split(",")]
    k0 = max(on_cf, key=lambda k: x2[lp[k], 2])
    lp = np.roll(lp, -k0)
    if x2[lp[1], 0] < x2[lp[0], 0]:
        lp = np.r_[lp[0], lp[1:][::-1]]
    cbk = next(k for k, v in enumerate(lp) if cb_id in seg2[v].split(","))

    # 合併太近的切點：剪的時候線剛好擦過頂點附近，會切出幾乎重疊的點（邊長≈0，領子照領口每一段切欄，會擠成一團）。
    # 沿領口走一圈，和上一個留下的點距離不到 MIN_SEG 的「切點」併到上一點（前中心、後中心保留）。
    n_old = len(x)
    keep, merge = [lp[0]], {}
    for k, v in enumerate(lp[1:], start=1):
        last = keep[-1]
        if np.linalg.norm(x2[v] - x2[last]) < MIN_SEG and k != cbk:
            if v >= n_old:
                merge[v] = last
                continue
            if last >= n_old and last != lp[0] and last != lp[cbk]:
                merge[last] = v
                keep[-1] = v
                continue
        keep.append(v)
    if len(keep) > 2 and np.linalg.norm(x2[keep[-1]] - x2[keep[0]]) < MIN_SEG and keep[-1] >= n_old:
        merge[keep.pop()] = keep[0]
    if merge:
        f2 = np.vectorize(lambda v: merge.get(v, v))(f2)
        f2 = f2[(f2[:, 0] != f2[:, 1]) & (f2[:, 1] != f2[:, 2]) & (f2[:, 0] != f2[:, 2])]
    lp = np.array(keep)
    cbk = int(np.flatnonzero(lp == next(v for v in lp if cb_id in seg2[v].split(",")))[0])
    # 被壓成一條線的三角形（三點排成一直線）：翻最長那條邊（2026-12-07）
    f2, n_flat = fix_flat_triangles(x2, f2)
    if n_flat:
        print(f"壓成一條線的三角形：{n_flat} 個（翻邊修好）")
    print(f"合併太近的切點：{len(merge)} 個；領口剩 {len(lp)} 點，最短一段 "
          f"{np.linalg.norm(np.diff(x2[np.r_[lp, lp[0]]], axis=0), axis=1).min():.2f} cm")

    dst = ROOT / "output" / "spec_to_pattern" / DST / CODE / SIZE
    dst.mkdir(parents=True, exist_ok=True)
    igl.write_triangle_mesh(str(dst / f"{CODE}_{SIZE}.obj"), x2, f2)
    (dst / "segmentation.txt").write_text("\n".join(seg2), encoding="utf-8")
    if (src / "量測.json").exists():   # 依尺寸表打版的才有（別件 POLO 沒有）
        shutil.copy(src / "量測.json", dst / "量測.json")
    sp_src = spec_path(src, CODE, SIZE)   # 重縫的衣身有自己的縫線表（編號跟著那次 build），一起帶過去
    if sp_src.name == "_spec.json":
        shutil.copy(sp_src, dst / "_spec.json")
    else:
        (dst / "_spec.json").unlink(missing_ok=True)
    (dst / "neck_loop.json").write_text(json.dumps({"loop": lp.tolist(), "cb": cbk}), encoding="utf-8")

    p = x2[lp]
    L = float(np.linalg.norm(np.diff(np.r_[p, p[:1]], axis=0), axis=1).sum())
    L0 = neck_loop(CODE, SIZE, SRC)[3]
    sd = igl.signed_distance(x2[[lp[0], lp[0]]] / 100, BV, np.asarray(BF, dtype=np.int64))[0][0] * 100
    print(f"鎖骨中間：高 {notch_y:.1f} cm（身體前緣 z {notch_z:.1f}）｜頸側點高 {y_snp:.1f}、離前中心 {x_snp:.1f} cm")
    print(f"前中心：{x[loop[0], 1]:.1f} → {x2[lp[0], 1]:.1f} cm（前領深 {y_snp - x[loop[0], 1]:+.1f} → {y_snp - x2[lp[0], 1]:+.1f}），離身體 {sd:.1f} cm")
    print(f"領口一圈 {L0:.1f} → {L:.1f} cm；三角形 {len(f)} → {len(f2)}、新增切點 {len(x2) - len(x)} 個")

    # 圖：剪之前／之後，正面、側面
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.6))
    for ax, (title, P, F_, lp_) in zip(axes, [("剪之前｜正面", x, f, loop), ("剪之後｜正面", x2, f2, lp),
                                              ("剪之前｜側面", x, f, loop), ("剪之後｜側面", x2, f2, lp)]):
        yaw = 0 if "正面" in title else -90
        cam = rt.Camera(yaw=yaw, pitch=5)
        q = cam.R @ np.array([cfx, notch_y + 1, 0]) / 100
        cam = rt.Camera(yaw=yaw, pitch=5, window=(q[0] - 0.13, q[0] + 0.13, q[1] - 0.1, q[1] + 0.12), px_per_m=1500)
        sc = rt.Scene(cam)
        sc.add_body()
        sc.add_mesh(P / 100, F_, color=(0.62, 0.64, 0.70))
        ax.imshow(sc.image(ao=0.6))
        q2 = cam.project(P[np.r_[lp_, lp_[0]]] / 100 + cam.view * 0.003)
        ax.plot(q2[:, 0], q2[:, 1], c="#d7191c", lw=1.5)
        n2 = cam.project(np.array([[cfx, notch_y, notch_z + 0.3]]) / 100 + cam.view * 0.01)[0]
        ax.scatter(n2[0], n2[1], s=40, c="#2f6fd6", zorder=5)
        ax.set_title(title, fontsize=14)
        ax.axis("off")
    fig.suptitle(f"{CODE} POLO {SIZE}：前領口裁到鎖骨中間（藍點，{notch_y:.1f} cm）；紅線＝領口", fontsize=15)
    fig.tight_layout()
    png = ROOT / "output" / "polo_collar" / f"step15_cut_neckline{DST.replace('/', '_').replace('_polo_cut', '')}{'' if CODE == 'z04' else '_' + CODE}{'' if SIZE == 'M' else '_' + SIZE}.png"
    fig.savefig(png, dpi=90)
    print("圖：", png)


if __name__ == "__main__":
    main()
