# -*- coding: utf-8 -*-
r"""縫好的衣服「掛在肩膀上、衣身受重力往下垂」：讓前領口照版片的長度自然垂下來。

問題：z04 M 版片前領深 6.2 cm，縫好後前中心反而比頸側點高 1 cm、頂在喉嚨上（照片裡的 POLO 前領垂到鎖骨中間）。
  之前查過（docs/筆記_袖子偏短與縮口.md 八）：衣服本來就該掛在肩膀上；拉回原高度（anchor_y）幾乎沒用。
  差別在「領口那段沒有往下垂」：真的衣服領口一圈比脖子大，前面那段靠重量垂下來；縫合沒有重力，就停在縫的時候被帶到的地方。
  整件加重力（flows/size_chart/experiments/sew_gravity_neck.py）不行：縫合沒有摩擦力，袖子從水平的手臂上滑掉、整件掉下去。
做法：肩線和袖子（含袖口、袖籠）固定不動，等於代替摩擦力把衣服掛在肩膀上；只有衣身（含舊領子）受重力往下。
  每條邊盡量維持縫好時的長度（拉長、壓短超過 2% 時權重 100，同 sew.py 的交付縫法），加一點彎曲、不能進身體。
  前領垂多少由版片長度決定，不是我們給的；垂完照實重量。

執行（newfashion_VT 根目錄）：
  .venv\Scripts\python tools\polo_collar\drape_neck.py [重力值…，預設 0.02 0.05 0.1]
"""
import json
import sys
from pathlib import Path

import igl
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from neck import ROOT, load_garment, neck_loop, stitch_pairs  # noqa: E402
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
sys.path.insert(0, str(ROOT / "flows" / "body_fit"))
import render_textured as rt  # noqa: E402
from sew import mesh_edges, push_out  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
LIMIT, LIMIT_W = 0.02, 100.0   # 同交付縫法：拉長／壓短超過 2% 時邊變硬
BEND = 1.0
BODY_W = 10.0
MARGIN = 0.3
ITERS = 300
MAX_STEP = 0.5


def hang_points(x, seg, stitches):
    """固定不動的點：肩線（前後片在肩上的縫）、袖子、袖口（含袖籠縫上的點）。"""
    tags = [set(t.split(",")) for t in seg]
    shoulder = set()
    for i, p, q in stitch_pairs(stitches):
        if {p.replace("left_", "").replace("right_", ""), q.replace("left_", "").replace("right_", "")} == {"ftorso", "btorso"}:
            ids = [v for v, t in enumerate(tags) if f"stitch_{i}" in t]
            if ids and x[ids, 1].min() > x[:, 1].max() - 15:   # 肩上那條（另一條是側縫）
                shoulder.add(f"stitch_{i}")
    sleeve_st = {f"stitch_{i}" for i, p, q in stitch_pairs(stitches) if "sleeve" in p + q or "cuff" in p + q}
    fixed = np.array([("sleeve" in seg[v] or "cuff" in seg[v] or bool(tags[v] & shoulder) or bool(tags[v] & sleeve_st))
                      for v in range(len(x))])
    return fixed, sorted(shoulder)


def drape(x, f, fixed, g, body, bend=BEND, bend_mode="keep"):
    """固定 fixed 的點，其他點受重力 g 往下，找平衡。回傳新位置。
    bend_mode："keep"＝拉普拉斯盡量等於垂之前（維持目前的形狀，會把頂在喉嚨的形狀鎖住）；
              "flat"＝拉普拉斯盡量等於 0（相對於平的布，和 sew.py 的 bend 一樣）。"""
    n = len(x)
    e = mesh_edges(f)
    m = len(e)
    A = sp.csr_matrix((np.tile([1.0, -1.0], m), (np.repeat(np.arange(m), 2), e.ravel())), shape=(m, n))
    rest = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)
    adj = sp.csr_matrix((np.ones(2 * m), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n))
    Lap = sp.identity(n) - sp.diags(1.0 / np.maximum(np.asarray(adj.sum(1)).ravel(), 1)) @ adj
    lap0 = Lap @ x if bend_mode == "keep" else np.zeros_like(x)
    free = np.flatnonzero(~fixed)
    fx = np.flatnonzero(fixed)
    bv, bf = body
    bn = igl.per_face_normals(bv, bf, np.array([0.0, 0.0, 1.0]))
    y = x.copy()
    w = np.ones(m)
    for _ in range(ITERS):
        d = A @ y
        ln = np.linalg.norm(d, axis=1)
        ratio = ln / np.maximum(rest, 1e-9) - 1
        w = np.where(np.abs(ratio) > LIMIT, LIMIT_W, 1.0)
        d *= (rest / np.maximum(ln, 1e-9))[:, None]
        b = A.T @ (w[:, None] * d) + bend * Lap.T @ lap0
        b[:, 1] -= g
        tgt = push_out(y.copy(), bv, bf, bn, MARGIN)
        hit = np.any(tgt != y, axis=1) * BODY_W
        b += hit[:, None] * tgt
        Q = (A.T @ sp.diags(w) @ A + bend * Lap.T @ Lap + sp.diags(hit)).tocsr()
        Qff = Q[free][:, free].tocsc()
        rhs = b[free] - Q[free][:, fx] @ y[fx]
        solve = factorized(Qff)
        yf = np.column_stack([solve(rhs[:, k]) for k in range(3)])
        step = yf - y[free]
        s = np.linalg.norm(step, axis=1, keepdims=True)
        y[free] += step * np.minimum(1.0, MAX_STEP / np.maximum(s, 1e-9))
    return y


def neck_depths(x, code="z04", size="M"):
    """前／後領深（頸側點平均高度 − 前／後中心高度）、前中心離身體。"""
    _, loop, _, L, cb = neck_loop(code, size)
    m = json.loads((ROOT / "output" / "spec_to_pattern" / "_batch" / code / size / "量測.json").read_text(encoding="utf-8"))
    snp = [m["量測點"]["肩頸點"][k] for k in ("left", "right")]
    ys = float(np.mean(x[snp, 1]))
    return ys - x[loop[0], 1], ys - x[loop[cb], 1], np.linalg.norm(np.diff(x[np.r_[loop, loop[0]]], axis=0), axis=1).sum()


if __name__ == "__main__":
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    bend, mode = float(opts.get("bend", BEND)), opts.get("mode", "keep")   # 例：--bend=0.05 --mode=flat
    values = [float(a) for a in sys.argv[1:] if not a.startswith("--")] or [0.02, 0.05, 0.1]
    print(f"彎曲：{mode}，權重 {bend}")
    x, f, seg, stitches = load_garment("z04", "M")
    if "--keep-old-collar" not in sys.argv:
        # POLO 流程會先拿掉 GarmentCode 的舊領子（一圈套在脖子上的布，會把領口撐住），這裡也先拿掉再垂
        from neck import old_collar_faces
        f = f[~old_collar_faces(f, seg, stitches)]
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    body = (BV * 100, np.asarray(BF, dtype=np.int64))
    f_full = load_garment("z04", "M")[1]   # 量測用完整的三角形（舊領子的點不動，量法和 _batch 一樣）
    fixed, shoulder = hang_points(x, seg, stitches)
    print(f"固定：肩線 {shoulder}、袖子／袖口／袖籠，共 {fixed.sum()} 點；會動 {(~fixed).sum()} 點")
    sys.path.insert(0, str(ROOT / "flows" / "size_chart"))
    import spec_batch as sb  # noqa: E402  （量測用；import 時會切到 GarmentCodeRC 目錄）
    import spec_measure as smeas  # noqa: E402
    lm = smeas.landmarks(ROOT / "output" / "chatgarment" / "specb_z04_M", "specb_z04_M")
    out = ROOT / "output" / "polo_collar" / "drape"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for g in [0.0] + values:
        y = x if g == 0 else drape(x, f, fixed, g, body, bend, mode)
        fd, bd, L = neck_depths(y)
        m3 = sb.measure_3d(y, f_full, seg, lm)
        sd = igl.signed_distance(y, *body)[0]
        el = np.linalg.norm(y[mesh_edges(f)[:, 0]] - y[mesh_edges(f)[:, 1]], axis=1) / np.linalg.norm(
            x[mesh_edges(f)[:, 0]] - x[mesh_edges(f)[:, 1]], axis=1) - 1
        rows.append((g, fd, bd, L, m3, (sd < 0).sum(), el.max(), -el.min(), y[:, 1].min()))
        if g:
            igl.write_triangle_mesh(str(out / f"z04_M_drape_{mode}{bend}_g{g}.obj"), y, f)
    print("| 重力 | 前領深 | 後領深 | 領口一圈 | 胸寬 | 肩寬 | 衣長 | 袖長 | 下襬最低 | 在身體裡 | 邊最多拉長／壓短 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for g, fd, bd, L, m3, nin, smax, cmax, ylow in rows:
        print(f"| {'縫好（不垂）' if g == 0 else g} | {fd:+.1f} | {bd:+.1f} | {L:.1f} | {m3['chest']:.1f} | {m3['shoulder']:.1f} | "
              f"{m3['length']:.1f} | {m3['sleeve']:.1f} | {ylow:.1f} | {nin} | {smax * 100:.0f}%／{cmax * 100:.0f}% |")
    print("| 尺寸表 | POLO 約 7–9 | 約 2 |  | 58 | 60 | 60 | 54 |  |  |  |")
