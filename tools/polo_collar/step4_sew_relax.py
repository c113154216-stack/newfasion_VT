# -*- coding: utf-8 -*-
"""POLO 領 第 4 步：把領子跟衣服縫成一塊，再讓領子自己找平衡（放鬆）。

1. 縫成一塊：領子下緣的「欄」改成剛好落在衣服領口的頂點上（每兩個領口點之間再插 1 欄，間距約 1 cm），
   落在領口頂點上的那幾個領子點直接用衣服的頂點（同一個編號）→ 兩塊網格真的接在一起。
   領子繞滿整圈，兩端都接在前中心那個領口點上（第 6 步剪開後，一端接左前片、一端接右前片）。
2. 放鬆：和 flows/body_fit/sew.py 同一種「局部－全域」解法，但領子下緣固定不動（縫在衣服上），只動領子：
     每條邊盡量回到攤平時的長度（第 2 步的布條）
     ＋ 彎曲：盡量保持第 3 步擺好的彎折形狀（不然翻折線會被抹平、領子攤開）
     ＋ 兩層布之間的間隔：領片每一排和它正下方的領座那排保持第 3 步的距離（布的厚度，避免兩層穿過去）
     ＋ 不能進身體（同 sew.push_out）
   sew.py 沒有「某些點固定」的功能，所以這裡另外寫一個小的版本。
3. 順便畫出門襟和鈕扣的預定位置（估計值），看領子會不會蓋到鈕扣。

執行（newfashion_VT 根目錄）：
  .venv\\Scripts\\python tools\\polo_collar\\step4_sew_relax.py
"""
import sys
from pathlib import Path

import igl
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from neck import ROOT, load_garment, neck_loop, old_collar_faces  # noqa: E402
from step2_reference_collar import STAND, reference_collar  # noqa: E402
from step3_place_collar import place  # noqa: E402
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
sys.path.insert(0, str(ROOT / "flows" / "body_fit"))
import render_textured as rt  # noqa: E402
from sew import mesh_edges, push_out  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
OUT = ROOT / "output" / "polo_collar"

SUB = 2            # 每兩個領口點之間切成幾段（2 → 領子欄距約 1 cm）
BEND = 2.0         # 保持彎折形狀的權重
SPACER = 5.0       # 兩層布間隔的權重
BODY_W = 10.0      # 推出身體的權重（同 sew.py）
MARGIN = 0.3       # 離身體表面至少幾公分
ITERS = 300
MAX_STEP = 0.5     # 每輪每點最多動幾公分
# 門襟與鈕扣（估計的常見尺寸，之後可以量真的 POLO 再改）
PLACKET_W = 4.0    # 門襟寬（照 z04 商品照估）
PLACKET_LEN = 14.0
BUTTONS = (2.0, 8.0)  # 鈕扣在領口縫線下方幾公分（沿布面）


def relax(pos, faces, v, rest, fixed, body):
    """固定 fixed 的點，其他點找平衡。回傳新位置。"""
    n = len(pos)
    edges = mesh_edges(faces)
    m = len(edges)
    A = sp.csr_matrix((np.tile([1.0, -1.0], m), (np.repeat(np.arange(m), 2), edges.ravel())), shape=(m, n))
    # 彎曲：拉普拉斯 L x 盡量等於擺好時的 L x0（保持原本的彎折，不是壓平）
    adj = sp.csr_matrix((np.ones(2 * m), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(n, n))
    Lap = sp.identity(n) - sp.diags(1.0 / np.asarray(adj.sum(1)).ravel()) @ adj
    # 兩層布的間隔：領片第 k 排 ↔ 領座第 −k 排（同一欄），保持擺好時的距離
    rows = np.unique(v)
    fold = int(np.flatnonzero(np.isclose(rows, STAND))[0])
    grid = np.arange(n).reshape(len(rows), -1)
    sp_pairs = np.vstack([np.c_[grid[fold + k], grid[fold - k]] for k in range(1, min(fold, len(rows) - 1 - fold) + 1)])
    S = sp.csr_matrix((np.tile([1.0, -1.0], len(sp_pairs)), (np.repeat(np.arange(len(sp_pairs)), 2), sp_pairs.ravel())),
                      shape=(len(sp_pairs), n))
    sp_rest = np.linalg.norm(pos[sp_pairs[:, 0]] - pos[sp_pairs[:, 1]], axis=1)

    Q0 = (A.T @ A + BEND * Lap.T @ Lap + SPACER * S.T @ S).tocsr()
    lap0 = Lap @ pos
    free = np.setdiff1d(np.arange(n), fixed)
    bv, bf = body
    bn = igl.per_face_normals(bv, bf, np.array([0.0, 0.0, 1.0]))
    x = pos.copy()
    for _ in range(ITERS):
        d = A @ x
        d *= (rest / np.maximum(np.linalg.norm(d, axis=1), 1e-9))[:, None]
        e = S @ x
        e *= (sp_rest / np.maximum(np.linalg.norm(e, axis=1), 1e-9))[:, None]
        b = A.T @ d + BEND * Lap.T @ lap0 + SPACER * S.T @ e
        target = push_out(x.copy(), bv, bf, bn, MARGIN)
        hit = np.any(target != x, axis=1) * BODY_W
        b += hit[:, None] * target
        Q = (Q0 + sp.diags(hit)).tocsr()
        Qff = Q[free][:, free].tocsc()
        rhs = b[free] - Q[free][:, fixed] @ x[fixed]
        solve = factorized(Qff)
        xf = np.column_stack([solve(rhs[:, k]) for k in range(3)])
        step = xf - x[free]
        ln = np.linalg.norm(step, axis=1, keepdims=True)
        x[free] += step * np.minimum(1.0, MAX_STEP / np.maximum(ln, 1e-9))
    return x


def surface_down(x, f, x0, y_top, dists):
    """在衣服前面、x＝x0 的切線上，從高度 y_top 沿布面往下走 dists 公分，回傳那些點。"""
    pts = []
    for t in f:
        p = x[t]
        s = p[:, 0] - x0
        q = [p[a] + s[a] / (s[a] - s[b]) * (p[b] - p[a]) for a, b in ((0, 1), (1, 2), (2, 0)) if (s[a] > 0) != (s[b] > 0)]
        pts += q
    pts = np.array(pts)
    pts = pts[(pts[:, 2] > 0) & (pts[:, 1] <= y_top + 0.5)]
    pts = pts[np.argsort(-pts[:, 1])]
    # 同高度可能有前後兩層（領口附近），每 0.5 cm 高度只留最前面那個
    keep, last = [], None
    for p in pts:
        if last is None or last[1] - p[1] > 0.3:
            keep.append(p)
            last = p
    keep = np.array(keep)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(keep, axis=0), axis=1))]
    return np.array([[np.interp(dd, arc, keep[:, k]) for k in range(3)] for dd in dists])


def collar_relaxed(code=None, size=None):
    """第 3 步擺好、第 4 步放鬆的 POLO 領。回傳 dict：
    x 衣服頂點、loop 領口、i0/i1 領子兩端在 loop 的位置、cols 每欄弧長、pos 放鬆前、new 放鬆後、cf 領子三角形、vv 每點的 v、nu 欄數。"""
    x, loop, s, L, _ = neck_loop(code, size)
    # 領子繞滿整圈：從前中心（s＝0）一路到繞回前中心（s＝L）；每兩個領口點之間切 SUB 段
    s_next = np.r_[s[1:], L]
    cols = np.concatenate([s[i] + (s_next[i] - s[i]) * np.arange(SUB) / SUB for i in range(len(s))] + [[L]])
    row0 = np.r_[loop, loop[0]]  # 第 0 排每 SUB 欄對到的衣服頂點（頭尾都是前中心那一點）
    i0, i1 = 0, len(loop)
    _, _, pos, cf, v, (_, Lc) = place(code, size, cols=cols)
    print(f"領口 {L:.1f} cm；領子繞滿整圈，長 {Lc:.1f} cm，兩端在前中心")

    # 攤平時的長度（第 2 步的布條）
    u, vv, shift, _, _ = reference_collar(Lc, u=(cols - cols[0]) / Lc)
    flat = np.c_[u * Lc + shift, vv, np.zeros_like(u)]
    edges = mesh_edges(cf)
    rest = np.linalg.norm(flat[edges[:, 0]] - flat[edges[:, 1]], axis=1)
    nu = len(cols)
    fixed = np.arange(nu)  # 第 0 排＝縫線
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    body = (BV * 100, np.asarray(BF, dtype=np.int64))

    def report(p, name):
        ln = np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1) / rest - 1
        sd = igl.signed_distance(p, *body)[0]
        rows = p.reshape(-1, nu, 3)
        outer = float(np.linalg.norm(np.diff(rows[-1], axis=0), axis=1).sum())
        flat_outer = float(np.linalg.norm(np.diff(flat.reshape(-1, nu, 3)[-1], axis=0), axis=1).sum())
        worst = edges[np.argmax(ln)]
        print(f"  {name}：邊長變化 平均 {np.mean(np.abs(ln)) * 100:.1f}%、最多拉長 {ln.max() * 100:.0f}%"
              f"（在 u≈{u[worst].mean():.2f}、v≈{vv[worst].mean():.1f}）、最多壓短 {-ln.min() * 100:.0f}%｜"
              f"外緣 {outer:.1f} cm（攤平 {flat_outer:.1f}）｜在身體裡 {(sd < 0).sum()} 點")

    report(pos, "放鬆前（第 3 步）")
    new = relax(pos, cf, v, rest, fixed, body)
    report(new, "放鬆後")

    return dict(x=x, loop=loop, row0=row0, i0=i0, i1=i1, cols=cols, pos=pos, new=new, cf=cf, vv=vv, nu=nu, Lc=Lc)


if __name__ == "__main__":
    code, size = "z04", "M"
    r = collar_relaxed(code, size)
    x, loop, i0, i1, pos, new, cf, vv, nu = (r[k] for k in ("x", "loop", "i0", "i1", "pos", "new", "cf", "vv", "nu"))
    # 縫成一塊：領子第 0 排落在領口點上的，換成衣服的頂點編號
    _, f, seg, stitches = load_garment(code, size)
    old = old_collar_faces(f, seg, stitches)
    gmap = np.full(len(new), -1)
    gmap[np.arange(0, nu, SUB)] = r["row0"]                 # 和衣服共用的點
    extra = np.flatnonzero(gmap < 0)
    gmap[extra] = len(x) + np.arange(len(extra))             # 領子自己的點接在衣服頂點後面
    allx = np.vstack([x, new[extra]])
    allf = np.vstack([f[~old], gmap[cf]])
    used = np.unique(allf)                                    # 拿掉舊領子後沒用到的點刪掉
    remap = np.full(len(allx), -1)
    remap[used] = np.arange(len(used))
    allx, allf = allx[used], remap[allf]
    labels = np.array(seg + ["polo_stand" if vv[k] <= STAND + 1e-9 else "polo_fall" for k in extra])[used]
    igl.write_triangle_mesh(str(OUT / "step4_z04_M_polo.obj"), allx, allf)
    (OUT / "step4_z04_M_polo_segmentation.txt").write_text("\n".join(labels), encoding="utf-8")
    print(f"  縫成一塊：{len(allx)} 個點、{len(allf)} 個三角形（衣服 {(~old).sum()} ＋ 領子 {len(cf)}）→ step4_z04_M_polo.obj")

    # 門襟、鈕扣的預定位置（畫在衣服表面）
    cfx = x[loop[0], 0]
    ytop = x[loop[0], 1]
    gf = f[~old]
    plk = [surface_down(x, gf, cfx + dx, ytop, np.linspace(0, PLACKET_LEN, 15)) for dx in (-PLACKET_W / 2, PLACKET_W / 2)]
    btn = surface_down(x, gf, cfx, ytop, BUTTONS)
    # 從正面看，第一顆鈕扣有沒有被領子擋住
    cam = rt.Camera(yaw=0, pitch=10)
    P = cam.project(new / 100)
    B = cam.project(btn / 100)
    covered = []
    for b in B:
        hit = False
        for t in cf:
            a, b1, c = P[t]
            M = np.array([[b1[0] - a[0], c[0] - a[0]], [b1[1] - a[1], c[1] - a[1]]])
            if abs(np.linalg.det(M)) < 1e-12:
                continue
            l1, l2 = np.linalg.solve(M, b[:2] - a[:2])
            if l1 >= 0 and l2 >= 0 and l1 + l2 <= 1 and max(a[2], b1[2], c[2]) > b[2]:
                hit = True
                break
        covered.append(hit)
    for dd, cv in zip(BUTTONS, covered):
        print(f"  鈕扣（縫線下 {dd:.0f} cm）從正面看{'被領子擋住' if cv else '沒被擋住'}")

    # 畫圖：放鬆前 vs 放鬆後，正面／側面／背面
    stand_f = np.all(vv[cf] <= STAND + 1e-9, axis=1)
    shots = [("正面", 0, 10), ("側面（左＝前）", -90, 10), ("背面", 180, 10)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.4))
    c0 = new.mean(axis=0) / 100
    for r, (P3, name) in enumerate(((pos, "放鬆前（第 3 步）"), (new, "放鬆後（第 4 步）"))):
        for ax, (title, yaw, pitch) in zip(axes[r], shots):
            cam = rt.Camera(yaw=yaw, pitch=pitch)
            q = cam.R @ c0
            cam = rt.Camera(yaw=yaw, pitch=pitch, window=(q[0] - 0.17, q[0] + 0.17, q[1] - 0.17, q[1] + 0.09), px_per_m=1500)
            sc = rt.Scene(cam)
            sc.add_body()
            sc.add_mesh(x / 100, gf, color=(0.55, 0.57, 0.62))
            sc.add_mesh(P3 / 100, cf[stand_f], color=(0.45, 0.68, 0.86))
            sc.add_mesh(P3 / 100, cf[~stand_f], color=(0.95, 0.70, 0.42))
            ax.imshow(sc.image())
            if yaw == 0:
                lift = cam.view * 0.003
                for line in plk:
                    q2 = cam.project(line / 100 + lift)
                    ax.plot(q2[:, 0], q2[:, 1], c="k", lw=1.6, ls=(0, (4, 2)))
                q2 = cam.project(btn / 100 + lift)
                ax.scatter(q2[:, 0], q2[:, 1], s=90, facecolors="white", edgecolors="k", linewidths=1.5, zorder=5)
            ax.set_title(f"{name}　{title}", fontsize=14)
            ax.axis("off")
    fig.suptitle(f"z04 POLO M：POLO 領縫上去並放鬆（藍＝領座、橘＝領片）　虛線＝門襟 {PLACKET_W:.0f}×{PLACKET_LEN:.0f} cm、白點＝鈕扣（預定位置）", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT / "step4_sew_relax.png", dpi=100)
    print("圖：", OUT / "step4_sew_relax.png")
