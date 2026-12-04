# -*- coding: utf-8 -*-
"""POLO 門襟 第 7 步：扣子——扣幾顆決定開口的樣子。

從第 6 步的網格（領子＋兩條門襟，扣起來的位置）出發：
  1. 扣子位置：5 顆，沿開口從領口往下 BUTTONS 公分（照 z04 商品照估）。
     扣子縫在下層（左前片，開口邊上＝CF），扣眼開在上層（右前片，開口邊上）。
  2. 扣住的扣子：下層那點和上層那點「綁」在一起（距離 0）。門襟底部兩層也綁在一起（縫死）。
  3. 沒扣的部分要張開。我們的放鬆是純幾何，沒有重量、脖子推力這些讓布張開的力，
     放開也不會自己動，所以先「手動推開」：最上面那顆還扣著的扣子以上，左右各往外推，
     領口處開口寬＝OPEN_RATIO ×（領口到那顆扣子的距離），最多 OPEN_MAX（**這是給的參數，不是算出來的**）。
  4. 再放鬆：每條邊盡量維持第 6 步的長度、彎曲盡量維持推開後的形狀、扣子／底部的綁定、不能進身體。
     只動前面開口附近和整個領子，其他地方固定（後片、袖子不會被開口影響）。

執行（newfashion_VT 根目錄）：
  .venv\\Scripts\\python tools\\polo_collar\\step7_buttons.py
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
from neck import ROOT  # noqa: E402
from step2_reference_collar import STAND  # noqa: E402
from step6_placket import W, build  # noqa: E402
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
sys.path.insert(0, str(ROOT / "flows" / "body_fit"))
import render_textured as rt  # noqa: E402
from sew import mesh_edges, push_out  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
OUT = ROOT / "output" / "polo_collar"

BUTTONS = (1.5, 4.5, 7.5, 10.5, 13.5)  # 扣子在領口下方幾公分（沿開口量），5 顆間距 3 cm
OPEN_RATIO = 1.0   # 領口開口寬 ÷ 沒扣的那段長度（假設）
OPEN_MAX = 10.0    # 開口最多幾公分（假設）
FALLOFF = 15.0     # 推開的影響範圍（cm）：離開口越遠推得越少（9 cm 太小：變形擠在開口旁，放鬆時被彈回一半）
LAYER_GAP = 0.3    # 兩層布至少隔多遠（cm）
TIE_W = 30.0       # 扣子、門襟底部綁定的權重
BEND = 2.0
BODY_W = 10.0
MARGIN = 0.3
ITERS = 150
MAX_STEP = 0.5
FIX_COLLAR = False   # True：全扣放鬆時不動領子的點


def on_edge(x, edge, dist):
    """開口邊 edge（由上往下的頂點）上、離領口 dist 公分的點：回傳 (前一點, 後一點, 比例)。"""
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x[edge], axis=0), axis=1))]
    k = int(np.clip(np.searchsorted(arc, dist) - 1, 0, len(edge) - 2))
    t = (dist - arc[k]) / (arc[k + 1] - arc[k])
    return edge[k], edge[k + 1], float(t)


def solve(X, F, rows, rest, wts, free, x_init, lap_target, body, layers=()):
    """局部－全域：rows 是稀疏矩陣（每一列＝幾個點的加權和，例如邊＝xi−xj、綁定＝兩個內插點相減），
    每列的長度盡量等於 rest；加上彎曲（拉普拉斯接近 lap_target）、不能進身體。只動 free 的點。
    layers：[(點, 三角形, 正負號)]——這些點要待在那片布的外面（＋1）或裡面（−1）至少 LAYER_GAP。
      只管靠近的（2 cm 內）：門襟張開後離得遠了就不管。sew.py 只會避開身體、不會避開別片布，
      不加這個的話，下層門襟會戳穿右前片。"""
    n = len(X)
    edges = mesh_edges(F)
    m = len(edges)
    adj = sp.csr_matrix((np.ones(2 * m), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(n, n))
    Lap = sp.identity(n) - sp.diags(1.0 / np.maximum(np.asarray(adj.sum(1)).ravel(), 1)) @ adj
    Wd = sp.diags(wts)
    Q0 = (rows.T @ Wd @ rows + BEND * Lap.T @ Lap).tocsr()
    fixed = np.setdiff1d(np.arange(n), free)
    bv, bf = body
    bn = igl.per_face_normals(bv, bf, np.array([0.0, 0.0, 1.0]))
    x = x_init.copy()
    for _ in range(ITERS):
        d = rows @ x
        ln = np.linalg.norm(d, axis=1)
        d = np.where(ln[:, None] > 1e-9, d * (rest / np.maximum(ln, 1e-9))[:, None], 0.0)
        b = rows.T @ (wts[:, None] * d) + BEND * Lap.T @ lap_target
        xf_cur = x[free]
        tgt = push_out(xf_cur.copy(), bv, bf, bn, MARGIN)
        hit = np.zeros(n)
        hit[free] = np.any(tgt != xf_cur, axis=1) * BODY_W
        target = x.copy()
        target[free] = tgt
        for pts, tri, sgn in layers:
            fn = igl.per_face_normals(x, tri, np.array([0.0, 0.0, 1.0]))
            fn *= np.where(fn[:, 2:3] < 0, -1.0, 1.0)
            dd, fi, cp = igl.point_mesh_squared_distance(x[pts], x, tri)
            v = x[pts] - cp
            h = (v * fn[fi]).sum(1) * sgn  # 在正確那一側的距離
            # 只管「正對著」那片布的點：最近點落在布的邊緣上時，v 是斜的，分不出裡外，不管
            facing = (np.abs((v * fn[fi]).sum(1)) > 0.9 * np.linalg.norm(v, axis=1)) | (np.sqrt(dd) < 0.05)
            bad = facing & (np.sqrt(dd) < 2.0) & (h < LAYER_GAP)
            hit[pts[bad]] = BODY_W
            target[pts[bad]] = cp[bad] + sgn * LAYER_GAP * fn[fi[bad]]
        b += hit[:, None] * target
        Q = (Q0 + sp.diags(hit)).tocsr()
        Qff = Q[free][:, free].tocsc()
        rhs = b[free] - Q[free][:, fixed] @ x[fixed]
        fz = factorized(Qff)
        xf = np.column_stack([fz(rhs[:, k]) for k in range(3)])
        step = xf - x[free]
        s = np.linalg.norm(step, axis=1, keepdims=True)
        x[free] += step * np.minimum(1.0, MAX_STEP / np.maximum(s, 1e-9))
    return x


def kind_of(F, lab):
    kind = np.full(len(F), "garment", dtype=object)
    for k in ("placket_top", "placket_under", "polo_stand", "polo_fall", "placket_edge"):
        kind[np.isin(F, np.flatnonzero(lab == k)).any(axis=1)] = k
    return kind


def run(X, F, lab, grids, le, re_, n_open, body):
    """n_open：最上面幾顆沒扣（0＝全扣、5＝全開）。回傳 (新位置, 說明)。"""
    n = len(X)
    cfx, y_neck = X[le[0], 0], X[le[0], 1]
    edges = mesh_edges(F)
    blocks, rests, wts = [], [], []

    def add_rows(entries, rest, w):
        """entries：每列一組 [(頂點, 係數), …]"""
        r, c, v = [], [], []
        for i, e in enumerate(entries):
            for vid, coef in e:
                r.append(i)
                c.append(vid)
                v.append(coef)
        blocks.append(sp.csr_matrix((v, (r, c)), shape=(len(entries), n)))
        rests.append(np.asarray(rest, float))
        wts.append(np.full(len(entries), w))

    # 每條邊：維持第 6 步的長度
    add_rows([[(a, 1.0), (b, -1.0)] for a, b in edges], np.linalg.norm(X[edges[:, 0]] - X[edges[:, 1]], axis=1), 1.0)
    # 領子兩層布的間隔（領片第 k 排 ↔ 領座第 −k 排）：用標籤找同一欄（第 6 步的領子是整齊的格子）
    # 扣住的扣子：下層（左）那點＝上層（右）那點
    fastened = BUTTONS[n_open:]
    ties = []
    for dd in fastened:
        a, b, t = on_edge(X, le, dd)
        c, d, s = on_edge(X, re_, dd)
        ties.append([(a, 1 - t), (b, t), (c, -(1 - s)), (d, -s)])
    if ties:
        # 綁定的長度＝一開始兩點的距離（第 6 步兩點重合＝0；第 9 步上下層隔一層布厚）
        tie_rest = [np.linalg.norm(sum(c * X[v] for v, c in e)) for e in ties]
        add_rows(ties, tie_rest, TIE_W)
    # 門襟底部縫死：兩條門襟最下面那排，綁在它下面（上面）那片布的最近點上
    bottom = []
    garment_f = F[~np.isin(lab[F], ["placket_top", "placket_under", "polo_stand", "polo_fall", "placket_edge"]).any(axis=1)]
    vids = np.concatenate([grids[name][-1, 1:] for name in ("placket_top", "placket_under")])
    _, fi, cp = igl.point_mesh_squared_distance(X[vids], X, garment_f)
    tri = garment_f[fi]
    bc = igl.barycentric_coordinates_tri(cp, X[tri[:, 0]], X[tri[:, 1]], X[tri[:, 2]])
    for k, vid in enumerate(vids):
        bottom.append(([(vid, 1.0)] + [(tri[k, j], -bc[k, j]) for j in range(3)], float(np.linalg.norm(cp[k] - X[vid]))))
    add_rows([e for e, _ in bottom], [r for _, r in bottom], TIE_W)
    rows = sp.vstack(blocks).tocsr()
    rest = np.concatenate(rests)
    w = np.concatenate(wts)

    # 推開：最上面那顆還扣著的扣子（沒有的話＝開口底）以上，左右往外推
    pivot_d = fastened[0] if fastened else float(np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[le], axis=0), axis=1))][-1])
    a, b, t = on_edge(X, le, pivot_d)
    y_piv = (1 - t) * X[a, 1] + t * X[b, 1]
    gap = min(OPEN_RATIO * pivot_d, OPEN_MAX) if n_open else 0.0
    side = np.sign(X[:, 0] - cfx)
    side[np.isin(lab, ["placket_top"])] = -1
    side[np.isin(lab, ["placket_under"])] = 1
    side[re_[:-1]] = -1
    side[le[:-1]] = 1
    hgt = np.clip((X[:, 1] - y_piv) / max(y_neck - y_piv, 1e-6), 0, 1)
    dist = np.linalg.norm(X - X[le[0]], axis=1)
    # 前後方向用平滑過渡：前中心那個深度推滿，往後 16 cm 漸漸變 0（硬切的話，切的地方領子會被扯開 40%）
    zf = np.clip((X[:, 2] - (X[le[0], 2] - 16)) / 12, 0, 1)
    near = np.exp(-(np.maximum(dist - 2, 0) / FALLOFF) ** 2) * zf * zf * (3 - 2 * zf)
    x0 = X.copy()
    x0[:, 0] += side * (gap / 2) * hgt * near

    # 會動的點：開口底再往下 10 cm 以上的整個上半身（前後片、肩膀、領子、門襟）。
    # 只放前面的話，推開時肩線一邊動一邊不動，會被拉長 50～80%。固定的點維持第 6 步的位置。
    # 也不放袖子（離前中心 26 cm 以外）：T-pose 手臂是水平的，袖口貼著手腕，放進來會被推來推去。
    free = np.flatnonzero((X[:, 1] > X[le[-1], 1] - 10) & (np.abs(X[:, 0] - cfx) < 26))
    if FIX_COLLAR:   # 領子在上領子那一步已經定型（貼衣服、兩端固定），全扣這步不動它，不然會被弄皺（第 22 步）
        free = np.setdiff1d(free, np.flatnonzero(np.isin(lab, ["polo_stand", "polo_fall"])))
    fixed_mask = np.ones(n, bool)
    fixed_mask[free] = False
    x0[fixed_mask] = X[fixed_mask]
    edges_lap = mesh_edges(F)
    m = len(edges_lap)
    adj = sp.csr_matrix((np.ones(2 * m), (np.r_[edges_lap[:, 0], edges_lap[:, 1]], np.r_[edges_lap[:, 1], edges_lap[:, 0]])), shape=(n, n))
    Lap = sp.identity(n) - sp.diags(1.0 / np.maximum(np.asarray(adj.sum(1)).ravel(), 1)) @ adj
    # 層次：上層門襟在左前片外面、下層門襟在右前片裡面（只看開口附近的前片三角形）
    cen = X[F].mean(axis=1)
    near_slit = (np.abs(cen[:, 0] - cfx) < 6) & (cen[:, 2] > 0) & (cen[:, 1] > X[le[-1], 1] - 3)
    is_r = np.isin(F, np.r_[np.flatnonzero(lab == "right_ftorso"), re_[:-1]]).any(axis=1)
    plain = kind_of(F, lab) == "garment"
    layers = [(grids["placket_top"][:, 1:].ravel(), F[near_slit & plain & ~is_r], 1),
              (grids["placket_under"][:, 1:].ravel(), F[near_slit & plain & is_r], -1)]
    x = solve(X, F, rows, rest, w, free, x0, Lap @ x0, body, layers)

    e_len = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1) / np.maximum(np.linalg.norm(X[edges[:, 0]] - X[edges[:, 1]], axis=1), 1e-9) - 1
    sd = igl.signed_distance(x[free], *body)[0]
    got = float(np.linalg.norm(x[le[0]] - x[re_[0]]))
    tie_err = [float(np.linalg.norm(x[[a for a, _ in e[:2]]].T @ np.array([c for _, c in e[:2]]) + x[[c_ for c_, _ in e[2:]]].T @ np.array([c for _, c in e[2:]])))
               for e in ties]
    info = (f"扣 {len(fastened)} 顆、開 {n_open} 顆：推開 {gap:.1f} cm → 放鬆後領口開口 {got:.1f} cm；"
            f"邊長最多拉長 {e_len.max() * 100:.0f}%、壓短 {-e_len.min() * 100:.0f}%；在身體裡 {(sd < 0).sum()} 點；"
            f"扣子兩層最多差 {max(tie_err) if tie_err else 0:.2f} cm")
    return x, info, fastened


if __name__ == "__main__":
    X, F, lab, grids, le, re_, _ = build()
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    body = (BV * 100, np.asarray(BF, dtype=np.int64))
    kind = kind_of(F, lab)
    COL = {"garment": (0.55, 0.57, 0.62), "placket_top": (0.20, 0.55, 0.55), "placket_under": (0.95, 0.80, 0.30),
           "polo_stand": (0.45, 0.68, 0.86), "polo_fall": (0.95, 0.70, 0.42)}
    states = [(0, "全扣"), (2, "開最上面 2 顆"), (5, "全開")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.6))
    cam = rt.Camera(yaw=0, pitch=8)
    q = cam.R @ (X[le[3]] / 100)
    cam = rt.Camera(yaw=0, pitch=8, window=(q[0] - 0.15, q[0] + 0.15, q[1] - 0.15, q[1] + 0.15), px_per_m=1500)
    for ax, (n_open, title) in zip(axes, states):
        x, info, fastened = run(X, F, lab, grids, le, re_, n_open, body)
        print(info)
        igl.write_triangle_mesh(str(OUT / f"step7_z04_M_open{n_open}.obj"), x, F)
        sc = rt.Scene(cam)
        sc.add_body()
        for k, c in COL.items():
            sc.add_mesh(x / 100, F[kind == k], color=c)
        ax.imshow(sc.image())
        lift = cam.view * 0.004
        for dd in BUTTONS:
            a, b, t = on_edge(X, le, dd)
            p = (1 - t) * x[a] + t * x[b]
            c, d, s = on_edge(X, re_, dd)
            h = (1 - s) * x[c] + s * x[d]
            if dd in fastened:   # 扣住：扣子穿過上層的扣眼，看到的是上層那點
                q2 = cam.project(h[None] / 100 + lift)[0]
                ax.scatter(q2[0], q2[1], s=70, c="white", edgecolors="k", linewidths=1.2, zorder=5)
            else:                # 沒扣：扣子在下層（左），扣眼在上層（右）
                q2 = cam.project(p[None] / 100 + lift)[0]
                ax.scatter(q2[0], q2[1], s=70, c="white", edgecolors="k", linewidths=1.2, zorder=5)
                q3 = cam.project(h[None] / 100 + lift)[0]
                ax.plot([q3[0] - 6, q3[0] + 6], [q3[1], q3[1]], c="k", lw=2.5, zorder=5)
        ax.set_title(title, fontsize=15)
        ax.axis("off")
    fig.suptitle(f"z04 POLO M：扣幾顆決定開口（白點＝扣子、黑短線＝沒扣的扣眼）｜開口寬是給的參數：沒扣那段長 × {OPEN_RATIO}，最多 {OPEN_MAX:.0f} cm",
                 fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "step7_buttons.png", dpi=100)
    print("圖：", OUT / "step7_buttons.png")
