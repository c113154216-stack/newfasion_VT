# -*- coding: utf-8 -*-
"""POLO 門襟 第 6 步：在開口兩邊各接一條門襟布（延伸式門襟），再把第 4 步的領子接上去。

開口是在前中心（CF）剪一刀，沒有挖掉布。門襟做法跟襯衫前襟一樣：
  每片前片在開口邊「多長出」半個門襟寬（W/2＝2 cm），越過中心線伸到另一邊：
    右片（上層）：從開口往 +x（穿的人的左邊）伸 2 cm，浮在左前片外面一層布厚 T_OFF
    左片（下層）：從開口往 −x 伸 2 cm，藏在右前片裡面一層布厚
  扣起來時，看到的門襟＝右片在 CF−2 ～ CF+2 這一段，寬 4 cm、正中間是 CF（扣子的位置），兩層疊在一起。
  門襟最下面那排之後會縫死（第 7 步跟扣子一起當成「綁在一起」的點）。
領子：繞滿整圈，兩端接在開口最上面那一點——繞過左邊回來的那端（u＝0）接左前片，另一端（u＝1）接右前片複製出來的點。
  全扣時兩邊領座在前中心碰在一起；扣子解開、門襟分開時，領子兩端跟著分開。

輸出 output/polo_collar/step6_z04_M_placket.obj（＋segmentation、npz 給第 7 步用）

執行（newfashion_VT 根目錄）：
  .venv\\Scripts\\python tools\\polo_collar\\step6_placket.py
"""
import sys
from pathlib import Path

import igl
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from neck import ROOT  # noqa: E402
from step2_reference_collar import STAND, reference_collar  # noqa: E402
from step4_sew_relax import SUB, collar_relaxed, surface_down  # noqa: E402
from step5_cut_front import cut_front  # noqa: E402
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
import render_textured as rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
OUT = ROOT / "output" / "polo_collar"

W = 4.0        # 門襟寬（照 z04 商品照估）
NCOL = 2       # 延伸的那 2 cm 切成幾欄（1 cm 一欄）
T_OFF = 0.3    # 一層布的厚度（cm）


def vertex_normals_front(x, f):
    """每個點的法線，統一朝外（前片朝 +z）。GarmentCode 網格三角形方向不一定一致，所以用 z 的正負來翻。"""
    n = igl.per_vertex_normals(x, f)
    n *= np.where(n[:, 2:3] < 0, -1.0, 1.0)
    return n


def extension(x, f, nrm, edge, sign, off):
    """沿開口邊 edge（由上往下）長出一條 W/2 寬的布，蓋在（或墊在）另一片前片上。
    sign：往 +x（1）或 −x（−1）；off：離另一片布面多遠（＋外面、−裡面）。回傳 (列, NCOL, 3)。
    先沿「垂直開口」的方向伸出去，再投影到另一片前片的布面上、沿那裡的法線偏 off。
    不投影的話：胸口是弧形，直直伸出去的布會浮到布面前面（下層的門襟會露出來）。"""
    p = x[edge]
    T = np.gradient(p, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = nrm[edge]
    B = np.cross(N, T)
    B /= np.linalg.norm(B, axis=1, keepdims=True)
    B *= np.sign(B[:, :1]) * sign
    # 另一片前片：開口那一側、前面（z>0）、開口高度附近的三角形
    cen = x[f].mean(axis=1)
    cx = x[edge, 0].mean()
    tgt = f[((cen[:, 0] - cx) * sign > 0) & (cen[:, 2] > 0) & (np.abs(cen[:, 0] - cx) < 6)
            & (cen[:, 1] < p[0, 1] + 3) & (cen[:, 1] > p[-1, 1] - 3)]
    fn = igl.per_face_normals(x, tgt, np.array([0.0, 0.0, 1.0]))
    fn *= np.where(fn[:, 2:3] < 0, -1.0, 1.0)
    pts = []
    for j in range(1, NCOL + 1):
        q = p + (j * (W / 2) / NCOL) * B
        _, fi, c = igl.point_mesh_squared_distance(q, x, tgt)
        pts.append(c + off * fn[fi])
    return np.stack(pts, axis=1)  # (列, NCOL, 3)


def grid_faces(ids):
    a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]
    return np.r_[np.c_[a.ravel(), b.ravel(), c.ravel()], np.c_[a.ravel(), c.ravel(), d.ravel()]]


def build():
    x, f, seg, le, re_, slit_len = cut_front()
    r = collar_relaxed()
    nrm = vertex_normals_front(x, f)
    allx, faces, labels = [x], [f], list(seg)
    n0 = len(x)

    # 領子：第 0 排每 SUB 欄落在領口點上（衣服的點），其他是新點
    col = r["new"]
    gmap = np.full(len(col), -1)
    row0 = r["row0"].copy()
    row0[-1] = re_[0]  # 最後一欄（從右邊繞回前中心）接右前片的點（第 5 步複製出來的）
    gmap[np.arange(0, r["nu"], SUB)] = row0
    extra = np.flatnonzero(gmap < 0)
    gmap[extra] = n0 + np.arange(len(extra))
    allx.append(col[extra])
    faces.append(gmap[r["cf"]])
    labels += ["polo_stand" if r["vv"][k] <= STAND + 1e-9 else "polo_fall" for k in extra]
    n0 += len(extra)
    # 領子格子的對照（第 8 步貼羅紋要用）：格子編號 → 網格頂點、攤平時的位置（cm）、三角形（格子編號）
    nu = r["nu"]
    uu, vv, shift, _, _ = reference_collar(r["Lc"], u=(r["cols"] - r["cols"][0]) / r["Lc"])
    grids = {"collar": gmap.reshape(-1, nu), "collar_flat": np.c_[uu * r["Lc"] + shift, vv], "collar_faces": r["cf"]}

    # 兩條門襟延伸
    for name, edge, sign, off in (("placket_top", re_, 1, T_OFF), ("placket_under", le, -1, -T_OFF)):
        pts = extension(x, f, nrm, edge, sign, off)
        ids = np.c_[edge, n0 + np.arange(pts.shape[0] * NCOL).reshape(-1, NCOL)]
        allx.append(pts.reshape(-1, 3))
        faces.append(grid_faces(ids))
        labels += [name] * (pts.shape[0] * NCOL)
        grids[name] = ids
        n0 += pts.shape[0] * NCOL

    X, F = np.vstack(allx), np.vstack(faces)
    return X, F, np.array(labels), grids, le, re_, slit_len


def section_y(v, f, y0):
    segs = []
    for t in f:
        p = v[t]
        s = p[:, 1] - y0
        q = [p[a] + s[a] / (s[a] - s[b]) * (p[b] - p[a]) for a, b in ((0, 1), (1, 2), (2, 0)) if (s[a] > 0) != (s[b] > 0)]
        if len(q) == 2:
            segs.append(q)
    return np.array(segs).reshape(-1, 2, 3)


if __name__ == "__main__":
    X, F, lab, grids, le, re_, slit_len = build()
    face_lab = np.array([lab[t[1]] if lab[t[1]].startswith(("placket", "polo")) else lab[t[0]] for t in F])
    # 每個三角形屬於哪一類（門襟三角形的第 0 欄是衣服的點，所以看第 2 個點）
    kind = np.full(len(F), "garment", dtype=object)
    for k in ("placket_top", "placket_under", "polo_stand", "polo_fall"):
        kind[np.array([any(lab[v] == k for v in t) for t in F])] = k
    igl.write_triangle_mesh(str(OUT / "step6_z04_M_placket.obj"), X, F)
    (OUT / "step6_z04_M_placket_segmentation.txt").write_text("\n".join(lab), encoding="utf-8")
    np.savez(OUT / "step6_placket.npz", X=X, F=F, top=grids["placket_top"], under=grids["placket_under"], left=le, right=re_)
    print(f"門襟：開口 {slit_len:.1f} cm × 寬 {W:.0f} cm，每邊 {grids['placket_top'].shape[0]} 列 × {NCOL + 1} 欄；"
          f"全部 {len(X)} 個點、{len(F)} 個三角形")

    # 右前片（含它的門襟）：畫「掀開上層」那張圖時要藏起來
    right_side = np.array([any(lab[v] in ("right_ftorso", "placket_top") for v in t) for t in F])
    near_cf = np.abs(X[F].mean(axis=1)[:, 0] - X[le[0], 0]) < 12
    COL = {"garment": (0.55, 0.57, 0.62), "placket_top": (0.20, 0.55, 0.55), "placket_under": (0.95, 0.80, 0.30),
           "polo_stand": (0.45, 0.68, 0.86), "polo_fall": (0.95, 0.70, 0.42)}
    fig = plt.figure(figsize=(16, 6.4))
    cam0 = rt.Camera(yaw=0, pitch=8)
    q = cam0.R @ (X[le[len(le) // 2]] / 100)
    cam = rt.Camera(yaw=0, pitch=8, window=(q[0] - 0.13, q[0] + 0.13, q[1] - 0.15, q[1] + 0.14), px_per_m=1500)
    for i, (title, hide) in enumerate((("扣起來的樣子（正面）", None), ("把右前片拿掉：看到藏在下面的左片門襟", right_side & near_cf))):
        ax = fig.add_axes([0.01 + i * 0.32, 0.02, 0.31, 0.86])
        sc = rt.Scene(cam)
        sc.add_body()
        for k, c in COL.items():
            sel = (kind == k) & (True if hide is None else ~hide)
            if sel.any():
                sc.add_mesh(X / 100, F[sel], color=c)
        ax.imshow(sc.image())
        if hide is None:
            # 門襟另一側的車縫線（右前片上、離開口 W/2）：之後畫在貼圖上
            g = F[kind == "garment"]
            line = surface_down(X, g, X[le[0], 0] - W / 2, X[le[0], 1], np.linspace(0, slit_len, 12))
            q2 = cam.project(line / 100 + cam.view * 0.003)
            ax.plot(q2[:, 0], q2[:, 1], c="k", lw=1.6, ls=(0, (4, 2)))
            ax.text(q2[-1, 0] - 8, q2[-1, 1], "車縫線\n（之後畫在貼圖上）", ha="right", va="center", fontsize=11)
        ax.set_title(title, fontsize=14)
        ax.axis("off")
    # 橫切面：開口中段的高度，從上往下看
    ax = fig.add_axes([0.67, 0.08, 0.32, 0.78])
    y0 = X[le[len(le) // 2], 1]
    cx = X[le[0], 0]
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    for k, c in [("body", (0.85, 0.72, 0.6))] + list(COL.items()):
        S = section_y(BV * 100, BF, y0) if k == "body" else section_y(X, F[kind == k], y0)
        for a, b in S:
            if abs(a[0] - cx) < 7:
                ax.plot([a[0], b[0]], [a[2], b[2]], c=c, lw=3 if k != "body" else 2)
    for k, name in (("garment", "前片"), ("placket_top", "右片門襟（上層）"), ("placket_under", "左片門襟（下層）"), ("body", "身體")):
        ax.plot([], [], c=COL.get(k, (0.85, 0.72, 0.6)), lw=3, label=name)
    ax.axvline(cx, c="k", lw=0.8, ls=":")
    ax.text(cx, ax.get_ylim()[1], "CF", ha="center", va="bottom")
    ax.set_aspect("equal")
    ax.invert_xaxis()  # 從正面看：穿的人的右邊在畫面左邊
    ax.set_xlabel("← 穿的人的左邊　　　　右邊 →（cm）")
    ax.legend(fontsize=11, loc="lower center")
    ax.set_title(f"橫切面（開口中段，高 {y0:.0f} cm），上＝前面", fontsize=14)
    ax.grid(alpha=.3)
    fig.suptitle("z04 POLO M：門襟（綠＝右片門襟在上層、黃＝左片門襟在下層）＋POLO 領", fontsize=15)
    fig.savefig(OUT / "step6_placket.png", dpi=100)
    print("圖：", OUT / "step6_placket.png")
