# -*- coding: utf-8 -*-
"""POLO 第 8 步：在「全扣」的樣子上加細節（先假設都扣起來；開口的形狀之後再做）。

從第 7 步全扣（n_open＝0）的網格出發，加上：
  1. 扣子：5 顆真的 3D 小圓片（直徑 BTN_R×2、厚 BTN_T），中間 4 個洞、線交叉縫。
     扣子放在上層門襟的正中間（＝CF），面朝那裡的布面法線。
  2. 扣眼：每顆扣子底下一條直的扣眼（POLO 的扣眼是直的），長 HOLE_LEN，線鎖邊；扣子蓋住中間，只露兩端。
  3. 車縫線：門襟兩側各一條（離邊 EDGE_IN），門襟底部一個方框打叉（把兩層門襟釘死的地方）。
     車縫線做成貼在布面上的一小段一小段（針距 STITCH、間隔 GAP_ST），浮在布面上 LIFT。
  4. 羅紋領：POLO 領是針織羅紋，紋路從領口直直往外緣走。用貼圖（顏色＋法線貼圖）做，不改網格。
     第 2 步的領子是攤平的布條，攤平的位置（cm）直接當貼圖座標。

這些都是「外觀」：不參與第 7 步的放鬆，不會改變衣服的形狀或量測。

執行（newfashion_VT 根目錄）：
  .venv\\Scripts\\python tools\\polo_collar\\step8_details.py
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
from step6_placket import W, NCOL, build  # noqa: E402
from step7_buttons import BUTTONS, kind_of, run  # noqa: E402
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
import render_textured as rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
OUT = ROOT / "output" / "polo_collar"

BTN_R = 0.55      # 扣子半徑（cm）：直徑 11 mm，POLO 常見大小
BTN_T = 0.22      # 扣子厚度
HOLE_OFF = 0.15   # 扣子 4 個洞離中心
HOLE_LEN = 1.4    # 扣眼長（比扣子直徑多一點）
EDGE_IN = 0.2     # 車縫線離門襟邊
BOX = 1.2         # 門襟底部方框的高
STITCH, GAP_ST = 0.30, 0.10   # 針距、針與針之間的空隙
ST_W = 0.06       # 線的粗細
LIFT = 0.04       # 線浮在布面上多高
RIB = 0.25        # 羅紋一條的寬（cm）
EDGE_BAND = 0.35  # 領子外緣收邊的寬
VMAX = 7.0        # 領子攤平的高（領座 3＋領片 4）

NAVY = (0.14, 0.18, 0.32)
THREAD = (0.45, 0.50, 0.66)
BUTTON = (0.92, 0.90, 0.84)
DARK = (0.10, 0.10, 0.12)


class TopSurface:
    """上層（看得到的那層）門襟附近的布面：用 (d＝從領口沿開口往下幾公分, w＝離 CF 幾公分，往穿的人左邊為正) 找點。
    w ≥ 0：在右片的門襟延伸上（第 6 步的格子，欄距 W/2/NCOL）；w < 0：在右前片上（對 CF 鏡射後投影到布面）。"""

    def __init__(self, x, F, lab, grids, re_):
        self.x, self.G = x, grids["placket_top"]
        self.arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x[re_], axis=0), axis=1))]
        cfx = x[re_[0], 0]
        cen = x[F].mean(axis=1)
        near = (np.abs(cen[:, 0] - cfx) < 6) & (cen[:, 2] > 0) & (cen[:, 1] > x[re_[-1], 1] - 3)
        kind = kind_of(F, lab)
        is_r = np.isin(F, np.r_[np.flatnonzero(lab == "right_ftorso"), re_[:-1]]).any(axis=1)
        self.rp = F[near & (kind == "garment") & is_r]                       # 右前片（開口旁）
        self.top = np.vstack([self.rp, F[kind == "placket_top"]])          # 上層全部
        fn = igl.per_face_normals(x, self.top, np.array([0.0, 0.0, 1.0]))
        self.fn = fn * np.where(fn[:, 2:3] < 0, -1.0, 1.0)
        self.length = float(self.arc[-1])

    def _placket(self, d, w):
        x, G = self.x, self.G
        k = np.clip(np.searchsorted(self.arc, d) - 1, 0, len(self.arc) - 2)
        t = ((d - self.arc[k]) / (self.arc[k + 1] - self.arc[k]))[:, None]
        c = np.clip(w / (W / 2 / NCOL), 0, NCOL)
        j = np.minimum(c.astype(int), NCOL - 1)
        s = (c - j)[:, None]
        p = lambda r, cc: x[G[r, cc]]  # noqa: E731
        return ((1 - t) * ((1 - s) * p(k, j) + s * p(k, j + 1)) + t * ((1 - s) * p(k + 1, j) + s * p(k + 1, j + 1)))

    def at(self, d, w, lift=0.0):
        """回傳 (點, 法線)。"""
        d, w = np.broadcast_arrays(np.atleast_1d(np.asarray(d, float)), np.atleast_1d(np.asarray(w, float)))
        d, w = d.astype(float), w.astype(float)
        p = self._placket(d, np.abs(w))
        neg = w < 0
        if neg.any():
            e = self._placket(d[neg], np.zeros(neg.sum()))
            q = 2 * e - p[neg]
            _, _, cp = igl.point_mesh_squared_distance(q, self.x, self.rp)
            p[neg] = np.reshape(cp, (-1, 3))  # 只有一個點時 igl 會把維度壓掉
        _, fi, _ = igl.point_mesh_squared_distance(p, self.x, self.top)
        n = self.fn[np.atleast_1d(fi)]
        return p + lift * n, n


def quads(a, b, n, width):
    """一段段的線：a→b 每段做成寬 width、貼著法線 n 的長方形（兩個三角形）。"""
    t = b - a
    side = np.cross(n, t)
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
    side *= width / 2
    V = np.stack([a - side, a + side, b + side, b - side], axis=1).reshape(-1, 3)
    o = 4 * np.arange(len(a))[:, None]
    Fq = np.r_[np.c_[o, o + 1, o + 2], np.c_[o, o + 2, o + 3]]
    return V, Fq


def stitch_line(S, d, w):
    """沿 (d, w) 這條路線縫一條車縫線（一針一針）。回傳 (頂點, 三角形)。"""
    p, _ = S.at(d, w)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    st = np.arange(GAP_ST / 2, arc[-1] - STITCH * 0.5, STITCH + GAP_ST)
    e = np.minimum(st + STITCH, arc[-1])
    di = lambda s: np.interp(s, arc, d)  # noqa: E731
    wi = lambda s: np.interp(s, arc, w)  # noqa: E731
    a, na = S.at(di(st), wi(st), LIFT)
    b, nb = S.at(di(e), wi(e), LIFT)
    n = na + nb
    return quads(a, b, n / np.linalg.norm(n, axis=1, keepdims=True), ST_W)


def merge(parts):
    V, Fs, o = [], [], 0
    for v, f in parts:
        V.append(v)
        Fs.append(f + o)
        o += len(v)
    return (np.vstack(V), np.vstack(Fs)) if V else (np.zeros((0, 3)), np.zeros((0, 3), int))


def disc(c, t, b, n, r, h0, seg=24):
    """以 c 為中心、在 (t, b) 平面上、沿 n 高 h0 的實心圓片（只做上面那片）。"""
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    ring = c + r * (np.cos(a)[:, None] * t + np.sin(a)[:, None] * b) + h0 * n
    V = np.vstack([c + h0 * n, ring])
    k = np.arange(seg)
    return V, np.c_[np.zeros(seg, int), 1 + k, 1 + (k + 1) % seg]


def button(c, t, b, n, seg=32):
    """一顆扣子：側面＋上面（中間微凹）＋4 個洞＋交叉的線。回傳 {顏色: (頂點, 三角形)}。"""
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    circ = np.cos(a)[:, None] * t + np.sin(a)[:, None] * b
    bot = c + BTN_R * circ
    top = c + BTN_R * circ + BTN_T * n
    rim = c + 0.82 * BTN_R * circ + (BTN_T - 0.01) * n     # 邊緣一圈比較高
    mid = c + (BTN_T - 0.05) * n                           # 中間凹下去
    V = np.vstack([bot, top, rim, mid[None]])
    k = np.arange(seg)
    k1 = (k + 1) % seg
    side = np.r_[np.c_[k, k1, seg + k1], np.c_[k, seg + k1, seg + k]]
    ring = np.r_[np.c_[seg + k, seg + k1, 2 * seg + k1], np.c_[seg + k, 2 * seg + k1, 2 * seg + k]]
    dish = np.c_[np.full(seg, 3 * seg), 2 * seg + k, 2 * seg + k1]
    body = (V, np.r_[side, ring, dish])
    holes, ends = [], []
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        hc = c + HOLE_OFF * (sx * t + sy * b)
        # 洞要浮在凹面上面一點點（凹面從中間 BTN_T−0.05 線性升到邊緣那圈 BTN_T−0.01）
        h_dish = BTN_T - 0.05 + 0.04 * min(HOLE_OFF * np.sqrt(2) / (0.82 * BTN_R), 1)
        holes.append(disc(hc, t, b, n, 0.055, h_dish + 0.006, 12))
        ends.append(hc + (h_dish + 0.012) * n)
    ends = np.array(ends)
    thread = quads(ends[[0, 1]], ends[[2, 3]], np.repeat(n[None], 2, 0), 0.06)   # 兩條對角線＝交叉
    return {"button": body, "hole": merge(holes), "thread": thread}


def collar_texture(Lc, color=None, rib_contrast=0.30, edge_gain=1.25):
    """羅紋：沿領子長的方向，每 RIB 公分一條凸起。回傳 (顏色貼圖, 法線貼圖)。"""
    wpx = int(Lc / RIB * 16)
    u = (np.arange(wpx) + 0.5) / wpx * Lc
    ph = 2 * np.pi * u / RIB
    h = 0.5 + 0.5 * np.cos(ph)
    base = np.asarray(NAVY if color is None else color)
    col = base[None] * (1.0 - rib_contrast * 2 / 3 + rib_contrast * h)[:, None]
    nx = 0.45 * (rib_contrast / 0.30) * np.sin(ph)   # 凹凸跟著顏色深淺一起調
    nrm = np.c_[nx, np.zeros_like(nx), np.sqrt(1 - nx ** 2)]
    # 直的方向：0～7 cm 分 HPX 列；外緣 EDGE_BAND 公分是針織收邊（沒有羅紋、稍微亮一點），翻下來時看得出領子的邊
    HPX = 70
    v = (1 - (np.arange(HPX) + 0.5) / HPX) * VMAX     # 圖片第 0 列＝v 最大（外緣）
    edge = (v > VMAX - EDGE_BAND)[:, None, None]
    tex = np.where(edge, base * edge_gain, col[None])
    ntex = np.where(edge, np.array([0.5, 0.5, 1.0]), ((nrm + 1) / 2)[None])
    return np.clip(tex, 0, 1).astype(np.float32), ntex.astype(np.float32)


def details(x, F, lab, grids, re_):
    S = TopSurface(x, F, lab, grids, re_)
    L = S.length
    stitch = []
    dd = np.linspace(0.3, L, 200)
    for w in (W / 2 - EDGE_IN, -(W / 2 - EDGE_IN)):                     # 門襟兩側
        stitch.append(stitch_line(S, dd, np.full_like(dd, w)))
    w0 = W / 2 - EDGE_IN
    ww = np.linspace(-w0, w0, 60)
    for d0 in (L - BOX, L - 0.15):                                        # 方框上下兩條
        stitch.append(stitch_line(S, np.full_like(ww, d0), ww))
    for s in (1, -1):                                                     # 方框裡的叉
        stitch.append(stitch_line(S, np.linspace(L - BOX, L - 0.15, 60), s * ww))

    parts = {"button": [], "hole": [], "thread": [], "buttonhole": [], "slit": []}
    for d0 in BUTTONS:
        c, n = S.at([d0], [0.0])
        c, n = c[0], n[0]
        p1, _ = S.at([d0 + 0.3], [0.0])
        p0, _ = S.at([d0 - 0.3], [0.0])
        t = p1[0] - p0[0]
        t -= (t @ n) * n
        t /= np.linalg.norm(t)
        b = np.cross(n, t)
        # 扣眼：直的，線鎖邊（亮）＋中間一條縫（暗）
        h = np.linspace(d0 - HOLE_LEN / 2, d0 + HOLE_LEN / 2, 12)
        for name, wid, lift in (("buttonhole", 0.26, 0.03), ("slit", 0.05, 0.036)):
            a, na = S.at(h[:-1], 0.0, lift)
            bb, nb = S.at(h[1:], 0.0, lift)
            parts[name].append(quads(a, bb, (na + nb) / 2, wid))
        for k, v in button(c + 0.06 * n, t, b, n).items():
            parts[k].append(v)
    out = {k: merge(v) for k, v in parts.items()}
    out["stitch"] = merge(stitch)
    return out, S


def make_drawer(x, F, lab, grids, det, hide=None, tint=None, body_color=None, collar_color=None, rib_contrast=0.30, edge_gain=1.25):
    """回傳 draw(cam) → 圖片：衣服（深藍）＋羅紋領＋扣子、扣眼、車縫線。hide：不要畫的三角形（布林，對 F）。
    tint：{"placket_under": 顏色, …} 某幾類三角形改用別的顏色（說明用）。"""
    gc = grids["collar"].ravel()
    flat = grids["collar_flat"]
    Lc = float(flat[:, 0].max() - flat[:, 0].min())
    vt = np.c_[(flat[:, 0] - flat[:, 0].min()) / Lc, flat[:, 1] / VMAX]
    tex, ntex = collar_texture(Lc, collar_color, rib_contrast, edge_gain)
    kind = kind_of(F, lab)
    keep = ~np.isin(kind, ["polo_stand", "polo_fall"]) & (True if hide is None else ~hide)
    # 三角形方向統一（GarmentCode 各片方向不一致，畫圖算頂點法線時會互相抵消，門襟邊上出現一條假的暗線）
    plain, _ = igl.bfs_orient(F[keep])
    plain_kind = kind[keep]
    cf = grids["collar_faces"]
    if hide is not None:  # 領子也可以藏一部分：hide 對到領子的三角形 → 領子格子的三角形
        cf = cf[~grids.get("collar_hide", np.zeros(len(cf), bool))]

    def draw(cam, ao=0.0):
        sc = rt.Scene(cam)
        sc.add_body()
        special = np.isin(plain_kind, list(tint or {}))
        sc.add_mesh(x / 100, plain[~special], color=NAVY if body_color is None else body_color)
        for k, c in (tint or {}).items():
            if (plain_kind == k).any():
                sc.add_mesh(x / 100, plain[plain_kind == k], color=c)
        sc.add_mesh(x[gc] / 100, cf, vt=vt, ft=cf, tex=tex, ntex=ntex)
        if det is not None:
            for k, c in (("buttonhole", THREAD), ("slit", DARK), ("stitch", THREAD), ("button", BUTTON), ("hole", DARK), ("thread", THREAD)):
                v, f = det[k]
                sc.add_mesh(v / 100, f, color=c, flat=(k == "button"))
        return sc.image(ao=ao)
    return draw


def cam_at(c, yaw, pitch, half, ppm):
    cam = rt.Camera(yaw=yaw, pitch=pitch)
    q = cam.R @ c
    return rt.Camera(yaw=yaw, pitch=pitch, window=(q[0] - half, q[0] + half, q[1] - half * 0.95, q[1] + half * 1.05), px_per_m=ppm)


def three_views(x, F, lab, grids, re_, det, S, out_png, title, ao=0.0):
    draw = make_drawer(x, F, lab, grids, det)
    fig = plt.figure(figsize=(18, 7.2))
    mid = x[re_[len(re_) // 2]] / 100
    shots = [("正面", 0, 8, mid, 0.17, 1400, [0.0, 0.02, 0.33, 0.88]),
             ("門襟特寫", 0, 8, S.at([S.length * 0.45], [0.0])[0][0] / 100, 0.05, 4800, [0.34, 0.02, 0.33, 0.88]),
             ("斜前方（看扣子厚度、領子立體）", 40, 14, mid, 0.15, 1500, [0.67, 0.02, 0.33, 0.88])]
    for name, yaw, pitch, c, half, ppm, rect in shots:
        ax = fig.add_axes(rect)
        ax.imshow(draw(cam_at(c, yaw, pitch, half, ppm), ao=ao))
        ax.set_title(name, fontsize=15)
        ax.axis("off")
    fig.suptitle(title, fontsize=16)
    fig.savefig(out_png, dpi=100)
    print("圖：", out_png)


if __name__ == "__main__":
    X, F, lab, grids, le, re_, _ = build()
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    body = (BV * 100, np.asarray(BF, dtype=np.int64))
    x, info, _ = run(X, F, lab, grids, le, re_, 0, body)
    print(info)
    det, S = details(x, F, lab, grids, re_)
    print(f"門襟（上層）長 {S.length:.1f} cm；車縫線 {len(det['stitch'][1]) // 2} 針；扣子 {len(BUTTONS)} 顆")

    # 存檔：衣服（全扣）＋細節各一個 obj
    igl.write_triangle_mesh(str(OUT / "step8_z04_M_polo.obj"), x, F)
    for k in ("stitch", "button"):
        v, f = det[k]
        igl.write_triangle_mesh(str(OUT / f"step8_z04_M_{k}.obj"), v, f)
    three_views(x, F, lab, grids, re_, det, S, OUT / "step8_details.png",
                "z04 POLO M（全扣）細節：3D 扣子＋扣眼、門襟兩側車縫線、底部方框打叉、羅紋領")
