# -*- coding: utf-8 -*-
r"""高領（turtle_sweep.py）、古巴領（camp_sweep.py）共用的底：讀衣身和身體、推開身體、貼著衣服、門襟貼片、畫圖。

alt_sweep_collar.py（POLO、襯衫）是一匯入就照全域變數跑完，不能當函式庫用；這裡把一樣的規則整理成函式，那支不動。
兩支形狀程式算完都要有 alt_attach.py 需要的名字：gv gf loop u s t Ltot Ltot0 C Rh grid NS NR NF WC collar_V collar_F
  placket stitch buttons holes（貼片）和這裡的畫圖工具，alt_attach.py --shape=<模組> 就能把它接到衣身上。
命令列共用：--code= --size= --batch= --tag=，其他 大寫名字=值 由各自的程式讀（args()）。
"""
import json
import sys
from pathlib import Path

import igl
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
import render_textured as rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
OUT = ROOT / "output" / "polo_collar"
WHITE, THREAD, BTN, DARK = (0.90, 0.90, 0.88), (0.45, 0.45, 0.45), (0.95, 0.95, 0.93), (0.05, 0.08, 0.15)
UP = np.array([0, 1.0, 0])


def args(g):
    """讀命令列：大寫名字=值 直接改 g（模組的 globals()）。"""
    for a in sys.argv[1:]:
        if "=" in a and a.split("=", 1)[0].isupper() and a.split("=", 1)[0] in g:
            g[a.split("=", 1)[0]] = eval(a.split("=", 1)[1])


def opt(name, default=""):
    return next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith(f"--{name}=")), default)


CODE, SZ, BATCH = opt("code", "i32"), opt("size", "M"), opt("batch", "_polo_nocut")
TAG = "_" + opt("tag") if opt("tag") else ""
NAME = SZ if CODE == "z04" else f"{CODE}_{SZ}"
GDIR = ROOT / "output" / "spec_to_pattern" / BATCH / CODE / SZ


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


gv, gf = igl.read_triangle_mesh(str(GDIR / f"{CODE}_{SZ}.obj"))
gf = gf.astype(np.int64)
_nl = json.loads((GDIR / "neck_loop.json").read_text(encoding="utf-8"))
loop, cb = np.array(_nl["loop"]), int(_nl["cb"])
BV, _, BF, _, _ = rt.read_obj(rt.BODY)
bv, bf = BV * 100, np.asarray(BF, dtype=np.int64)
bn = igl.per_face_normals(bv, bf, np.array([0, 0, 1.0]))
gn = igl.per_face_normals(gv, gf, np.array([0, 0, 1.0]))      # 衣服每個三角形「往身體外」的法向
_cen = gv[gf].mean(1)
_, _, _cb = igl.point_mesh_squared_distance(_cen, bv, bf)
gn[((_cen - _cb) * gn).sum(1) < 0] *= -1


def body_h(P):
    """每點離身體表面多遠（負的＝在身體裡）、最近點、法向。"""
    _, fi, c = igl.point_mesh_squared_distance(P, bv, bf)
    return ((P - c) * bn[fi]).sum(1), c, bn[fi]


def push_body(P, off):
    h, c, n = body_h(P)
    P = P.copy()
    bad = h < off
    P[bad] = c[bad] + n[bad] * off
    return P


def wrap_garment(P, off, depth=6.0):
    """在衣服底下或貼太近的點推到衣服外 off（只管最近點在三角形內部、離衣服 depth 內的點）。"""
    _, fi, c = igl.point_mesh_squared_distance(P, gv, gf)
    n = gn[fi]
    h = ((P - c) * n).sum(1)
    tang = np.linalg.norm((P - c) - h[:, None] * n, axis=1)
    bad = (h < off) & (tang < 0.3) & (h > -depth)
    P = P.copy()
    P[bad] = c[bad] + n[bad] * off
    return P


def smooth_loop(P, harm, n=512):
    """一圈點 → 低通濾波（留 harm 個諧波）後的 n 點、每點弧長、原本弧長的取樣位置。回傳 (R0, s, Ltot, t, Ltot0)。"""
    seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    s0 = np.r_[0, np.cumsum(seg)]
    t = np.linspace(0, s0[-1], n, endpoint=False)
    Pc = np.vstack([P, P[:1]])
    R = np.stack([np.interp(t, s0, Pc[:, k]) for k in range(3)], 1)
    Fq = np.fft.rfft(R, axis=0)
    Fq[harm:] = 0
    R = np.fft.irfft(Fq, n=n, axis=0)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.roll(R, -1, 0) - R, axis=1))]
    return R, s, s[-1], t, s0[-1]


def fix_length(col, L):
    """一欄布：沿折線重新照長度 L 取點（太短就順著最後一段延長）。"""
    d = np.linalg.norm(np.diff(col, axis=0), axis=1)
    cs = np.r_[0, np.cumsum(d)]
    if cs[-1] < L:
        k = np.where(d >= 0.1)[0]
        k = k[-1] if len(k) else len(d) - 1
        col = np.vstack([col, col[-1] + unit(col[k + 1] - col[k]) * (L - cs[-1])])
        cs = np.r_[cs, L]
    want = np.linspace(0, L, len(d) + 1)
    return np.stack([np.interp(want, cs, col[:, k]) for k in range(3)], 1)


def grid_faces(nu, nrow):
    i = np.arange(nu * nrow).reshape(nu, nrow)
    a, b, c, d = i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]
    return np.stack([np.stack([a, b, c], -1), np.stack([a, c, d], -1)], 2).reshape(-1, 3)


# ---- 貼片（車縫線、扣子）----
EMPTY = (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))


def merge(parts):
    if not parts:
        return EMPTY
    o = np.cumsum([0] + [len(v) for v, _ in parts])
    return np.concatenate([v for v, _ in parts]), np.concatenate([f + k for (_, f), k in zip(parts, o)])


def strip(points, normals, w=0.06, lift=0.05):
    """沿一串點做一條細帶（車縫線）。"""
    points, normals = np.asarray(points), np.asarray(normals)
    sd = unit(np.cross(normals, unit(np.gradient(points, axis=0))))
    v = np.concatenate([points + sd * w / 2 + normals * lift, points - sd * w / 2 + normals * lift])
    n = len(points)
    return v, np.array([[i, i + 1, n + i + 1] for i in range(n - 1)] + [[i, n + i + 1, n + i] for i in range(n - 1)])


def disc(c, n, r, thick, seg=20):
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    e1 = unit(np.cross(n, UP))
    e2 = np.cross(n, e1)
    ring = c + r * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)
    v = np.vstack([ring, ring + n * thick, c + n * thick])
    f = [[seg * 2, seg + i, seg + (i + 1) % seg] for i in range(seg)]
    f += [[i, (i + 1) % seg, seg + (i + 1) % seg] for i in range(seg)] + [[i, seg + (i + 1) % seg, seg + i] for i in range(seg)]
    return v, np.array(f)


def button(p, n, r=0.55):
    """一顆四孔扣子：(圓盤, 四個孔)。"""
    k = r / 0.55
    e1 = unit(np.cross(n, UP))
    e2 = np.cross(n, e1)
    return disc(p, n, r, 0.20), merge([disc(p + n * 0.205 + 0.15 * k * (a * e1 + b * e2), n, 0.06 * k, 0.005, 8)
                                       for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))])


def front_hit(x, y):
    """從正前方打到衣身最前面的點和法向（朝前）；打不到回傳 (None, None)。"""
    hits = igl.ray_mesh_intersect(np.array([x, y, 60.0]), np.array([0, 0, -1.0]), gv, gf)
    if not hits:
        return None, None
    h = min(hits, key=lambda q: q[4])
    n = gn[int(h[0])]
    return np.array([x, y, 60.0 - h[4]]), (n if n[2] > 0 else -n)


# ---- 畫圖 ----
plain, _ = igl.bfs_orient(gf)


def cam_at(c, yaw, pitch, half, ppm):
    q = rt.Camera(yaw=yaw, pitch=pitch).R @ c
    return rt.Camera(yaw=yaw, pitch=pitch, window=(q[0] - half, q[0] + half, q[1] - half * 0.95, q[1] + half * 1.05), px_per_m=ppm)
