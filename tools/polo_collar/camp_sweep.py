# -*- coding: utf-8 -*-
r"""古巴領（開領、camp collar）：前面剪成 V 口，V 邊的布往外翻成駁領（小三角），接一片沒有領座的領子（2026-12-28）。

真的古巴領：衣身前中心的布沒有縫起來，從第一顆扣子上面往外翻開；翻出來的是衣身自己（駁領），
  後面到兩側另外縫一片領子，領子前端和駁領之間有一個缺角。翻折線從第一顆扣子一路到後領。
做法：
  1. 衣身先用 step15 --v=<高度> 剪出 V 口，領口那一圈＝V 的兩邊＋後領（從第一顆扣子上方出發繞一圈）
  2. 翻折線：前面就是 V 邊；過了 G 點（駁領和領子的接縫）開始有一點領座，後中心 HS_BACK
  3. 翻出來的布當成一張攤平的紙：位置用「沿翻折線多遠 a、離翻折線多遠 b」表示，外框照商品照量的幾個點
     （駁領尖 T → 缺角 Q → 領尖 P → 側邊 S → 後面 FALL；FRONT 是正面看的位置，用 W 反推成 (a, b)）；再把這張紙沿著衣服表面鋪出去（W(a,b)，像 Shrinkwrap）
  4. 每一欄從翻折線走直線到外框。外框的轉角對到衣服領口的頂點上，降點數以後角還是尖的
  門襟邊、扣子、胸前口袋是貼片（照商品照的位置）。
  FRONT 的數字：從 MUJI 開領襯衫的穿著照量的，左右平均（1 px≈0.039 cm，用脖子寬換算，左右本來就差 1～2 cm，誤差約 ±1 cm）。
執行：一般由 run_polo.py 叫；單獨看：.venv\Scripts\python tools\polo_collar\camp_sweep.py --code=c01 --size=M
"""
import igl
import numpy as np
from scipy.ndimage import gaussian_filter1d

from sweep_base import *  # noqa: F401,F403
from sweep_base import args, body_h, button, disc, front_hit, gn, grid_faces, gf, gv, loop, merge, push_body, rt, smoothstep, strip, unit, wrap_garment, EMPTY, UP

HS_BACK = 2.4                  # 翻折線在後中心比縫線高多少（沒有領座，布自己立起來的高度）
LEAN = 10.0                    # 後面立起來的布往脖子傾幾度
STAND_FROM, STAND_LEN = 0.5, 7.0   # 過了 G 點多遠開始立起來、多長爬到全高
U_T, G, U_P = 4.0, 6.0, 9.0     # 駁領尖、缺角、領尖各從翻折線的哪裡長出來（離 V 尖沿翻折線 cm）：離它們自己攤平的位置越近，布的直向線越不斜、三角形越不細長
IRON = 80                      # 領片熨平幾次
FRONT = dict(T=(6.3, 2.3), Q=(5.2, 3.6), P=(11.4, 2.5), S=(10.4, 9.4))   # 從正面看，離 V 尖（往旁邊, 往上）cm：駁領尖、缺角、領尖、領子外緣
FALL = 5.2                     # 後面往下蓋多長
ROLL_R = 0.22                  # 翻折半徑
GAMMA = 52.0                   # 後面翻下來的角度（0＝貼著領座往下）
OFF_G, OFF_B = 0.45, 0.45      # 離衣服、離身體至少（引擎會把太近的兩層布撐開：0.28 時領片進引擎會出現凹坑，0.6 時缺角會翹）
LIFT = 0.35                    # 駁領中段離衣服多浮多少（真的駁領是鼓的，不是貼平）
EDGE_X = -1.4                  # 門襟邊在前中心往穿的人右邊多少（左蓋右）
BUTTONS, BTN_SPACE = 2.2, 10.3 # 第一顆扣子在 V 尖下面多少、間距
POCKET = (5.4, 7.7, 11.8, 13.6)  # 胸前口袋：離前中心、上緣在 V 尖下面、寬、高；()＝沒有
N_U = 241
args(globals())
BLUE = (0.62, 0.68, 0.76)

# ---- 1. 翻折線的底：領口一圈（V 尖出發）；V 尖要保持尖的，所以頭尾固定、中間抹平 ----
P0 = gv[loop]
s0 = np.r_[0, np.cumsum(np.linalg.norm(np.roll(P0, -1, 0) - P0, axis=1))]
Ltot0 = s0[-1]
M = 720
t = np.linspace(0, Ltot0, M, endpoint=False)
Pc = np.vstack([P0, P0[:1]])


def smooth_open(R, sig):
    """抹平一條頭尾固定的線：頭尾外面用「點對稱」補出去再抹，端點不會縮進來。"""
    n = len(R) // 3
    pad = np.vstack([2 * R[:1] - R[n:0:-1], R, 2 * R[-1:] - R[-2:-n - 2:-1]])
    return gaussian_filter1d(pad, sig, axis=0)[n:n + len(R)]


R0 = smooth_open(np.stack([np.interp(np.r_[t, Ltot0], s0, Pc[:, k]) for k in range(3)], 1), 1.3 / (Ltot0 / M))
s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R0, axis=0), axis=1))]
Ltot = s[-1]
u_loop = np.interp(s0[:-1], np.r_[t, Ltot0], s)                    # 衣服領口每個頂點的弧長（alt_attach 用同一套算法）
curve = lambda q: np.stack([np.interp(q, s, R0[:, k]) for k in range(3)], 1)   # noqa: E731



def corner_u(ul):
    """ul：從 V 尖出發這一側的衣服領口頂點（遞增弧長）。外框轉角各自從哪個頂點出發 → 降點數以後角還是尖的。"""
    pick = lambda x, lo: float(min((v for v in ul if v > lo + 0.3), key=lambda v: abs(v - x)))   # noqa: E731
    uT = pick(U_T, 0.0)
    uG = pick(G, uT)
    uP = pick(max(U_P, uG + 1.3), uG)
    return uT, uG, uP, pick(max(16.0, uP + 4.0), uP)


half = u_loop[1:]
UL, UR = corner_u(np.sort(half[half < Ltot / 2])), corner_u(np.sort(Ltot - half[half > Ltot / 2]))
u = np.unique(np.round(np.r_[np.linspace(0, Ltot, N_U), UL, Ltot - np.array(UR)], 6))
u[0], u[-1] = 0.0, Ltot
u = u[np.r_[True, np.diff(u) > 1e-4]]
N_U = len(u)
left = u <= Ltot / 2                                              # 前半圈＝穿的人左邊（+x）
a_ = np.where(left, u, Ltot - u)                                  # 離 V 尖多遠

# ---- 2. 翻折線的框架：T 沿線、A 布離開衣服的方向（前面＝往 V 口裡、後面＝往上）、B 往外 ----
C = curve(u)
ctr = np.array([0, 0, C[:, 2].mean()])
fine = np.linspace(0, Ltot, 600)                                  # 鋪布用的細取樣
FC = curve(fine)
fa = np.minimum(fine, Ltot - fine)
FT = unit(np.gradient(FC, axis=0))
FT[:3], FT[-3:] = FT[4], FT[-5]
frG = np.where(fine <= Ltot / 2, UL[1], UR[1])
hs_f = HS_BACK * smoothstep((fa - frG - STAND_FROM) / STAND_LEN)
_, fi, _ = igl.point_mesh_squared_distance(FC, gv, gf)
_vn = np.nan_to_num(igl.per_vertex_normals(gv, gf))              # 沒用到的頂點（剪掉的布）法向是 nan
_vn *= np.sign((_vn[gf].mean(1) * gn).sum(1).sum())
inn = np.stack([_vn[np.linalg.norm(gv - p, axis=1) < 2.5].mean(0) for p in FC])   # 附近 2.5 cm 衣服法向的平均
sig = 1.2 / (Ltot / 600)
N_f = unit(gaussian_filter1d(inn, sig, axis=0, mode="nearest"))
Rh = FC - ctr
Rh[:, 1] = 0
Rh = unit(Rh)
A_front = unit(np.cross(FT, N_f))
A_front *= np.sign((A_front * (np.array([0, FC[0, 1] + 6, FC[0, 2]]) - FC)).sum(1))[:, None]   # 指向 V 口裡面
le = np.radians(LEAN)
A_back = UP * np.cos(le) - Rh * np.sin(le)
w = smoothstep((fa - frG + 1.0) / 5.0)[:, None]
A_f = unit(A_front * (1 - w) + A_back * w)
A_f = unit(gaussian_filter1d(A_f, sig, axis=0, mode="nearest"))
A_f = unit(A_f - (A_f * FT).sum(1, keepdims=True) * FT)
B_f = unit(np.cross(FT, A_f))
B_f *= np.sign((B_f * (Rh * w + N_f * (1 - w))).sum(1))[:, None]
Fold_f = FC + A_f * hs_f[:, None]
h = body_h(Fold_f)[0]
need = np.clip(OFF_B - h, 0, None) * smoothstep(hs_f / 1.5)
out = unit(Rh - (Rh * FT).sum(1, keepdims=True) * FT)             # 往外推時不沿著領口滑，不然三角形會被拉成一條線
Fold_f = Fold_f + out * gaussian_filter1d(need, sig, mode="nearest")[:, None]

# ---- 3. 把布沿衣服鋪出去：W[i, j]＝從翻折線第 i 點往外走 j·DB 公分 ----
DB, NB = 0.25, 48
W = np.zeros((600, NB + 1, 3))
rr = ROLL_R * smoothstep(fa / 1.5) + 0.05
W[:, 0] = Fold_f + B_f * (2 * rr)[:, None]
g = np.radians(GAMMA)
d = unit(-A_f * (1 - w) + (-A_f * np.cos(g) + B_f * np.sin(g)) * w)
keep = unit(np.cross(FT, N_f))                                    # 前面：垂直翻折線
for j in range(1, NB + 1):
    b = j * DB
    p = W[:, j - 1] + d * DB
    off = OFF_G + LIFT * np.sin(np.pi * np.clip(b / 6.0, 0, 1)) * (1 - w[:, 0]) * smoothstep(fa / 4)
    _, fi, c = igl.point_mesh_squared_distance(p, gv, gf)
    n = unit(gaussian_filter1d(gn[fi], sig * 0.8, axis=0, mode="nearest"))
    hh = ((p - c) * n).sum(1)
    near = hh < off
    p[near] += n[near] * (off - hh)[near][:, None]
    p = push_body(p, OFF_B)
    nd = p - W[:, j - 1]
    nd = unit(nd + (smooth_open(nd, 0.6 * sig) - nd) * smoothstep(fa / 2)[:, None])   # 只抹平「往哪走」，抹位置的話整片布會越縮越小
    W[:, j] = W[:, j - 1] + nd * DB
    # 還沒碰到衣服的往下垂；碰到的順著表面走
    nd = np.where(near[:, None], nd - (nd * n).sum(1, keepdims=True) * n * 0.8, nd + np.array([0, -0.10, 0]))
    d = unit(nd)


def sheet(a, b, is_left):
    """攤平座標 (a, b) → 3D（雙線性內插）。a 從 V 尖算。"""
    q = np.where(is_left, a, Ltot - a) / Ltot * 599
    i = np.clip(np.floor(q).astype(int), 0, 598)
    f = np.clip(q - i, 0, 1)[..., None]
    v = np.clip(b / DB, 0, NB - 1e-6)
    j = np.floor(v).astype(int)
    e = (v - j)[..., None]
    return (W[i, j] * (1 - f) + W[i + 1, j] * f) * (1 - e) + (W[i, j + 1] * (1 - f) + W[i + 1, j + 1] * f) * e


# ---- 外框：正面看的位置 → 攤平座標（在鋪好的布上找正面看最接近的點）----
def unroll(is_left):
    ii = np.flatnonzero((fine <= Ltot / 2) == is_left)
    ii = ii[fa[ii] < 18]
    X = W[ii].reshape(-1, 3)
    aa, bb = np.repeat(fa[ii], NB + 1), np.tile(np.arange(NB + 1) * DB, len(ii))
    out = {}
    for k, (dx, dy) in FRONT.items():
        t_ = np.array([dx if is_left else -dx, C[0, 1] + dy])
        e = np.linalg.norm(X[:, :2] - t_, axis=1)
        m_ = int(np.argmin(e))
        out[k] = (float(aa[m_]), float(bb[m_]))
        if e[m_] > 0.6:
            print(f"  {k}（{'左' if is_left else '右'}）離想要的位置 {e[m_]:.1f} cm")
    return out


E2 = np.zeros((N_U, 2))                                           # 每一欄外端的 (a, b)
for side, (uT, uG_, uP, uS), lr in ((left, UL, True), (~left, UR, False)):
    c = unroll(lr)
    aS = c["S"][0]
    # 後面接一點直的再彎，領子外緣從領尖到肩膀是一條直線
    A_ = [(0.0, (0.0, 0.0)), (uT, c["T"]), (uG_, c["Q"]), (uP, c["P"]), (uS, c["S"]), (uS + 5.0, (max(uS, aS) + 5.0, FALL)), (Ltot / 2, (Ltot / 2, FALL))]
    print("  左" if lr else "  右", {k: tuple(round(x, 1) for x in v) for k, v in c.items()})
    for k in range(2):
        E2[side, k] = np.interp(a_[side], [v for v, _ in A_], [e[k] for _, e in A_])

# ---- 4. 每一欄：縫線 → 領座 → 翻折 → 鋪在衣服上的布 ----
at = lambda X: np.stack([np.interp(u, fine, X[:, k]) for k in range(3)], 1)   # noqa: E731
A, B, Fold = unit(at(A_f)), unit(at(B_f)), at(Fold_f)
hs, r_u = np.interp(u, fine, hs_f), np.interp(u, fine, rr)
Fold = np.where(hs[:, None] < 1e-3, C, Fold)
NS, NR, NF = 7, 6, 22
stand = C[:, None] + (Fold - C)[:, None] * np.linspace(0, 1, NS)[None, :, None]
th = np.linspace(0, np.pi, NR + 1)[1:]
roll = np.stack([Fold + B * (r_u * (1 - np.cos(q)))[:, None] + A * (r_u * np.sin(q))[:, None] for q in th], 1)
q = np.linspace(0, 1, NF)[None, :]
fall = sheet(a_[:, None] + (E2[:, :1] - a_[:, None]) * q, E2[:, 1:] * q, left[:, None] & np.ones((1, NF), bool))
fall[:, 0] = roll[:, -1]
fall = wrap_garment(push_body(fall.reshape(-1, 3), OFF_B * 0.9), OFF_G * 0.95).reshape(fall.shape)
fall[:, 0] = roll[:, -1]
for k in range(IRON):      # 熨平：外框和翻折線不動，中間往四周的平均靠；最後幾次邊抹邊貼回衣服上方（衣身的小皺褶不要印到領片上，進引擎會變凹坑）
    mid = (fall[:-2, 1:-1] + fall[2:, 1:-1] + fall[1:-1, :-2] + fall[1:-1, 2:]) / 4
    fall[1:-1, 1:-1] += 0.8 * (mid - fall[1:-1, 1:-1])
    if k % 20 == 19:
        fall[1:-1, 1:-1] = wrap_garment(push_body(fall[1:-1, 1:-1].reshape(-1, 3), OFF_B * 0.9), OFF_G * 0.95).reshape(fall[1:-1, 1:-1].shape)
grid = np.concatenate([stand, roll, fall], 1)
grid[0] = grid[-1] = C[0]                                          # V 尖：兩邊收成同一點
nrow = grid.shape[1]
collar_V, collar_F = grid.reshape(-1, 3), grid_faces(N_U, nrow)
WC = float(np.linalg.norm(np.diff(grid, axis=1), axis=2).sum(1).max())
kP = [int(np.argmin(np.abs(u - c_))) for c_ in (UL[2], Ltot - UR[2])]
kT = [int(np.argmin(np.abs(u - c_))) for c_ in (UL[0], Ltot - UR[0])]
kb = int(np.argmin(np.abs(u - Ltot / 2)))
print(f"領口一圈（含 V 邊）{Ltot:.1f} cm；V 尖高 {C[0, 1]:.1f}；兩領尖距離 {np.linalg.norm(grid[kP[0], -1] - grid[kP[1], -1]):.1f} cm、"
      f"兩駁領尖距離 {np.linalg.norm(grid[kT[0], -1] - grid[kT[1], -1]):.1f} cm；後面布長 領座 {hs[kb]:.1f}＋翻領 {np.linalg.norm(np.diff(fall[kb], axis=0), axis=1).sum():.1f}")
print(f"離身體最近 {body_h(collar_V)[0].min():.2f} cm")


# ---- 貼片：門襟邊、扣子、口袋 ----
def on_front(x, y, lift):
    p, n = front_hit(x, y)
    return (None, None) if p is None else (p + n * lift, n)


def line(pts, w=0.07, lift=0.10):
    r = [on_front(x, y, 0.0) for x, y in pts]
    r = [(p, n) for p, n in r if p is not None]
    return strip([p for p, _ in r], [n for _, n in r], w, lift)


y0 = C[0, 1]
y_hem = min(y for y in np.arange(y0 - 90, y0, 0.25) if front_hit(EDGE_X, y)[0] is not None and front_hit(0.0, y)[0] is not None)
st = [line([(EDGE_X * smoothstep((y0 + 0.2 - y) / 3.0), y) for y in np.linspace(y0 - 0.3, y_hem + 0.2, 160)], 0.16)]
by = np.arange(y0 - BUTTONS, y_hem + 6, -BTN_SPACE)
btn = [button(*on_front(0.0, y, 0.10), 0.5) for y in by]
buttons, holes = merge([a for a, _ in btn]), merge([b for _, b in btn])
placket = EMPTY
if POCKET:
    px, py, pw, ph = POCKET
    xs, ys = np.linspace(px, px + pw, 22), np.linspace(y0 - py, y0 - py - ph, 26)
    k = [[on_front(x, y, 0.13)[0] for x in xs] for y in ys]
    placket = (np.array(k).reshape(-1, 3), grid_faces(len(ys), len(xs)))
    x0, x1, yt, yb = px + 0.15, px + pw - 0.15, y0 - py, y0 - py - ph + 0.15
    seg = lambda p, q: [(p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f) for f in np.linspace(0, 1, 40)]   # noqa: E731
    st += [line(seg(*e), 0.07, 0.17) for e in (((x0, yt), (x0, yb)), ((x1, yt), (x1, yb)), ((x0, yb), (x1, yb)), ((x0, yt - 2.4), (x1, yt - 2.4)), ((x0, yt), (x1, yt)))]
stitch = merge(st)
print(f"扣子 {len(by)} 顆；下襬高 {y_hem:.1f}")
if __name__ == "__main__":
    import sweep_fig
    sweep_fig.draw(globals(), cloth=(0.80, 0.82, 0.84))
