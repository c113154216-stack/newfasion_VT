# -*- coding: utf-8 -*-
r"""高領：從領口往上長一圈筒狀羅紋（2026-12-28）。三種款式同一套規則，差在參數（run_polo.py 的 PRESET_TURTLE…）：
  翻折高領（i32、i36）：筒子往上到下巴底下，頂端翻半圈，外層再往下蓋到領口縫線附近
  立高領（i34、h09）  ：只有一層；h09 頂端自然捲一小圈（ROLL_R 小、FALL 短）
  半高領（i33、i35）  ：只有一層、比較矮
做法：
  1. 縫線：衣身領口一圈，低通濾波去鋸齒（同 POLO）
  2. 頂圈：在一個前低後高的斜面上切脖子的剖面（人的下巴在前面、後腦在後面，高領的開口就是這樣斜的），
     往外 GAP，只留幾個諧波 → 圓順的一圈；開口比脖子大多少由 GAP 決定
     前面的高度會自動停在下巴底下 CHIN 公分（人偶脖子短，商品的 20 cm 高領放不下就矮一點）
  3. 筒身：每一欄從縫線連到頂圈，中間鼓出 BULGE；離身體不到 OFF_B 的整欄往外推（沿領口抹平，不一點一點推）
  4. 翻折：半圈，半徑 ROLL_R；外層往下 FALL 公分，下緣往外張 FLARE、碰到衣服就貼上去
  5. SLOUCH：外層和開口有一點點不規則的高低、鬆緊（固定亂數，同一件每次一樣），不然像塑膠管
執行：一般由 run_polo.py 叫（alt_attach.py --shape=turtle_sweep …）；單獨看：
  .venv\Scripts\python tools\polo_collar\turtle_sweep.py --code=i36 H_FRONT=6 H_BACK=8 FALL=7
"""
import zlib

import igl
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from sweep_base import *  # noqa: F401,F403
from sweep_base import args, body_h, bf, bv, fix_length, grid_faces, gv, loop, push_body, rt, smooth_loop, smoothstep, unit, wrap_garment, CODE, EMPTY, UP

H_FRONT, H_BACK = 6.0, 7.5     # 筒子的高度（沿布，cm）：前中心、後中心
CHIN = 0.7                     # 前面頂端至少離下巴底這麼多
GAP_F, GAP_B, GAP_S = 0.9, 0.7, 0.7   # 頂圈離脖子：前、後、兩側
BULGE = 0.25                   # 筒身中段往外鼓
OFF_B = 0.35                   # 筒身離身體至少
FALL = 0.0                     # 外層往下的長度（後中心）；0＝不翻折（立領）
FALL_F = None                  # 外層在前中心的長度；None＝同筒子前後比例
ROLL_R = 0.30                  # 翻折半徑（兩層布的距離＝2 倍）
FLARE = 0.5                    # 外層下緣比上緣多往外多少
SLOUCH = 0.0                   # 不規則程度（cm）
RIB = 0.45                     # 一條羅紋多寬（畫圖、貼圖用）
RIB_BAND = 0.0                 # 半高領下緣的車縫線（離縫線多遠；0＝沒有）
HARM = 7                       # 縫線抹平留幾個諧波（高領的接縫是圓的，比襯衫 12 個少）
WC = 1.0
N_U = 241
args(globals())
BLUE = (0.35, 0.42, 0.50)

# ---- 1. 縫線 ----
R0, s, Ltot, t, Ltot0 = smooth_loop(gv[loop], HARM)
u = np.linspace(0, Ltot, N_U)                                   # 頭尾同一點（前中心）
C = np.stack([np.interp(u, s[:-1], R0[:, k], period=Ltot) for k in range(3)], 1)
C[-1] = C[0]
kb = int(np.argmin(C[:, 2]))                                    # 後中心
ctr = C.mean(0)

# ---- 2. 頂圈：斜面切脖子 ----
def ray(o, d):
    h = igl.ray_mesh_intersect(o, d, bv, bf)
    return min(q[4] for q in h) if h else np.nan


# 下巴底：前中心線上從縫線往上、離脖子前緣 1.5 cm 的地方往上打，第一個碰到的就是下巴底
_zf = lambda y: ray(np.array([0, y, -2.0]), np.array([0, 0, 1.0])) - 2.0   # noqa: E731
_p = np.array([0, C[0, 1] + 0.5, _zf(C[0, 1] + 1.0) + 1.5])
y_chin = _p[1] + ray(_p, UP)
y_f = min(C[0, 1] + H_FRONT, y_chin - CHIN)
y_b = C[kb, 1] + H_BACK
print(f"下巴底 {y_chin:.1f} cm；頂端 前 {y_f:.1f}（從縫線往上 {y_f - C[0, 1]:.1f}，想要 {H_FRONT}）、後 {y_b:.1f}（{H_BACK}）")
z_f, z_b = _zf(y_f) + GAP_F, -(ray(np.array([0, y_b, -2.0]), np.array([0, 0, -1.0])) + 2.0) - GAP_B
O = np.array([0, (y_f + y_b) / 2, (z_f + z_b) / 2])              # 斜面中心
e2 = unit(np.array([0, y_f - y_b, z_f - z_b]))                   # 斜面上往前
half = np.linalg.norm([0, y_f - y_b, z_f - z_b]) / 2
# 每一欄在頂圈的角度：縫線弧長均勻 → 頂圈弧長也均勻（布才不會扭）；先取密的一圈再照弧長分
ang = np.linspace(0, 2 * np.pi, 256, endpoint=False)
rad = np.array([ray(O, np.sin(a) * np.array([1.0, 0, 0]) + np.cos(a) * e2) for a in ang])
rad = np.where(np.isfinite(rad), rad, np.nanmedian(rad))
gap = GAP_S + (GAP_F - GAP_S) * np.clip(np.cos(ang), 0, 1) ** 2 + (GAP_B - GAP_S) * np.clip(-np.cos(ang), 0, 1) ** 2
want = np.minimum(rad, np.median(rad) * 1.35) + gap              # 斜面切到下巴／耳朵下緣的地方不要跟著凸
Fq = np.fft.rfft(maximum_filter1d(want, 9, mode="wrap"))
Fq[5:] = 0
rs = np.fft.irfft(Fq, n=256)
Rt = O + (rs * np.sin(ang))[:, None] * np.array([1.0, 0, 0]) + (rs * np.cos(ang))[:, None] * e2
sT = np.r_[0, np.cumsum(np.linalg.norm(np.roll(Rt, -1, 0) - Rt, axis=1))]
# 對應：前中心對前中心、後中心對後中心，中間照弧長比例
frac = np.where(np.arange(N_U) <= kb, u / u[kb] / 2, 0.5 + (u - u[kb]) / (Ltot - u[kb]) / 2)
want_s = np.where(frac <= 0.5, frac * 2 * sT[128], sT[128] + (frac - 0.5) * 2 * (sT[-1] - sT[128]))
Top = np.stack([np.interp(want_s, sT, np.r_[Rt[:, k], Rt[0, k]]) for k in range(3)], 1)
Top[-1] = Top[0]
print(f"縫線一圈 {Ltot:.1f} cm、頂圈 {sT[-1]:.1f} cm")

ws = lambda a, sig: gaussian_filter1d(a[:-1], sig, axis=0, mode="wrap")   # noqa: E731  沿領口抹平（頭尾相接）


def wrap_close(a):
    return np.concatenate([a, a[:1]])


rng = np.random.default_rng(zlib.crc32(CODE.encode()))


def wobble(sig, amp):
    """沿領口慢慢變的不規則（平均 0、最大約 amp）。"""
    w = gaussian_filter1d(rng.standard_normal(N_U - 1), sig, mode="wrap")
    w -= w.mean()
    return wrap_close(w / np.abs(w).max() * amp)


Rh = Top - O
Rh[:, 1] = 0
Rh = unit(Rh)
if SLOUCH > 0:
    Top = Top + UP * wobble(14, SLOUCH * 0.7)[:, None] * smoothstep((C[:, 2].max() - C[:, 2]) / 2)[:, None] \
        + Rh * (wobble(9, SLOUCH) + SLOUCH * 0.5).clip(0)[:, None]

# ---- 3. 筒身 ----
NS, NR, NF = 11, 7, 16
fr = np.linspace(0, 1, NS)


def tube(Top):
    g = C[:, None] + (Top - C)[:, None] * fr[None, :, None]
    return g + (Rh[:, None] * np.sin(np.pi * fr)[None, :, None]) * BULGE


stand = tube(Top)
for _ in range(4):      # 整欄往外推：每一列各自看差多少，沿領口取包絡再抹平
    h = body_h(stand[:, 1:].reshape(-1, 3))[0].reshape(N_U, NS - 1)
    need = np.clip(OFF_B * np.clip(fr[1:] * 4, 0.3, 1) - h, 0, None)
    if need.max() < 0.02:
        break
    need = np.stack([wrap_close(gaussian_filter1d(maximum_filter1d(need[:-1, j], 9, mode="wrap"), 4, mode="wrap")) for j in range(NS - 1)], 1)
    need = gaussian_filter1d(need, 0.8, axis=1, mode="nearest")
    stand[:, 1:] += Rh[:, None] * need[:, :, None]
Fold = stand[:, -1]
hs = np.linalg.norm(np.diff(stand, axis=1), axis=2).sum(1)
print(f"筒身高（沿布）：前 {hs[0]:.1f}、側 {hs[kb // 2]:.1f}、後 {hs[kb]:.1f} cm")

# ---- 4. 翻折＋外層 ----
A = unit(stand[:, -1] - stand[:, -4])                             # 頂端往上的方向
B = unit(Rh - (Rh * A).sum(1, keepdims=True) * A)                 # 往外
if FALL > 0:
    th = np.linspace(0, np.pi, NR + 1)[1:]
    roll = np.stack([Fold + B * (ROLL_R * (1 - np.cos(a))) + A * (ROLL_R * np.sin(a)) for a in th], 1)
    ff = FALL * hs[0] / hs[kb] if FALL_F is None else FALL_F
    back = smoothstep((C[0, 2] - C[:, 2]) / (C[0, 2] - C[kb, 2]))
    Lf = ff + (FALL - ff) * back
    if SLOUCH > 0:
        Lf = Lf + wobble(16, SLOUCH * 0.8)
    # 外層沿著筒身往下（離筒身 2R，越往下越鬆），比筒身長的部分順著往下
    q = np.linspace(0, 1, NF)
    fall = np.zeros((N_U, NF, 3))
    for i in range(N_U):
        path = stand[i, ::-1]                                     # 從頂往縫線
        path = np.vstack([path, path[-1] + (unit(path[-1] - path[-3]) * 0.6 + Rh[i] * 0.4) * 6.0])
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        fall[i] = np.stack([np.interp(q * Lf[i], d, path[:, k]) for k in range(3)], 1)
    loose = 2 * ROLL_R + FLARE * q[None, :] ** 1.3 * np.ones((N_U, 1))
    if SLOUCH > 0:
        loose = loose + (wobble(7, SLOUCH) + SLOUCH * 0.3)[:, None] * np.sin(np.pi * q * 0.75)[None, :]
    fall = fall + Rh[:, None] * np.maximum(loose, 2 * ROLL_R * 0.9)[:, :, None]
    fall[:, 0] = roll[:, -1]
    for _ in range(6):
        fall = wrap_garment(push_body(fall.reshape(-1, 3), 0.45), 0.30).reshape(fall.shape)
        fall[:, 0] = roll[:, -1]
        fall = np.stack([fix_length(fall[i], Lf[i]) for i in range(N_U)])
        fall[:-1, 1:] = gaussian_filter1d(fall[:-1, 1:], 2.0, axis=0, mode="wrap")
        fall[-1] = fall[0]
else:   # 立領：不翻折。後面幾列疊在頂端，alt_attach 會合成一點
    roll = np.repeat(Fold[:, None], NR, 1)
    fall = np.repeat(Fold[:, None], NF, 1)
grid = np.concatenate([stand, roll, fall], 1)
grid[-1] = grid[0]
nrow = grid.shape[1]
collar_V, collar_F = grid.reshape(-1, 3), grid_faces(N_U, nrow)
WC = float(np.linalg.norm(np.diff(grid, axis=1), axis=2).sum(1).max())
# 檢查：伸縮（每一列一圈的長度 ÷ 縫線）、穿進身體
girth = np.linalg.norm(np.diff(grid, axis=0), axis=2).sum(0)
print(f"一圈長度：縫線 {girth[0]:.1f}、筒頂 {girth[NS - 1]:.1f}、外層下緣 {girth[-1]:.1f} cm；離身體最近 {body_h(collar_V)[0].min():.2f} cm")

placket = stitch = buttons = holes = EMPTY
if __name__ == "__main__":
    import sweep_fig
    sweep_fig.draw(globals())
