# -*- coding: utf-8 -*-
r"""縫衣服用的「架子」身體（2026-12-10）：瘦的軀幹 ＋ β=0 身體的肩膀和手臂。

為什麼：縫衣服的身體只用來決定衣服縫好的形狀（引擎裡衣服還是穿在使用者身上），它要做到兩件事：
  1. 軀幹比衣服小：尺寸表胸圍比身體小的合身款（z05、z07）才不會被撐開 → 用瘦的 betas 身體
  2. 肩膀、手臂夠寬：落肩款（z06）的肩線和袖子要靠肩膀、上臂撐住
很瘦的 betas 身體（胸圍 69）手臂只剩約 2.4 cm 粗（β=0 是 11.9），z06 縫上去肩角被壓 1～2.5 cm、
肩寬短 0.6～1.9、袖子皺成一團短 1～2.4。SMPL-X 的 betas 沒有單獨管肩寬的，所以直接混合頂點：
同一套拓樸，軀幹中間（|x| < X_IN）用瘦身體，往外到 X_OUT 漸變成 β=0；高度上腋下以下用瘦身體，
腋下往上 Y_HI 內漸變。手臂整條、肩膀都是 β=0，脖子、頭、腋下以下的軀幹和腿是瘦身體。
結果（_batch_hybrid）：z06 肩寬差 −0.2～−0.6、袖長 −0.7～+0.2，z07 照舊，布都沒被拉長。不像人沒關係。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "body_fit"))
import measure_body as mb  # noqa: E402
import smplx_body  # noqa: E402

X_IN, X_OUT = 6.0, 12.0  # cm，離身體中線多遠開始／完全換成 β=0
Y_LO, Y_HI = 0.0, 4.0    # cm，腋下往上多高開始／完全換成 β=0


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def make_scaffold(gender, betas):
    """回傳 (頂點 m, 面, 蒙皮權重)，介面和 smplx_body.make_body 一樣。"""
    v0, f, _ = smplx_body.make_body(gender)
    v1, _, wts = smplx_body.make_body(gender, betas)
    c1 = v1 * 100
    armpit = mb.measure(c1, f)["_levels"]["腋下（胸圍）"]
    w = _smooth((np.abs(c1[:, 0]) - X_IN) / (X_OUT - X_IN)) * _smooth((c1[:, 1] - armpit - Y_LO) / (Y_HI - Y_LO))
    return v1 + w[:, None] * (v0 - v1), f, wts


ROD_TO_M = 1.00      # 延長棍伸到離身體中線多遠（m）：25 件 gr 袖口最遠 0.94（z01 XL）
ROD_BACK_M = 0.03    # 棍子從手腕往回伸進前臂多少，和前臂重疊（兩個封閉網格聯集，碰撞用 winding number 沒問題）
ROD_SEGMENTS = 24
ROD_RING_M = 0.02


def add_arm_rods(v, f, gender):
    """手腕以外（手掌、手指）拿掉、洞口封起來，接一根和手腕一樣粗的直棍伸到離中線 ROD_TO_M（2026-12-21 試驗）。
    為什麼：架子身體的手是很瘦身體的（混合權重看高度，T-pose 手臂幾乎都在門檻下），肩峰到手腕只有 42 cm、指尖在
    離中線 74 cm；25 件 gr 有 24 件袖口超過，袖子最後一段沒東西撐、縫的時候擠在一起。棍子要和手腕一樣細，
    比袖口粗的話縫的時候會把袖口撐開，撐開的長度會被引擎當成布原長。
    回傳 (頂點 m, 面)；拿掉手以後頂點編號會變，只拿來縫（碰撞），不要拿去對 SMPL-X 頂點編號。"""
    J = np.asarray(smplx_body.load_model(gender)["J_regressor"], float) @ v
    hand = np.zeros(len(v), bool)
    axes = []
    for elbow, wrist in ((18, 20), (19, 21)):
        d = J[wrist] - J[elbow]
        d /= np.linalg.norm(d)
        hand |= (v - J[wrist]) @ d > 0
        axes.append((J[wrist], d))
    keep_f = f[~np.any(hand[f], axis=1)]
    used = np.unique(keep_f)
    remap = -np.ones(len(v), np.int64)
    remap[used] = np.arange(len(used))
    V, F = [v[used]], [remap[keep_f]]
    n = len(used)
    # 手腕的洞口：用中心點扇形封起來（方向照洞口的邊在面裡的方向反過來，法線朝外）
    import igl
    for loop in igl.all_boundary_loop(F[0]):
        c = V[0][loop].mean(0)
        V.append(c[None]); ci = n; n += 1
        F.append(np.stack([np.roll(loop, -1), loop, np.full(len(loop), ci)], 1))
    # 直棍
    t = np.linspace(0, 2 * np.pi, ROD_SEGMENTS, endpoint=False)
    loops = igl.all_boundary_loop(F[0])  # 兩個手腕洞口（SMPL-X 嘴巴本來也有一個洞，上面一起封了）
    for p, d in axes:
        ring = V[0][min(loops, key=lambda lp: np.linalg.norm(V[0][lp].mean(0) - p))]
        r = np.mean(np.linalg.norm(np.cross(ring - p, d), axis=1))  # 棍子半徑＝手腕洞口到骨頭軸的平均距離
        u = np.cross(d, [0.0, 0.0, 1.0]); u /= np.linalg.norm(u); w = np.cross(d, u)
        start = p - ROD_BACK_M * d
        length = (ROD_TO_M - abs(start[0])) / abs(d[0])
        k = max(2, int(np.ceil(length / ROD_RING_M)) + 1)
        rings = [start + s * d + r * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * w) for s in np.linspace(0, length, k)]
        base = n
        V.append(np.vstack(rings)); n += k * ROD_SEGMENTS
        m = ROD_SEGMENTS
        for i in range(k - 1):
            a = base + i * m + np.arange(m); b = base + i * m + (np.arange(m) + 1) % m
            F.append(np.stack([a, b, b + m], 1)); F.append(np.stack([a, b + m, a + m], 1))
        for end, flip in ((0, True), (k - 1, False)):
            c = start + (0 if end == 0 else length) * d
            V.append(c[None]); ci = n; n += 1
            a = base + end * m + np.arange(m); b = base + end * m + (np.arange(m) + 1) % m
            F.append(np.stack([b, a, np.full(m, ci)], 1) if flip else np.stack([a, b, np.full(m, ci)], 1))
    V, F = np.vstack(V), np.vstack(F).astype(np.int64)
    # 每一塊（身體、兩根棍子）各自檢查法線朝外：體積要是正的，不是就整塊翻面
    import scipy.sparse.csgraph as cg
    from scipy.sparse import coo_matrix
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    _, lab = cg.connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    flab = lab[F[:, 0]]
    for c in np.unique(flab):
        sel = flab == c
        a, b, cc = V[F[sel, 0]], V[F[sel, 1]], V[F[sel, 2]]
        if np.einsum("ij,ij->i", a, np.cross(b, cc)).sum() < 0:
            F[sel] = F[sel][:, ::-1]
    return V, F
