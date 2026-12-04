# -*- coding: utf-8 -*-
"""POLO 第 9 步：照真實的做衣服順序重做門襟＋領子，讓左右兩片真的疊在一起。

之前（第 2–6 步）：先在完整的領口上做一整圈領子 → 再剪開前片 → 把領子兩端硬接在開口上。
  問題：領子兩端在同一點、同一層；上層門襟在前中心那條邊跟下層重合 → 看不出「一片蓋在另一片上」，領端擠成一團。

這一步照工廠的順序：
  1. 剪開口（第 5 步）。
  2. 上層抬高：右前片開口旁（扣起來時蓋在上面的那片）整塊抬高一層布厚 T_OFF，
     離開口 RAISE_FULL 公分內抬滿，到 RAISE_END 公分漸漸回到原位；開口底那 2 cm 漸漸收回（兩層在那裡縫死）。
  3. 兩邊各接門襟延伸（第 6 步的做法）：右片的門襟蓋在左前片外面、左片的門襟藏在右前片裡面。
  4. 最後才上領子：領子從「下層門襟的外緣（CF−2）」開始，沿左片門襟頂端 → 左邊領口 → 後中心 → 右邊領口
     → 右片門襟頂端，到「上層門襟的外緣（CF+2）」結束。領子兩端各被一邊門襟包住（真的 POLO 就是這樣縫的）。
     → 扣起來時，前中心左右各 W/2 這段，右邊的領子疊在左邊的領子外面，跟門襟一樣分上下兩層。
  5. 領子放鬆時加「層次限制」：左端（下層）整段要待在右端領座的裡面（第 7 步用的同一套）。
  6. 全扣（第 7 步，扣子綁定長度＝兩層之間的距離），再加第 8 步的細節。

執行（newfashion_VT 根目錄）：
  .venv\\Scripts\\python tools\\polo_collar\\step9_sew_order.py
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
from neck import ROOT, neck_loop  # noqa: E402
from step2_reference_collar import STAND, TIP_BACK, reference_collar  # noqa: E402
from step3_place_collar import GAP_FOLD, LEAN, SPREAD, frames, smooth_loop  # noqa: E402
from step4_sew_relax import SUB  # noqa: E402
from step5_cut_front import cut_front  # noqa: E402
from step6_placket import NCOL, T_OFF, W, extension, grid_faces, section_y, vertex_normals_front  # noqa: E402
from step7_buttons import kind_of, run, solve  # noqa: E402
from step8_details import BUTTONS, cam_at, details, make_drawer, three_views  # noqa: E402
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
sys.path.insert(0, str(ROOT / "flows" / "body_fit"))
import render_textured as rt  # noqa: E402
from sew import mesh_edges  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
OUT = ROOT / "output" / "polo_collar"

END_COLS = 0                       # 領子兩端各伸過 CF 幾欄門襟（1 欄＝1 cm）。試過 1：下層領端夾在喉嚨和上層領座之間沒空間，拉長 57～107%
                                   # 0＝兩端都停在 CF（照參考照片），一上一下隔一層布厚
RAISE_FULL, RAISE_END = 2.5, 5.0   # 右前片抬高：開口旁幾公分內抬滿、幾公分外回到原位
OVL_IN, OVL_OUT = 0.0, 0.7         # 疊在一起那段：下層領子往裡、上層領子往外多擺幾公分（下層往裡會擠到脖子，所以只把上層往外擺）
SPACER = 5.0                       # 領座／領片兩層間隔的權重（同第 4 步）
TILT_MAX = 60.0                    # 領子最多往外倒幾度
CLEAR = 0.5                        # 擺放時領子離身體至少幾公分
# 領子的形狀（第 11 步改成真的 POLO 領；OLD_COLLAR 是第 2～10 步用的，留著比較）
POLO_COLLAR = dict(stand_back=3.0, stand_front=1.5, taper=12.0, fall=4.5, flare=0.30, spread=50.0, gap=0.25)
OLD_COLLAR = dict(stand_back=3.0, stand_front=3.0, taper=12.0, fall=4.0, flare=0.0, spread=SPREAD, gap=GAP_FOLD)
COLLAR = POLO_COLLAR
#   stand_back／stand_front：領座高（後面／兩端），中間從兩端往後 taper 公分內平滑變化
#   fall：翻領寬（從翻折線到外緣）
#   flare：翻領外緣比領口長多少（0.3＝長 30%）。羅紋可以撐開，外緣落在比較大的一圈上，領片才會往外攤；
#          攤平的布條因此從長方形變成扇形（外緣比較長）。0＝直布條，外緣被鎖成跟領口一樣長，只能貼著領座垂下
#   spread：翻領和垂直方向的夾角；gap：翻折處兩層布的距離
# 領座從剪開的地方（兩端）才開始長高：兩端各伸過 CF 疊在一起、領尖自然交叉（第 12 步）
CROSS_COLLAR = dict(POLO_COLLAR, stand_front=0.5, tip_back=3.5)   # 兩端疊 2 cm，領尖多收一點才張得開成倒 V
# 照工廠做法（第 13 步）：兩條門襟沿車縫線平行往上長成高領、再往下翻成 POLO 領
#   → 領子兩端各到門襟外緣（END_COLS＝2 欄＝W/2），兩端疊滿門襟寬；端口是直的（不斜切，tip_back＝0），
#     領尖的角度由翻下來時外緣撐開自然形成（針織 POLO 領本來就是長方形羅紋、兩端平切）
PLACKET_COLLAR = dict(POLO_COLLAR, tip_back=0.0)
# 照真實製程（第 17 步）：長方形羅紋領（兩端平切、停在前中心），先立起來縫成高領，再往下翻、靠自己的重量落下來貼在衣服上
#   rib：翻領沿領子方向可以撐開到多長（羅紋），被拉長不出力、被壓短才出力 → 外緣要多長就撐多長，不會擠出波浪
#   weight：領子自己的重量（每點往下的力）；garment：翻領不能穿過底下的衣服（以前只避開身體）
FOLD_COLLAR = dict(stand_back=3.0, stand_front=2.5, taper=12.0, fall=4.5, flare=0.0, spread=35.0, gap=0.25,
                   tip_back=0.0, drape=True, rib=0.40, weight=0.03, spread_end=75.0, end_lean=0.0, lean_zone=8.0)   # end_lean：硬把兩端領座往外扳（試過：放鬆後會被推回去合起來；改由領口線的形狀讓它自然外傾）
# 真實順序（第 18 步）：先立成高領縫上 → 分 fold_steps 小步往下翻（引導權重 guide_w）→ 鬆手靠重量落下
PROCESS_COLLAR = dict(FOLD_COLLAR, process=True, spread_end=FOLD_COLLAR["spread"], fold_steps=6, guide_w=3.0)
# 用已經摺好的領子縫上去、門襟那一塊空著不縫（第 19 步，使用者提議）
SKIP_COLLAR = dict(FOLD_COLLAR, skip_placket=True, end_stiff=3.0, end_hold=6.0, end_hold_w=30.0,
                   spread=58.0, spread_end=58.0, rib=0.70)
#   領口縮到 44 cm 後（第 15 步 _polo_cut 用 u＝−0.35 的衣身），翻領照 35° 翻、羅紋最多撐 40% 會貼著領座站著像高領；
#   翻開到 58°、羅紋可撐 70%，外緣才夠長、往外下方蓋到肩上
# 我自己照 POLO 製程理解做的版本（第 20 步）：
#   長方形羅紋領，兩端各停在自己那條門襟的中線（前中心），扣起來邊對邊碰在第一顆扣子上方、右端在上一層；
#   兩端被門襟頂端包住車好（硬挺）→ 兩端 6 cm 固定在擺上去的形狀（end_hold，布長用擺上去的長度）；
#   領座在前面往外傾 end_lean 度做出扣子上方的 V，翻領順著往外下方翻（spread）、靠羅紋撐開蓋到肩上
MY_COLLAR = dict(SKIP_COLLAR, skip_placket=False, end_lean=25.0, lean_zone=4.0)
# 使用者指定（第 21 步）：領子整體寬度留一半（7.5 → 3.75 cm）、從領口立起來的部分（領座）＝整體的 10%、
#   其他往下翻垂下來；門襟那塊不縫領子（兩端停在門襟外緣）
_W = (SKIP_COLLAR["stand_back"] + SKIP_COLLAR["fall"]) / 2
USER_COLLAR = dict(SKIP_COLLAR, stand_back=0.10 * _W, stand_front=0.10 * _W, fall=0.90 * _W, tilt_max=0.0)
# 第 22 步：後領的領座佔 15%（前面維持 10%），翻領隆起成一段大圓弧（彎 40°）
DOME_COLLAR = dict(USER_COLLAR, stand_back=0.15 * _W, fall=0.85 * _W, arc=40.0)   # （理解錯的版本：翻領剖面彎起來）
# 第 22 步（照使用者的圖）：攤平的領子下緣直、上緣是大圓弧，後中心寬 3.75 cm、兩端剩 40%；領座後 15%、前 10%
ARCH_COLLAR = dict(USER_COLLAR, arch=True, width_mid=_W, end_ratio=0.40, stand_ratio_back=0.15, stand_ratio_front=0.10)
# 第 23 步：大小比較後最像照片的一組（B）：後中心寬 7 cm、兩端 80%、領座後 30%／前 25%（約 2.1／1.4 cm）
BIG_COLLAR = dict(ARCH_COLLAR, width_mid=7.0, end_ratio=0.80, stand_ratio_back=0.30, stand_ratio_front=0.25, tilt_max=TILT_MAX)
# 第 24 步（使用者畫的比例、大小用 B）：領子上緣大圓弧、兩端 40%；領座是後中心最高（領子中間的 49%＝3.4 cm）往兩端降到 0 的小山丘
PIC_COLLAR = dict(BIG_COLLAR, end_ratio=0.40, stand_bump=True, stand_mid=0.49 * 7.0, stand_min=0.1)
LAYER_ALL = False                  # 層次限制要不要管上層那端的整段領子（見 build_sewn）
EDGE_ROLL = True                   # 上層門襟加折邊（B）
EDGE_SEG = 4                       # 折邊半圈切幾段
EDGE_RMAX = 0.25                   # 折邊半徑上限（cm）
USE_LAYERS = True                  # 除錯用：關掉領子的層次限制


def smooth01(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def raise_top(x, f, le, re_):
    """右前片開口旁（上層）抬高 T_OFF。"""
    nrm = np.nan_to_num(vertex_normals_front(x, f))
    cfx, y_bot = x[le[0], 0], x[le[-1], 1]
    right = (x[:, 0] < cfx - 1e-6) & (x[:, 2] > 0)
    right[re_[:-1]] = True
    right[le[-1]] = False
    wx = smooth01((RAISE_END - (cfx - x[:, 0])) / (RAISE_END - RAISE_FULL))
    wy = smooth01((x[:, 1] - y_bot) / 2.0)
    used = np.zeros(len(x), bool)
    used[np.unique(f)] = True
    w = right * used * wx * wy
    return x + T_OFF * w[:, None] * nrm, w


def collar_path(grids, le, re_, xg=None):
    """領子下緣要縫的那條線（頂點編號）：下層門襟外緣 → 左片門襟頂 → 領口一圈 → 右片門襟頂 → 上層門襟外緣。"""
    _, loop, _, _, _ = neck_loop()
    assert loop[0] == le[0]
    if COLLAR.get("skip_placket") and xg is not None:
        # 門襟那一塊不縫（第 19 步）：領子只縫在門襟兩側的領口上，兩端各停在門襟外緣（前中心左右各 W/2），
        # 門襟頂端空著 → 兩端隔著門襟寬、不會疊在一起；門襟頂端和第一顆扣子從兩個領尖中間露出來
        cfx = xg[loop[0], 0]
        front = xg[loop, 2] > xg[loop, 2].mean()
        dx = xg[loop, 0] - cfx
        # 左右各取最靠近門襟外緣（前中心 ±W/2）的領口點，兩端才對稱（領口點約每 1.7～2 cm 一個；
        # 原本「第一個超過 W/2 的點」會讓一邊停在 2.1、另一邊跳到 3.3 cm）
        half = len(loop) // 2
        i0 = int(np.argmin(np.where(front[:half], np.abs(dx[:half] - W / 2), 1e9)))
        i1 = half + int(np.argmin(np.where(front[half:], np.abs(-dx[half:] - W / 2), 1e9)))
        return loop[i0:i1 + 1], loop, np.arange(i0, i1 + 1)
    U, T = grids["placket_under"], grids["placket_top"]
    path = np.r_[U[0, END_COLS:0:-1], loop, re_[0], T[0, 1:END_COLS + 1]]
    floop = np.r_[np.zeros(END_COLS, int), np.arange(len(loop)), 0, np.zeros(END_COLS, int)]  # 每點用領口哪一點的方向
    return path, loop, floop


def place_on_path(x, path, loop, floop, body):
    """第 3 步的擺法，但沿一條「不封閉」的線。回傳 (pos, faces, uu, vv, shift, cols, base, Nq)。"""
    P = x[path]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    Lc = float(s[-1])
    cols = np.r_[np.concatenate([s[i] + (s[i + 1] - s[i]) * np.arange(SUB) / SUB for i in range(len(s) - 1)]), Lc]
    uu, vv, shift, faces, _ = reference_collar(Lc, u=cols / Lc)
    shift = shift * COLLAR.get("tip_back", TIP_BACK) / TIP_BACK   # 領尖往回收多少（第 2 步預設 TIP_BACK）
    hv, stand_c, xfan = collar_shape(uu * Lc, vv, shift, Lc)
    Tl, Nl, Ul = frames_by_arc(x[loop]) if COLLAR.get("arc_frames", True) else frames(smooth_loop(x[loop]))
    fT, fN, fU = Tl[floop], Nl[floop], Ul[floop]
    arc = np.tile(cols, len(np.unique(vv)))
    k = np.clip(np.searchsorted(s, arc, side="right") - 1, 0, len(path) - 2)
    t = ((arc - s[k]) / (s[k + 1] - s[k]))[:, None]
    base = (1 - t) * P[k] + t * P[k + 1]

    def lerp(a):
        r = (1 - t) * a[k] + t * a[k + 1]
        return r / np.linalg.norm(r, axis=1, keepdims=True)

    Tq, Nq0, Uq0 = lerp(fT), lerp(fN), lerp(fU)
    lean = np.radians(LEAN)
    # 翻領往下翻的角度：後面 spread，往兩端（前中心）在 taper 公分內漸變到 spread_end（領尖一開始就往兩邊張開，不會垂進前面的 V 裡疊在一起）
    d_end = np.minimum(arc, Lc - arc)
    te = np.clip(d_end / COLLAR["taper"], 0, 1)
    te = te * te * (3 - 2 * te)
    spread = np.radians(COLLAR.get("spread_end", COLLAR["spread"]) + (COLLAR["spread"] - COLLAR.get("spread_end", COLLAR["spread"])) * te)[:, None]
    v, sc = hv[:, None], stand_c[:, None]
    # 兩端往外傾的角度：前中心 end_lean 度，lean_zone 公分內漸漸變 0；方向＝沿領子往離開那一端的方向
    tl = np.clip(d_end / COLLAR.get("lean_zone", 8.0), 0, 1)
    side_lean = np.radians(COLLAR.get("end_lean", 0.0) * (1 - tl * tl * (3 - 2 * tl)))[:, None]
    away = Tq * np.where(arc < Lc / 2, 1.0, -1.0)[:, None]
    nu = len(cols)

    def build(tilt):
        """tilt：每一欄整欄往外倒幾度（繞 T 轉，領座和領片一起轉）。"""
        a = np.radians(np.tile(tilt, len(np.unique(vv))))[:, None]
        Uq = np.cos(a) * Uq0 + np.sin(a) * Nq0
        Nq = -np.sin(a) * Uq0 + np.cos(a) * Nq0
        # 兩端的領座往外傾（第 17 步，示意圖）：在領子自己的平面裡（繞 N 轉），往離開前中心的方向倒；
        # 領座和翻領一起轉，翻領翻下來就跟著往外，兩個領尖分開成倒 V
        if COLLAR.get("end_lean"):
            Uq = np.cos(side_lean) * Uq + np.sin(side_lean) * away
            Uq /= np.linalg.norm(Uq, axis=1, keepdims=True)
        up = np.cos(lean) * Uq - np.sin(lean) * Nq
        down = -np.cos(spread) * Uq + np.sin(spread) * Nq
        top = base + sc * up + COLLAR["gap"] * Nq
        if COLLAR.get("arc"):
            # 翻領隆起（第 22 步）：翻下來的那段是一段圓弧，不是直線。
            # 和往下方向的夾角從 spread＋arc/2（剛出翻折線、比較往外平）沿布線性變到 spread−arc/2（外緣、比較往下）
            # → 從側面看是一個平緩的圓頂；圓的半徑＝翻領寬 ÷ arc（弧度）
            ar = np.radians(COLLAR["arc"])
            a0 = spread + ar / 2
            k = -ar / COLLAR["fall"]
            sl = np.clip(v - sc, 0, None)
            # 方向 d(s)＝−cos α U＋sin α N，α＝a0＋k s；位置＝翻折點＋∫d ds
            curved = top - ((np.sin(a0 + k * sl) - np.sin(a0)) / k) * Uq + ((np.cos(a0) - np.cos(a0 + k * sl)) / k) * Nq
            stand_pos = base + v * up
            build.high = base + v * up
            return np.where(vv[:, None] <= STAND + 1e-9, stand_pos, curved) + shift[:, None] * Tq, Nq
        build.high = base + v * up   # 高領：整條（領座＋翻領）沿 up 直直立起來（第 18 步，真實順序的第一步）
        return np.where(vv[:, None] <= STAND + 1e-9, base + v * up, top + (v - sc) * down) + shift[:, None] * Tq, Nq

    # 前中心的領口很貼近下巴／喉嚨：照原本的角度立起來會插進身體。每一欄找「最少要往外倒幾度」才離身體 CLEAR 以上
    tmax = COLLAR.get("tilt_max", TILT_MAX)   # 領座很矮的領子不會插進喉嚨，可以設 0 關掉（最下面幾排本來就貼著領口）
    tilt = np.full(nu, tmax, float)
    for ang in np.arange(tmax, -1, -5.0)[::-1]:            # 0, 5, 10, …：找到就停
        cand, _ = build(np.full(nu, ang))
        sd = igl.signed_distance(cand[nu:], *body)[0].reshape(-1, nu).min(axis=0)
        ok = (sd >= CLEAR) & (tilt == tmax)
        tilt[ok] = ang
    # 抹平：相鄰欄的角度不能差太多，不然領子會被扭出摺痕
    for _ in range(3):
        tilt = np.maximum(tilt, np.maximum(np.r_[tilt[1:], 0], np.r_[0, tilt[:-1]]) - 5)
    tilt = np.convolve(np.r_[tilt[:1].repeat(2), tilt, tilt[-1:].repeat(2)], np.ones(5) / 5, "valid")
    if COLLAR.get("end_hold"):
        # 兩端被固定的那一段用同一個往外倒的角度（取那段最大的）：每欄角度不同，相鄰欄差太多，領尖會被扭
        d_col = np.minimum(cols, Lc - cols)
        for side in (cols < Lc / 2, cols >= Lc / 2):
            zone = side & (d_col < COLLAR["end_hold"])
            if zone.any():
                tilt[zone] = tilt[zone].max()
    pos, Nq = build(tilt)
    place_on_path.high = build.high                 # 立成高領的位置
    place_on_path.fold_angle = np.pi - spread.ravel()   # 翻下來要轉幾度（從朝上轉到往下、往外 spread）
    return pos, faces, uu, vv, shift, cols, arc, base, Nq, Lc, tilt, hv, xfan


def frames_by_arc(p, step=0.5, rounds=40):
    """領口每點的 (T, N, U)，但先把領口照長度重新取樣成每 step 公分一點，再抹平、算方向，最後對回原本的點。
    第 15 步裁過的領口，點的間距很不平均（0.6～2 cm）；照點的順序抹平（smooth_loop）會在間距不同的地方抹歪，
    那幾欄的領座、翻領就朝別的方向立起來，翻領外緣出現階梯狀的折角。"""
    seg = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    L = s[-1]
    q_s = np.arange(0, L, step)
    pc = np.vstack([p, p[:1]])
    q = np.column_stack([np.interp(q_s, s, pc[:, k]) for k in range(3)])
    Tq, Nq, Uq = frames(smooth_loop(q, rounds))
    idx = np.clip(np.round(s[:-1] / step).astype(int), 0, len(q) - 1)
    return Tq[idx], Nq[idx], Uq[idx]


def collar_shape(a, vv, shift, Lc):
    """領子每個格點的真實高度 hv（cm，從縫線沿布量）、所在欄的領座高、攤平時沿領子方向的位置 xfan。
    a：格點在領子上的弧長；vv：第 2 步格子的 v（0～STAND＝領座那幾排、STAND～＝翻領那幾排，只當排的編號用）。"""
    C = COLLAR
    d_end = np.minimum(a, Lc - a)                                  # 離最近的領尖（兩端都在前中心）
    t = np.clip(d_end / C["taper"], 0, 1)
    stand_c = C["stand_front"] + (C["stand_back"] - C["stand_front"]) * t * t * (3 - 2 * t)
    in_fall = np.clip((vv - STAND) / (vv.max() - STAND), 0, 1)
    fall_c = np.full_like(a, C["fall"], dtype=float)
    if C.get("arch"):
        # 第 22 步（使用者畫的圖）：攤平的領子下緣是直線、上緣是一段大圓弧——後中心最寬 width_mid，
        # 兩端剩 end_ratio × width_mid；領座佔整體寬的比例從前面 stand_ratio_front 漸變到後面 stand_ratio_back
        Wm, We = C["width_mid"], C["width_mid"] * C["end_ratio"]
        h = Wm - We
        R = (Lc ** 2 / 4 + h ** 2) / (2 * h)
        Wt = We + np.sqrt(np.clip(R ** 2 - (a - Lc / 2) ** 2, 0, None)) - (R - h)
        ratio = C["stand_ratio_front"] + (C["stand_ratio_back"] - C["stand_ratio_front"]) * t * t * (3 - 2 * t)
        stand_c = ratio * Wt
        if C.get("stand_bump"):
            # 第 24 步（使用者的圖）：領座像一座小山丘——後中心最高 stand_mid，往兩端照 cos² 降下來，兩端剩 stand_min
            uu_ = np.clip(np.abs(a - Lc / 2) / (Lc / 2), 0, 1)
            stand_c = np.maximum(C["stand_min"], C["stand_mid"] * np.cos(np.pi / 2 * uu_) ** 2)
        fall_c = Wt - stand_c
    hv = np.where(vv <= STAND + 1e-9, vv / STAND * stand_c, stand_c + in_fall * fall_c)
    # 扇形：翻領那幾排沿領子方向以領子中間為中心放大，外緣放大 (1 + flare) 倍
    xfan = Lc / 2 + (a + shift - Lc / 2) * (1 + C["flare"] * in_fall)
    return hv, stand_c, xfan


def drape_collar(pos, cf, rows, rest, wts, free, body, garment, stretchy, fall_mask, layers=(), iters=None,
                 weight=None, guide=None, x_init=None, weight_mask=None):
    """領子翻下來以後靠自己的重量找位置（縫線那排固定）。和 step7.solve 一樣的局部－全域，多三件事：
      stretchy 的邊（翻領沿領子方向）：長度在 [原長, 原長×(1＋rib)] 之間不出力（羅紋撐開）、壓短才拉回
      每點往下 COLLAR["weight"]（領子的重量）
      翻領的點（fall_mask）不能穿過底下的衣服 garment＝(頂點, 三角形)：離衣服表面至少 MARGIN（往身體外的方向）"""
    from step7_buttons import BEND as BEND7, BODY_W as BW, LAYER_GAP, MARGIN as MG, MAX_STEP as MS
    from sew import push_out
    n = len(pos)
    Lap = lap_of(cf, n)
    lap0 = Lap @ (pos if x_init is None else x_init)   # 彎曲：保持「這一步開始時」的形狀（不是一開始擺的高領）
    Wd = sp.diags(wts)
    Q0 = (rows.T @ Wd @ rows + BEND7 * Lap.T @ Lap).tocsr()
    fixed = np.setdiff1d(np.arange(n), free)
    bv, bf = body
    bn = igl.per_face_normals(bv, bf, np.array([0.0, 0.0, 1.0]))
    gv, gf = garment
    rib, g = COLLAR["rib"], (COLLAR["weight"] if weight is None else weight)
    iters = COLLAR.get("iters", 200) if iters is None else iters
    fall_ids = np.flatnonzero(fall_mask)
    x = (pos if x_init is None else x_init).copy()
    for _ in range(iters):
        d = rows @ x
        ln = np.linalg.norm(d, axis=1)
        tgt_len = np.where(stretchy, np.clip(ln, rest, rest * (1 + rib)), rest)
        d = np.where(ln[:, None] > 1e-9, d * (tgt_len / np.maximum(ln, 1e-9))[:, None], 0.0)
        b = rows.T @ (wts[:, None] * d) + BEND7 * Lap.T @ lap0
        if weight_mask is None:
            b[free, 1] -= g
        else:   # 只有 weight_mask 的點受重量（領子兩端收進門襟、比較硬，不往下掉）
            b[free, 1] -= g * weight_mask[free]
        hit = np.zeros(n)
        target = x.copy()
        tb = push_out(x[free].copy(), bv, bf, bn, MG)
        moved = np.any(tb != x[free], axis=1)
        hit[free[moved]] = BW
        target[free[moved]] = tb[moved]
        # 翻領不能穿過衣服：衣服上最近點 c，往身體外的方向 nrm（c 減掉身體上離 c 最近的點）
        if len(fall_ids) == 0:   # 立成高領時還沒有翻領要貼衣服
            cg = np.zeros((0, 3))
        else:
            _, _, cg = igl.point_mesh_squared_distance(x[fall_ids], gv, gf)
        cg = np.reshape(cg, (-1, 3))
        _, _, cb_ = igl.point_mesh_squared_distance(cg, bv, bf) if len(cg) else (None, None, np.zeros((0, 3)))
        nrm = cg - np.reshape(cb_, (-1, 3))
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        h = ((x[fall_ids] - cg) * nrm).sum(1)
        bad = h < MG
        hit[fall_ids[bad]] = BW
        target[fall_ids[bad]] = cg[bad] + MG * nrm[bad]
        for pts, tri, sgn in layers:
            fn = igl.per_face_normals(x, tri, np.array([0.0, 0.0, 1.0]))
            fn *= np.where(fn[:, 2:3] < 0, -1.0, 1.0)
            dd, fi, cp = igl.point_mesh_squared_distance(x[pts], x, tri)
            v = x[pts] - cp
            hh = (v * fn[fi]).sum(1) * sgn
            facing = (np.abs((v * fn[fi]).sum(1)) > 0.9 * np.linalg.norm(v, axis=1)) | (np.sqrt(dd) < 0.05)
            bb = facing & (np.sqrt(dd) < 2.0) & (hh < LAYER_GAP)
            hit[pts[bb]] = BW
            target[pts[bb]] = cp[bb] + sgn * LAYER_GAP * fn[fi[bb]]
        b += hit[:, None] * target
        diag = hit.copy()
        if guide is not None:   # 引導：把這些點拉向指定位置（gw 可以是每點各自的權重），其他限制照樣有效
            gid, gpos, gw = guide
            gw = np.broadcast_to(np.asarray(gw, float), (len(gid),))
            b[gid] += gw[:, None] * gpos
            diag[gid] += gw
        Q = (Q0 + sp.diags(diag)).tocsr()
        Qff = Q[free][:, free].tocsc()
        rhs = b[free] - Q[free][:, fixed] @ x[fixed]
        fz = factorized(Qff)
        xf = np.column_stack([fz(rhs[:, k]) for k in range(3)])
        step = xf - x[free]
        sl = np.linalg.norm(step, axis=1, keepdims=True)
        x[free] += step * np.minimum(1.0, MS / np.maximum(sl, 1e-9))
    return x


def fold_down(pos_high, cf, rows, rest, wts, free, body, garment, stretchy, fall_mask, layers, grid, fold, nu,
              hv, stand_c, fold_angle, Nout, n_edges):
    """真實順序：高領（pos_high）先放鬆站好 → 翻領分 FOLD_STEPS 小步往下翻 → 鬆手靠重量落下。回傳最後的位置。
    每一小步：每一欄以「目前翻折線那點」為軸、繞沿領子的方向轉 θ＝fold_angle × k/K，
    翻領的點被輕輕帶到轉過去的位置（引導），同時照樣要維持布長、不穿過身體／衣服、兩端分上下層。"""
    K = COLLAR.get("fold_steps", 6)
    # 領座↔翻領的間隔彈簧（rows 的後半段）是照「翻好」的距離設的，立著和翻的過程中會自己把翻領往下扯 → 先關掉，鬆手那步才開
    w_np = wts.copy()
    w_np[n_edges:] = 0.0
    x = drape_collar(pos_high, cf, rows, rest, w_np, free, body, garment, stretchy, np.zeros(len(pos_high), bool),
                     layers, iters=60, weight=0.0)
    fall_ids = np.flatnonzero(fall_mask)
    col = np.arange(len(pos_high)) % nu
    fold_down.frames = [("立成高領（擺上去）", pos_high.copy()), ("高領放鬆後", x.copy())]   # 每個階段的位置（除錯、畫圖用）
    for k in range(1, K + 1):
        th = (fold_angle * k / K)[fall_ids]
        F = x[grid[fold]][col[fall_ids]]                  # 這一欄翻折線那點（目前）
        S0 = x[grid[0]][col[fall_ids]]                    # 這一欄縫線那點
        U = F - S0
        U /= np.linalg.norm(U, axis=1, keepdims=True)      # 領座的方向（往上）
        n = Nout[fall_ids] - (Nout[fall_ids] * U).sum(1, keepdims=True) * U
        n /= np.linalg.norm(n, axis=1, keepdims=True)      # 往外（離開脖子）
        dist = (hv - stand_c)[fall_ids][:, None]           # 離翻折線多遠（沿布）
        tgt = F + COLLAR["gap"] * (k / K) * n + dist * (np.cos(th)[:, None] * U + np.sin(th)[:, None] * n)
        x = drape_collar(pos_high, cf, rows, rest, w_np, free, body, garment, stretchy, fall_mask, layers,
                         iters=40, weight=0.0, guide=(fall_ids, tgt, COLLAR.get("guide_w", 3.0)), x_init=x)
        fold_down.frames.append((f"翻 {k}/{K}（{np.degrees(fold_angle.mean()) * k / K:.0f}°）", x.copy()))
    # 鬆手：領座↔翻領的間隔照「翻好時」的實際距離（不是另一種擺法算的），再打開
    rest_f = rest.copy()
    rest_f[n_edges:] = np.linalg.norm(rows[n_edges:] @ x, axis=1)
    x = drape_collar(pos_high, cf, rows, rest_f, wts, free, body, garment, stretchy, fall_mask, layers, x_init=x)
    fold_down.frames.append(("鬆手、靠重量落下", x.copy()))
    return x


def lap_of(F, n):
    e = mesh_edges(F)
    adj = sp.csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n))
    return sp.identity(n) - sp.diags(1.0 / np.maximum(np.asarray(adj.sum(1)).ravel(), 1)) @ adj


def roll_edge(x, P, inward, under_f, K=EDGE_SEG):
    """上層布邊往下捲的折邊：每個邊上的點 P，往外（−inward）捲半圈，落到底下那層布面上。
    半徑＝那點離底下布面的高度 ÷ 2（門襟底那頭高度漸漸變 0，折邊也跟著變小）。
    回傳 (新點 (len(P), K, 3), 半徑)。"""
    p = x[P]
    t = np.gradient(p, axis=0)                       # 沿著邊的方向
    a = x[inward] - p
    n = np.cross(t, a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    n *= np.where(n[:, 2:3] < 0, -1.0, 1.0)          # 朝外（前面）
    b = -(a - (a * n).sum(1, keepdims=True) * n)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
    fn = igl.per_face_normals(x, under_f, np.array([0.0, 0.0, 1.0]))
    fn *= np.where(fn[:, 2:3] < 0, -1.0, 1.0)
    _, fi, cp = igl.point_mesh_squared_distance(p, x, under_f)
    h = np.clip(((p - np.reshape(cp, (-1, 3))) * fn[np.atleast_1d(fi)]).sum(1), 0, None)
    r = np.minimum(h / 2, EDGE_RMAX)
    th = np.pi * np.arange(1, K + 1) / K
    q = (p[:, None] + b[:, None] * (r[:, None, None] * np.sin(th)[None, :, None])
         - n[:, None] * (r[:, None, None] * (1 - np.cos(th))[None, :, None]))
    return q, r


def build_sewn(body):
    # 1. 剪開口
    x, f, seg, le, re_, slit_len = cut_front()
    # 2. 上層抬高一層布厚
    x, w_raise = raise_top(x, f, le, re_)
    cfx, cfz = x[le[0], 0], x[le[0], 2]
    print(f"開口 {slit_len:.1f} cm；右前片開口旁抬高 {T_OFF} cm 的點：{(w_raise > 0.99).sum()} 個（漸變 {((w_raise > 0) & (w_raise < 0.99)).sum()} 個）")
    # 3. 門襟
    nrm = vertex_normals_front(x, f)
    allx, faces, labels, grids = [x], [f], list(seg), {}
    n0 = len(x)
    for name, edge, sign, off in (("placket_top", re_, 1, T_OFF), ("placket_under", le, -1, -T_OFF)):
        pts = extension(x, f, nrm, edge, sign, off)
        ids = np.c_[edge, n0 + np.arange(pts.shape[0] * NCOL).reshape(-1, NCOL)]
        allx.append(pts.reshape(-1, 3))
        faces.append(grid_faces(ids))
        labels += [name] * (pts.shape[0] * NCOL)
        grids[name] = ids
        n0 += pts.shape[0] * NCOL
    xg = np.vstack(allx)
    print(f"前中心：下層（左片）和上層（右片）開口邊的距離 {np.linalg.norm(xg[le[0]] - xg[re_[0]]):.2f} cm（之前是 0）")

    # 3b. 上層門襟的折邊：外緣（CF+2）和底端各捲一圈到左前片布面，正面、斜面才看得到「疊在上面」的台階
    if EDGE_ROLL:
        G = grids["placket_top"]
        cen = x[f].mean(axis=1)
        left_f = f[(cen[:, 0] > cfx) & (cen[:, 2] > 0) & (np.abs(cen[:, 0] - cfx) < 6)
                   & (cen[:, 1] < x[le[0], 1] + 3) & (cen[:, 1] > x[le[-1], 1] - 3)]
        # 底端從第 1 欄開始：第 0 欄是開口底（兩層在那裡縫在一起，沒有高度差，捲不出東西）
        for name, P, inward in (("外緣", G[:, -1], G[:, -2]), ("底端", G[-1, 1:], G[-2, 1:])):
            q, r = roll_edge(xg, P, inward, left_f)
            ids = np.c_[P, len(xg) + np.arange(q.shape[0] * q.shape[1]).reshape(q.shape[:2])]
            xg = np.vstack([xg, q.reshape(-1, 3)])
            allx = [xg]
            faces.append(grid_faces(ids))
            labels += ["placket_edge"] * (q.shape[0] * q.shape[1])
            grids[f"edge_{name}"] = ids
            print(f"門襟{name}折邊：{len(P)} 個點，捲的半徑 {r.min():.2f}～{r.max():.2f} cm（＝離左前片的高度 ÷ 2）")

    # 4. 上領子
    path, loop, floop = collar_path(grids, le, re_, xg)
    pos, cf, uu, vv, shift, cols, arc, base, Nq, Lc, tilt, hv, xfan = place_on_path(xg, path, loop, floop, body)
    print(f"領子往外倒（避開下巴／喉嚨）：{(tilt > 0.5).sum()} 欄，最多 {tilt.max():.0f}°（在離 CF {base[np.argmax(tilt), 0] - cfx:+.1f} cm）")
    nu, nv = len(cols), len(np.unique(vv))
    ext = END_COLS * W / 2 / NCOL
    zone = smooth01((ext + 1.0 - np.abs(base[:, 0] - cfx)) / 1.0) * (base[:, 2] > cfz - 3)
    first = arc < Lc / 2               # 領子前半段＝左端（下層），後半段＝右端（上層）
    # 往外擺的量照「離縫線的真實高度」漸增（1 cm 以上才擺滿）；照格子排數算的話，領座很矮的地方第一排就被推出去
    pos += (np.where(first, -OVL_IN, OVL_OUT) * zone * np.clip(hv / 1.0, 0, 1))[:, None] * Nq
    print(f"領子長 {Lc:.1f} cm（領口一圈＋兩端各伸過前中心 {ext:.0f} cm）；前中心疊在一起 {2 * ext:.0f} cm")

    # 5. 領子放鬆（下緣固定）：邊長回到攤平長度、保持兩層間隔、左端在右端領座裡面
    flat = np.c_[xfan, hv, np.zeros_like(uu)]   # 攤平的領子（扇形、領座前低後高）
    ed = mesh_edges(cf)
    rows_e = sp.csr_matrix((np.tile([1.0, -1.0], len(ed)), (np.repeat(np.arange(len(ed)), 2), ed.ravel())), shape=(len(ed), len(pos)))
    rest_e = np.linalg.norm(flat[ed[:, 0]] - flat[ed[:, 1]], axis=1)
    grid = np.arange(len(pos)).reshape(nv, nu)
    fold = int(np.flatnonzero(np.isclose(np.unique(vv), STAND))[0])
    pairs = np.vstack([np.c_[grid[fold + k], grid[fold - k]] for k in range(1, min(fold, nv - 1 - fold) + 1)])
    rows_s = sp.csr_matrix((np.tile([1.0, -1.0], len(pairs)), (np.repeat(np.arange(len(pairs)), 2), pairs.ravel())), shape=(len(pairs), len(pos)))
    rows = sp.vstack([rows_e, rows_s]).tocsr()
    rest = np.r_[rest_e, np.linalg.norm(pos[pairs[:, 0]] - pos[pairs[:, 1]], axis=1)]
    wts = np.r_[np.ones(len(ed)), np.full(len(pairs), SPACER)]
    under_pts = np.flatnonzero(first & (np.abs(base[:, 0] - cfx) < 3) & (base[:, 2] > cfz - 4) & (vv > 0))
    in_top = ~first & (np.abs(base[:, 0] - cfx) < 3) & (base[:, 2] > cfz - 4)
    # 上層那端：兩端領座夠高時只管領座（下層夾在領座後面）；LAYER_ALL＝整段（領座＋翻領），領座從兩端才長高、主要是翻領疊在一起時用
    top_rows = np.ones(len(cf), bool) if LAYER_ALL else np.all(vv[cf] <= STAND + 1e-9, axis=1)
    top_stand_f = cf[in_top[cf].any(axis=1) & np.all(~first[cf], axis=1) & top_rows]
    free = np.arange(nu, len(pos))
    lay = [(under_pts, top_stand_f, -1)] if USE_LAYERS and len(top_stand_f) and len(under_pts) else []
    if COLLAR.get("process"):
        row_of = grid.ravel() // nu
        stretchy = np.r_[(row_of[ed[:, 0]] == row_of[ed[:, 1]]) & (row_of[ed[:, 0]] > fold), np.zeros(len(pairs), bool)]
        near = xg[np.vstack(faces)].mean(axis=1)[:, 1] > x[le[0], 1] - 20
        under = np.vstack(faces)[near]
        stand_c = hv.reshape(nv, nu)[fold][np.arange(len(pos)) % nu]
        high = place_on_path.high
        # 高領的兩層之間（領座 k 排 ↔ 翻領 k 排）一開始是同一片布往上延伸，間隔條件改用翻好時的距離（pos），翻的過程才不會被撐開
        new = fold_down(high, cf, rows, rest, wts, free, body, (xg, under), stretchy, vv > STAND + 1e-9, lay, grid, fold, nu,
                        hv, stand_c, place_on_path.fold_angle, Nq, len(ed))
    elif COLLAR.get("drape"):
        row_of = grid.ravel() // nu
        stretchy = np.r_[(row_of[ed[:, 0]] == row_of[ed[:, 1]]) & (row_of[ed[:, 0]] > fold), np.zeros(len(pairs), bool)]
        wmask = None
        if COLLAR.get("end_stiff"):
            # 兩端 end_stiff 公分內：羅紋不撐長、不受重量（真的領子兩端收進門襟頂端車好，比較硬；
            # 不這樣的話兩端的角會被重量拉長、垂到門襟和第一顆扣子上）
            soft = np.minimum(arc, Lc - arc) >= COLLAR["end_stiff"]
            stretchy[:len(ed)] &= soft[ed[:, 0]] & soft[ed[:, 1]]
            wmask = soft.astype(float)
        near = xg[np.vstack(faces)].mean(axis=1)[:, 1] > x[le[0], 1] - 20
        under = np.vstack(faces)[near]
        guide = None
        if COLLAR.get("end_hold"):
            # 兩端 end_hold 公分內拉回擺上去的位置（越靠近端點拉越緊）：擺上去時兩端在門襟兩側立好、端口是直的；
            # 交給重量去落的話，兩端沒有東西撐，翻領尾巴會往內捲成一團
            d_end = np.minimum(arc, Lc - arc)
            hold = np.clip(1 - d_end / COLLAR["end_hold"], 0, 1) ** 2 * COLLAR.get("end_hold_w", 30.0)
            gid = np.flatnonzero((hold > 1e-3) & (np.arange(len(pos)) >= nu))
            guide = (gid, pos[gid], hold[gid])
            # 被固定的那一段，布長就用擺上去時的長度（翻開角度大時外緣本來就要比攤平長；
            # 要它回到攤平長度又要它待在擺好的位置，兩邊拉扯，領尖會扭）
            held = hold > 1e-3
            both = held[ed[:, 0]] & held[ed[:, 1]]
            rest = rest.copy()
            rest[:len(ed)][both] = np.linalg.norm(pos[ed[both, 0]] - pos[ed[both, 1]], axis=1)
        new = drape_collar(pos, cf, rows, rest, wts, free, body, (xg, under), stretchy, vv > STAND + 1e-9, lay,
                           weight_mask=wmask, guide=guide)
    else:
        new = solve(pos, cf, rows, rest, wts, free, pos, lap_of(cf, len(pos)) @ pos, body, layers=lay)
    for nm, pp in (("擺好", pos), ("放鬆後", new)):
        st = np.linalg.norm(pp[ed[:, 0]] - pp[ed[:, 1]], axis=1) / rest_e - 1
        sd = igl.signed_distance(pp, *body)[0]
        wi = ed[np.argmax(st)]
        print(f"領子{nm}：邊長最多拉長 {st.max() * 100:.0f}%（第 {wi[0] // nu} 排、第 {wi[0] % nu}/{nu} 欄，"
              f"離 CF {pp[wi[0], 0] - cfx:+.1f} cm）、壓短 {-st.min() * 100:.0f}%；在身體裡 {(sd < 0).sum()} 點")

    # 縫成一塊
    gmap = np.full(len(pos), -1)
    gmap[np.arange(0, nu, SUB)] = path
    extra = np.flatnonzero(gmap < 0)
    gmap[extra] = len(xg) + np.arange(len(extra))
    X = np.vstack([xg, new[extra]])
    F = np.vstack(faces + [gmap[cf]])
    labels += ["polo_stand" if vv[k] <= STAND + 1e-9 else "polo_fall" for k in extra]
    col = grid % nu
    # collar_flat：貼圖座標用（沿領子＝扇形位置，羅紋跟著散開；直的＝格子的排，外緣那排剛好是收邊）
    grids.update(collar=gmap.reshape(nv, nu), collar_flat=np.c_[xfan, vv], collar_faces=cf,
                 collar_first=first, collar_col=col)
    return X, F, np.array(labels), grids, le, re_, slit_len


def collar_halves_near_cf(x, grids, cfx, cfz, r=3.0):
    """前中心附近（r 公分內、前面）的領子：右端（上層）的三角形、左端（下層）的點。"""
    gc = grids["collar"].ravel()
    cf = grids["collar_faces"]
    first = grids["collar_first"]
    p = x[gc]
    nearv = (np.abs(p[:, 0] - cfx) < r) & (p[:, 2] > cfz - 4)
    top_f = np.all(~first[cf], axis=1) & nearv[cf].any(axis=1)
    under_v = first & nearv
    return top_f, under_v


def layer_check(x, grids, cfx, cfz):
    """前中心附近：左端（下層）的領子點，在右端領座（上層）的哪一側、多遠。h＜0＝在裡面（對）。"""
    gc = grids["collar"].ravel()
    cf = grids["collar_faces"]
    vv = grids["collar_flat"][:, 1]
    top_f, under_v = collar_halves_near_cf(x, grids, cfx, cfz)
    tri = gc[cf[top_f & np.all(vv[cf] <= STAND + 1e-9, axis=1)]]
    pts = gc[under_v & (vv > 0)]
    fn = igl.per_face_normals(x, tri, np.array([0.0, 0.0, 1.0]))
    fn *= np.where(fn[:, 2:3] < 0, -1.0, 1.0)
    d2, fi, cp = igl.point_mesh_squared_distance(x[pts], x, tri)
    v = x[pts] - cp
    h = (v * fn[fi]).sum(1)
    close = (np.abs(h) > 0.9 * np.linalg.norm(v, axis=1)) & (np.sqrt(d2) < 2)
    return int(close.sum()), float(h[close].max()) if close.any() else np.nan


if __name__ == "__main__":
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    body = (BV * 100, np.asarray(BF, dtype=np.int64))
    X, F, lab, grids, le, re_, slit_len = build_sewn(body)
    x, info, _ = run(X, F, lab, grids, le, re_, 0, body)
    print("全扣：" + info.replace("扣子兩層最多差", "扣子兩層距離最多"))
    cfx, cfz = x[le[0], 0], x[le[0], 2]
    n_close, worst = layer_check(x, grids, cfx, cfz)
    print(f"層次檢查：左端領子在右端領座正後方（2 cm 內）的點 {n_close} 個，"
          + ("兩端沒有重疊的部分（都停在前中心）" if np.isnan(worst) else
             f"最靠外的也還在裡面 {-worst:.2f} cm" if worst < 0 else f"有點跑到外面 {worst:.2f} cm"))
    det, S = details(x, F, lab, grids, re_)
    igl.write_triangle_mesh(str(OUT / "step9_z04_M_polo.obj"), x, F)
    (OUT / "step9_z04_M_polo_segmentation.txt").write_text("\n".join(lab), encoding="utf-8")
    for k in ("stitch", "button"):
        v, f = det[k]
        igl.write_triangle_mesh(str(OUT / f"step9_z04_M_{k}.obj"), v, f)
    three_views(x, F, lab, grids, re_, det, S, OUT / "step9_details.png",
                "z04 POLO M（全扣）照真實順序重做：先剪開口、做門襟，最後上領子（右片在上）")

    # 交疊圖：特寫、把上層拿掉、橫切面
    kind = kind_of(F, lab)
    cfx = x[le[0], 0]
    cen = x[F].mean(axis=1)
    near = (np.abs(cen[:, 0] - cfx) < 9) & (cen[:, 2] > x[le[0], 2] - 4)
    is_r = np.isin(F, np.r_[np.flatnonzero(lab == "right_ftorso"), re_[:-1]]).any(axis=1) & (kind == "garment")
    top_layer = near & (is_r | (kind == "placket_top"))
    fig = plt.figure(figsize=(18, 7.0))
    c = x[re_[1]] / 100
    for i, (name, hide, dt) in enumerate((("扣起來（特寫）", None, det), ("把上層拿掉：右前片、右片門襟、右端領子\n（黃＝藏在下面的左片門襟）", top_layer, None))):
        g = dict(grids)
        g["collar_hide"] = (collar_halves_near_cf(x, grids, cfx, cfz, r=9.0)[0] if hide is not None
                            else np.zeros(len(grids["collar_faces"]), bool))
        draw = make_drawer(x, F, lab, g, dt, hide=hide, tint=None if hide is None else {"placket_under": (0.95, 0.80, 0.30)})
        ax = fig.add_axes([0.0 + i * 0.33, 0.02, 0.32, 0.86])
        ax.imshow(draw(cam_at(c, 15, 12, 0.065, 3600)))
        ax.set_title(name, fontsize=15)
        ax.axis("off")
    # 橫切面（從上往下看）：開口中段切一刀看門襟兩層、領口上方切一刀看領子兩端
    gc = grids["collar"].ravel()
    cfc = grids["collar_faces"]
    first_f = np.all(grids["collar_first"][cfc], axis=1)
    groups = [("右前片＋右片門襟（上層）", F[top_layer], (0.20, 0.55, 0.55)),
              ("左前片＋左片門襟（下層）", F[near & ~top_layer & np.isin(kind, ["garment", "placket_under"])], (0.95, 0.80, 0.30)),
              ("領子右端（上層）", gc[cfc[~first_f]], (0.30, 0.45, 0.85)),
              ("領子左端（下層）", gc[cfc[first_f]], (0.90, 0.45, 0.30))]
    BV2, _, BF2, _, _ = rt.read_obj(rt.BODY)
    for j, (y_cut, name_cut) in enumerate(((x[le[len(le) // 2], 1], "門襟中段"), (x[le[0], 1] + 0.6, "領口上方 0.6 cm（領座）"))):
        ax = fig.add_axes([0.69, 0.53 - j * 0.45, 0.30, 0.36])
        for a_, b_ in section_y(BV2 * 100, BF2, y_cut):
            if abs(a_[0] - cfx) < 5:
                ax.plot([a_[0], b_[0]], [a_[2], b_[2]], c=(0.85, 0.72, 0.6), lw=2)
        for name, tri, colr in groups:
            for a_, b_ in section_y(x, tri, y_cut):
                if abs(a_[0] - cfx) < 5 and a_[2] > x[le[0], 2] - 3:
                    ax.plot([a_[0], b_[0]], [a_[2], b_[2]], c=colr, lw=2.5)
        ax.axvline(cfx, c="k", lw=0.8, ls=":")
        ax.set_aspect("equal")
        zc = max(np.max(l.get_ydata()) for l in ax.lines if len(l.get_ydata()))
        ax.set_xlim(cfx + 4, cfx - 4)   # 從正面看：穿的人的右邊在畫面左邊
        ax.set_ylim(zc - 4, zc + 0.8)
        ax.set_title(f"橫切面：{name_cut}（上＝前）", fontsize=13)
        ax.grid(alpha=.3)
    for name, _, colr in groups + [("身體", None, (0.85, 0.72, 0.6))]:
        ax.plot([], [], c=colr, lw=3, label=name)
    ax.set_xlabel("← 穿的人的左邊　　　右邊 →（cm）")
    ax.legend(fontsize=9, loc="center left", bbox_to_anchor=(-0.02, -0.55), ncol=3)
    fig.suptitle("前中心兩片交疊：右片（門襟＋領子右端）蓋在左片（門襟＋領子左端）外面", fontsize=16)
    fig.savefig(OUT / "step9_overlap.png", dpi=100)
    print("圖：", OUT / "step9_overlap.png")
