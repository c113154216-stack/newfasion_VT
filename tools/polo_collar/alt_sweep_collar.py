# -*- coding: utf-8 -*-
r"""另一種做法（不走第 9～24 步的縫合／放鬆）：POLO 領直接用幾何「搭」出來，形狀每一處都有規則和參數。

想法：真的 POLO 領是一條長方形羅紋（攤開寬 WC），縫在領口上、翻下來就定型了。
  與其讓模擬去「找」它翻下來的樣子（兩端常常卡住、立成高領），不如照這個結構直接把形狀做出來。
  每一步都只看「這件衣服的領口線」和「這個身體的脖子」，所以換尺碼、換衣服會自己跟著變。
  1. 縫線：衣身（第 15 步 _polo_cut）領口一圈，低通濾波去鋸齒、沿弧長取點；
     門襟那段不縫（SKIP_PLACKET，領子兩端停在前中心 ±PW/2）；
     肩線那兩個角削平（SEAM_CUT：GarmentCode 前後片領口在肩線接成一個角，比後中心多凸 1.1 cm）
  2. 領座：門襟旁邊高 0（HS_FRONT），沿整條領子一路升到後中心 HS_BACK（STAND_RAMP）
  3. 翻折線：水平位置照脖子剖面往外 NECK_GAP（NECK_RING），高度＝縫線＋領座；前端慢慢回到縫線上
  4. 翻折：半圈，半徑 ROLL_R 跟著領座高縮小（沒有領座就不翻折）
  5. 翻領：從翻折往外往下倒，布寬 WC − 領座 − 翻折全部往下；碰到衣服就貼上去（像 Shrinkwrap），
     每一欄重新照布寬截長（布橫向不會伸長），沿領子抹平
  6. 領尖：兩端 TIP_ZONE 公分內翻領往側邊轉（最多 TIP_TWIST 度）→ 往下往外張，中間露出門襟
  門襟、扣子、車縫線：貼在衣身前中心的零件（不剪開衣身）。
  原理、每條規則的由來、圖：docs/筆記_POLO領_幾何搭法.md
執行（ASCII 路徑的 repo 副本根目錄，libigl 不吃中文路徑）：
  .venv\Scripts\python tools\polo_collar\alt_sweep_collar.py [--size=S|M|L] [--tag=名字] [參數=值 …]
  例：WC=6.5（小領）、"BUTTONS=()"（沒扣子）、PL=0 SKIP_PLACKET=False（沒門襟）
輸出 output/polo_collar/：alt_sweep_collar_<號><tag>.obj（只有領子）、_full.obj（衣身＋全部零件，分群組，cm）、.png
"""
import json
import sys
from pathlib import Path

import igl
import numpy as np
from scipy.ndimage import gaussian_filter1d, grey_opening, maximum_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
import render_textured as rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
OUT = ROOT / "output" / "polo_collar"
GDIR = ROOT / "output" / "spec_to_pattern" / "_polo_cut" / "z04" / "M"

# ---- 領子的參數（cm、度） ----
WC, WC_END = 8.5, 7.5   # 羅紋攤開的寬（領座＋翻領）：後中心、兩端（2026-12-06：後面加長）
HS_BACK, HS_FRONT = 3.0, 0.0   # 領座高：後中心、兩端（2026-12-04 看參考模型側面：門襟旁邊沒有領座）
STAND_RAMP = True   # 領座高從兩端（0）沿整段領子一路升到後中心（翻折線從後面斜斜往前降到領口線上）
RAMP_P = 1.0        # 升高的曲線：1＝直線、＜1 兩端升得快、＞1 兩端升得慢
TAPER = 10.0        # STAND_RAMP＝False 時（舊做法）：領座高只在兩端幾公分內變化
LEAN = 6.0          # 領座往脖子傾
ROLL_R = 0.22       # 翻折半徑（兩層布的距離＝2 倍）
GAMMA_BACK, GAMMA_END = 40.0, 55.0   # 翻領和領座的夾角：後面、兩端（越大越往外攤）
NECK_RING = True    # 翻折線的水平位置照脖子剖面（不照領口）
NECK_GAP = 0.6      # 翻折線離脖子表面
NECK_BLEND = 0.5    # 從兩端往後多遠（佔半條領子的比例）才完全照脖子
SEAM_CUT = 5.0      # 縫線切掉肩線那兩個角：比這個寬度（cm）窄的往外凸都削平（0＝照領口原樣）
SEAM_BLEND = 0.5    # 從兩端往後多遠才完全照削平的縫線（前端門襟旁邊照原本領口）
GUIDE_K = 3         # 導引曲線留幾個諧波（越少越圓順；5 還留著後領轉角的凸起，2026-12-06 改 3）
TIP_ZONE, TIP_TWIST = 10.0, 35.0      # 領尖：兩端幾公分內往側邊轉、最多轉幾度
TIP_FLAT = False    # 2026-12-08：領尖只在水平方向往側邊轉（領口往後爬時，沿領口的「側邊」帶往上的成分，會把領尖抬起來）
END_HINT_DEG = None  # 2026-12-08：領子兩端（沒有領座）翻領方向的提示：往前再往上幾度（None＝照舊往上 A）；別件 POLO 才不會一邊往前平伸
WRAP_DEPTH = 3.0    # 2026-12-08：翻領點在衣服底下多深以內才推出來；不挖領口時前面衣服鼓在喉嚨前，領尖會陷 3.3 cm → 用 6
TIP_SHARP = 0.0     # 2026-12-08：領尖附近（離端點這麼多公分內）翻領沿領子方向少抹一點，抹圓的領尖保持尖；0＝照舊
END_SMOOTH = False  # 2026-12-08：兩端那欄翻領也一起抹平（不抹的話被身體推歪就留著歪）
END_OVER = 0.20     # 沒有門襟時：兩端各伸過前中心多少（兩端疊在一起，不露縫）
SKIP_PLACKET = True # 門襟那一段不縫領子（2026-12-04 使用者定：真的 POLO 把領子立起來，門襟上方是空的）
                    #   → 領子兩端停在門襟兩側外緣（前中心 ±PW/2），沒有門襟（PL＝0）時才照舊兩端疊過前中心
TOP_LIFT = 0.18     # 上層那端往外多少
OFF_G, OFF_B = 0.30, 0.45            # 離衣服、離身體至少多遠
N_U = 241
# ---- 門襟 ----
PW, PL = 2.5, 13.0                   # 門襟寬、長
BUTTONS = (2.0, 5.6, 9.2)            # 扣子離門襟頂端
# ---- 其他款式（2026-12-22，預設全關＝POLO，結果不變；款式的整組參數在 run_polo.py 的 PRESET_SHIRT／PRESET_HENLEY）----
JOIN_FRONT = False  # 領座兩端在前中心接成同一排點（扣起來的襯衫領座）；只疊著的話引擎裡會分開、露出洞
BTN_STAND = False   # 襯衫：領座正中間（前中心疊起來的地方）一顆扣子
BTN_TIP = False     # 襯衫釦領：兩個領尖各一顆小扣子
BTN_SPACE = 0.0     # ＞0：扣子從第一顆（BUTTONS 的第一個數字）開始每隔這麼多公分排到門襟底（長門襟用）
PL_TO_HEM = False   # 門襟一路到下襬（蓋掉 PL），底端不車方框和 X
FALL_ZONE = 0.0     # ＞0：翻領只在兩端這麼多公分內變長（WC_END），其他地方都跟後中心一樣長；0＝照舊從後中心一路變長到兩端
                    #   （照舊的話襯衫兩側太長，碰到肩膀往外折出一截，2026-12-23）
FALL_POW = 0.0      # FALL_ZONE 內變長的曲線：0＝兩頭平順的 S 形；＞0＝(1−距離/FALL_ZONE)^FALL_POW，離開領尖馬上變短 → 領尖比較尖
FALL_STRAIGHT = False  # 翻領每一欄直直下來、尾巴剛好搭在衣服上：角度從 GAMMA 開始加大到整欄都不碰衣服為止（2026-12-23）
                    #   （關＝先照 GAMMA 往下掉、碰到衣服才轉彎，肩膀那邊會折出一截）
WHITE, BLUE = (0.90, 0.90, 0.88), (0.16, 0.30, 0.62)
THREAD, BTN, DARK = (0.12, 0.22, 0.45), (0.95, 0.95, 0.93), (0.05, 0.08, 0.15)
# 命令列：--code=h04（哪件衣服，預設 z04）、--size=S、--tag=名字、參數=值（例：WC=6.5 BUTTONS=() PL=0）→ 同一套規則換參數
SZ, TAG, CODE = "M", "", "z04"
for _a in sys.argv[1:]:
    if _a.startswith("--size="):
        SZ = _a.split("=", 1)[1]
    elif _a.startswith("--batch="):   # 2026-12-08：衣身批次（預設 _polo_cut；不挖前領口的是 _polo_nocut）
        GDIR = ROOT / "output" / "spec_to_pattern" / _a.split("=", 1)[1] / "z04" / "M"
    elif _a.startswith("--code="):   # 2026-12-08：別件 POLO（第 15 步要先用同一個 --code 裁好領口）
        CODE = _a.split("=", 1)[1]
    elif _a.startswith("--tag="):
        TAG = "_" + _a.split("=", 1)[1]
    elif "=" in _a and _a.split("=", 1)[0].isupper():
        globals()[_a.split("=", 1)[0]] = eval(_a.split("=", 1)[1])
GDIR = GDIR.parent.parent / CODE / SZ
NAME = SZ if CODE == "z04" else f"{CODE}_{SZ}"   # 輸出檔名：z04 照舊（alt_sweep_collar_M），別件加代號


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


# ---- 讀資料 ----
gv, gf = igl.read_triangle_mesh(str(GDIR / f"{CODE}_{SZ}.obj"))
gf = gf.astype(np.int64)
loop = np.array(json.loads((GDIR / "neck_loop.json").read_text(encoding="utf-8"))["loop"])
BV, _, BF, _, _ = rt.read_obj(rt.BODY)
bv, bf = BV * 100, np.asarray(BF, dtype=np.int64)
bn = igl.per_face_normals(bv, bf, np.array([0, 0, 1.0]))

# 衣服每個三角形「往身體外」的法向
gn = igl.per_face_normals(gv, gf, np.array([0, 0, 1.0]))
cen = gv[gf].mean(1)
_, _, cb = igl.point_mesh_squared_distance(cen, bv, bf)
gn[((cen - cb) * gn).sum(1) < 0] *= -1


def push_body(P, off=OFF_B):
    d2, fi, c = igl.point_mesh_squared_distance(P, bv, bf)
    n = bn[fi]
    h = ((P - c) * n).sum(1)
    bad = h < off
    P = P.copy()
    P[bad] = c[bad] + n[bad] * off
    return P


def wrap_garment(P, off=OFF_G):
    """在衣服底下或貼太近的點推到衣服外 off（只管最近點在三角形內部、離衣服 WRAP_DEPTH 內的點）。"""
    d2, fi, c = igl.point_mesh_squared_distance(P, gv, gf)
    n = gn[fi]
    h = ((P - c) * n).sum(1)
    tang = np.linalg.norm((P - c) - h[:, None] * n, axis=1)
    bad = (h < off) & (tang < 0.3) & (h > -WRAP_DEPTH)
    P = P.copy()
    P[bad] = c[bad] + n[bad] * off
    return P


# ---- 1. 領口線：低通濾波、沿弧長取點（從前中心往身體左邊（+x）走一圈回前中心）----
P = gv[loop]
seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
s = np.r_[0, np.cumsum(seg)]
Ltot0 = s[-1]
M = 512
t = np.linspace(0, Ltot0, M, endpoint=False)
Pc = np.vstack([P, P[:1]])
R0 = np.stack([np.interp(t, s, Pc[:, k]) for k in range(3)], 1)
Fq = np.fft.rfft(R0, axis=0)
Fq[14:] = 0
R0 = np.fft.irfft(Fq, n=M, axis=0)
R0[:, 0] -= R0[0, 0]   # 前中心在 x＝0（衣服左右對稱）
seg = np.linalg.norm(np.roll(R0, -1, 0) - R0, axis=1)
s = np.r_[0, np.cumsum(seg)]
Ltot = s[-1]
Rc = np.vstack([R0, R0[:1]])
if SKIP_PLACKET and PL > 0:
    # 領口線從前中心往 +x 走：第一個 x ≥ PW/2 的位置是左端；倒著走第一個 x ≤ −PW/2 是右端（線性內插到剛好 ±PW/2）
    k0 = int(np.argmax(R0[:, 0] >= PW / 2))
    u0 = np.interp(PW / 2, [R0[k0 - 1, 0], R0[k0, 0]], [s[k0 - 1], s[k0]])
    k1 = len(R0) - 1 - int(np.argmax(R0[::-1, 0] <= -PW / 2))
    u1 = np.interp(-PW / 2, [R0[k1 + 1, 0], R0[k1, 0]], [s[k1 + 1], s[k1]])
else:
    u0, u1 = (0.0, Ltot) if JOIN_FRONT else (-END_OVER, Ltot + END_OVER)
u = np.linspace(u0, u1, N_U)
C = np.stack([np.interp(u, s[:-1], R0[:, k], period=Ltot) for k in range(3)], 1)
print(f"領口一圈 {Ltot:.1f} cm（原本 {Ltot0:.1f}）")

# ---- 2. 每一點的方向：用一條很平順的導引曲線（只留領口最大的形狀）----
# 2026-12-06：GarmentCode 的領口在後領接肩線的地方有尖角、側頸點有高度台階；翻折線照領口長會把它們帶上去（側後方的凸起）。
#   真的領子：縫線照領口，但翻折線是繞脖子一圈的平順曲線 → 方向和翻折線都照導引曲線
Fq2 = np.fft.rfft(R0, axis=0)
Fq2[GUIDE_K:] = 0
R0g = np.fft.irfft(Fq2, n=M, axis=0)
R0g[:, 0] -= R0g[0, 0]
Cg = np.stack([np.interp(u, s[:-1], R0g[:, k], period=Ltot) for k in range(3)], 1)
T = unit(np.gradient(Cg, axis=0))
ctr = Cg.mean(0)
Rh = Cg - ctr
Rh[:, 1] = 0
Rh = unit(Rh - (Rh * T).sum(1, keepdims=True) * T)
up = np.array([0, 1.0, 0])
lean = np.radians(LEAN)
A = unit(up * np.cos(lean) - Rh * np.sin(lean))
A = unit(A - (A * T).sum(1, keepdims=True) * T)

d_end = np.clip(np.minimum(u - max(u0, 0), min(u1, Ltot) - u), 0, None)
if STAND_RAMP:
    tt = np.sin(np.pi / 2 * np.clip(d_end / d_end.max(), 0, 1)) ** RAMP_P   # 0＝兩端、1＝後中心（後中心是圓頂，不是尖峰）
else:
    tt = smoothstep(d_end / TAPER)
hs = HS_FRONT + (HS_BACK - HS_FRONT) * tt
if SEAM_CUT > 0:
    # 2026-12-06：GarmentCode 前後片領口在肩線接成一個角（比後中心多凸 1.1 cm），領座在那裡被迫斜 36° → 翻折折出尖。
    #   縫線改走削平的曲線（只削往外凸的、不往外補），衣身上那個角藏在翻領底下
    du = u[1] - u[0]
    rel = (C - ctr)[:, [0, 2]]
    r = np.linalg.norm(rel, axis=1)
    r2 = grey_opening(r, size=int(SEAM_CUT / du) | 1, mode="nearest")
    r2 = np.minimum(gaussian_filter1d(r2, 1.0 / du, mode="nearest"), r)
    y2 = gaussian_filter1d(C[:, 1], 1.5 / du, mode="nearest")
    ws = smoothstep(tt / SEAM_BLEND)
    rn = r + (r2 - r) * ws
    C = C.copy()
    C[:, [0, 2]] = ctr[[0, 2]] + rel / r[:, None] * rn[:, None]
    C[:, 1] += (y2 - C[:, 1]) * ws
    print(f"縫線削角：最多往內 {np.max(r - rn):.2f} cm")
rr = ROLL_R * np.clip(hs / 1.0, 0, 1)                      # 翻折半徑跟著領座變小，沒有領座的地方不翻折
gam = np.radians(GAMMA_END + (GAMMA_BACK - GAMMA_END) * tt)
tw = np.radians(TIP_TWIST) * (1 - smoothstep(d_end / TIP_ZONE))
side = np.where(u < (u0 + u1) / 2, 1.0, -1.0)[:, None] * T   # 從那一端往領子裡面（往後）的方向
if TIP_FLAT:
    side = unit(side * np.array([1.0, 0, 1.0]))

# 領座：縫線（C，照領口）→ 翻折線（導引曲線往上 hs；兩端沒有領座的地方回到縫線上）
NS, NR, NF = 7, 6, 16


def smooth_u(a, sigma, envelope=0):
    """沿領子方向抹平（先取 envelope 欄內的最大值，抹平後才不會又穿進去）。"""
    if envelope:
        a = maximum_filter1d(a, size=envelope, axis=0, mode="nearest")
    return gaussian_filter1d(a, sigma, axis=0, mode="nearest")


def need_body(P, off):
    _, fi, c = igl.point_mesh_squared_distance(P, bv, bf)
    return off - ((P - c) * bn[fi]).sum(1)


wg = smoothstep(hs / 1.0)[:, None]                     # 有領座的地方翻折線照導引曲線
Fold = C + (Cg - C) * wg + A * hs[:, None]
if NECK_RING:
    # 2026-12-06：領口從上往下看是 D 形（後中心離脖子 5.8 cm、後領轉角 7.6 cm），翻折線照它走會在轉角急轉鼓起來。
    #   真的領座是從 D 形的領口往上收成貼著脖子的一圈 → 翻折線的水平位置照「脖子剖面往外 NECK_GAP」，縫線照領口
    def neck_center(y, guess):
        c = np.array(guess, float)
        for _ in range(2):
            hits = []
            for a_ in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                h_ = igl.ray_mesh_intersect(np.array([c[0], y, c[1]]), np.array([np.sin(a_), 0, np.cos(a_)]), bv, bf)
                if h_:
                    t_ = min(q[4] for q in h_)
                    hits.append(c + t_ * np.array([np.sin(a_), np.cos(a_)]))
            c = np.mean(hits, 0)
        return c
    yf = Fold[:, 1]
    ys = np.linspace(yf.min(), yf.max(), 8)
    cs = np.array([neck_center(y, (0.0, ctr[2])) for y in ys])
    cxz = np.stack([np.interp(yf, ys, cs[:, k]) for k in range(2)], 1)
    rad = np.zeros(N_U)
    ang = np.arctan2(Cg[:, 0] - cxz[:, 0], Cg[:, 2] - cxz[:, 1])
    for i in range(N_U):
        d_ = np.array([np.sin(ang[i]), 0, np.cos(ang[i])])
        h_ = igl.ray_mesh_intersect(np.array([cxz[i, 0], yf[i], cxz[i, 1]]), d_, bv, bf)
        rad[i] = min(q[4] for q in h_) if h_ else np.nan
    rad = gaussian_filter1d(np.nan_to_num(rad, nan=np.nanmean(rad)), 6, mode="nearest") + NECK_GAP
    ring = np.c_[cxz[:, 0] + rad * np.sin(ang), yf, cxz[:, 1] + rad * np.cos(ang)]
    wn = smoothstep(tt / NECK_BLEND)[:, None]          # 前端（領座矮）慢慢回到縫線上
    Fold = Fold + (ring - Fold) * wn * np.array([1.0, 0, 1.0])
fr = np.linspace(0, 1, NS)
for _ in range(2):   # 碰到脖子：整欄往外移（沿領子取包絡再抹平），不一個點一個點推
    stand = C[:, None] + (Fold - C)[:, None] * fr[None, :, None]
    need = need_body(stand[:, 1:].reshape(-1, 3), OFF_B).reshape(N_U, NS - 1).max(1)
    Fold = Fold + Rh * smooth_u(np.clip(need, 0, None), 15, 31)[:, None]
if JOIN_FRONT:
    C[-1] = C[0]
    Fold[0] = Fold[-1] = (Fold[0] + Fold[-1]) / 2
stand = C[:, None] + (Fold - C)[:, None] * fr[None, :, None]
# 沒有領座的地方 Fold＝C，用提示的方向。2026-12-08：提示原本是 A（往上）→ 兩端翻領往哪倒全看「推離身體」漏過來多少：
#   z04 兩端都被推、剛好變成往前（翻領往下垂）；h04 右端沒被推 → 往上 → 翻領往前平伸出去。
#   END_HINT_DEG＝提示改成「往前（Rh）再往上這麼多度」（z04 兩端實際是往前、往上約 6°）；None＝照舊用 A
if END_HINT_DEG is None:
    hint = A
else:
    hint = unit(Rh * np.cos(np.radians(END_HINT_DEG)) + up * np.sin(np.radians(END_HINT_DEG)))
A2 = unit(Fold - C + hint * 0.05)
B = unit(np.cross(T, A2))
# 翻領往哪一面翻：原本看 B 有沒有朝外（Rh）；兩端領座往前倒（A2≈Rh）時 B 幾乎垂直 Rh、正負號變成亂猜（翻領會往上立）
#   → 2026-12-08 改成朝「外、偏下」判斷（中間領座直立時結果一樣）
B[(B * (Rh - 0.5 * up)).sum(1) < 0] *= -1
# 翻折半圈
th = np.linspace(0, np.pi, NR + 1)[1:]
roll = np.stack([Fold + B * (rr * (1 - np.cos(a)))[:, None] + A2 * (rr * np.sin(a))[:, None] for a in th], 1)
start = roll[:, -1]
# 翻領：往下（−A2）、往外（B）、兩端往側邊轉；碰到衣服就貼上去，每欄照布寬截長，沿領子抹平
wc = WC_END + (WC - WC_END) * tt
Lf = wc - hs - np.pi * rr
if FALL_ZONE > 0:
    w_ = np.clip(1 - d_end / FALL_ZONE, 0, 1) ** FALL_POW if FALL_POW > 0 else 1 - smoothstep(d_end / FALL_ZONE)
    Lf = Lf[N_U // 2] + (Lf[0] - Lf[N_U // 2]) * w_
if FALL_STRAIGHT:
    gam0, gam, done = gam, gam.copy(), np.zeros(N_U, bool)
    for add in np.radians(np.arange(0, 90, 2.0)):
        g_ = np.minimum(gam0 + add, np.radians(115))
        D = unit(-A2 * np.cos(g_)[:, None] + B * np.sin(g_)[:, None])
        D = unit(D + side * np.tan(tw)[:, None])
        q_ = np.stack([start + D * (Lf * k / (NF - 1))[:, None] for k in range(2, NF)], 1).reshape(-1, 3)
        hit = (np.linalg.norm(push_body(wrap_garment(q_, OFF_G * 0.5), OFF_G * 0.5) - q_, axis=1) > 1e-6).reshape(N_U, -1).any(1)
        new = ~done & ~hit
        gam[new] = g_[new]
        done |= new
    gam[~done] = np.radians(115)
    gam = smooth_u(gam, 8, 9)     # 先取附近最大的再抹平，才不會又碰到
    print(f"翻領角度：{np.degrees(gam.min()):.0f}～{np.degrees(gam.max()):.0f}°，找不到不碰衣服的角度 {int((~done).sum())} 欄")
D = unit(-A2 * np.cos(gam)[:, None] + B * np.sin(gam)[:, None])
D = unit(D + side * np.tan(tw)[:, None])
fall = np.stack([start + D * (Lf * k / (NF - 1))[:, None] for k in range(NF)], 1)


def fix_length(col, L):
    """一欄翻領：沿折線重新照長度 L 取點（太短就順著最後一段延長）。"""
    d = np.linalg.norm(np.diff(col, axis=0), axis=1)
    cs = np.r_[0, np.cumsum(d)]
    if cs[-1] < L:
        # 2026-12-08：貼衣服時尾巴幾個點可能擠在一起，最後一段方向是亂的（S 領尖因此往內戳進衣服 3.3 cm）
        #   → 改用最後一段夠長（≥ 0.1 cm）的方向延長
        k = np.where(d >= 0.1)[0]
        k = k[-1] if len(k) else len(d) - 1
        col = np.vstack([col, col[-1] + unit(col[k + 1] - col[k]) * (L - cs[-1])])
        cs = np.r_[cs, L]
    want = np.linspace(0, L, len(d) + 1)
    return np.stack([np.interp(want, cs, col[:, k]) for k in range(3)], 1)


def smooth_fall(f, sigma):
    g = f.copy()
    g[:, 1:] = gaussian_filter1d(f[:, 1:], sigma, axis=0, mode="nearest")
    if TIP_SHARP > 0:
        w = smoothstep(d_end / TIP_SHARP)[:, None, None]
        g[:, 1:] = f[:, 1:] + (g[:, 1:] - f[:, 1:]) * w
    if not END_SMOOTH:
        g[[0, -1]] = f[[0, -1]]   # 兩端那欄不動，領尖保持尖
    return g


for it in range(10):
    fall = push_body(wrap_garment(fall.reshape(-1, 3))).reshape(fall.shape)
    fall[:, 0] = start
    fall = np.stack([fix_length(fall[i], Lf[i]) for i in range(N_U)])
    fall = smooth_fall(fall, 4.0)
fall = smooth_fall(fall, 6.0)
fall = push_body(wrap_garment(fall.reshape(-1, 3), OFF_G * 0.5)).reshape(fall.shape)
grid = np.concatenate([stand, roll, fall], 1)          # (N_U, 列, 3)
# 上層那端（u 大＝穿的人的右邊）往外一點
lift = smoothstep((u - (Ltot - 4.0)) / 3.0) * (u0 < 0)   # 兩端疊在一起時才要分上下層
grid += (B * (TOP_LIFT * lift)[:, None])[:, None, :] * (np.arange(grid.shape[1]) > 0)[None, :, None]
nrow = grid.shape[1]
vcm = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(grid, axis=1), axis=2), axis=1).mean(0)])
idx = np.arange(N_U * nrow).reshape(N_U, nrow)
cf_ = []
for i in range(N_U - 1):
    for j in range(nrow - 1):
        a, b_, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
        cf_ += [[a, b_, c], [a, c, d]]
collar_F = np.array(cf_)
collar_V = grid.reshape(-1, 3)
uvs = np.stack(np.meshgrid((u - u[0]) / (u[-1] - u[0]), vcm / WC, indexing="ij"), -1).reshape(-1, 2)
print(f"領子：{len(collar_V)} 頂點；翻領每欄長 {Lf.min():.1f}～{Lf.max():.1f} cm")

# 羅紋貼圖（沿領子方向一條一條；外緣 0.35 cm 收邊）
RIB = 0.25
Lc = u[-1] - u[0]
wpx = int(Lc / RIB * 10)
ph = 2 * np.pi * ((np.arange(wpx) + 0.5) / wpx * Lc) / RIB
h = 0.5 + 0.5 * np.cos(ph)
HPX = 60
vv = 1 - (np.arange(HPX) + 0.5) / HPX
base = np.array(BLUE)
col = base[None] * (0.92 + 0.12 * h)[:, None]
nx = 0.25 * np.sin(ph)
nrm = np.c_[nx, np.zeros_like(nx), np.sqrt(1 - nx ** 2)]
edge = (vv * WC > WC - 0.35)[:, None, None]
tex = np.clip(np.where(edge, base * 1.08, col[None]), 0, 1).astype(np.float32)
ntex = np.where(edge, np.array([0.5, 0.5, 1.0]), ((nrm + 1) / 2)[None]).astype(np.float32)

# ---- 門襟（貼在衣身前中心）----
def front_hit(x, y, stand_too=False):
    """從正前方打到衣身（stand_too：領座那一圈也算）最前面的點和法向（朝前）。"""
    best = None
    for v_, f_ in ((gv, gf),) + (((stand_V, stand_F),) if stand_too else ()):
        hits = igl.ray_mesh_intersect(np.array([x, y, 60.0]), np.array([0, 0, -1.0]), v_, f_)
        if hits:
            hh = min(hits, key=lambda q: q[4])
            if best is None or hh[4] < best[0]:
                best = (hh[4], v_, f_, int(hh[0]))
    if best is None:
        return None, None
    t_, v_, f_, k_ = best
    if v_ is gv:
        n = gn[k_]
    else:
        a, b, c = v_[f_[k_]]
        n = unit(np.cross(b - a, c - a))
        n = n if n[2] > 0 else -n
    return np.array([x, y, 60.0 - t_]), n


# 領座（打領座扣子用）
stand_V = grid[:, :NS].reshape(-1, 3)
_i = np.arange(N_U * NS).reshape(N_U, NS)
stand_F = np.vstack([np.stack([_i[:-1, :-1], _i[1:, :-1], _i[1:, 1:]], -1).reshape(-1, 3),
                     np.stack([_i[:-1, :-1], _i[1:, 1:], _i[:-1, 1:]], -1).reshape(-1, 3)]).astype(np.int64)


# 門襟頂邊貼著領口線（領口是 U 形，門襟兩側比前中心高一點）：前面那段領口照 x 排好，內插出每個 x 的領口高度
_fr = R0[R0[:, 2] > R0[:, 2].mean()]
_fr = _fr[np.argsort(_fr[:, 0])]


def y_top(x):
    return float(np.interp(x, _fr[:, 0], _fr[:, 1])) - 0.08


if PL_TO_HEM:   # 往下找到打不到衣服為止（下襬）
    PL = max(d for d in np.arange(5, 90, 0.25) if all(front_hit(x_, y_top(0) - d)[0] is not None for x_ in (-PW / 2, 0, PW / 2)))
    PL = float(PL) - 0.3
    print(f"門襟到下襬：{PL:.1f} cm")
if BTN_SPACE > 0:
    BUTTONS = tuple(np.arange(BUTTONS[0], PL - 4.0, BTN_SPACE))
    print(f"扣子 {len(BUTTONS)} 顆，每隔 {BTN_SPACE} cm")


def on_front(x, d, lift):
    p, n = front_hit(x, y_top(x) - d)
    return p + n * lift, n


xs = np.linspace(-PW / 2, PW / 2, 7)
ds = np.linspace(0, PL, 40)
pk = np.zeros((0, 7, 3)) if PL <= 0 else np.array([[on_front(x, d, 0.12)[0] for x in xs] for d in ds])
pid = np.arange(pk.shape[0] * pk.shape[1]).reshape(pk.shape[:2])
pf = []
for i in range(pk.shape[0] - 1):
    for j in range(pk.shape[1] - 1):
        a, b_, c, d = pid[i, j], pid[i + 1, j], pid[i + 1, j + 1], pid[i, j + 1]
        pf += [[a, b_, c], [a, c, d]]
placket = (pk.reshape(-1, 3), np.array(pf, dtype=np.int64).reshape(-1, 3))


def strip(points, normals, w=0.06, lift=0.05):
    """沿一串點做一條細帶（車縫線）。"""
    tg = unit(np.gradient(points, axis=0))
    sd = unit(np.cross(normals, tg))
    v = np.concatenate([points + sd * w / 2 + normals * lift, points - sd * w / 2 + normals * lift])
    n = len(points)
    f = [[i, i + 1, n + i + 1] for i in range(n - 1)] + [[i, n + i + 1, n + i] for i in range(n - 1)]
    return v, np.array(f)


def merge(parts):
    if not parts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    vs, fs, o = [], [], 0
    for v, f in parts:
        vs.append(v)
        fs.append(f + o)
        o += len(v)
    return np.concatenate(vs), np.concatenate(fs)


st = []
if PL > 0:   # 沒有門襟就沒有車縫線
    for x in (-PW / 2 + 0.22, PW / 2 - 0.22):
        pts, ns = zip(*[on_front(x, d, 0.12) for d in np.linspace(0.2, PL - 0.1, 60)])
        st.append(strip(np.array(pts), np.array(ns)))
    for d in () if PL_TO_HEM else (PL - 1.2, PL - 0.15):
        pts, ns = zip(*[on_front(x, d, 0.12) for x in np.linspace(-PW / 2 + 0.22, PW / 2 - 0.22, 20)])
        st.append(strip(np.array(pts), np.array(ns)))
    for sgn in () if PL_TO_HEM else (1, -1):
        pts, ns = zip(*[on_front(sgn * x, PL - 0.15 - 1.05 * (x + PW / 2 - 0.22) / (PW - 0.44), 0.12)
                        for x in np.linspace(-PW / 2 + 0.22, PW / 2 - 0.22, 20)])
        st.append(strip(np.array(pts), np.array(ns)))
stitch = merge(st)


def disc(c, n, r, thick, seg=20):
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    e1 = unit(np.cross(n, [0, 1.0, 0]))
    e2 = np.cross(n, e1)
    ring = c + r * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)
    top = ring + n * thick
    v = np.vstack([ring, top, c + n * thick])
    f = [[seg * 2, seg + i, seg + (i + 1) % seg] for i in range(seg)]
    f += [[i, (i + 1) % seg, seg + (i + 1) % seg] for i in range(seg)] + [[i, seg + (i + 1) % seg, seg + i] for i in range(seg)]
    return v, np.array(f)


btn, holes = [], []


def add_button(p, n, r_=0.55):
    k = r_ / 0.55
    btn.append(disc(p, n, r_, 0.20))
    e1 = unit(np.cross(n, [0, 1.0, 0]))
    e2 = np.cross(n, e1)
    for a_, b2 in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        holes.append(disc(p + n * 0.205 + 0.15 * k * (a_ * e1 + b2 * e2), n, 0.06 * k, 0.005, 8))


for d in BUTTONS:
    add_button(*on_front(0.0, d, 0.14))
if BTN_STAND:   # 領座正中間
    ym = (grid[0, 0, 1] + grid[0, NS - 1, 1]) / 2
    p, n = front_hit(0.0, ym, True)
    add_button(p + n * 0.05, n, 0.5)
if BTN_TIP:     # 領尖：離外緣、離前緣各約 1 cm 的地方，面朝外
    for i0, sg in ((0, 1), (N_U - 1, -1)):
        k_e = int(np.argmin(np.abs(np.abs(u - u[i0]) - 1.0)))      # 往領子裡面 1 cm 那一欄
        col_ = grid[k_e, NS + NR - 1:]
        L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(col_, axis=0), axis=1))]
        j_ = int(np.argmin(np.abs(L_ - (L_[-1] - 1.0)))) + NS + NR - 1
        k2 = min(max(k_e, 2), N_U - 3)
        n = unit(np.cross(grid[k2 + 2, j_] - grid[k2 - 2, j_], grid[k2, min(j_ + 1, nrow - 1)] - grid[k2, j_ - 1]))
        n = n if n[2] > 0 else -n
        add_button(grid[k_e, j_] + n * 0.02, n, 0.42)
buttons, holes = merge(btn), merge(holes)

# ---- 存檔、畫圖 ----
igl.write_triangle_mesh(str(OUT / f"alt_sweep_collar_{NAME}{TAG}.obj"), collar_V, collar_F)


def write_full(path):
    """成果網格（cm）：衣身、領子（帶 UV，羅紋方向沿 u）、門襟、車縫線、扣子、扣眼，各自一個 o 群組。"""
    parts = [("garment", gv, gf), ("collar", collar_V, collar_F), ("placket", *placket), ("stitch", *stitch),
             ("buttons", *buttons), ("button_holes", *holes)]
    o = 0
    with open(path, "w", encoding="utf-8") as fh:
        NL = chr(10)
        fh.write(f"# alt_sweep_collar.py 產生｜{CODE} {SZ}{TAG}｜單位 cm{NL}")
        for name, v, f in parts:
            fh.write(f"o {name}{NL}")
            fh.writelines(f"v {a:.5f} {b:.5f} {c:.5f}{NL}" for a, b, c in v)
            if name == "collar":
                fh.writelines(f"vt {a:.5f} {b:.5f}{NL}" for a, b in uvs)
                fh.writelines(f"f {a+o+1}/{a+1} {b+o+1}/{b+1} {c+o+1}/{c+1}{NL}" for a, b, c in f)
            else:
                fh.writelines(f"f {a+o+1} {b+o+1} {c+o+1}{NL}" for a, b, c in f)
            o += len(v)


write_full(OUT / f"alt_sweep_collar_{NAME}{TAG}_full.obj")
plain, _ = igl.bfs_orient(gf)


def cam_at(c, yaw, pitch, half, ppm):
    cam = rt.Camera(yaw=yaw, pitch=pitch)
    q = cam.R @ c
    return rt.Camera(yaw=yaw, pitch=pitch, window=(q[0] - half, q[0] + half, q[1] - half * 0.95, q[1] + half * 1.05),
                     px_per_m=ppm)


def draw(cam):
    sc = rt.Scene(cam)
    sc.add_body()
    sc.add_mesh(gv / 100, plain, color=WHITE)
    sc.add_mesh(placket[0] / 100, placket[1], color=BLUE)
    sc.add_mesh(stitch[0] / 100, stitch[1], color=THREAD)
    sc.add_mesh(collar_V / 100, collar_F, vt=uvs, ft=collar_F, tex=tex, ntex=ntex)
    sc.add_mesh(buttons[0] / 100, buttons[1], color=BTN, flat=True)
    sc.add_mesh(holes[0] / 100, holes[1], color=DARK)
    return sc.image(ao=0.8)


if __name__ == "__main__":
    c0 = C[0] / 100 + np.array([0, -0.005, 0])
    views = [("正面特寫", 0, 4, c0, 0.10), ("斜前方", 35, 8, c0, 0.10), ("側面", -90, 5, None, 0.11),
             ("背面", 180, 10, None, 0.12), ("全身正面", 0, 4, c0 + np.array([0, -0.20, 0]), 0.32)]
    fig = plt.figure(figsize=(26, 6.2))
    for j, (vn, yaw, pitch, cc, half) in enumerate(views):
        ax = fig.add_axes([j * 0.2, 0.02, 0.195, 0.86])
        cc = C.mean(0) / 100 if cc is None else cc
        ax.imshow(draw(cam_at(cc, yaw, pitch, half, 1800 if half < 0.2 else 700)))
        ax.set_title(vn, fontsize=15)
        ax.axis("off")
    fig.suptitle(f"{CODE} {SZ}{TAG}｜領口 {Ltot:.1f} cm｜另一種做法：長方形羅紋領直接搭出來（領座→翻折→翻領往外下倒、貼衣服、兩端往側邊轉成領尖）；門襟、扣子貼在衣身上",
                 fontsize=15)
    png = OUT / f"alt_sweep_collar_{NAME}{TAG}.png"
    fig.savefig(png, dpi=80)
    print("圖：", png)
