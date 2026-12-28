# -*- coding: utf-8 -*-
r"""把 alt_sweep_collar.py 搭出來的領子真的接到衣身上（同一塊網格，縫線上的點共用）。

為什麼：alt_sweep_collar 的領子是另外一片，縫線（第 0 列）照「削掉肩線角、低通濾波」的曲線走，
  離衣服領口最多 1.26 cm（肩線那裡），衣服一動就分開、露出空隙。
做法（衣服跟著領子，領子不動）：
  0. 領子點數降到引擎用得起（預設；--full＝用原本的細網格 241 欄 × 29 列）：
     原本的細網格照算（形狀不變），再重新取點——
     - 欄：剛好放在衣服領口每個頂點的位置（＋兩端），一個衣服頂點對一欄 → 接的時候不用拆三角形，不會有細長三角形
           （離兩端不到 SNAP 的衣服頂點直接對到端點那欄）
     - 列：領座 NS_L 段、翻折 NR_L 段、翻領 NF_L 段（每段沿布等長）
     - 兩端沒有領座（高 0）的地方好幾列疊在同一點 → 合成一點、壓扁的三角形拿掉
  1. 衣服領口每個頂點 → 找它在領子上的位置（沿領口的弧長 u），對到那一欄，移到那一欄的縫線點上，兩個點合成一個
  2. 衣服領口附近的頂點跟著移一點（離越遠移越少，FALLOFF），布才不會在領口折一下
  3. 衣服領口的邊中間如果還有領子縫線上的其他點（--full 才會有），那條邊所在的三角形拆成一把扇子（同一個對角點）
  4. 門襟上方（領子兩端之間、前中心那段）沒有領子，衣服領口照原樣留著當開口
結果：衣身＋領子是一塊網格；門襟、車縫線、扣子還是貼在表面的零件（另外的群組）。
執行（newfashion_VT 根目錄）：.venv\Scripts\python tools\polo_collar\alt_attach.py [--full] [--size=M] [alt_sweep_collar 的參數 …]
輸出 output/polo_collar/alt_attach_<號><tag>[_full].obj（cm，分群組）、.png（細網格 vs 接好的網格，畫出三角形）
"""
import importlib
import sys
from pathlib import Path

import igl
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
# --shape=turtle_sweep（高領）｜camp_sweep（古巴領）：換形狀程式，接法一樣（2026-12-28）；沒給＝POLO／襯衫
SHAPE = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--shape=")), "alt_sweep_collar")
m = importlib.import_module(SHAPE)
rt = m.rt
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
FALLOFF = 2.5   # 衣服領口附近跟著移的範圍（cm）：移動量照 exp(−(距離/FALLOFF)²) 遞減
LOW = "--full" not in sys.argv
NS_L, NR_L, NF_L = 3, 3, 6   # 降點數時：領座、翻折、翻領各幾段
SNAP = 0.6                   # 衣服領口頂點離領子端點不到這麼遠（cm）→ 直接對到端點那欄
MIN_SEG = 0.3                # 每一欄沿布的一段至少多長（cm）；兩端領座矮的地方段數變少
MAX_DU = 2.0                 # 欄距超過這個（cm）中間補欄
SUF = "" if LOW else "_full"
CLEAR = 0.15                 # 2026-12-08：翻領底下的衣服頂點至少要在翻領下面這麼深（cm）；
                             #   降點數後翻領三角形大，衣服在肩頸點的折角會從兩個領子頂點中間穿出來（S 0.43 cm，引擎裡看到白點）
for _a in sys.argv[1:]:
    if _a.split("=", 1)[0] in ("CLEAR", "MAX_DU", "NS_L", "NF_L"):   # 2026-12-28：欄距、列數也可以從命令列給（古巴領、高領）
        globals()[_a.split("=", 1)[0]] = (float if _a[0] in "CM" else int)(_a.split("=", 1)[1])

gv0, gf, loop = m.gv, m.gf, m.loop
NG = len(gv0)

# ---- 1. 衣服領口的頂點 → 沿領子的弧長 u ----
P = gv0[loop]
s_orig = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]      # 原本領口上的弧長（從前中心出發）
u_loop = np.interp(s_orig, np.r_[m.t, m.Ltot0], m.s)                           # 換成領子用的弧長 u（低通濾波後）
inside = (u_loop >= m.u[0]) & (u_loop <= m.u[-1])

# ---- 0. 領子網格：原本的細網格，或重新取點 ----
G0 = m.grid
NU0, NROW0 = G0.shape[:2]
if LOW:
    ui = u_loop[inside]
    ui = ui[(ui - m.u[0] >= SNAP) & (m.u[-1] - ui >= SNAP)]
    U = np.r_[m.u[0], np.sort(ui), m.u[-1]]
    # 太寬的欄距（> MAX_DU）中間補欄（那裡衣服的三角形會拆成 2～3 個，不細）
    U = np.concatenate([np.linspace(U[k], U[k + 1], int(np.ceil((U[k + 1] - U[k]) / MAX_DU)) + 1)[:-1]
                        for k in range(len(U) - 1)] + [U[-1:]])
    fi_ = np.interp(U, m.u, np.arange(NU0))
    i0 = np.minimum(np.floor(fi_).astype(int), NU0 - 2)
    fr_ = (fi_ - i0)[:, None, None]
    Gu = G0[i0] * (1 - fr_) + G0[i0 + 1] * fr_                                  # 沿領子內插（細網格 0.16 cm 一欄，內插很準）

    def resample(pts, n):
        """折線 pts 沿長度分成 n 段（n+1 列）。每段至少 MIN_SEG：太短（兩端領座矮、翻折小）就只分 ni＜n 段，
        多出來的列跟旁邊的列疊在同一點（之後合成一點），不切出比 MIN_SEG 還細的長條三角形。"""
        cs = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        ni = min(n, int(cs[-1] // MIN_SEG))
        if ni == 0:
            return np.repeat(pts[:1], n + 1, 0)
        w_ = np.round(np.arange(n + 1) * ni / n) / ni * cs[-1]
        return np.stack([np.interp(w_, cs, pts[:, k]) for k in range(3)], 1)

    a_, b_ = m.NS - 1, m.NS - 1 + m.NR   # 細網格：第 a_ 列＝翻折線、第 b_ 列＝翻領開始
    def column(g):
        """一欄：領座、翻折、翻領依序取點；下一段從上一段實際的終點開始（上一段合成一點時才接得上）。"""
        st = resample(g[:a_ + 1], NS_L)
        ro = resample(np.vstack([st[-1:], g[a_ + 1:b_ + 1]]), NR_L)
        fa = resample(np.vstack([ro[-1:], g[b_ + 1:]]), NF_L)
        return np.vstack([st, ro[1:], fa[1:]])

    grid = np.stack([column(g) for g in Gu])
    NS_E, NR_E = NS_L, NR_L
else:
    U, grid = m.u, G0
    NS_E, NR_E = m.NS - 1, m.NR
NU, nrow = grid.shape[:2]
idx = np.arange(NU * nrow).reshape(NU, nrow)
q00, q10, q11, q01 = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
CF0 = np.vstack([np.stack([q00, q10, q11], -1).reshape(-1, 3), np.stack([q00, q11, q01], -1).reshape(-1, 3)])
frow0 = CF0[:, 0] % nrow   # 每個三角形在第幾列（0～NS_E−1 領座、之後翻折、翻領）
CV0 = grid.reshape(-1, 3)
vcm = np.r_[0, np.cumsum(np.linalg.norm(np.diff(grid, axis=1), axis=2), axis=1).mean(0)]
UV0 = np.stack(np.meshgrid((U - U[0]) / (U[-1] - U[0]), vcm / m.WC, indexing="ij"), -1).reshape(-1, 2)
# 疊在同一點的（兩端沒有領座）合成一點、壓扁的三角形拿掉；照第一次出現的順序編號，縫線點（第 0 列）一定留著
_, first, inv = np.unique(np.round(CV0 * 1e4).astype(np.int64), axis=0, return_index=True, return_inverse=True)
order = np.argsort(first)
rank = np.empty_like(order)
rank[order] = np.arange(len(order))
vmap = rank[inv.ravel()]
CV, UV = CV0[first[order]], UV0[first[order]]
CFm = vmap[CF0]
okf = (CFm[:, 0] != CFm[:, 1]) & (CFm[:, 1] != CFm[:, 2]) & (CFm[:, 2] != CFm[:, 0])
CF, frow = CFm[okf], frow0[okf]
C = grid[:, 0]                                       # 縫線
seam_id = NG + vmap[np.arange(NU) * nrow]            # 每一欄縫線點在合併網格裡的編號
print(f"領子網格：{NU} 欄 × {nrow} 列 → 合併疊在一起的點後 {len(CV)} 頂點、{len(CF)} 三角形"
      f"（拿掉壓扁的 {(~okf).sum()} 個）")

# ---- 衣服領口的頂點 → 領子的哪一欄 ----
col = np.full(len(loop), -1)
col[inside] = np.abs(U[None, :] - u_loop[inside, None]).argmin(1)
assert len(set(col[inside])) == inside.sum(), "兩個衣服頂點對到同一欄"

# ---- 2. 衣服跟著移：領口頂點移到縫線點上，附近的頂點照距離遞減跟著移 ----
d_loop = np.zeros((len(loop), 3))
d_loop[inside] = C[col[inside]] - P[inside]
dist = np.linalg.norm(gv0[:, None] - P[None], axis=2)                          # 每個頂點到每個領口頂點
# 照距離加權平均領口的移動量。
# 2026-12-06 試過 biharmonic（領口固定、離領口 R 以外不動、中間解最平順的移動量）：沒有比較好（多折超過 10° 的邊 7 → 11 條），
#   而且衣服網格裡有面積幾乎 0 的三角形，R＝6、12 cm 時解爆掉（點被移 156 cm）→ 不用。
#   多折的邊都在領口第一圈：是領口相鄰兩點被拉的方向、多少差很多（縫線削角、抹平高度），不是中間怎麼內插的問題。
w = np.exp(-(dist / (FALLOFF * 0.6)) ** 2)
D = (w @ d_loop) / np.maximum(w.sum(1, keepdims=True), 1e-9)
D *= np.exp(-(dist.min(1) / FALLOFF) ** 2)[:, None]
gv = gv0 + D
gv[loop[inside]] = C[col[inside]]
moved = np.linalg.norm(gv - gv0, axis=1)   # 實際移動量（含領口頂點直接放到縫線上那一步）

# ---- 3. 衣服領口的邊插進縫線點：邊所在的三角形拆成扇子 ----
remap = np.arange(NG)
remap[loop[inside]] = seam_id[col[inside]]


def chain(i, j):
    """領口第 i、j 個頂點（相鄰）之間，沿縫線走過的點（合併網格的編號，含兩端）。"""
    ci, cj = col[i], col[j]
    if ci < 0 and cj < 0:
        return [loop[i], loop[j]]
    if ci < 0:   # i 在門襟那段：從 i 走到領子那一端的縫線點，再走到 j
        end = 0 if cj < NU // 2 else NU - 1
        mid = list(range(end, cj + (1 if cj >= end else -1), 1 if cj >= end else -1))
        return [loop[i]] + list(seam_id[mid])
    if cj < 0:
        return chain(j, i)[::-1]
    if abs(cj - ci) > NU // 2:   # 2026-12-22：領子兩端在前中心相接時，跨過前中心那條邊要走短的那邊（不然會繞領口一整圈）
        if ci < cj:
            return chain(j, i)[::-1]
        L = [int(v) for v in np.r_[seam_id[ci:NU], seam_id[:cj + 1]]]
        return [v for q, v in enumerate(L) if q == 0 or v != L[q - 1]]
    step = 1 if cj >= ci else -1
    return list(seam_id[np.arange(ci, cj + step, step)])


face_edge = {}
for k, f in enumerate(gf):
    for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
        face_edge[(a, b)] = k
new_f, drop = [], set()
n_fan = 0
for i in range(len(loop)):
    j = (i + 1) % len(loop)
    a, b = loop[i], loop[j]
    for x, y, ii, jj in ((a, b, i, j), (b, a, j, i)):
        k = face_edge.get((x, y))
        if k is None:
            continue
        f = gf[k]
        c = remap[[v for v in f if v not in (x, y)][0]]
        L = chain(ii, jj)
        if len(L) == 2 and L[0] == x and L[1] == y:
            continue   # 兩端都在門襟那段：不用改
        drop.add(k)
        new_f += [[L[q], L[q + 1], c] for q in range(len(L) - 1)]
        n_fan += len(L) - 1
keepk = [k for k in range(len(gf)) if k not in drop]
garment_F = np.vstack([remap[gf[keepk]], np.array(new_f)])

# ---- 合併：衣服頂點（移過、合併掉的不要）＋領子頂點 ----
V_all = np.vstack([gv, CV])
collar_F = CF + NG
used = np.unique(np.r_[garment_F.ravel(), collar_F.ravel()])
keep = np.zeros(len(V_all), bool)
keep[used] = True
keep[NG:] = True   # 領子的點全部留著（UV 照順序）
newid = np.cumsum(keep) - 1
V = V_all[keep]
GF, CFg = newid[garment_F], newid[collar_F]
collar_off = newid[NG]


# ---- 4. 翻領讓開衣服：衣服頂點穿出翻領（或離翻領底面不到 CLEAR）→ 那個翻領三角形的三個點往外推 ----
def clear_fall(V, n_it=6):
    FF = CFg[frow >= NS_E + NR_E]
    gid = np.setdiff1d(np.unique(GF), np.unique(CFg))          # 純衣服頂點（縫線點算領子的）
    pushed = np.zeros(len(V))
    n0 = None
    for _ in range(n_it):
        nf = fn(V, FF)
        _, bfi, bc = igl.point_mesh_squared_distance(V[FF].mean(1), m.bv, m.bf)
        nf *= np.sign((nf * m.bn[bfi]).sum(1))[:, None]          # 翻領法向朝外（離開身體）
        Q = V[gid]
        d2, fi, c = igl.point_mesh_squared_distance(Q, V, FF)
        h = ((Q - c) * nf[fi]).sum(1)
        tang = np.linalg.norm((Q - c) - h[:, None] * nf[fi], axis=1)
        bad = (h > -CLEAR) & (tang < 0.3) & (h < 2.0)
        if n0 is None:
            n0 = bad.sum()
        if not bad.any():
            break
        need = np.zeros(len(V))
        for k in np.where(bad)[0]:
            for v in FF[fi[k]]:
                need[v] = max(need[v], h[k] + CLEAR)
        mv = need > 0
        vn = np.zeros((len(V), 3))
        np.add.at(vn, FF.ravel(), np.repeat(nf, 3, axis=0))
        vn = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9)
        V[mv] += vn[mv] * need[mv, None]
        pushed += need
    return V, n0, pushed


def fn(Vx, Fx):
    n = np.cross(Vx[Fx[:, 1]] - Vx[Fx[:, 0]], Vx[Fx[:, 2]] - Vx[Fx[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


HAS_FALL = bool((frow >= NS_E + NR_E).any())   # 半高領、立高領只有一層，沒有翻領
if CLEAR > 0 and HAS_FALL:
    V, n_poke, pushed = clear_fall(V)
    CV = V[collar_off:collar_off + len(CV)]
    print(f"翻領讓開衣服：一開始 {n_poke} 個衣服頂點離翻領底面不到 {CLEAR} cm，翻領點往外推最多 {pushed.max():.2f} cm（{(pushed > 0).sum()} 個點）")


# ---- 檢查 ----
def fn(Vx, Fx):
    return np.cross(Vx[Fx[:, 1]] - Vx[Fx[:, 0]], Vx[Fx[:, 2]] - Vx[Fx[:, 0]])


def min_angle(Vx, Fx):
    A = Vx[Fx]
    ang = []
    for q in range(3):
        e1 = A[:, (q + 1) % 3] - A[:, q]
        e2 = A[:, (q + 2) % 3] - A[:, q]
        cs = (e1 * e2).sum(1) / np.maximum(np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1), 1e-12)
        ang.append(np.degrees(np.arccos(np.clip(cs, -1, 1))))
    return np.min(ang, 0)


def bend(Vx, F):
    """每條內部邊兩邊三角形的夾角（度，0＝平的）。回傳 (邊 (k,2), 角度)。"""
    Fo, _ = igl.bfs_orient(F.astype(np.int64))
    n = fn(Vx, Fo)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    e = np.sort(np.vstack([Fo[:, [0, 1]], Fo[:, [1, 2]], Fo[:, [2, 0]]]), 1)
    fid = np.tile(np.arange(len(Fo)), 3)
    o = np.argsort(e[:, 0] * len(Vx) + e[:, 1], kind="stable")
    ks = (e[:, 0] * len(Vx) + e[:, 1])[o]
    same = ks[1:] == ks[:-1]
    i1, i2 = o[:-1][same], o[1:][same]
    return e[i1], np.degrees(np.arccos(np.clip(np.abs((n[fid[i1]] * n[fid[i2]]).sum(1)), 0, 1)))


BE, bend0 = bend(gv0, gf)
_, bend1 = bend(gv, gf)            # 同一套三角形（還沒換成縫線點），只看衣服被拉了以後多折多少
dbend = bend1 - bend0
n_before = fn(gv0, gf[keepk])
n_after = fn(V, GF[:len(keepk)])
flip = ((n_before * n_after).sum(1) < 0).sum()
fan_ang = min_angle(V, GF[len(keepk):])
col_ang = min_angle(V, CFg)
_, fi, cc = igl.point_mesh_squared_distance(V, m.bv, m.bf)
inbody = (((V - cc) * m.bn[fi]).sum(1) < 0).sum()
# 形狀跟細網格差多少：細網格每個點到這個領子網格的距離
dev = np.sqrt(igl.point_mesh_squared_distance(m.collar_V, CV, CF.astype(np.int64))[0])
# 翻領的三角形有沒有切進衣服（只看三角形中心：點離衣服 0.15 cm，三角形大了中間可能陷進去）
fallc = CV[CF[frow >= NS_E + NR_E]].mean(1)
fall_under = 0
if HAS_FALL:
    _, fi2, c2 = igl.point_mesh_squared_distance(fallc, gv, gf)
    h2 = ((fallc - c2) * m.gn[fi2]).sum(1)
    t2 = np.linalg.norm((fallc - c2) - h2[:, None] * m.gn[fi2], axis=1)
    fall_under = ((h2 < 0) & (t2 < 0.3)).sum()
n_deco = sum(len(v) for v, _ in (m.placket, m.stitch, m.buttons, m.holes))
print(f"衣服領口 {len(loop)} 點：{inside.sum()} 點合到領子縫線上（其餘 {(~inside).sum()} 點在門襟上方，照原樣）")
print(f"衣服頂點移動：最多 {moved.max():.2f} cm、移超過 0.1 cm 的 {(moved > 0.1).sum()} 點")
print(f"衣服多折：最多多折 {dbend.max():.1f}°、多折超過 5° 的邊 {(dbend > 5).sum()} 條、超過 10° 的 {(dbend > 10).sum()} 條；"
      f"最大折角 {bend0.max():.0f}° → {bend1.max():.0f}°")
for k in np.argsort(-dbend)[:5]:
    mid = gv0[BE[k]].mean(0)
    li_ = int(np.argmin(np.linalg.norm(P - mid, axis=1)))
    print(f"  多折 {dbend[k]:4.1f}°（{bend0[k]:.0f}→{bend1[k]:.0f}°）：離領口第 {li_} 點 {np.linalg.norm(P[li_] - mid):.1f} cm，"
          f"那點被拉 {np.linalg.norm(d_loop[li_]):.2f} cm（往上 {d_loop[li_, 1]:+.2f}）")
if n_fan:
    print(f"拆成扇子的三角形：{len(drop)} 個 → {n_fan} 個；扇子三角形最小角 {fan_ang.min():.1f}°（中位數 {np.median(fan_ang):.1f}°）")
else:
    print("拆成扇子的三角形：0 個（每個衣服領口點剛好一欄）")
_k = int(np.argmin(col_ang))
print(f"  最細的三角形在 {V[CFg[_k]].mean(0).round(1)}（{'領座' if frow[_k] < NS_E else '翻折' if frow[_k] < NS_E + NR_E else '翻領'}）")
print(f"領子三角形最小角：最小 {col_ang.min():.1f}°、中位數 {np.median(col_ang):.1f}°、小於 5° 的 {(col_ang < 5).sum()} 個")
print(f"跟細網格的形狀差：中位數 {np.median(dev):.3f} cm、最多 {dev.max():.2f} cm")
print(f"衣服三角形翻面：{flip} 個；頂點在身體裡：{inbody} 個；翻領三角形中心陷進衣服：{fall_under} / {len(fallc)}")
print(f"合併後：{len(V)} 頂點（衣服 {collar_off}、領子 {len(V) - collar_off}）、{len(GF) + len(CFg)} 三角形；"
      f"另外門襟／車縫線／扣子貼片 {n_deco} 頂點")

# ---- 存檔 ----
OUTP = m.OUT / f"alt_attach_{m.NAME}{m.TAG}{SUF}.obj"
with open(OUTP, "w", encoding="utf-8") as fh:
    NL = chr(10)
    fh.write(f"# alt_attach.py 產生｜{m.CODE} {m.SZ}{m.TAG}{SUF}｜衣身＋領子同一塊網格（縫線共用頂點）｜單位 cm{NL}")
    fh.writelines(f"v {a:.5f} {b:.5f} {c:.5f}{NL}" for a, b, c in V)
    fh.writelines(f"vt {a:.5f} {b:.5f}{NL}" for a, b in UV)
    fh.write(f"o garment{NL}")
    fh.writelines(f"f {a+1} {b+1} {c+1}{NL}" for a, b, c in GF)
    fh.write(f"o collar{NL}")
    fh.writelines(f"f {a+1}/{a-collar_off+1} {b+1}/{b-collar_off+1} {c+1}/{c-collar_off+1}{NL}" for a, b, c in CFg)
    o = len(V)
    for name, (v, f) in (("placket", m.placket), ("stitch", m.stitch), ("buttons", m.buttons), ("button_holes", m.holes)):
        fh.write(f"o {name}{NL}")
        fh.writelines(f"v {a:.5f} {b:.5f} {c:.5f}{NL}" for a, b, c in v)
        fh.writelines(f"f {a+o+1} {b+o+1} {c+o+1}{NL}" for a, b, c in f)
        o += len(v)
print("網格：", OUTP)
# 領座（內層）的頂點：匯出給引擎時高領、古巴領要把它們固定（export_polo_engine.py）
OUTP.with_name(OUTP.stem + "_stand.json").write_text(str(sorted({int(v) for v in CFg[frow < NS_E].ravel()})), encoding="utf-8")


# ---- 圖 ----
def edges(F):
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    return np.unique(e, axis=0)


def wire(sc, img, Vx, E, color, tol=0.0015):
    """把邊畫在圖上（只畫看得到的：深度跟 z-buffer 比，tol 公尺內算看得到）。"""
    Pp = sc.cam.project(Vx / 100)
    pa, pb = Pp[E[:, 0]], Pp[E[:, 1]]
    n = np.clip(np.ceil(np.linalg.norm(pa[:, :2] - pb[:, :2], axis=1)).astype(int), 1, 400)
    rep = np.repeat(np.arange(len(E)), n + 1)
    t = np.concatenate([np.linspace(0, 1, k + 1) for k in n])
    q = pa[rep] * (1 - t)[:, None] + pb[rep] * t[:, None]
    ix, iy = q[:, 0].astype(int), q[:, 1].astype(int)
    ok = (ix >= 0) & (iy >= 0) & (ix < img.shape[1]) & (iy < img.shape[0])
    ix, iy, z = ix[ok], iy[ok], q[ok, 2]
    vis = z >= sc.zbuf[iy, ix] - tol
    img[iy[vis], ix[vis]] = color
    return img


def render(Vg, Fg, CVx, CFx, hide, cam, show_wire):
    """hide：拿掉翻領的三角形（布林陣列，對 CFx）。"""
    sc = rt.Scene(cam)
    sc.add_body()
    plain, _ = igl.bfs_orient(Fg.astype(np.int64))
    sc.add_mesh(Vg / 100, plain, color=(0.93, 0.93, 0.91))
    cf_ = CFx[~hide]
    sc.add_mesh(CVx / 100, cf_, color=(0.95, 0.56, 0.17))
    img = sc.image(ao=0.6).copy()
    if show_wire:
        img = wire(sc, img, Vg, edges(Fg), (90, 90, 90))
        img = wire(sc, img, CVx, edges(cf_), (120, 40, 0))
    return img


if __name__ == "__main__":
    cb = C.mean(0) / 100
    gap = np.linalg.norm(m.C[:, None] - P[None], axis=2).min(1)
    jc = int(np.argmax(gap))
    yaw_c = np.degrees(np.arctan2(-m.Rh[jc][0], m.Rh[jc][2]))   # 相機在外面往裡看（rt：朝相機的方向＝(−sin yaw, 0, cos yaw)）
    views = [("側面", -90, 5, cb, 0.09, 1700, False), ("斜後方（翻領拿掉）", 135, 25, cb, 0.09, 1700, True),
             ("肩線的角・特寫（翻領拿掉）", yaw_c, 20, m.C[jc] / 100, 0.04, 4000, True)]
    # 上排：原本的細網格（衣服原樣、領子另一片）；下排：這次接好的網格
    fine_row = m.collar_F[:, 0] % NROW0
    rows = [("原本：細網格，衣服、領子分開", gv0, gf, m.collar_V, m.collar_F, fine_row >= m.NS - 1 + m.NR),
            (f"{'降點數' if LOW else '細網格'}＋接好：同一塊", V, GF, V, CFg, frow >= NS_E + NR_E)]
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 11.5))
    for r, (rn, Vg, Fg, CVx, CFx, isfall) in enumerate(rows):
        for j, (vn, yaw, pitch, cc, half, px, hide_fall) in enumerate(views):
            cam = m.cam_at(cc + np.array([0, 0.01, 0]), yaw, pitch, half, px)
            hide = isfall if hide_fall else np.zeros(len(CFx), bool)
            axes[r, j].imshow(render(Vg, Fg, CVx, CFx, hide, cam, True))
            axes[r, j].set_title(f"{rn}｜{vn}", fontsize=12.5)
            axes[r, j].axis("off")
    fig.suptitle(f"{m.CODE} {m.SZ}：領子 {len(m.collar_V)} → {len(CV)} 點，整件 {len(V)} 點（引擎上限 4000）。"
                 f"線＝三角形的邊；上排領子密到變成一片", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    png = m.OUT / f"alt_attach_{m.NAME}{m.TAG}{SUF}.png"
    fig.savefig(png, dpi=75)
    print("圖：", png)
