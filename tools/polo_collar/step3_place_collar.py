# -*- coding: utf-8 -*-
"""POLO 領 第 3 步：把第 2 步的基準領（攤平的布條）擺到 z04 M 的領口上。

只做「擺上去」：用幾何算出每個點的位置，還沒有跟衣服縫成一塊、也還沒有讓布自己找平衡（第 4 步）。

做法：
  1. 找領口那一圈（neck.py，照縫線標籤）。領子繞滿整圈：全扣時兩邊領座在前中心碰在一起（參考照片），
     所以 GAP＝0、領子長度＝領口周長。（GAP 留著當參數：想讓前面空一段時可以改。）
  2. 在領口每個位置算三個方向（局部座標）：
       T＝沿著領口往前走的方向
       N＝水平往外（離開脖子中心）
       U＝往上（和 T、N 都垂直）
     領口有小彎折，算方向前先把這圈抹平一點，方向才不會亂跳（位置還是用真正的領口）。
  3. 領座：從縫線沿 U 往上立 STAND 公分（稍微往脖子傾 LEAN 度）。
  4. 翻折：到翻折線後往外翻，領片沿「往下、往外」的方向走 FALL 公分，和垂直方向夾 SPREAD 度；
     翻折處離領座留 GAP_FOLD 公分（布的厚度），兩層才不會穿在一起。
  5. 領尖：第 2 步的前端位移沿 T 方向加上去。

執行（newfashion_VT 根目錄）：
  .venv\\Scripts\\python tools\\polo_collar\\step3_place_collar.py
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
from neck import ROOT, load_garment, neck_loop, old_collar_faces  # noqa: E402
from step2_reference_collar import STAND, FALL, reference_collar  # noqa: E402
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
import render_textured as rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
OUT = ROOT / "output" / "polo_collar"

GAP = 0.0        # 前中心留空的寬度（cm）；0＝領子繞滿整圈，兩端在前中心碰在一起
LEAN = 5.0       # 領座往脖子傾斜的角度（度）：脖子上細下粗，領座會稍微往內靠
SPREAD = 20.0    # 領片翻下來後和垂直方向的夾角（度）：0＝貼著領座垂下，90＝水平往外
GAP_FOLD = 0.4   # 翻折處兩層布之間的距離（cm）


def smooth_loop(p, rounds=10):
    """封閉曲線抹平：每點往前後兩點的平均靠一半（只用來算方向）"""
    q = p.copy()
    for _ in range(rounds):
        q = 0.5 * q + 0.25 * (np.roll(q, 1, axis=0) + np.roll(q, -1, axis=0))
    return q


def frames(p):
    """封閉曲線每點的 (T, N, U)"""
    T = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    c = p.mean(axis=0)
    N = p - c
    N[:, 1] = 0                                   # 水平往外
    N -= (N * T).sum(1, keepdims=True) * T        # 去掉沿 T 的成分
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    U = np.cross(T, N)
    U *= np.sign(U[:, 1:2] + 1e-9)                # 保證朝上
    return T, N, U


def place(code=None, size=None, cols=None):
    """cols：每一欄在領口上的弧長（cm，從前中心量）；不給就從 GAP/2 到 L−GAP/2 每 STEP 公分一欄。"""
    x, loop, s, L, _ = neck_loop(code, size)
    p_true = x[loop]
    T, N, U = frames(smooth_loop(p_true))
    if cols is None:
        u, v, shift, faces, fold = reference_collar(L - GAP)
        arc = GAP / 2 + u * (L - GAP)  # 沿領口的位置：u＝0～1 → 弧長 GAP/2 ～ L−GAP/2
    else:
        Lc = cols[-1] - cols[0]
        u, v, shift, faces, fold = reference_collar(Lc, u=(cols - cols[0]) / Lc)
        arc = np.tile(cols, len(np.unique(v)))
    # 在真正的領口上線性內插
    s_ext = np.r_[s, L]
    k = np.clip(np.searchsorted(s_ext, arc, side="right") - 1, 0, len(loop) - 1)
    t = ((arc - s_ext[k]) / (s_ext[k + 1] - s_ext[k]))[:, None]
    nxt = (k + 1) % len(loop)
    base = (1 - t) * p_true[k] + t * p_true[nxt]

    def lerp(a):
        r = (1 - t) * a[k] + t * a[nxt]
        return r / np.linalg.norm(r, axis=1, keepdims=True)

    Tq, Nq, Uq = lerp(T), lerp(N), lerp(U)
    lean, spread = np.radians(LEAN), np.radians(SPREAD)
    up = np.cos(lean) * Uq - np.sin(lean) * Nq                  # 領座方向：往上、稍微往內
    down = -np.cos(spread) * Uq + np.sin(spread) * Nq           # 領片方向：往下、往外
    vv = v[:, None]
    in_stand = vv <= STAND + 1e-9
    top = base + STAND * up + GAP_FOLD * Nq                     # 翻折後領片的起點（離領座一層布厚）
    pos = np.where(in_stand, base + vv * up, top + (vv - STAND) * down)
    pos += shift[:, None] * Tq                                  # 領尖
    return x, loop, pos, faces, v, (L, arc.max() - arc.min())


if __name__ == "__main__":
    code, size = "z04", "M"
    x, loop, pos, cf, v, (L, Lc) = place(code, size)
    _, f, seg, stitches = load_garment(code, size)
    old = old_collar_faces(f, seg, stitches)
    gf = f[~old]
    print(f"領口周長 {L:.1f} cm，前中心留 {GAP:.0f} cm → 領子長 {Lc:.1f} cm；拿掉舊領子 {old.sum()} 個三角形")

    # 檢查 1：外緣被拉長多少（翻下來的領片在比較外面，一圈比較長；羅紋可以伸縮，但要知道多少）
    nv = len(np.unique(v))
    rows = pos.reshape(nv, -1, 3)
    ln = lambda r: float(np.linalg.norm(np.diff(r, axis=0), axis=1).sum())  # noqa: E731
    print(f"  縫線那排 {ln(rows[0]):.1f} cm　翻折線 {ln(rows[int(round(STAND))]):.1f} cm　外緣 {ln(rows[-1]):.1f} cm（攤平時都是 {Lc:.1f}，外緣多兩個領尖 3 cm）")
    # 檢查 2：有沒有點跑進身體裡
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    sd = igl.signed_distance(pos / 100.0, BV, np.asarray(BF, dtype=np.int64))[0]
    print(f"  領子點在身體裡面的有 {(sd < 0).sum()} 個（最深 {max(0, -sd.min()) * 100:.1f} cm）；離身體最近 {sd.min() * 100:.1f} cm")
    np.savez(OUT / "step3_collar_z04_M.npz", pos=pos, faces=cf, v=v)
    igl.write_triangle_mesh(str(OUT / "step3_collar_z04_M.obj"), pos, cf)

    # 畫圖：正面、側面、背面、從上往下
    stand_f = np.all(v[cf] <= STAND + 1e-9, axis=1)
    xm, pm = x / 100.0, pos / 100.0
    c = pm.mean(axis=0)
    shots = [("正面", 0, 10), ("側面（左＝前）", -90, 10), ("背面", 180, 10), ("斜後方往下看", 150, 40)]
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.6))
    for ax, (title, yaw, pitch) in zip(axes, shots):
        cam = rt.Camera(yaw=yaw, pitch=pitch, window=(-0.2, 0.2, 0, 0.27), px_per_m=1400)
        q = cam.R @ c  # 鏡頭對準領子中心
        cam = rt.Camera(yaw=yaw, pitch=pitch, window=(q[0] - 0.2, q[0] + 0.2, q[1] - 0.17, q[1] + 0.12), px_per_m=1400)
        sc = rt.Scene(cam)
        sc.add_body()
        sc.add_mesh(xm, gf, color=(0.55, 0.57, 0.62))
        sc.add_mesh(pm, cf[stand_f], color=(0.45, 0.68, 0.86))
        sc.add_mesh(pm, cf[~stand_f], color=(0.95, 0.70, 0.42))
        ax.imshow(sc.image())
        ax.set_title(title, fontsize=15)
        ax.axis("off")
    fig.suptitle(f"z04 POLO M：基準 POLO 領擺到領口上（藍＝領座、橘＝領片，灰＝衣身）　領子長 {Lc:.1f} cm", fontsize=16)
    fig.tight_layout()
    fig.savefig(OUT / "step3_place_collar.png", dpi=100)
    print("圖：", OUT / "step3_place_collar.png")
