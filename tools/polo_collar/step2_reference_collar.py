# -*- coding: utf-8 -*-
"""POLO 領 第 2 步：做「基準 POLO 領」── 攤平時的形狀（還沒套到衣服上）。

POLO 衫的領子通常是一整片橫織的羅紋布：攤開是一條長方形布條，縫在領口後往外翻折。
  ┌──────────────────────────────┐  ← 領片外緣（翻下來後蓋在肩膀上）
  │            領片 FALL           │
  ├ ─ ─ ─ ─ ─ ─ 翻折線 ─ ─ ─ ─ ─ ─┤
  │            領座 STAND          │
  └──────────────────────────────┘  ← 縫在衣服領口（長度＝領口周長）

座標：u＝沿著領口走了幾成（0＝前中心，往身體左邊繞，0.5≈後中心，1＝回到前中心）
      v＝離領口縫線幾公分（0＝縫線，STAND＝翻折線，STAND＋FALL＝外緣）
→ 套到不同衣服、不同尺寸時：長度方向用「u × 該件的領口周長」，寬度方向 v 永遠是真的公分，
  所以領子不會因為尺寸大就變寬（真實的 POLO 領各尺寸寬度也幾乎一樣）。

尺寸是常見 POLO 領的估計值（網路上查不到公開的打版數字），可以量一件真的 POLO 再改：
  STAND 3 cm、FALL 4 cm：領片比領座寬 1 cm，翻下來才蓋得住縫線。
  TIP_BACK 2 cm：領片前端往後收（領座前端保持直的）。全扣時兩邊領座在前中心碰在一起，
  領片前端往外斜，兩個領尖之間張開成倒 V、露出門襟頂端（照兩張參考照片，2026-11-30 改；原本往前多伸 1.5 cm 是錯的方向）。

執行（newfashion_VT 根目錄）：
  .venv\\Scripts\\python tools\\polo_collar\\step2_reference_collar.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neck import ROOT, neck_loop  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
OUT = ROOT / "output" / "polo_collar"

STAND = 3.0      # 領座：縫線 → 翻折線（cm）
FALL = 4.0       # 領片：翻折線 → 外緣（cm）
TIP_BACK = 2.0   # 領尖：領片前端在外緣往後收幾公分（領座不收）
TIP_ZONE = 5.0   # 往後收只影響前端這幾公分（越往中間收越少）
STEP = 1.0       # 網格間距（cm），比衣服（約 2 cm）細一點，翻折才圓順


def reference_collar(neck_len, u=None):
    """回傳 (u, v, 前端位移 cm, 三角形, 翻折線那排的編號)。頂點排成 nv 排 × nu 欄。
    u：自己指定每一欄的位置（0～1，遞增）；不給就每 STEP 公分一欄。"""
    if u is None:
        u = np.linspace(0.0, 1.0, int(round(neck_len / STEP)) + 1)
    nu = len(u)
    # v 的每一排：0, 1, 2, 3（翻折線）, 4, …, 7；保證翻折線剛好有一排
    v = np.r_[np.linspace(0, STAND, int(round(STAND / STEP)) + 1),
              np.linspace(STAND, STAND + FALL, int(round(FALL / STEP)) + 1)[1:]]
    U, V = np.meshgrid(u, v)  # 形狀 (nv, nu)
    # 領尖：領片部分越靠外緣，往中間（u 的內側）收得越多；領座不動。只在前端 TIP_ZONE 公分內
    d_left, d_right = U * neck_len, (1 - U) * neck_len
    fall = np.clip((V - STAND) / (FALL), 0, 1)
    shift = (TIP_BACK * fall * np.clip(1 - d_left / TIP_ZONE, 0, 1)
             - TIP_BACK * fall * np.clip(1 - d_right / TIP_ZONE, 0, 1))
    nv = len(v)
    idx = np.arange(nv * nu).reshape(nv, nu)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    faces = np.r_[np.c_[a.ravel(), b.ravel(), c.ravel()], np.c_[a.ravel(), c.ravel(), d.ravel()]]
    fold_row = int(np.flatnonzero(np.isclose(v, STAND))[0])
    return U.ravel(), V.ravel(), shift.ravel(), faces, idx[fold_row]


def flat_xy(neck_len):
    u, v, shift, faces, fold = reference_collar(neck_len)
    return np.c_[u * neck_len + shift, v], faces, fold


if __name__ == "__main__":
    # 三個尺寸的領口周長（照縫線找，見 neck.py）
    sizes = {}
    for size in ("S", "M", "L"):
        x, loop, s, L, cb = neck_loop("z04", size)
        m = json.loads((ROOT / "output" / "spec_to_pattern" / "_batch" / "z04" / size / "量測.json").read_text(encoding="utf-8"))
        snp = [m["量測點"]["肩頸點"][k] for k in ("left", "right")]
        snp_u = [s[list(loop).index(v)] / L for v in snp if v in loop]
        sizes[size] = (L, snp_u, s[cb] / L)
        print(f"z04 {size}：領口 {len(loop)} 個點，周長 {L:.1f} cm，頸側點在 u＝{np.round(snp_u, 2).tolist()}，後中心 u＝{s[cb] / L:.2f}")

    L = sizes["M"][0]
    xy, faces, fold = flat_xy(L)
    print(f"基準領（M）：{len(xy)} 個點、{len(faces)} 個三角形；寬 {STAND + FALL:.0f} cm，長 {L:.1f} cm")
    np.savez(OUT / "step2_reference_collar_M.npz", xy=xy, faces=faces, fold=fold, neck_len=L)

    fig = plt.figure(figsize=(15, 9.2))
    # (1) M 號攤平：領座／領片上色、翻折線、尺寸標註
    ax = fig.add_axes([0.03, 0.55, 0.94, 0.38])
    stand = np.all(xy[faces, 1] <= STAND + 1e-9, axis=1)
    ax.add_collection(PolyCollection(xy[faces[stand]], facecolors="#cfe3f2", edgecolors="#7a8c99", linewidths=0.4))
    ax.add_collection(PolyCollection(xy[faces[~stand]], facecolors="#f6d5b0", edgecolors="#9a8470", linewidths=0.4))
    ax.plot(xy[fold, 0], xy[fold, 1], c="k", lw=2, ls=(0, (5, 3)))
    ax.text(L * 0.5, STAND / 2, "領座 3 cm（立在脖子旁）", ha="center", va="center", fontsize=14)
    ax.text(L * 0.5, STAND + FALL / 2, "領片 4 cm（翻下來蓋住縫線）", ha="center", va="center", fontsize=14)
    ax.text(L * 0.75, STAND + 0.15, "翻折線", fontsize=12, va="bottom")
    ax.annotate("", xy=(0, -2.0), xytext=(L, -2.0), arrowprops=dict(arrowstyle="<->", lw=1.5))
    ax.text(L / 2, -2.2, f"下緣縫在衣服領口：長度＝領口周長 {L:.1f} cm（z04 M）", ha="center", va="top", fontsize=13)
    for uu, lab in [(0, "前中心"), (1, "前中心")] + [(u_, "頸側點") for u_ in sizes["M"][1]] + [(sizes["M"][2], "後中心")]:
        ax.plot([uu * L] * 2, [-0.35, 0], c="#d7191c", lw=2)
        ax.text(uu * L, -0.45, lab, ha="center", va="top", fontsize=12, color="#d7191c")
    ax.annotate("領尖往後收 2 cm", xy=(TIP_BACK, STAND + FALL), xytext=(6.0, STAND + FALL + 1.2), fontsize=12,
                arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.set_xlim(-3, L + 3)
    ax.set_ylim(-3.6, STAND + FALL + 2.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("① 基準 POLO 領攤平（M 號）：長條布，領片兩端斜切", fontsize=15, loc="left")

    # (2) S／M／L：只有長度不同，寬度一樣
    ax2 = fig.add_axes([0.03, 0.06, 0.55, 0.40])
    for k, (size, (Ls, _, _)) in enumerate(sizes.items()):
        p, fc, _ = flat_xy(Ls)
        y0 = -k * (STAND + FALL + 3.2)
        ax2.add_collection(PolyCollection(p[fc] + [0, y0], facecolors="#e6e6e2", edgecolors="#8a8a85", linewidths=0.3))
        ax2.text(-2, y0 + (STAND + FALL) / 2, size, ha="right", va="center", fontsize=16, weight="bold")
        ax2.text(Ls + 1.5, y0 + (STAND + FALL) / 2, f"長 {Ls:.1f} cm", va="center", fontsize=13)
    ax2.set_xlim(-6, max(v[0] for v in sizes.values()) + 15)
    ax2.set_ylim(-2 * (STAND + FALL + 3.2) - 1, STAND + FALL + 1)
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.set_title("② 換尺寸：長度跟著領口周長變，寬度固定 7 cm", fontsize=15, loc="left")

    # (3) 剖面示意：後中心從側面看，領座往上、翻折、領片往下蓋
    ax3 = fig.add_axes([0.62, 0.06, 0.35, 0.40])
    ax3.fill_betweenx([0, 9], [-1, -1], [1.2, 1.2], color="#e8d3c2")  # 脖子
    ax3.text(0.1, 8.3, "脖子", ha="center", fontsize=12)
    ax3.plot([1.2, 1.2, 4.5], [1.2, -1.5, -3.2], c="#2f6fd6", lw=4)  # 衣身（後片上緣）
    ax3.text(4.6, -3.2, "衣身", fontsize=12, color="#2f6fd6", va="center")
    seam = np.array([1.2, 1.2])
    ax3.plot([seam[0], seam[0]], [seam[1], seam[1] + STAND], c="#5b8fc9", lw=4)  # 領座往上
    top = seam + [0, STAND]
    ax3.plot([top[0], top[0] + 0.9, top[0] + 1.6], [top[1], top[1] - 1.3, top[1] - FALL + 0.3], c="#e08a3c", lw=4)  # 領片往下翻
    ax3.scatter(*seam, s=80, c="#d7191c", zorder=5)
    ax3.text(seam[0] - 0.3, seam[1], "縫線", ha="right", va="center", fontsize=12, color="#d7191c")
    ax3.text(seam[0] - 0.3, top[1], "翻折線", ha="right", va="center", fontsize=12)
    ax3.text(top[0] + 1.9, top[1] - 2.2, "領片蓋過縫線 1 cm", fontsize=12, color="#c0651c")
    ax3.set_xlim(-3, 8)
    ax3.set_ylim(-4, 9.5)
    ax3.set_aspect("equal")
    ax3.axis("off")
    ax3.set_title("③ 後中心剖面示意（左＝脖子，右＝背後）", fontsize=15, loc="left")
    fig.savefig(OUT / "step2_reference_collar.png", dpi=100)
    print("圖：", OUT / "step2_reference_collar.png")
