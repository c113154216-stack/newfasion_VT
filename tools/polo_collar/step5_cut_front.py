# -*- coding: utf-8 -*-
"""POLO 門襟 第 5 步：把前片正中間剪開（門襟開口）。

前中心本來就有一條縫線（GarmentCode 的右前片＋左前片，z04 是 stitch_26），縫線上的點左右兩片共用。
「剪開」＝把這條縫線上面 SLIT_LEN 那段的點拆成兩份：左前片繼續用原本的點，右前片改用複製出來的新點。
兩邊的點一開始在同一個位置，但已經不相連，之後拉開就會分開。最下面那一點不拆（開口的底，兩片在這裡還連著）。

尺寸照 z04 商品照估：門襟長約 17 cm（照片平放、誤差約 ±1 cm）。
網格的點間距約 2 cm，開口底會對齊到最近的點，實際長度會印出來。

執行（newfashion_VT 根目錄）：
  .venv\\Scripts\\python tools\\polo_collar\\step5_cut_front.py
"""
import json
import sys
from pathlib import Path

import igl
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from neck import ROOT, load_garment, neck_loop, old_collar_faces, stitch_pairs  # noqa: E402
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
import render_textured as rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
OUT = ROOT / "output" / "polo_collar"
SLIT_LEN = 17.0  # 門襟開口長（cm，沿布面從領口往下量）


def cut_front(code=None, size=None):
    """回傳 (頂點, 三角形, 標籤, 左邊緣點, 右邊緣點, 實際開口長)。舊領子已拿掉。
    左／右邊緣點：開口兩側由上往下的頂點編號（右邊是複製出來的新點），最後一點兩邊共用（開口底）。"""
    x, f, seg, stitches = load_garment(code, size)
    f = f[~old_collar_faces(f, seg, stitches)]  # 拿掉舊領子

    # 1. 前中心縫線上的點，由上往下排
    cf_id = next(f"stitch_{i}" for i, p, q in stitch_pairs(stitches) if {p, q} == {"left_ftorso", "right_ftorso"})
    used = set(np.unique(f).tolist())   # 第 15 步裁過領口的衣身：被剪掉的縫線點還留著（沒有三角形），不算
    seam = np.array([v for v, t in enumerate(seg) if cf_id in t.split(",") and v in used])
    seam = seam[np.argsort(-x[seam, 1])]
    _, loop, _, _, _ = neck_loop(code, size)
    assert seam[0] == loop[0], "縫線最上面那點應該就是領口前中心"
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x[seam], axis=0), axis=1))]
    bottom = int(np.argmin(np.abs(arc - SLIT_LEN)))  # 開口底：最接近 SLIT_LEN 的那點
    cut = seam[:bottom]                              # 要拆的點（不含開口底）

    # 2. 碰到這些點的三角形，哪些屬於右前片：看三角形中心在縫線的哪一邊（右前片在 x 比較小的那邊）
    xs = np.interp  # 縫線在某高度的 x
    sx, sy = x[seam[:bottom + 1], 0][::-1], x[seam[:bottom + 1], 1][::-1]
    touch = np.flatnonzero(np.isin(f, cut).any(axis=1))
    cen = x[f[touch]].mean(axis=1)
    right = touch[cen[:, 0] < xs(cen[:, 1], sy, sx)]

    # 3. 複製：右邊的三角形改用新點
    new_id = {v: len(x) + k for k, v in enumerate(cut)}
    x = np.vstack([x, x[cut]])
    seg = seg + [seg[v] for v in cut]
    for fi in right:
        f[fi] = [new_id.get(v, v) for v in f[fi]]
    left_edge = np.r_[cut, seam[bottom]]
    right_edge = np.r_[[new_id[v] for v in cut], seam[bottom]]
    return x, f, seg, left_edge, right_edge, float(arc[bottom])


def boundary_edges(f):
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    return u[c == 1]


if __name__ == "__main__":
    x, f, seg, le, re_, length = cut_front()
    print(f"前中心縫線拆開 {len(le) - 1} 個點，開口長 {length:.1f} cm（目標 {SLIT_LEN:.0f}）")
    on_slit = set(le) | set(re_)
    be = boundary_edges(f)
    slit_edges = [e for e in be if e[0] in on_slit and e[1] in on_slit]
    print(f"開口兩邊變成「開口邊」的邊：{len(slit_edges)} 條（左右各 {len(le) - 1} 條才對）")
    np.savez(OUT / "step5_cut_front.npz", x=x, f=f, left=le, right=re_)

    # 檢查：真的分開了嗎？把兩邊在開口附近各往外推一點（只是測試，不是結果）
    test = x.copy()
    top_y, bot_y = x[le[0], 1], x[le[-1], 1]
    w = np.clip((x[:, 1] - bot_y) / (top_y - bot_y), 0, 1)       # 開口底 0 → 領口 1
    near = np.exp(-((x[:, 0] - x[le[0], 0]) / 5.0) ** 2) * (x[:, 2] > 0)
    side = np.zeros(len(x))
    side[np.unique(f[np.isin(f, re_[:-1]).any(axis=1)])] = -1   # 右邊（含新點）往 −x
    side[np.unique(f[np.isin(f, le[:-1]).any(axis=1)])] = 1
    vs = np.flatnonzero(side != 0)
    # 讓整片左／右前片都跟著動：用離開口的距離決定，但只動有碰到開口那一圈的鄰近區域
    lab = np.array(seg)
    side_all = np.where(np.char.find(lab, "left_ftorso") >= 0, 1, np.where(np.char.find(lab, "right_ftorso") >= 0, -1, 0)).astype(float)
    side_all[re_[:-1]] = -1
    side_all[le[:-1]] = 1
    test[:, 0] += 2.5 * side_all * w * near

    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2))
    for ax, (P, title) in zip(axes, ((x, "剪開後（兩邊還在同一個位置）"), (test, "測試：兩邊各往外推 2.5 cm"))):
        cam = rt.Camera(yaw=0, pitch=8)
        q = cam.R @ (x[le[len(le) // 2]] / 100)
        cam = rt.Camera(yaw=0, pitch=8, window=(q[0] - 0.16, q[0] + 0.16, q[1] - 0.17, q[1] + 0.13), px_per_m=1500)
        sc = rt.Scene(cam)
        sc.add_body()
        sc.add_mesh(P / 100, f, color=(0.55, 0.57, 0.62))
        ax.imshow(sc.image())
        lift = cam.view * 0.003
        for e, c, lab_ in ((le, "#d7191c", "左前片的邊"), (re_, "#2f6fd6", "右前片的邊（新點）")):
            q2 = cam.project(P[e] / 100 + lift)
            ax.plot(q2[:, 0], q2[:, 1], c=c, lw=3, label=lab_)
        ax.set_title(title, fontsize=14)
        ax.axis("off")
    axes[1].legend(fontsize=12, loc="lower right")
    fig.suptitle(f"z04 POLO M：前中心剪開 {length:.1f} cm（舊領子已拿掉；看得到底下的身體＝真的開了）", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT / "step5_cut_front.png", dpi=100)
    print("圖：", OUT / "step5_cut_front.png")
