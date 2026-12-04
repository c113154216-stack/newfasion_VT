# -*- coding: utf-8 -*-
"""POLO 第 10 步（B）：上層門襟加折邊，讓正面看得出「右片疊在左片上面」。

第 9 步上下兩層已經分開（隔一層布厚 T_OFF），但上層門襟的邊只是一條線，跟底下的布同色、沒有側面，
正面看起來還是一整片布。真的門襟是兩層布對折、縫好的一條布，邊緣有厚度。

做法（step9_sew_order.EDGE_ROLL）：上層門襟的外緣（CF＋W/2）和底端，每個邊上的點往外捲半圈，
落到底下左前片的布面上。半徑＝那點離左前片的高度 ÷ 2（門襟底端靠 CF 那頭高度漸漸變 0，折邊跟著變小）。
折邊是網格的一部分，跟著第 7 步一起放鬆。

這支程式把「沒有折邊」和「有折邊」並排比較：正面特寫、斜側面特寫、橫切面。

執行（newfashion_VT 根目錄）：
  .venv\\Scripts\\python tools\\polo_collar\\step10_placket_edge.py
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
import step9_sew_order as s9  # noqa: E402
from neck import ROOT  # noqa: E402
from step6_placket import W, section_y  # noqa: E402
from step7_buttons import kind_of, run  # noqa: E402
from step8_details import cam_at, details, make_drawer, three_views  # noqa: E402
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
import render_textured as rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
OUT = ROOT / "output" / "polo_collar"
AO = 0.8   # 環境光遮蔽強度（render_textured.Scene.image）：布疊在上面時，底下那層靠邊的地方會被擋住、變暗


def make(edge, body):
    s9.EDGE_ROLL = edge
    X, F, lab, grids, le, re_, _ = s9.build_sewn(body)
    x, info, _ = run(X, F, lab, grids, le, re_, 0, body)
    print(("有折邊" if edge else "沒折邊") + "，全扣：" + info.replace("扣子兩層最多差", "扣子兩層距離最多"))
    det, S = details(x, F, lab, grids, re_)
    return x, F, lab, grids, le, re_, det, S


if __name__ == "__main__":
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    body = (BV * 100, np.asarray(BF, dtype=np.int64))
    res = {e: make(e, body) for e in (False, True)}

    # 存檔＋三視圖（有折邊）
    x, F, lab, grids, le, re_, det, S = res[True]
    igl.write_triangle_mesh(str(OUT / "step10_z04_M_polo.obj"), x, F)
    (OUT / "step10_z04_M_polo_segmentation.txt").write_text("\n".join(lab), encoding="utf-8")
    for k in ("stitch", "button"):
        v, f = det[k]
        igl.write_triangle_mesh(str(OUT / f"step10_z04_M_{k}.obj"), v, f)
    three_views(x, F, lab, grids, re_, det, S, OUT / "step10_details.png",
                "z04 POLO M（全扣）：上層門襟加折邊後的整體樣子（含環境光遮蔽）", ao=AO)
    # 檢查：折邊有沒有穿進左前片、身體
    sd = igl.signed_distance(x[lab == "placket_edge"], *body)[0]
    print(f"折邊 {(lab == 'placket_edge').sum()} 個點，在身體裡 {(sd < 0).sum()} 點")

    fig = plt.figure(figsize=(18, 12))
    for row, edge in enumerate((False, True)):
        x, F, lab, grids, le, re_, det, S = res[edge]
        draw = make_drawer(x, F, lab, grids, det)
        mid = S.at([S.length * 0.62], [W / 2])[0][0] / 100
        tag = "有折邊" if edge else "沒折邊（第 9 步）"
        for col, (name, yaw, pitch, half, ppm) in enumerate((("正面特寫", 0, 8, 0.065, 3700), ("斜側面特寫", 50, 10, 0.05, 4800))):
            ax = fig.add_axes([0.0 + col * 0.33, 0.51 - row * 0.49, 0.32, 0.44])
            ax.imshow(draw(cam_at(mid, yaw, pitch, half, ppm), ao=AO))
            ax.set_title(f"{tag}：{name}", fontsize=15)
            ax.axis("off")
        # 橫切面：開口中段
        ax = fig.add_axes([0.70, 0.56 - row * 0.49, 0.28, 0.36])
        kind = kind_of(F, lab)
        cfx = x[le[0], 0]
        y0 = S.at([S.length * 0.55], [0.0])[0][0][1]
        is_r = np.isin(F, np.r_[np.flatnonzero(lab == "right_ftorso"), re_[:-1]]).any(axis=1) & (kind == "garment")
        groups = [("左前片", F[(kind == "garment") & ~is_r], (0.95, 0.80, 0.30)),
                  ("右前片", F[is_r], (0.20, 0.55, 0.55)),
                  ("右片門襟（上層）", F[kind == "placket_top"], (0.30, 0.45, 0.85)),
                  ("左片門襟（下層）", F[kind == "placket_under"], (0.90, 0.45, 0.30)),
                  ("折邊", F[kind == "placket_edge"], (0.1, 0.1, 0.1))]
        for name, tri, c in groups:
            for a_, b_ in section_y(x, tri, y0):
                if abs(a_[0] - cfx) < 5 and a_[2] > x[le[0], 2]:
                    ax.plot([a_[0], b_[0]], [a_[2], b_[2]], c=c, lw=2.5)
            ax.plot([], [], c=c, lw=3, label=name)
        ax.axvline(cfx, c="k", lw=0.8, ls=":")
        zc = max(np.max(l.get_ydata()) for l in ax.lines if len(l.get_ydata()))
        ax.set_aspect("equal")
        ax.set_xlim(cfx + 3.5, cfx - 3.5)
        ax.set_ylim(zc - 1.5, zc + 0.5)
        ax.set_title(f"{tag}：橫切面（開口中段，上＝前）", fontsize=13)
        ax.grid(alpha=.3)
        if edge:
            ax.legend(fontsize=10, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.75))
            ax.set_xlabel("← 穿的人的左邊　　　右邊 →（cm）")
    fig.suptitle("B：上層門襟的外緣和底端加折邊（兩層之間那層布厚，往下捲半圈）；兩排都有環境光遮蔽", fontsize=16, y=0.995)
    fig.savefig(OUT / "step10_placket_edge.png", dpi=100)
    print("圖：", OUT / "step10_placket_edge.png")
