# -*- coding: utf-8 -*-
r"""POLO 第 12 步：領座從剪開的地方（兩端）才開始長高，兩端各伸過前中心疊在一起，領尖自然交叉。

第 9 步試過兩端各伸過 CF 1 cm：下層那端的領座 3 cm 高，夾在喉嚨和上層領座之間沒空間，拉長 57～107%，沒採用。
第 11 步領座改成前低後高（兩端 1.5 cm），但兩端還是停在 CF，只是碰在一起。
這一步：兩端的領座只有 CROSS_COLLAR["stand_front"]（0.5 cm），往後 taper 公分內長到 3 cm。
  兩端幾乎沒有領座，翻領直接從門襟頂上翻下來，不會擠到喉嚨 → 兩端可以各伸過 CF（END_COLS 欄＝1 cm），
  右端（上層）蓋在左端（下層）外面。層次限制改成管上層那端的整段領子（LAYER_ALL）。
並排比較：第 11 步（兩端停在 CF）和這一步（交叉），正面特寫、斜前方、從上往下、把上層拿掉。

執行（newfashion_VT 根目錄）：
  .venv\Scripts\python tools\polo_collar\step12_collar_cross.py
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
from step7_buttons import kind_of, run  # noqa: E402
from step8_details import cam_at, details, make_drawer, three_views  # noqa: E402
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
import render_textured as rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
OUT = ROOT / "output" / "polo_collar"
AO = 0.8


def make(collar, end_cols, layer_all, body):
    s9.COLLAR, s9.END_COLS, s9.LAYER_ALL = collar, end_cols, layer_all
    X, F, lab, grids, le, re_, _ = s9.build_sewn(body)
    x, info, _ = run(X, F, lab, grids, le, re_, 0, body)
    print("全扣：" + info.replace("扣子兩層最多差", "扣子兩層距離最多"))
    cfx, cfz = x[le[0], 0], x[le[0], 2]
    n, worst = s9.layer_check(x, grids, cfx, cfz)
    print(f"層次檢查（左端在右端領座後面）：{n} 點，" + ("沒有重疊" if np.isnan(worst) else
          f"最靠外的也還在裡面 {-worst:.2f} cm" if worst < 0 else f"有點跑到外面 {worst:.2f} cm"))
    det, S = details(x, F, lab, grids, re_)
    return x, F, lab, grids, le, re_, det, S


def compare_figure(cases, res, out_png, title):
    """每個 case 一排：正面特寫、斜前方、從上往下、把上層拿掉。"""
    fig = plt.figure(figsize=(20, 10.5))
    for i, ((name, *_), (x, F, lab, grids, le, re_, det, S)) in enumerate(zip(cases, res)):
        cfx, cfz = x[le[0], 0], x[le[0], 2]
        c = x[le[0]] / 100 + np.array([0, -0.005, 0])
        kind = kind_of(F, lab)
        cen = x[F].mean(axis=1)
        near = (np.abs(cen[:, 0] - cfx) < 9) & (cen[:, 2] > cfz - 4)
        is_r = np.isin(F, np.r_[np.flatnonzero(lab == "right_ftorso"), re_[:-1]]).any(axis=1) & (kind == "garment")
        top_layer = near & (is_r | np.isin(kind, ["placket_top", "placket_edge"]))
        g = dict(grids)
        g["collar_hide"] = s9.collar_halves_near_cf(x, grids, cfx, cfz, r=9.0)[0]
        draws = [("正面特寫", make_drawer(x, F, lab, grids, det), 0, 8),
                 ("斜前方", make_drawer(x, F, lab, grids, det), 40, 12),
                 ("從上往下", make_drawer(x, F, lab, grids, det), 0, 50),
                 ("把上層拿掉（黃＝左片門襟）", make_drawer(x, F, lab, g, None, hide=top_layer,
                                                       tint={"placket_under": (0.95, 0.80, 0.30)}), 0, 8)]
        for j, (vn, draw, yaw, pitch) in enumerate(draws):
            ax = fig.add_axes([j * 0.25, 0.5 - i * 0.47, 0.245, 0.43])
            ax.imshow(draw(cam_at(c, yaw, pitch, 0.07, 3000), ao=AO))
            ax.set_title(f"{name}｜{vn}" if j == 0 else vn, fontsize=13)
            ax.axis("off")
    fig.suptitle(title, fontsize=17)
    fig.savefig(out_png, dpi=90)
    print("圖：", out_png)


if __name__ == "__main__":
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    body = (BV * 100, np.asarray(BF, dtype=np.int64))
    cases = [("第 11 步：兩端停在 CF", s9.POLO_COLLAR, 0, False),
             ("第 12 步：領座從兩端長高、兩端交叉", s9.CROSS_COLLAR, 1, True)]
    res = []
    for name, c, ec, la in cases:
        print(f"\n=== {name}")
        res.append(make(c, ec, la, body))

    x, F, lab, grids, le, re_, det, S = res[1]
    igl.write_triangle_mesh(str(OUT / "step12_z04_M_polo.obj"), x, F)
    (OUT / "step12_z04_M_polo_segmentation.txt").write_text("\n".join(lab), encoding="utf-8")
    for k in ("stitch", "button"):
        v, f = det[k]
        igl.write_triangle_mesh(str(OUT / f"step12_z04_M_{k}.obj"), v, f)
    three_views(x, F, lab, grids, re_, det, S, OUT / "step12_details.png",
                "z04 POLO M（全扣）：領座從兩端長高、領尖交叉", ao=AO)

    compare_figure(cases, res, OUT / "step12_collar_cross.png",
                   "z04 POLO M：領子兩端停在前中心（上）和 領座從兩端長高、兩端交叉（下）")
