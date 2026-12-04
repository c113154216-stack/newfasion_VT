# -*- coding: utf-8 -*-
"""POLO 第 11 步：領子改成真的 POLO 領的形狀（不要像高領往下折）。

第 2～10 步的領子：領座一圈都 3 cm、翻領 4 cm、攤平是長方形布條、翻領只往外張 20°、翻折處兩層隔 0.4 cm。
  放鬆時每條邊回到「直布條」的長度 → 翻領外緣被鎖成跟領口一樣長，只能貼著領座垂下，看起來像高領往下折。
真的 POLO 領（針織羅紋）：
  - 領座後面高、往前變矮（step9_sew_order.POLO_COLLAR：後 3 cm → 兩端 1.5 cm）
  - 羅紋可以撐開：翻領外緣落在比較大的一圈上，領片往外攤、蓋到肩膀（攤平改成扇形，外緣長 30%）
  - 翻領往外張開（50°），翻折處比較薄（兩層隔 0.25 cm）
這支程式把舊領子（OLD_COLLAR）和新領子（POLO_COLLAR）並排比較：正面、斜前方、側面、背面，含細節和環境光遮蔽。

執行（newfashion_VT 根目錄）：
  .venv\\Scripts\\python tools\\polo_collar\\step11_collar_shape.py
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
from step7_buttons import run  # noqa: E402
from step8_details import cam_at, details, make_drawer, three_views  # noqa: E402
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
import render_textured as rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
OUT = ROOT / "output" / "polo_collar"
AO = 0.8


def make(collar, body):
    s9.COLLAR = collar
    X, F, lab, grids, le, re_, _ = s9.build_sewn(body)
    x, info, _ = run(X, F, lab, grids, le, re_, 0, body)
    print("全扣：" + info.replace("扣子兩層最多差", "扣子兩層距離最多"))
    det, S = details(x, F, lab, grids, re_)
    return x, F, lab, grids, le, re_, det, S


def collar_report(x, grids):
    """領子外緣一圈多長、翻領外緣離身體多遠（平均）。"""
    gc = grids["collar"]
    outer = x[gc[-1]]
    fold = x[gc[int(np.flatnonzero(np.isclose(np.unique(grids["collar_flat"][:, 1]), s9.STAND))[0])]]
    return float(np.linalg.norm(np.diff(outer, axis=0), axis=1).sum()), float(np.linalg.norm(np.diff(fold, axis=0), axis=1).sum())


if __name__ == "__main__":
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    body = (BV * 100, np.asarray(BF, dtype=np.int64))
    cases = [("舊領子（第 2～10 步）", s9.OLD_COLLAR), ("POLO 領（領座前低後高、翻領扇形外攤）", s9.POLO_COLLAR)]
    res = []
    for name, c in cases:
        print(f"\n=== {name}")
        r = make(c, body)
        o, f_ = collar_report(r[0], r[3])
        print(f"翻折線一圈 {f_:.1f} cm、翻領外緣一圈 {o:.1f} cm（外緣比翻折線長 {(o / f_ - 1) * 100:.0f}%）")
        res.append(r)

    x, F, lab, grids, le, re_, det, S = res[1]
    igl.write_triangle_mesh(str(OUT / "step11_z04_M_polo.obj"), x, F)
    (OUT / "step11_z04_M_polo_segmentation.txt").write_text("\n".join(lab), encoding="utf-8")
    for k in ("stitch", "button"):
        v, f = det[k]
        igl.write_triangle_mesh(str(OUT / f"step11_z04_M_{k}.obj"), v, f)
    three_views(x, F, lab, grids, re_, det, S, OUT / "step11_details.png",
                "z04 POLO M（全扣）：POLO 領（領座前低後高、翻領扇形外攤）", ao=AO)

    views = [("正面", 0, 8), ("斜前方", 40, 12), ("側面", -90, 8), ("背面", 180, 12)]
    fig = plt.figure(figsize=(20, 10.5))
    for i, ((name, _), (x, F, lab, grids, le, re_, det, S)) in enumerate(zip(cases, res)):
        draw = make_drawer(x, F, lab, grids, det)
        c = x[grids["collar"][0]].mean(axis=0) / 100 + np.array([0, -0.02, 0])
        for j, (vn, yaw, pitch) in enumerate(views):
            ax = fig.add_axes([j * 0.25, 0.5 - i * 0.47, 0.245, 0.43])
            ax.imshow(draw(cam_at(c, yaw, pitch, 0.13, 1700), ao=AO))
            ax.set_title(f"{name}｜{vn}" if j == 0 else vn, fontsize=13)
            ax.axis("off")
    fig.suptitle("z04 POLO M：舊領子（上）和 POLO 領（下）", fontsize=17)
    fig.savefig(OUT / "step11_collar_shape.png", dpi=90)
    print("圖：", OUT / "step11_collar_shape.png")
