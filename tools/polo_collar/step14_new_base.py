# -*- coding: utf-8 -*-
r"""POLO 第 14 步：用修好領口寬的 z04 M（spec_batch.keep_neck_width，2026-12-01 重跑）重做第 13 步的 POLO 領，和參考照片並排。

領子做法同第 13 步（PLACKET_COLLAR：兩端＝門襟往上延續、端口平切、層次管整段）。
執行（newfashion_VT 根目錄）：
  .venv\Scripts\python tools\polo_collar\step14_new_base.py [參考照片]
"""
import sys
from pathlib import Path

import igl
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import step9_sew_order as s9  # noqa: E402
from step8_details import cam_at, make_drawer, three_views  # noqa: E402
from step12_collar_cross import AO, OUT, make, rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
GRAY = (0.70, 0.71, 0.72)   # 參考照片是灰色 POLO

if __name__ == "__main__":
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    body = (BV * 100, np.asarray(BF, dtype=np.int64))
    x, F, lab, grids, le, re_, det, S = make(s9.PLACKET_COLLAR, 2, True, body)
    igl.write_triangle_mesh(str(OUT / "step14_z04_M_polo.obj"), x, F)
    (OUT / "step14_z04_M_polo_segmentation.txt").write_text("\n".join(lab), encoding="utf-8")
    for k in ("stitch", "button"):
        v, f = det[k]
        igl.write_triangle_mesh(str(OUT / f"step14_z04_M_{k}.obj"), v, f)
    three_views(x, F, lab, grids, re_, det, S, OUT / "step14_details.png",
                "z04 POLO M（全扣）：領口寬修好後重做（領口一圈 49.5 cm，原本 59.8）", ao=AO)
    # 和參考照片並排：照片的取景大約是下巴到胸口
    import step8_details as s8
    old = s8.NAVY
    s8.NAVY = GRAY
    draw = make_drawer(x, F, lab, grids, det)
    c = x[re_[2]] / 100 + np.array([0, 0.01, 0])
    img = draw(cam_at(c, 0, 4, 0.11, 2000), ao=AO)
    s8.NAVY = old
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6))
    if len(sys.argv) > 1:
        axes[0].imshow(Image.open(sys.argv[1]).convert("RGB"))
    axes[0].set_title("參考照片", fontsize=15)
    axes[1].imshow(img)
    axes[1].set_title("我們的 z04 M（換成灰色）", fontsize=15)
    for a in axes:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "step14_vs_photo.png", dpi=90)
    print("圖：", OUT / "step14_vs_photo.png")
