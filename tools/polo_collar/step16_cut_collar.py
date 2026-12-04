# -*- coding: utf-8 -*-
r"""POLO 第 16 步：在第 15 步裁好前領口的衣身上，照真實順序做（剪開口 → 門襟 → 上領子 → 扣子、細節），和參考照片並排。

領子兩端放哪，兩種都做：
  A：兩端停在前中心（第 11 步，POLO_COLLAR、END_COLS＝0）——一上一下隔一層布厚
  B：兩端到門襟外緣（第 13 步，PLACKET_COLLAR、END_COLS＝2）——兩端疊滿門襟寬、端口平切
之前兩種都因為前領口頂在喉嚨，前面的領子要往外倒近 60°、被拉長；領口裁到鎖骨中間後重看。

執行（newfashion_VT 根目錄）：
  .venv\Scripts\python tools\polo_collar\step16_cut_collar.py [參考照片]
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
import neck  # noqa: E402
neck.BATCH = "_polo_cut"   # 讀第 15 步裁好前領口的衣身
import step9_sew_order as s9  # noqa: E402
import step8_details as s8  # noqa: E402
from step8_details import cam_at, make_drawer, three_views  # noqa: E402
from step12_collar_cross import AO, OUT, make, rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
GRAY = (0.70, 0.71, 0.72)

if __name__ == "__main__":
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    body = (BV * 100, np.asarray(BF, dtype=np.int64))
    cases = [("A", "兩端停在前中心", s9.POLO_COLLAR, 0, False), ("B", "兩端到門襟外緣", s9.PLACKET_COLLAR, 2, True)]
    imgs = []
    for key, name, c, ec, la in cases:
        print(f"\n=== {key}：{name}")
        x, F, lab, grids, le, re_, det, S = make(c, ec, la, body)
        igl.write_triangle_mesh(str(OUT / f"step16{key}_z04_M_polo.obj"), x, F)
        (OUT / f"step16{key}_z04_M_polo_segmentation.txt").write_text("\n".join(lab), encoding="utf-8")
        for k in ("stitch", "button"):
            v, f = det[k]
            igl.write_triangle_mesh(str(OUT / f"step16{key}_z04_M_{k}.obj"), v, f)
        three_views(x, F, lab, grids, re_, det, S, OUT / f"step16{key}_details.png",
                    f"z04 POLO M（全扣）：前領口裁到鎖骨中間＋領子{name}", ao=AO)
        old = s8.NAVY
        s8.NAVY = GRAY
        draw = make_drawer(x, F, lab, grids, det)
        c0 = x[re_[2]] / 100 + np.array([0, 0.01, 0])
        imgs.append((f"{key}：{name}", draw(cam_at(c0, 0, 4, 0.11, 2000), ao=AO)))
        s8.NAVY = old
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.6))
    if len(sys.argv) > 1:
        axes[0].imshow(Image.open(sys.argv[1]).convert("RGB"))
    axes[0].set_title("參考照片", fontsize=15)
    for ax, (t, im) in zip(axes[1:], imgs):
        ax.imshow(im)
        ax.set_title(t, fontsize=15)
    for a in axes:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "step16_vs_photo.png", dpi=90)
    print("圖：", OUT / "step16_vs_photo.png")
