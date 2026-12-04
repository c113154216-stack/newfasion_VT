# -*- coding: utf-8 -*-
r"""POLO 第 23 步：現在這版（攤平的領子上緣是大圓弧、門襟那塊不縫）偏小，做幾個大小和參考照片並排比。
執行（newfashion_VT 根目錄）：
  .venv\Scripts\python tools\polo_collar\step23_size_candidates.py [參考照片]
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import neck  # noqa: E402
neck.BATCH = "_polo_cut"
import step9_sew_order as s9  # noqa: E402
import step7_buttons  # noqa: E402
import step8_details as s8  # noqa: E402
from step8_details import cam_at, make_drawer  # noqa: E402
from step12_collar_cross import AO, OUT, make, rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
GREEN, ORANGE = (0.10, 0.27, 0.22), (0.93, 0.50, 0.18)
CANDIDATES = [
    ("現在：寬 3.75、兩端 40%、領座 15/10%", dict(s9.ARCH_COLLAR)),
    ("A：寬 6.0、兩端 60%、領座 15/10%", dict(s9.ARCH_COLLAR, width_mid=6.0, end_ratio=0.60)),
    ("B：寬 7.0、兩端 80%、領座 30/25%", dict(s9.ARCH_COLLAR, width_mid=7.0, end_ratio=0.80,
                                          stand_ratio_back=0.30, stand_ratio_front=0.25, tilt_max=s9.TILT_MAX)),
    ("C：寬 7.5、兩端 100%、領座 40/33%", dict(s9.ARCH_COLLAR, width_mid=7.5, end_ratio=0.999,
                                           stand_ratio_back=0.40, stand_ratio_front=0.33, tilt_max=s9.TILT_MAX)),
]

if __name__ == "__main__":
    step7_buttons.FIX_COLLAR = True
    s8.THREAD, s8.BUTTON, s8.DARK = (0.08, 0.20, 0.16), (0.06, 0.10, 0.09), (0.02, 0.04, 0.03)
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    body = (BV * 100, np.asarray(BF, dtype=np.int64))
    photo = next((a for a in sys.argv[1:] if not a.startswith("--")), None)
    n = len(CANDIDATES)
    fig, axes = plt.subplots(2, n + 1, figsize=(4.6 * (n + 1), 9.4))
    if photo:
        axes[0, 0].imshow(Image.open(photo).convert("RGB"))
    axes[0, 0].set_title("參考照片（全扣）", fontsize=13)
    axes[1, 0].axis("off")
    for j, (name, cfg) in enumerate(CANDIDATES, start=1):
        print(f"\n=== {name}", flush=True)
        x, F, lab, grids, le, re_, det, S = make(cfg, 0, True, body)
        draw = make_drawer(x, F, lab, grids, det, body_color=GREEN, collar_color=ORANGE, rib_contrast=0.12, edge_gain=1.0)
        c0 = x[re_[0]] / 100 + np.array([0, -0.005, 0])
        axes[0, j].imshow(draw(cam_at(c0, 0, 4, 0.10, 1500), ao=AO))
        axes[0, j].set_title(name, fontsize=12)
        axes[1, j].imshow(draw(cam_at(x[grids["collar"][0]].mean(axis=0) / 100, -60, 10, 0.12, 1300), ao=AO))
        axes[1, j].set_title("斜後方", fontsize=12)
    for a in axes.ravel():
        a.axis("off")
    fig.suptitle("z04 POLO M：領子大小比較（攤平上緣大圓弧、門襟那塊不縫）", fontsize=16)
    fig.tight_layout()
    fig.savefig(OUT / "step23_size_candidates.png", dpi=80)
    print("圖：", OUT / "step23_size_candidates.png")
