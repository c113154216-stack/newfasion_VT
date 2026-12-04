# -*- coding: utf-8 -*-
r"""現在這版 POLO 領（第 24 步 PIC_COLLAR）裝到 S／M／L 上，看流程換尺碼能不能用（2026-12-03）。
衣身：_polo_cut（領口改窄 u＝−0.35、第 15 步裁前領口 --cf-above-notch=2.5 --widen=1.9）。
每個尺碼一排：正面、斜前方、側面、背面。網格另存 output/polo_collar/sizes/step24_z04_<尺碼>_*.obj。
執行（newfashion_VT 根目錄）：
  .venv\Scripts\python tools\polo_collar\sizes_collar_figure.py [尺碼…]   （預設 S M L）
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
VIEWS = [("正面", 0, 4, 0.10), ("斜前方", 35, 8, 0.10), ("側面", -90, 5, 0.11), ("背面", 180, 10, 0.12)]

if __name__ == "__main__":
    sizes = sys.argv[1:] or ["S", "M", "L"]
    step7_buttons.FIX_COLLAR = True
    s8.THREAD, s8.BUTTON, s8.DARK = (0.08, 0.20, 0.16), (0.06, 0.10, 0.09), (0.02, 0.04, 0.03)
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    body = (BV * 100, np.asarray(BF, dtype=np.int64))
    fig, axes = plt.subplots(len(sizes), len(VIEWS), figsize=(4.6 * len(VIEWS), 4.9 * len(sizes)), squeeze=False)
    (OUT / "sizes").mkdir(exist_ok=True)
    for i, z in enumerate(sizes):
        neck.SIZE = z
        print(f"\n=== {z}（領口一圈 {neck.neck_loop()[3]:.1f} cm）", flush=True)
        x, F, lab, grids, le, re_, det, S = make(dict(s9.PIC_COLLAR), 0, True, body)
        # 網格存起來（公分、和 output/spec_to_pattern 同座標）：整件、每個頂點屬於哪部分、車縫線和扣子
        igl.write_triangle_mesh(str(OUT / "sizes" / f"step24_z04_{z}_polo.obj"), x, F)
        (OUT / "sizes" / f"step24_z04_{z}_polo_segmentation.txt").write_text("\n".join(lab), encoding="utf-8")
        for k in ("stitch", "button"):
            igl.write_triangle_mesh(str(OUT / "sizes" / f"step24_z04_{z}_{k}.obj"), *det[k])
        draw = make_drawer(x, F, lab, grids, det, body_color=GREEN, collar_color=ORANGE, rib_contrast=0.12, edge_gain=1.0)
        c0 = x[re_[0]] / 100 + np.array([0, -0.005, 0])
        cb = x[grids["collar"][0]].mean(axis=0) / 100
        for j, (vn, yaw, pitch, half) in enumerate(VIEWS):
            ax = axes[i, j]
            ax.imshow(draw(cam_at(c0 if yaw in (0, 35) else cb, yaw, pitch, half, 1500), ao=AO))
            ax.set_title(f"{z}｜{vn}", fontsize=14)
            ax.axis("off")
    fig.suptitle("現在的 POLO 領（第 24 步）直接裝到 S／M／L 上：參數全部沒改", fontsize=17)
    fig.tight_layout(rect=(0, 0, 1, 0.96))   # 留位置給大標題
    (OUT / "sizes").mkdir(exist_ok=True)
    png = OUT / "sizes" / f"step24_pic_{''.join(sizes)}.png"
    fig.savefig(png, dpi=75)
    print("圖：", png)
