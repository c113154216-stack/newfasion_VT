# -*- coding: utf-8 -*-
r"""POLO 第 25 步：照 Sketchfab 參考模型（Ikal.Ichwan「T-shirt Polo Lengan Pendek」，CC BY）的樣子試做。

只看參考、不下載它的檔案。參考的特徵（正面特寫看到的）：
  - 領子兩端停在門襟上方、幾乎碰在一起（不像第 24 步 --pic 停在門襟外緣、中間空 4 cm）
  - 領尖長、往下往外張，翻領寬、平貼在肩上
  - 門襟窄（約 2.5 cm）、3 顆扣子，第一顆在領尖下面
  - 白色衣身，領子、門襟是藍色
做法：沿用第 9／17 步的整套流程（衣身 _polo_cut、build_sewn、drape、全扣、細節），只換參數，不改原本檔案的預設值。
  --pic   ：第 24 步原樣（對照用）
  （預設）：IKAL 版——兩端到門襟中線（skip_placket＝False）、兩端寬 90%、門襟 2.5 cm、開口 13 cm、3 顆扣
執行（newfashion_VT 根目錄）：
  .venv\Scripts\python tools\polo_collar\step25_ikal_reference.py [--pic] [--size=M]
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
SZ = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--size=")), "M")
neck.SIZE = SZ
import step5_cut_front as s5  # noqa: E402
import step6_placket as s6  # noqa: E402
import step7_buttons as s7  # noqa: E402
import step8_details as s8  # noqa: E402
import step9_sew_order as s9  # noqa: E402
import step10_placket_edge as s10  # noqa: E402
from step8_details import cam_at, make_drawer  # noqa: E402
from step12_collar_cross import AO, OUT, make, rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
WHITE, BLUE = (0.90, 0.90, 0.88), (0.16, 0.30, 0.62)   # 參考的顏色（大約）

PIC = "--pic" in sys.argv
if PIC:
    COLLAR, TAG, TITLE = s9.PIC_COLLAR, "pic", "第 24 步原樣（--pic）：兩端停在門襟外緣、兩端寬 40%、門襟 4 cm、5 顆扣"
else:
    # 門襟、開口、扣子：照參考（每個模組都 import 了自己一份，全部改）
    W = 2.5
    for m in (s6, s7, s8, s9, s10):
        m.W = W
    s5.SLIT_LEN = 13.0
    for m in (s7, s8, s9):
        m.BUTTONS = (1.5, 5.5, 9.5)
    COLLAR = dict(s9.BIG_COLLAR, skip_placket=False, end_ratio=0.90, stand_bump=True, stand_mid=0.49 * 7.0, stand_min=0.1)
    TAG, TITLE = "ikal", "照參考試做：兩端到門襟中線、兩端寬 90%（領尖長）、門襟 2.5 cm、開口 13 cm、3 顆扣"
    # 第一版前面立起來像荷葉邊高領 → 兩端領座往外扳（end_lean，同第 20 步 MY_COLLAR）、翻領兩端翻得更開
    if "--v2" in sys.argv:
        COLLAR = dict(COLLAR, end_lean=25.0, lean_zone=4.0, spread_end=80.0)
        TAG, TITLE = "ikal_v2", TITLE + "＋兩端領座外扳 25°、翻領兩端翻開 80°"
    if "--v3" in sys.argv:
        COLLAR = dict(COLLAR, end_ratio=0.60, end_lean=25.0, lean_zone=4.0, spread_end=80.0)
        TAG, TITLE = "ikal_v3", TITLE.replace("90%", "60%") + "＋兩端領座外扳 25°、翻領兩端翻開 80°"

if __name__ == "__main__":
    s7.FIX_COLLAR = True
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    body = (BV * 100, np.asarray(BF, dtype=np.int64))
    x, F, lab, grids, le, re_, det, S = make(COLLAR, 0, True, body)
    igl.write_triangle_mesh(str(OUT / f"step25_z04_{SZ}_{TAG}.obj"), x, F)
    s8.THREAD, s8.BUTTON, s8.DARK = (0.12, 0.22, 0.45), (0.95, 0.95, 0.93), (0.05, 0.08, 0.15)
    tint = {k: BLUE for k in ("placket_top", "placket_under", "placket_edge")}
    draw = make_drawer(x, F, lab, grids, det, tint=tint, body_color=WHITE, collar_color=BLUE, rib_contrast=0.12, edge_gain=1.0)
    gc = grids["collar"]
    c0 = x[re_[0]] / 100 + np.array([0, -0.005, 0])
    views = [("正面特寫", 0, 4, c0, 0.10), ("斜前方", 35, 8, c0, 0.10), ("側面", -90, 5, None, 0.11),
             ("背面", 180, 10, None, 0.12), ("全身正面", 0, 4, c0 + np.array([0, -0.20, 0]), 0.32)]
    fig = plt.figure(figsize=(26, 6.2))
    for j, (vn, yaw, pitch, cc, half) in enumerate(views):
        ax = fig.add_axes([j * 0.2, 0.02, 0.195, 0.86])
        cc = x[gc[0]].mean(axis=0) / 100 if cc is None else cc
        ax.imshow(draw(cam_at(cc, yaw, pitch, half, 1800 if half < 0.2 else 700), ao=AO))
        ax.set_title(vn, fontsize=15)
        ax.axis("off")
    fig.suptitle(f"z04 POLO {SZ}｜{TITLE}", fontsize=16)
    png = OUT / f"step25_{TAG}_{SZ}.png"
    fig.savefig(png, dpi=80)
    print("圖：", png)
