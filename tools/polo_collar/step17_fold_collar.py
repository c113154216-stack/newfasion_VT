# -*- coding: utf-8 -*-
r"""POLO 第 17 步：照真實製程上領子，和參考照片（綠色 POLO、橘色領子、全扣）並排。

製程：前片（還沒有領子）先做門襟（左右各多長出 W/2、交疊面積一樣、右片在上）→ 把做好的領子縫上去 → 往下翻。
  - 衣身：第 15 步前領口裁到鎖骨中間的 z04 M（neck.BATCH＝"_polo_cut"）；落肩款的領口寬、領深已修（spec_batch）
  - 領子：長方形羅紋（兩端平切、停在前中心；step9_sew_order.FOLD_COLLAR）
      先立起來縫成高領，再把翻領往下翻 → 靠自己的重量落下來、貼在肩膀的衣服上（drape_collar）
      羅紋沿領子方向可以撐開（不擠出波浪），翻領不能穿過底下的衣服
執行（newfashion_VT 根目錄）：
  .venv\Scripts\python tools\polo_collar\step17_fold_collar.py [參考照片]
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
neck.BATCH = "_polo_cut"
SZ = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--size=")), "M")   # 例：--size=S（2026-12-03 試其他尺碼）
neck.SIZE = SZ
import step9_sew_order as s9  # noqa: E402
import step8_details as s8  # noqa: E402
from step8_details import cam_at, make_drawer  # noqa: E402
from step12_collar_cross import AO, OUT, make, rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
GREEN, ORANGE = (0.10, 0.27, 0.22), (0.93, 0.50, 0.18)   # 參考照片的顏色（大約）

if __name__ == "__main__":
    import step7_buttons
    step7_buttons.FIX_COLLAR = "--arch" in sys.argv or "--pic" in sys.argv   # 第 22 步起：全扣放鬆不動領子
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    body = (BV * 100, np.asarray(BF, dtype=np.int64))
    x, F, lab, grids, le, re_, det, S = make(s9.PROCESS_COLLAR if "--process" in sys.argv else s9.SKIP_COLLAR if "--skip" in sys.argv else s9.MY_COLLAR if "--mine" in sys.argv else s9.USER_COLLAR if "--user" in sys.argv else s9.DOME_COLLAR if "--dome" in sys.argv else s9.ARCH_COLLAR if "--arch" in sys.argv else s9.PIC_COLLAR if "--pic" in sys.argv else s9.FOLD_COLLAR, 0, True, body)   # 兩端整段（含翻領）分上下層
    igl.write_triangle_mesh(str(OUT / f"step17_z04_{SZ}_polo.obj"), x, F)
    (OUT / f"step17_z04_{SZ}_polo_segmentation.txt").write_text("\n".join(lab), encoding="utf-8")
    for k in ("stitch", "button"):
        v, f = det[k]
        igl.write_triangle_mesh(str(OUT / f"step17_z04_{SZ}_{k}.obj"), v, f)
    # 翻領貼在衣服上了嗎：翻領外緣離底下衣服多遠
    gc = grids["collar"]
    s8.THREAD, s8.BUTTON, s8.DARK = (0.08, 0.20, 0.16), (0.06, 0.10, 0.09), (0.02, 0.04, 0.03)
    draw = make_drawer(x, F, lab, grids, det, body_color=GREEN, collar_color=ORANGE, rib_contrast=0.12, edge_gain=1.0)
    c0 = x[re_[0]] / 100 + np.array([0, -0.005, 0])
    views = [("正面", 0, 4, 0.10), ("斜前方", 35, 8, 0.10), ("側面", -90, 5, 0.11), ("背面", 180, 10, 0.12)]
    fig = plt.figure(figsize=(25, 6.4))
    ax = fig.add_axes([0.0, 0.02, 0.19, 0.86])
    photo = next((a for a in sys.argv[1:] if not a.startswith("--")), None)
    if photo:
        ax.imshow(Image.open(photo).convert("RGB"))
    ax.set_title("參考照片（全扣）", fontsize=15)
    ax.axis("off")
    for j, (vn, yaw, pitch, half) in enumerate(views):
        ax = fig.add_axes([0.2 + j * 0.2, 0.02, 0.195, 0.86])
        cc = c0 if yaw in (0, 35) else x[gc[0]].mean(axis=0) / 100
        ax.imshow(draw(cam_at(cc, yaw, pitch, half, 1800), ao=AO))
        ax.set_title(vn, fontsize=15)
        ax.axis("off")
    title = ("z04 POLO M：先做門襟 → 縫上長方形羅紋領（立起來）→ 往下翻、靠重量貼在衣服上" if "--process" in sys.argv else
             "z04 POLO M：先做門襟 → 縫上已經摺好的領子（門襟那一塊空著不縫）→ 靠重量貼在衣服上" if "--skip" in sys.argv else
             "z04 POLO M（我照製程理解做的）：領子兩端停在各自門襟的中線、被門襟包住車硬，扣起來在第一顆扣子上方碰在一起" if "--mine" in sys.argv else
             "z04 POLO M：領子寬 3.75 cm（領座 10%、其餘往下垂），門襟那塊不縫領子" if "--user" in sys.argv else
             "z04 POLO M：領子寬 3.75 cm（後領領座 15%、前 10%），翻領隆起成大圓弧，門襟那塊不縫領子" if "--dome" in sys.argv else
             "z04 POLO M：攤平的領子上緣是大圓弧（後中心寬 3.75 cm、兩端 40%），領座後 15%、前 10%，門襟那塊不縫領子" if "--arch" in sys.argv else
             "z04 POLO M：照使用者畫的比例——領子後中心 7 cm、兩端 2.8 cm；領座小山丘（後中心 3.4 cm → 兩端 0）" if "--pic" in sys.argv else
             "z04 POLO M：先做門襟 → 縫上已經摺好的領子（兩端到前中心）→ 靠重量貼在衣服上")
    fig.suptitle(title.replace("z04 POLO M", f"z04 POLO {SZ}"), fontsize=16)
    png = OUT / ("step18_process_vs_photo.png" if "--process" in sys.argv else "step19_skip_vs_photo.png" if "--skip" in sys.argv else "step20_mine_vs_photo.png" if "--mine" in sys.argv else "step21_user_vs_photo.png" if "--user" in sys.argv else "step22_dome_vs_photo.png" if "--dome" in sys.argv else "step22_arch_vs_photo.png" if "--arch" in sys.argv else "step24_pic_vs_photo.png" if "--pic" in sys.argv else "step17_vs_photo.png")
    if SZ != "M":   # 其他尺碼放 sizes/，檔名加尺碼，不蓋掉 M 的圖
        (OUT / "sizes").mkdir(exist_ok=True)
        png = OUT / "sizes" / png.name.replace(".png", f"_{SZ}.png")
    fig.savefig(png, dpi=85)
    print("圖：", png)
