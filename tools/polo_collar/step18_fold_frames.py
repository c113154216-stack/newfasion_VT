# -*- coding: utf-8 -*-
r"""第 18 步除錯：真實順序（立成高領 → 分小步往下翻 → 鬆手）每個階段的領子，正面、側面。
執行（newfashion_VT 根目錄）：.venv\Scripts\python tools\polo_collar\step18_fold_frames.py"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import neck  # noqa: E402
neck.BATCH = "_polo_cut"
import step9_sew_order as s9  # noqa: E402
from step7_buttons import kind_of  # noqa: E402
from step8_details import cam_at  # noqa: E402
from step12_collar_cross import OUT, make, rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]

if __name__ == "__main__":
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    body = (BV * 100, np.asarray(BF, dtype=np.int64))
    x, F, lab, grids, le, re_, det, S = make(s9.PROCESS_COLLAR, 0, True, body)
    frames = s9.fold_down.frames
    kind = kind_of(F, lab)
    plain = F[~np.isin(kind, ["polo_stand", "polo_fall"])]
    cf = grids["collar_faces"]
    vv = grids["collar_flat"][:, 1]
    stand_f = np.all(vv[cf] <= s9.STAND + 1e-9, axis=1)
    c0 = x[re_[0]] / 100 + np.array([0, 0.01, 0])
    fig, axes = plt.subplots(2, len(frames), figsize=(3.6 * len(frames), 7.4))
    for j, (name, P) in enumerate(frames):
        for i, (yaw, pitch) in enumerate(((0, 6), (-90, 6))):
            sc = rt.Scene(cam_at(c0, yaw, pitch, 0.11, 1200))
            sc.add_body()
            sc.add_mesh(x / 100, plain, color=(0.10, 0.27, 0.22))
            sc.add_mesh(P / 100, cf[stand_f], color=(0.98, 0.75, 0.45))
            sc.add_mesh(P / 100, cf[~stand_f], color=(0.90, 0.42, 0.12))
            ax = axes[i, j]
            ax.imshow(sc.image())
            ax.axis("off")
            if i == 0:
                ax.set_title(name, fontsize=12)
    fig.suptitle("真實順序：立成高領 → 往下翻（淺橘＝領座、深橘＝翻領）；上排正面、下排側面", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT / "step18_fold_frames.png", dpi=80)
    print("圖：", OUT / "step18_fold_frames.png")
