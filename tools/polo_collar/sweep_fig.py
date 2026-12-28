# -*- coding: utf-8 -*-
"""turtle_sweep／camp_sweep 單獨跑時的檢查圖：正面、斜前、側面、背面＋半身。"""
import sys
from concurrent.futures import ThreadPoolExecutor  # noqa: F401
from pathlib import Path

import igl
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_base as b  # noqa: E402

plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]


def scene(cam, meshes, body=True):
    """meshes：[(頂點 cm, 三角形, 顏色)]"""
    sc = b.rt.Scene(cam)
    if body:
        sc.add_body()
    for v, f, col in meshes:
        if len(f):
            sc.add_mesh(v / 100, igl.bfs_orient(np.asarray(f, dtype=np.int64))[0], color=tuple(col))
    return sc.image(ao=0.7)


def draw(g, path=None, cloth=(0.62, 0.66, 0.70)):
    c = g["C"].mean(0) / 100 + [0, 0.02, 0]
    ms = [(g["gv"], g["gf"], cloth), (g["collar_V"], g["collar_F"], np.array(cloth) * 0.93), (*g["placket"], np.array(cloth) * 0.97), (*g["stitch"], b.THREAD), (*g["buttons"], b.BTN), (*g["holes"], b.DARK)]
    views = [("正面", 0, 3, c, 0.15), ("斜前方", 35, 8, c, 0.15), ("側面", -90, 3, c, 0.15), ("背面", 180, 8, c, 0.15), ("半身", 0, 3, c - [0, 0.26, 0], 0.42)]
    fig, ax = plt.subplots(1, 5, figsize=(25, 5.6))
    for a, (n, y, p, cc, h) in zip(ax, views):
        a.imshow(scene(b.cam_at(cc, y, p, h, 165 / h), ms))
        a.set_title(n)
        a.axis("off")
    fig.suptitle(f"{b.CODE} {b.SZ}{b.TAG}")
    fig.tight_layout()
    path = path or b.OUT / f"sweep_{b.NAME}{b.TAG}.png"
    fig.savefig(path, dpi=70)
    plt.close(fig)
    print("圖：", path)
