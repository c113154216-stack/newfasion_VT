# -*- coding: utf-8 -*-
r"""縫合資料夾（output/chatgarment/specb_<代號>_<尺碼>）被別的試驗蓋掉、又要補貼圖時用（2026-12-23，z01 XL、z06 L）。
同一個版型重縫，點數、三角形都一樣，但 GarmentCode 每次的頂點編號順序會變（左右片先後不固定），UV 就對不上已經匯出的衣服。
做法：重縫的（--out _batch_v3re）和原本的（_batch_v3）形狀幾乎一樣 → 照 3D 位置一對一配對，把縫合資料夾的檔案改成原本的編號。
配不成一對一、或三角形不一樣就停。
執行：.venv\Scripts\python flows\size_chart\experiments\remap_boxmesh.py z01 XL _batch_v3 _batch_v3re
"""
import sys
from pathlib import Path

import igl
import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
sys.stdout.reconfigure(encoding="utf-8")


def main(g, s, old, new):
    sp, name = ROOT / "output" / "spec_to_pattern", f"specb_{g}_{s}"
    chat = ROOT / "output" / "chatgarment" / name
    xo, fo = igl.read_triangle_mesh(str(sp / old / g / s / f"{g}_{s}.obj"))
    xn, fn = igl.read_triangle_mesh(str(sp / new / g / s / f"{g}_{s}.obj"))
    so = (sp / old / g / s / "segmentation.txt").read_text().splitlines()
    sn = (chat / f"{name}_sim_segmentation.txt").read_text().splitlines()
    assert len(xo) == len(xn) and len(fo) == len(fn) and len(sn) == len(xn)
    plain = lambda q: "stitch" if q.startswith("stitch") else q  # noqa: E731  縫線的編號每次也不一樣，只比版片
    po, pn = np.array([plain(q) for q in so]), np.array([plain(q) for q in sn])
    to_old = -np.ones(len(xn), int)              # 新編號 → 原編號
    for p in np.unique(po):
        a, b = np.flatnonzero(pn == p), np.flatnonzero(po == p)
        assert len(a) == len(b), p
        d = np.linalg.norm(xn[a][:, None] - xo[b][None], axis=2)
        i, j = linear_sum_assignment(d ** 2)
        to_old[a[i]] = b[j]
    dist = np.linalg.norm(xn - xo[to_old], axis=1)
    key = lambda f: [tuple(t) for t in np.sort(f, 1).tolist()]  # noqa: E731
    ko, kn = key(fo), key(to_old[fn])
    print(f"{g} {s}：配對距離 中位 {np.median(dist):.3f}、最大 {dist.max():.2f} cm；三角形相同 {len(set(ko) & set(kn))}／{len(ko)}")
    if set(ko) != set(kn):
        raise SystemExit("三角形不一樣，沒有改檔案")
    # boxmesh：v 照原編號排；f 照原本的面順序、角順序，UV 跟著角走
    vl, vtl, fl, rest = [], [], [], []
    for ln in (chat / f"{name}_boxmesh.obj").read_text(encoding="utf-8").splitlines():
        (vl if ln.startswith("v ") else vtl if ln.startswith("vt ") else fl if ln.startswith("f ") else rest).append(ln)
    corner = [[tuple(int(q) - 1 for q in c.split("/")[:2]) for c in ln.split()[1:]] for ln in fl]
    assert np.array_equal(np.array([[c[0] for c in t] for t in corner]), fn), "boxmesh 和重縫的網格不是同一次"
    where = {k: i for i, k in enumerate(kn)}
    fnew = []
    for k, tri in zip(ko, fo.tolist()):
        uv = {int(to_old[v]): t for v, t in corner[where[k]]}
        fnew.append("f " + " ".join(f"{v + 1}/{uv[v] + 1}" for v in tri))
    back = np.argsort(to_old)                    # 原編號 → 新編號
    (chat / f"{name}_boxmesh.obj").write_text("\n".join([vl[i] for i in back] + vtl + fnew) + "\n", encoding="utf-8")
    (chat / f"{name}_sim_segmentation.txt").write_text("\n".join(sn[i] for i in back) + "\n")
    lab = chat / f"{name}_vertex_labels.yaml"
    d = yaml.safe_load(lab.read_text(encoding="utf-8"))
    lab.write_text(yaml.safe_dump({k: sorted(int(to_old[i]) for i in v) for k, v in d.items()}, allow_unicode=True), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
