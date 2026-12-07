# -*- coding: utf-8 -*-
r"""修已經裁好的衣身（_polo_cut）：被壓成一條線的三角形（neck.fix_flat_triangles，翻最長那條邊）。

為什麼另外修、不重跑第 15 步：_polo_cut z04 M 是 12-02 較早版本的第 15 步做的，
  用現在的程式重跑，領口 32 → 28 點、一圈 45.3 → 42.5 cm，整件衣身都會換掉。這裡只改那兩個三角形的連法，其他不動。
頂點不動、編號不變、領口順序不變（segmentation.txt、neck_loop.json 不用改）。修之前的 obj 留一份 *_before_flatfix（只在本機 output/）。
執行（newfashion_VT 根目錄）：.venv\Scripts\python tools\polo_collar\fix_flat_triangles.py [--size=M] [--batch=_polo_cut]
"""
import shutil
import sys
from pathlib import Path

import igl
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neck import ROOT, fix_flat_triangles  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
CODE, SIZE, BATCH = "z04", "M", "_polo_cut"
for _a in sys.argv[1:]:
    if _a.startswith("--size="):
        SIZE = _a.split("=", 1)[1]
    elif _a.startswith("--batch="):
        BATCH = _a.split("=", 1)[1]

obj = ROOT / "output" / "spec_to_pattern" / BATCH / CODE / SIZE / f"{CODE}_{SIZE}.obj"
x, f = igl.read_triangle_mesh(str(obj))
f2, n = fix_flat_triangles(x, f)
print(f"{BATCH}/{CODE}/{SIZE}：壓成一條線的三角形 {n} 個")
if n:
    bak = obj.with_name(obj.stem + "_before_flatfix.obj")
    if not bak.exists():
        shutil.copy(obj, bak)
    igl.write_triangle_mesh(str(obj), x, f2)
    print("已修好並存檔（修之前的留在", bak.name, "）")
