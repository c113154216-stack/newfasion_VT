# -*- coding: utf-8 -*-
r"""POLO 第 13 步：照工廠做法，領子兩端＝兩條門襟往上的延續。

胸口打叉方框是門襟的底，從那裡往上兩塊布一前一後（右片在前、左片在後），扣子在這兩層上。
兩條門襟沿車縫線平行往上、越過領口繼續長高成一圈高領，最後把上半段往下翻成 POLO 領。
所以：
  - 領子兩端各到門襟外緣：右端（外層）到 CF＋W/2、左端（裡層）到 CF−W/2，兩端疊滿門襟寬 W（END_COLS＝2）
  - 端口是直的、跟車縫線對齊（tip_back＝0，不斜切）；領尖角度由翻領外緣撐開（flare）自然形成
  - 層次限制管整段領子（左端整段在右端後面）
和第 12 步（兩端各伸過 CF 1 cm、領尖斜切 3.5 cm）並排比較。

執行（newfashion_VT 根目錄）：
  .venv\Scripts\python tools\polo_collar\step13_collar_from_placket.py
"""
import sys
from pathlib import Path

import igl
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import step9_sew_order as s9  # noqa: E402
from step8_details import three_views  # noqa: E402
from step12_collar_cross import AO, OUT, compare_figure, make, rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

if __name__ == "__main__":
    BV, _, BF, _, _ = rt.read_obj(rt.BODY)
    body = (BV * 100, np.asarray(BF, dtype=np.int64))
    cases = [("第 12 步：伸過 CF 1 cm、領尖斜切", s9.CROSS_COLLAR, 1, True),
             ("第 13 步：領子兩端＝門襟往上延續", s9.PLACKET_COLLAR, 2, True)]
    res = []
    for name, c, ec, la in cases:
        print(f"\n=== {name}")
        res.append(make(c, ec, la, body))
    x, F, lab, grids, le, re_, det, S = res[1]
    igl.write_triangle_mesh(str(OUT / "step13_z04_M_polo.obj"), x, F)
    (OUT / "step13_z04_M_polo_segmentation.txt").write_text("\n".join(lab), encoding="utf-8")
    for k in ("stitch", "button"):
        v, f = det[k]
        igl.write_triangle_mesh(str(OUT / f"step13_z04_M_{k}.obj"), v, f)
    three_views(x, F, lab, grids, re_, det, S, OUT / "step13_details.png",
                "z04 POLO M（全扣）：領子兩端＝門襟往上延續、往下翻成 POLO 領", ao=AO)
    compare_figure(cases, res, OUT / "step13_collar_from_placket.png",
                   "z04 POLO M：第 12 步（上）和 領子兩端＝門襟往上延續（下）")
