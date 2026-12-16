# -*- coding: utf-8 -*-
r"""z03 放碼重縫（2026-12-15）：z03 的尺寸表沒有肩寬，照片是落肩（肩縫線在手臂彎的地方）。
只照尺寸表打版會被當成一般肩，肩膀太窄、看起來像帳篷。這裡把尺寸表複製到暫存資料夾，補一欄「肩幅＝身幅」
（M 試過 62／68／74，68 最像照片），落肩版型＋架子身體＋放碼縫到 _batch_grade/z03/。repo 的資料檔不改。

跑法（在 newfashion_VT 根目錄）：
    set DROP_ARMHOLE_SCALE=1.2
    .venv\Scripts\python flows\size_chart\experiments\z03_drop_grade.py [輸出資料夾名，預設 _batch_grade]
"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.stdout.reconfigure(encoding="utf-8")
import spec_batch  # noqa: E402  （會切換工作目錄，下面的路徑都用絕對路徑）

BETAS = str(HERE.parent / "betas_very_thin.npy")
GID = "z03_針織衫"

src = spec_batch.DATA / GID
tmp = Path(tempfile.mkdtemp())
d = tmp / GID
d.mkdir()
info = json.loads((src / "尺寸.json").read_text(encoding="utf-8"))
ci = info["cols"].index("身幅")
info["cols"].append("肩幅")
for k in info["sizes"]:
    info["sizes"][k].append(float(info["sizes"][k][ci]))  # 估計：肩幅＝身幅
(d / "尺寸.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
spec_batch.DATA = tmp
OUT = sys.argv[1] if len(sys.argv) > 1 else "_batch_grade"  # 2026-12-16 加袖口／下襬羅紋那批用 _batch_rib
spec_batch.main(GID, "--drop", "b", "--out", OUT, "--grade", "--betas", BETAS, "--scaffold")
