# -*- coding: utf-8 -*-
"""實驗（2026-12-01）：縫合加重力＋版片前領照 POLO 加深，看 z04 M 的領口能不能回到正常位置。

問題：z04 M 版片前領深 6.2 cm，縫好後前中心反而比頸側點高 1 cm、後中心高 2.5 cm（一般 POLO 前約 7–9、後約 2 cm 以下）。
      只把版片前領加深到 8.5 cm，3D 只往下 1.1 cm → 主要原因是縫合沒有重力，整件往上滑到領口卡在脖子上。
做法：和 spec_batch 一樣的流程（落肩規則 b、再縫），改兩件事：
  1. 版片領深：body_fit/neckline.py 的最淺領深改成前 FRONT_CM、後 BACK_CM（AI 判斷是淺領，所以就是這個值）。
  2. 縫合參數 SEW 加 gravity（第一次縫和再縫都用）。
  每個重力值輸出到 output/spec_to_pattern/_gravity_neck_try/g<值>/，不動 _batch。
  build 會重寫 output/chatgarment/specb_z04_M/（中間檔），先備份、跑完還原。
最後印出每個重力值的 3D 前／後領深、前中心離身體、領口一圈、胸寬、肩寬、衣長、袖長。

執行（newfashion_VT 根目錄，落肩袖籠要跟 _batch 一樣）：
  set DROP_ARMHOLE_SCALE=1.2
  .venv\\Scripts\\python flows\\size_chart\\experiments\\sew_gravity_neck.py [重力值…，預設 0 0.03 0.1 0.3]
"""
import json
import shutil
import sys
from pathlib import Path

import igl
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.stdout.reconfigure(encoding="utf-8")
import spec_batch as sb  # noqa: E402
import export_neutral  # noqa: E402  （spec_batch 已把 body_fit 加進 sys.path）
import neckline  # noqa: E402
from export_for_physics import prepare_smplx_body  # noqa: E402

GID, SIZE = "z04_POLO", "M"
FRONT_CM, BACK_CM = 8.5, 2.0
ROOT = sb.sp.ROOT
MID = ROOT / "output" / "chatgarment" / "specb_z04_M"
BACKUP = ROOT / "output" / "chatgarment" / "_backup_1201_before_gravity_neck" / "specb_z04_M"
OUT = ROOT / "output" / "spec_to_pattern" / "_gravity_neck_try"
sys.path.insert(0, str(ROOT / "tools" / "polo_collar"))
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))


def neck_report(batch):
    """3D 領口：前／後領深（頸側點平均高度 − 前／後中心高度）、前中心離身體、領口一圈。"""
    from neck import neck_loop
    import render_textured as rt
    bv, _, bf, _, _ = rt.read_obj(rt.BODY)
    x, loop, s, L, cb = neck_loop("z04", SIZE, batch)
    m = json.loads((ROOT / "output" / "spec_to_pattern" / batch / "z04" / SIZE / "量測.json").read_text(encoding="utf-8"))
    snp = [m["量測點"]["肩頸點"][k] for k in ("left", "right")]
    y = float(np.mean(x[snp, 1]))
    sd = float(np.atleast_1d(igl.signed_distance(x[[loop[0], loop[0]]] / 100, bv, np.asarray(bf, dtype=np.int64))[0])[0]) * 100
    return dict(front=y - x[loop[0], 1], back=y - x[loop[cb], 1], gap=sd, neck=L, **m["縫好量到"])


def main(values):
    if not BACKUP.exists():
        shutil.copytree(MID, BACKUP)
    body_obj, body_yaml, _ = prepare_smplx_body("neutral")
    nw = float(sb.BodyParameters(str(body_yaml))["neck_w"])
    neckline.FRONT_MIN_RATIO, neckline.BACK_MIN_RATIO = FRONT_CM / nw, BACK_CM / nw
    rows = []
    try:
        for g in values:
            export_neutral.SEW["gravity"] = g
            sb.OUT = OUT / f"g{g}"
            print(f"\n=== 重力 {g} → {sb.OUT}", flush=True)
            sb.run(GID, body_obj, body_yaml, drop="b", sizes=[SIZE])
            rows.append((g, neck_report(str(sb.OUT))))
    finally:
        export_neutral.SEW.pop("gravity", None)
        shutil.rmtree(MID)
        shutil.copytree(BACKUP, MID)
        print("中間檔已還原", flush=True)
    base = neck_report("_batch")
    tab = ["| 重力 | 前領深 | 後領深 | 前中心離身體 | 領口一圈 | 胸寬 | 肩寬 | 衣長 | 袖長 |", "|---|---|---|---|---|---|---|---|---|"]
    for name, r in [("現在（_batch，版片前 6.2）", base)] + [(f"{g}（版片前 {FRONT_CM}、後 {BACK_CM}）", r) for g, r in rows]:
        tab.append(f"| {name} | {r['front']:+.1f} | {r['back']:+.1f} | {r['gap']:.1f} | {r['neck']:.1f} | "
                   f"{r['chest']:.1f} | {r['shoulder']:.1f} | {r['length']:.1f} | {r['sleeve']:.1f} |")
    tab.append("| 尺寸表 |  |  |  |  | 58 | 60 | 60 | 54 |")
    text = "\n".join(tab)
    (OUT / "結果.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main([float(a) for a in sys.argv[1:]] or [0.0, 0.03, 0.1, 0.3])
