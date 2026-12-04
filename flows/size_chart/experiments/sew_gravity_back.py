# -*- coding: utf-8 -*-
"""實驗（2026-11-30）：縫合時加重力，看後片／後領口會不會落回背上。

問題：body_fit/sew.py 的 gravity 預設 0，spec_batch 縫衣服時也沒開，
      版片一開始擺在身體後面多遠、多高，縫完大致還在那裡 → z04 M 後領口離脖子 8 cm、比頸側點還高。
做法：和 spec_batch 完全一樣的流程（同樣的版片、落肩規則 b、再縫），只把縫合參數 SEW 加上 gravity。
      每個重力值輸出到 output/spec_to_pattern/_gravity_try/g<值>/，不動 _batch。
      build 會重寫 output/chatgarment/specb_z04_M/（中間檔），先備份、跑完還原，_batch 的重量才對得上。

執行（newfashion_VT 根目錄）：
  .venv\\Scripts\\python flows\\size_chart\\experiments\\sew_gravity_back.py [重力值…，預設 0.002 0.005 0.01]
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.stdout.reconfigure(encoding="utf-8")
import spec_batch as sb  # noqa: E402
import export_neutral  # noqa: E402  （spec_batch 已把 body_fit 加進 sys.path）
from export_for_physics import prepare_smplx_body  # noqa: E402

GID, SIZE = "z04_POLO", "M"
ROOT = sb.sp.ROOT
MID = ROOT / "output" / "chatgarment" / "specb_z04_M"
BACKUP = ROOT / "output" / "chatgarment" / "_backup_1130_before_gravity" / "specb_z04_M"


def main(values):
    if not BACKUP.exists():
        shutil.copytree(MID, BACKUP)
    body_obj, body_yaml, _ = prepare_smplx_body("neutral")
    try:
        for g in values:
            # SEW 是同一個 dict（spec_batch 從 export_neutral import 進來），第一次縫和再縫都會用到
            export_neutral.SEW["gravity"] = g
            sb.OUT = ROOT / "output" / "spec_to_pattern" / "_gravity_try" / f"g{g}"
            print(f"\n=== 重力 {g} → {sb.OUT}", flush=True)
            sb.run(GID, body_obj, body_yaml, drop="b", sizes=[SIZE])
    finally:
        export_neutral.SEW.pop("gravity", None)
        shutil.rmtree(MID)
        shutil.copytree(BACKUP, MID)
        print("中間檔已還原", flush=True)


if __name__ == "__main__":
    main([float(a) for a in sys.argv[1:]] or [0.002, 0.005, 0.01])
