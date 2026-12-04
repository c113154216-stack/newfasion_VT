# -*- coding: utf-8 -*-
r"""POLO 用的衣身：把版片領口寬改窄重縫 z04 M，讓 POLO 領口一圈接近目標（2026-12-02，目標 44 cm）。

尺寸表沒有領圍；z04 的領口寬來自 ChatGarment 看商品照的判斷（collar.width 0.218 → 版片領口寬 21.9 cm），
縫好領口一圈 53.8 cm，POLO 流程再把前領口裁低後 59.6 cm，看起來偏大（一般男 M 號 POLO 約 42～44 cm）。
裁只能把布拿掉、領口只會變大，所以要從版片改窄。
做法：和 spec_batch 一樣（落肩規則 b、領口寬／領深不跟著打版身體變），只把 collar.width 換成指定值。
  輸出到 output/spec_to_pattern/_polo_base/u<值>/，不動 _batch（量測用的那件）；build 的中間檔先備份、跑完還原。
執行（newfashion_VT 根目錄）：
  set DROP_ARMHOLE_SCALE=1.2
  .venv\Scripts\python flows\size_chart\experiments\polo_neck_width.py [collar.width 值…]
  加 --sizes=S,L 做其他尺碼（預設只做 M）；縫線表存在各尺碼資料夾的 _spec.json（M 的在批次最上層，照舊）
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.stdout.reconfigure(encoding="utf-8")
import spec_batch as sb  # noqa: E402
from export_for_physics import prepare_smplx_body  # noqa: E402

ROOT = sb.sp.ROOT
CG = ROOT / "output" / "chatgarment"
BACKUP_DIR = CG / "_backup_1202_before_polo_neck"
OUT = ROOT / "output" / "spec_to_pattern" / "_polo_base"
_template_for = sb.template_for


def main(values, sizes=("M",)):
    mids = {z: CG / f"specb_z04_{z}" for z in sizes}
    for z, mid in mids.items():   # build 會蓋掉 _batch 用的中間檔，先備份
        if not (BACKUP_DIR / mid.name).exists():
            shutil.copytree(mid, BACKUP_DIR / mid.name)
    body_obj, body_yaml, _ = prepare_smplx_body("neutral")
    try:
        for u in values:
            def template(gid, body, u=u):
                d = _template_for(gid, body)
                d["collar"]["width"]["v"] = u
                return d
            sb.template_for = template
            sb.OUT = OUT / f"u{u}"
            print(f"\n=== collar.width {u} → {sb.OUT}", flush=True)
            sb.run("z04_POLO", body_obj, body_yaml, drop="b", sizes=list(sizes))
            for z, mid in mids.items():
                spec = mid / f"specb_z04_{z}_specification.json"
                shutil.copy(spec, sb.OUT / "_spec.json" if z == "M" else sb.OUT / "z04" / z / "_spec.json")
    finally:
        sb.template_for = _template_for
        for mid in mids.values():
            shutil.rmtree(mid)
            shutil.copytree(BACKUP_DIR / mid.name, mid)
        print("中間檔已還原", flush=True)


if __name__ == "__main__":
    sz = next((a.split("=", 1)[1].split(",") for a in sys.argv[1:] if a.startswith("--sizes=")), ["M"])
    us = [float(a) for a in sys.argv[1:] if not a.startswith("--")]
    main(us or [0.0, -0.15], sz)
