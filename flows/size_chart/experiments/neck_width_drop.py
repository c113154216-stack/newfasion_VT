# -*- coding: utf-8 -*-
r"""實驗（2026-12-01）：落肩款的領口被撐寬，修回原本身體上的寬度，看 z04 M 的領口位置。

問題：GarmentCode 的領口寬 ＝ 頸寬 ＋ collar.width ×（袖子平衡寬 − 2 − 頸寬），袖子平衡寬跟著打版用身體的肩寬走。
      落肩款把打版用身體的肩寬改大（z04 M 34.5 → 59），同一個 collar.width（0.22）算出來的領口寬就從 21.9 變 26.8 cm。
      領口太寬 → 頸側點往外落到肩膀斜坡比較低的地方 → 前中心看起來比頸側點還高、頂在喉嚨上。
做法：fit2 算完打版用身體後，把 collar.width 換成「在這個身體上，領口寬＝原本身體上的領口寬（公分）」的值。
  兩組都輸出到 output/spec_to_pattern/_neck_width_try/<組>/，不動 _batch；build 的中間檔先備份、跑完還原。
    a：只修領口寬
    b：修領口寬＋版片前領深 8.5、後領深 2（POLO）

執行（newfashion_VT 根目錄，落肩袖籠要跟 _batch 一樣）：
  set DROP_ARMHOLE_SCALE=1.2
  .venv\Scripts\python flows\size_chart\experiments\neck_width_drop.py
"""
import copy
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import spec_batch as sb  # noqa: E402
import neckline  # noqa: E402
from export_for_physics import prepare_smplx_body  # noqa: E402
from sew_gravity_neck import neck_report  # noqa: E402

GID, SIZE = "z04_POLO", "M"
ROOT = sb.sp.ROOT
MID = ROOT / "output" / "chatgarment" / "specb_z04_M"
BACKUP = ROOT / "output" / "chatgarment" / "_backup_1201_before_neck_width" / "specb_z04_M"
OUT = ROOT / "output" / "spec_to_pattern" / "_neck_width_try"


def neck_width_cm(body, u):
    """GarmentCode bodice.add_collars 的領口寬（u ≥ 0 的情況）。"""
    lo, hi = body["neck_w"], body["_base_sleeve_balance"] - 2
    return lo + u * (hi - lo) if u >= 0 else lo * (1 + u)


def keep_neck_width(design, body_extra):
    """把 collar.width 換成：在打版用身體（BASE_BODY＋body_extra）上的領口寬 ＝ 在 BASE_BODY 上的領口寬。"""
    u = float(design["collar"]["width"]["v"])
    want = neck_width_cm(sb.sp.BASE_BODY, u)
    body = copy.deepcopy(sb.sp.BASE_BODY)
    for k, v in body_extra.items():
        body[k] = v
    lo, hi = body["neck_w"], body["_base_sleeve_balance"] - 2
    design["collar"]["width"]["v"] = (want - lo) / (hi - lo) if want >= lo else want / lo - 1
    return u, design["collar"]["width"]["v"], want, neck_width_cm(body, u)


_fit2 = sb.fit2


def fit2_keep_neck(target, template, drop_class=False):
    design, m, params, body_extra = _fit2(target, template, drop_class)
    if body_extra:
        u0, u1, want, was = keep_neck_width(design, body_extra)
        print(f"  領口寬：collar.width {u0:.3f} → {u1:.3f}（{was:.1f} → {want:.1f} cm，和原本身體一樣）", file=sys.__stdout__, flush=True)
    return design, m, params, body_extra


def main():
    if not BACKUP.exists():
        shutil.copytree(MID, BACKUP)
    body_obj, body_yaml, _ = prepare_smplx_body("neutral")
    nw = float(sb.BodyParameters(str(body_yaml))["neck_w"])
    f0, b0 = neckline.FRONT_MIN_RATIO, neckline.BACK_MIN_RATIO
    sb.fit2 = fit2_keep_neck
    groups = [("a", "只修領口寬", None), ("b", "修領口寬＋前領 8.5、後領 2", (8.5, 2.0))]
    rows = []
    try:
        for key, name, depth in groups:
            neckline.FRONT_MIN_RATIO, neckline.BACK_MIN_RATIO = (depth[0] / nw, depth[1] / nw) if depth else (f0, b0)
            sb.OUT = OUT / key
            print(f"\n=== {key}：{name} → {sb.OUT}", flush=True)
            sb.run(GID, body_obj, body_yaml, drop="b", sizes=[SIZE])
            rows.append((name, neck_report(str(sb.OUT))))
    finally:
        sb.fit2 = _fit2
        neckline.FRONT_MIN_RATIO, neckline.BACK_MIN_RATIO = f0, b0
        shutil.rmtree(MID)
        shutil.copytree(BACKUP, MID)
        print("中間檔已還原", flush=True)
    tab = ["| | 前領深 | 後領深 | 前中心離身體 | 領口一圈 | 胸寬 | 肩寬 | 衣長 | 袖長 |", "|---|---|---|---|---|---|---|---|---|"]
    for name, r in [("現在（_batch）", neck_report("_batch"))] + rows:
        tab.append(f"| {name} | {r['front']:+.1f} | {r['back']:+.1f} | {r['gap']:.1f} | {r['neck']:.1f} | "
                   f"{r['chest']:.1f} | {r['shoulder']:.1f} | {r['length']:.1f} | {r['sleeve']:.1f} |")
    tab.append("| 尺寸表 | POLO 約 7–9 | 約 2 |  |  | 58 | 60 | 60 | 54 |")
    (OUT / "結果.md").write_text("\n".join(tab) + "\n", encoding="utf-8")
    print("\n".join(tab))


if __name__ == "__main__":
    main()
