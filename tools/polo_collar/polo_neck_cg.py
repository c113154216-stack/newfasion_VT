# -*- coding: utf-8 -*-
r"""ChatGarment 的 POLO（h04、i40…）：版片領口改窄、重縫（2026-12-08，使用者：「A 先修領口」）。

為什麼：這幾件 ChatGarment 判的 collar.width ≈ 0.21，縫好拿掉舊領子後領口一圈 51～52 cm（z04 用 -0.35 是 39.5 cm），
  新領子接上去像個大圈套在脖子外面。裁只能把布拿掉、領口只會變大，所以跟 z04 一樣從版片改窄（flows/size_chart/experiments/polo_neck_width.py）。
做法：拿 export_neutral 當初用的款式（output/physics_export/neutral/<衣服>/design_used.yaml，已含衣長、袖長、領深校正），
  只把 collar.width 換掉，用同一套縫合（export_neutral.build）重縫。其他參數都不動。
輸出：output/spec_to_pattern/_polo_base_cg/u<值>/<代號>/M/<代號>_M.obj（＋segmentation.txt、_spec.json），
  格式跟 _polo_src 一樣，run_polo.py --src=_polo_base_cg/u<值> 直接接著跑。
執行（newfashion_VT 根目錄）：
  .venv\Scripts\python tools\polo_collar\polo_neck_cg.py --codes=h04,i40,i41,i42 -0.35 [--round] [--tag=名稱] [collar.fc_depth=0.177 …]
  --round：前領口換成 z04 的圓領形狀（CircleNeckHalf、不翻、角度 109、貝茲同 z04；舊領子不立起來）。
    ChatGarment 判的「彎曲 V 形、很淺」是配它自己那個立領，改窄以後前面變成 V 形凹口、衣服在喉嚨前皺起來，新領子是照圓領口做的
  區段.參數=值：其他款式參數直接改（例 collar.fc_depth=0.177）
"""
import copy
import shutil
import sys
from pathlib import Path

import igl
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "flows" / "body_fit"))
sys.path.insert(0, str(HERE))
import export_neutral as en  # noqa: E402  （匯入時切到 GarmentCodeRC 根目錄，這裡都用絕對路徑）
from export_for_physics import prepare_smplx_body  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
NEUTRAL = ROOT / "output" / "physics_export" / "neutral"
OUT = ROOT / "output" / "spec_to_pattern" / "_polo_base_cg"


def garment_name(code):
    c = [d.name for d in NEUTRAL.glob(f"{code}_*") if d.is_dir()]
    if len(c) != 1:
        raise SystemExit(f"找不到（或不只一個）output/physics_export/neutral/{code}_*：{c}")
    return c[0]


ROUND = {"f_collar": "CircleNeckHalf", "f_flip_curve": False, "fc_angle": 109, "f_bezier_x": 0.317, "f_bezier_y": 0.535}


def main(codes, values, rnd=False, sets=(), tag=""):
    en.dm.ensure_system_json()
    body_obj, body_yaml, _ = prepare_smplx_body("neutral")
    bv, bf = igl.read_triangle_mesh(str(body_obj))
    body_mesh = (bv * 100, bf)
    from neck import neck_loop   # neck 匯入時會讀設定，放在這裡
    for code in codes:
        g = garment_name(code)
        d0 = yaml.safe_load((NEUTRAL / g / "design_used.yaml").read_text(encoding="utf-8"))["design"]
        for u in values:
            d = copy.deepcopy(d0)
            old = d["collar"]["width"]["v"]
            d["collar"]["width"]["v"] = u
            if rnd:
                for k, v in ROUND.items():
                    d["collar"][k]["v"] = v
                d["collar"]["component"]["lapel_standing"]["v"] = False
            for k, v in sets:
                a, b = k.split(".")
                d[a][b]["v"] = v
            name = f"pb_{g}_u{u}{tag}"
            folder, *_ = en.build(d, name, body_yaml, body_mesh)
            dst = OUT / f"u{u}{tag}" / code / "M"
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy(folder / f"{name}_sewn.obj", dst / f"{code}_M.obj")
            shutil.copy(folder / f"{name}_sim_segmentation.txt", dst / "segmentation.txt")
            shutil.copy(folder / f"{name}_specification.json", dst / "_spec.json")
            (dst / "design.yaml").write_text(yaml.safe_dump({"design": d}, allow_unicode=True), encoding="utf-8")
            L = neck_loop(code, "M", f"_polo_base_cg/u{u}{tag}")[3]
            print(f"[{code}] collar.width {old:.3f} → {u}：領口一圈 {L:.1f} cm → {dst.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    cs = next((a.split("=", 1)[1].split(",") for a in sys.argv[1:] if a.startswith("--codes=")), ["h04"])
    us = [float(a) for a in sys.argv[1:] if not a.startswith("--") and "=" not in a]
    tg = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--tag=")), "")
    st = [(a.split("=", 1)[0], yaml.safe_load(a.split("=", 1)[1])) for a in sys.argv[1:] if "." in a.split("=", 1)[0] and "=" in a]
    main(cs, us or [-0.35], "--round" in sys.argv, st, tg)
