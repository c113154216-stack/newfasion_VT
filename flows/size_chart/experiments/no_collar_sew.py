# -*- coding: utf-8 -*-
r"""實驗（2026-12-02）：照 POLO 真實的做法，衣身先縫、不帶 GarmentCode 的領子，看前領口會不會回到正常位置。

POLO 的製作順序：先做門襟，領子最後才縫上去 → 上領子之前，衣身的領口是空的。
我們的 POLO 流程卻是拿「連同 GarmentCode 立領（SimpleLapel，高 8 cm）一起縫好」的衣身來改，縫完才拆掉立領。
懷疑：縫合時那圈立領套在脖子上、被身體往外往上推，把整圈領口撐高、定型 → 前中心比頸側點還高，拆掉後也垂不下來。
做法：和 spec_batch 一樣的流程（落肩規則 b、領口寬修正），只把 collar.component.style 改成 null（不縫領子配件）。
  輸出到 output/spec_to_pattern/_no_collar_try/，不動 _batch；build 的中間檔先備份、跑完還原。
量：領口那一圈（網格邊界）的前／後領深（頸側點＝肩線和領口邊界的交點）、前中心離身體、一圈長；胸寬、肩寬、衣長、袖長。

執行（newfashion_VT 根目錄）：
  set DROP_ARMHOLE_SCALE=1.2
  .venv\Scripts\python flows\size_chart\experiments\no_collar_sew.py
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
from export_for_physics import prepare_smplx_body  # noqa: E402

GID, SIZE, CODE = "z04_POLO", "M", "z04"
ROOT = sb.sp.ROOT
MID = ROOT / "output" / "chatgarment" / "specb_z04_M"
BACKUP = ROOT / "output" / "chatgarment" / "_backup_1202_before_no_collar" / "specb_z04_M"
OUT = ROOT / "output" / "spec_to_pattern" / "_no_collar_try"
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))


def neck_by_boundary(d, spec):
    """領口＝最高的那個網格邊界圈；頸側點＝邊界上、肩線（前後片在肩上的縫）的點。"""
    import render_textured as rt
    x, f = igl.read_triangle_mesh(str(d / f"{CODE}_{SIZE}.obj"))
    seg = (d / "segmentation.txt").read_text().splitlines()
    stitches = json.loads(Path(spec).read_text(encoding="utf-8"))["pattern"]["stitches"]
    sys.path.insert(0, str(ROOT / "tools" / "polo_collar"))
    from neck import stitch_pairs
    names = {f"stitch_{i}": {p_, q_} for i, p_, q_ in stitch_pairs(stitches)}
    loops = [np.array(lp) for lp in igl.all_boundary_loop(f)]
    neck = max(loops, key=lambda lp: x[lp, 1].max() if np.abs(x[lp, 0]).max() < 20 else -1e9)
    tags = [set(seg[v].split(",")) for v in neck]
    shoulder = [v for v, t in zip(neck, tags)
                if any(len(names.get(s, ())) == 2 and all("torso" in n for n in names[s])
                       and {n.split("_")[1] for n in names[s]} == {"ftorso", "btorso"} for s in t)]
    p = x[neck]
    zc = p[:, 2].mean()
    cf = neck[np.argmin(np.where(p[:, 2] > zc, np.abs(p[:, 0]), 1e9))]
    cb = neck[np.argmin(np.where(p[:, 2] < zc, np.abs(p[:, 0]), 1e9))]
    ys = float(np.mean(x[shoulder, 1])) if shoulder else float(p[:, 1].max())
    bv, _, bf, _, _ = rt.read_obj(rt.BODY)
    gap = float(np.atleast_1d(igl.signed_distance(x[[cf, cf]] / 100, bv, np.asarray(bf, dtype=np.int64))[0])[0]) * 100
    L = float(np.linalg.norm(np.diff(np.r_[p, p[:1]], axis=0), axis=1).sum())
    m = json.loads((d / "量測.json").read_text(encoding="utf-8"))["縫好量到"]
    return dict(front=ys - x[cf, 1], back=ys - x[cb, 1], gap=gap, neck=L, snp=len(shoulder), **m)


_template_for = sb.template_for


def template_no_collar(gid, body):
    design = _template_for(gid, body)
    design["collar"]["component"]["style"]["v"] = None   # 不縫領子配件：領子之後才縫上去
    return design


def report(spec_new):
    rows = [("縫的時候帶 GarmentCode 立領（_batch，拆掉立領前）", neck_by_boundary(ROOT / "output" / "spec_to_pattern" / "_batch" / CODE / SIZE,
                                                     MID / "specb_z04_M_specification.json")),
            ("不帶領子，只縫衣身", neck_by_boundary(OUT / CODE / SIZE, spec_new))]
    tab = ["| | 前領深 | 後領深 | 前中心離身體 | 領口一圈 | 胸寬 | 肩寬 | 衣長 | 袖長 |", "|---|---|---|---|---|---|---|---|---|"]
    for name, r in rows:
        tab.append(f"| {name} | {r['front']:+.1f} | {r['back']:+.1f} | {r['gap']:.1f} | {r['neck']:.1f} | "
                   f"{r['chest']:.1f} | {r['shoulder']:.1f} | {r['length']:.1f} | {r['sleeve']:.1f} |")
    tab.append("| 尺寸表／一般 POLO | 約 7–9 | 約 2 |  |  | 58 | 60 | 60 | 54 |")
    (OUT / "結果.md").write_text("\n".join(tab) + "\n", encoding="utf-8")
    print("\n".join(tab))


def main():
    if "--report" in sys.argv:   # 只重量（已經縫過）
        return report(OUT / "_spec.json")
    if not BACKUP.exists():
        shutil.copytree(MID, BACKUP)
    body_obj, body_yaml, _ = prepare_smplx_body("neutral")
    sb.template_for = template_no_collar
    sb.OUT = OUT
    try:
        sb.run(GID, body_obj, body_yaml, drop="b", sizes=[SIZE])
        spec_new = OUT / "_spec.json"
        shutil.copy(MID / "specb_z04_M_specification.json", spec_new)   # 量領口要用這次的縫線表
    finally:
        sb.template_for = _template_for
        shutil.rmtree(MID)
        shutil.copytree(BACKUP, MID)
        print("中間檔已還原", flush=True)
    report(spec_new)


if __name__ == "__main__":
    main()
