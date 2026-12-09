# -*- coding: utf-8 -*-
r"""一件 POLO 從衣身到「接好新領子、可以給引擎」一次跑完（2026-12-08）。

流程（每一步都是原本那支程式，這裡只是照順序叫）：
  1. 準備衣身：z04 用 _polo_base/u-0.35（S／M／L 共用的領口寬）；
     ChatGarment 的（h04、i40…）用 polo_neck_cg.py 重縫：領口改窄（collar.width -0.35）＋前領口換成圓領（--round）
     → _polo_base_cg/u-0.35_r（原本 51 cm、V 形 → 約 43 cm 圓領；沒有就自動先縫）
  2. step15_cut_neckline.py --no-cut：拿掉 GarmentCode 的舊領子、找出領口（前領口不挖，留在縫好的高度）→ _polo_nocut
  3. alt_attach.py：幾何搭法做領子、接在衣身上（同一塊網格）＋門襟／扣子貼片
  4. export_polo_engine.py：公尺、SMPL-X 座標、固定點 → output/physics_export/polo_alt/；給了 --vto 就複製到 VTO_PROJ
     （z 開頭的才會加進 garments.json；別件那是趙丞章的清單，要先問過，這裡只複製網格）

參數＝12-08 跟使用者定下的版本（PRESET）：不挖領口、兩端翻領立 85°、領尖往側邊轉 25°、翻領讓開衣服 0.15 cm。
  ChatGarment 的另外加 END_HINT_DEG=20（領子兩端翻領往哪倒的提示：往前上 20°），翻領寬 7.5／兩端 5.5 cm、領尖轉 15°（比 z04 小，照商品照）。z04 不加：它兩端本來就被身體推成往前，
  加了領尖反而變圓（12-08 試過）；ChatGarment 的不加會一邊翻領往前平伸出去。

執行（newfashion_VT 根目錄）：
  .venv\Scripts\python tools\polo_collar\run_polo.py --code=h04
  .venv\Scripts\python tools\polo_collar\run_polo.py --code=z04 --sizes=S,M,L --vto=C:/Users/User/Desktop/VTO_PROJ
  其他：--src=<批次>（換衣身，例 _polo_src＝ChatGarment 原樣不改領口）、--skip-export（只做到第 3 步）、其他 NAME=值 直接傳給領子（例 TIP_TWIST=20.0）
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SP = ROOT / "output" / "spec_to_pattern"
CG = ROOT / "output" / "chatgarment"
PRESET = ["GAMMA_END=85.0", "WRAP_DEPTH=6.0", "TIP_TWIST=25.0"]
PRESET_CG = ["END_HINT_DEG=20.0", "WC=7.5", "WC_END=5.5", "TIP_TWIST=15.0"]   # 12-08 使用者：翻領小一點、領尖靠近一點（照原圖，兩領尖 13.0 → 8.7 cm）
Z04_BASE = "_polo_base/u-0.35"
CG_BASE = "_polo_base_cg/u-0.35_r"
sys.stdout.reconfigure(encoding="utf-8")


def run(args):
    print("  $", " ".join(args[1:]), flush=True)
    r = subprocess.run([sys.executable] + args, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"失敗：{args[0]}")
    return r.stdout


def chatgarment_dir(code):
    c = [d for d in CG.glob(f"nx_{code}_*") if d.is_dir() and not d.name.endswith("_base")]
    if len(c) != 1:
        raise SystemExit(f"找不到（或不只一個）output/chatgarment/nx_{code}_*：{[d.name for d in c]}")
    return c[0]


def prepare(code, sz, src=None):
    """回傳 step15 的 --src。"""
    if src == "_polo_src" and code != "z04":
        return prepare_src_raw(code, sz)
    if src:
        if not (SP / src / code / sz / f"{code}_{sz}.obj").exists():
            raise SystemExit(f"沒有 {src}/{code}/{sz}/{code}_{sz}.obj（ChatGarment 的先跑 polo_neck_cg.py）")
        return src
    if code == "z04":
        return Z04_BASE
    if not (SP / CG_BASE / code / sz / f"{code}_{sz}.obj").exists():
        if sz != "M":
            raise SystemExit("ChatGarment 的只有 M 號")
        print("  重縫：領口改窄＋圓領", flush=True)
        print("   ", run([str(HERE / "polo_neck_cg.py"), f"--codes={code}", "-0.35", "--round", "--tag=_r"]).strip().splitlines()[-1])
    return CG_BASE


def prepare_src_raw(code, sz):
    """ChatGarment 原樣（不改領口）放到 _polo_src，給 --src=_polo_src 用。"""
    dst = SP / "_polo_src" / code / sz
    if not (dst / f"{code}_{sz}.obj").exists():
        s = chatgarment_dir(code)
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy(s / f"{s.name}_sewn.obj", dst / f"{code}_{sz}.obj")
        shutil.copy(s / f"{s.name}_sim_segmentation.txt", dst / "segmentation.txt")
        shutil.copy(s / f"{s.name}_specification.json", dst / "_spec.json")
        print(f"  衣身：{s.name} → _polo_src/{code}/{sz}", flush=True)
    return "_polo_src"


def main():
    code, sizes, vto, extra, export, src0 = "z04", None, None, [], True, None
    for a in sys.argv[1:]:
        if a.startswith("--code="):
            code = a.split("=", 1)[1]
        elif a.startswith("--sizes="):
            sizes = a.split("=", 1)[1].split(",")
        elif a.startswith("--vto="):
            vto = a.split("=", 1)[1]
        elif a.startswith("--src="):
            src0 = a.split("=", 1)[1]
        elif a == "--skip-export":
            export = False
        elif "=" in a and a.split("=", 1)[0].isupper():
            extra.append(a)
    sizes = sizes or (["S", "M", "L"] if code == "z04" else ["M"])
    report = []
    for sz in sizes:
        print(f"== {code} {sz}", flush=True)
        src = prepare(code, sz, src0)
        run([str(HERE / "step15_cut_neckline.py"), f"--code={code}", f"--size={sz}", f"--src={src}",
             "--dst=_polo_nocut", "--no-cut"])
        out = run([str(HERE / "alt_attach.py"), "--batch=_polo_nocut", f"--code={code}", f"--size={sz}",
                   "--tag=nocut"] + PRESET + (PRESET_CG if code != "z04" else []) + extra)
        keys = ("領口一圈", "翻領讓開衣服", "領子三角形最小角", "衣服三角形翻面", "合併後")
        lines = [ln for ln in out.splitlines() if ln.startswith(keys)]
        for ln in lines:
            print("   ", ln)
        sunk = re.search(r"陷進衣服：(\d+)", out)
        report.append((sz, int(sunk.group(1)) if sunk else -1))
    if export:
        print("== 匯出給引擎", flush=True)
        args = [str(HERE / "export_polo_engine.py"), f"--code={code}", f"--sizes={','.join(sizes)}", "--tag=nocut"]
        print(run(args + ([vto] if vto else [])).strip())
    print("== 檢查：翻領三角形陷進衣服", ", ".join(f"{s} {n}" for s, n in report),
          "（要 0；不是 0 的話引擎裡會看到衣服從領子穿出來）")


if __name__ == "__main__":
    main()
