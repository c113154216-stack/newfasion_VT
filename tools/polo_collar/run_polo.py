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

款式（2026-12-22）：--style=polo｜shirt｜henley｜turtle｜mock｜camp，沒給就照 STYLE_OF（哪件是哪種款式）。
  shirt（襯衫釦領）：前面也有領座（2.5 cm）、兩端疊過前中心、翻領貼著領座往下（25～30°，不往肩膀攤）、領座扣＋領尖扣、門襟到下襬。
  henley（亨利領）：沒有領座、沒有翻領，衣身就是圓領 T 恤（領口 u 0.1，約 48～51 cm）；領口 2 cm 羅紋＋半門襟都是貼片（rib_neck.py，代替第 3 步）。
  turtle／mock（高領／半高領，2026-12-28）：從領口往上長一圈筒子（turtle_sweep.py），前領口先剪成寬淺的圓弧。
  camp（古巴領）：前領口剪成 V、衣身翻出來當駁領＋一片領子（camp_sweep.py）。
執行（newfashion_VT 根目錄）：
  .venv\Scripts\python tools\polo_collar\run_polo.py --code=h04
  .venv\Scripts\python tools\polo_collar\run_polo.py --code=z04 --sizes=S,M,L --vto=../VTO_PROJ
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
# 襯衫：h05 12-09 使用者選的 ⑧ 再調（2026-12-22）：後面布寬 7.5 → 8.5（不然背面露出領座）、領尖轉 35 → 45°（兩領尖 5.1 → 7.0 cm）
PRESET_SHIRT = ["WRAP_DEPTH=6.0", "HS_FRONT=2.5", "HS_BACK=3.2", "WC=8.5", "WC_END=8.5", "GAMMA_BACK=25.0", "GAMMA_END=30.0",
                "TIP_TWIST=45.0", "TIP_ZONE=14.0", "SKIP_PLACKET=False", "PL_TO_HEM=True", "BUTTONS=(5.5,)", "BTN_SPACE=8.5",
                "JOIN_FRONT=True", "BTN_STAND=True", "BTN_TIP=True"]
# 高領（2026-12-28，turtle_sweep.py）：每件照商品照調，數字在 PRESET_CODE。立領只有一層，縱向多分幾列（NS_L）
PRESET_TURTLE = ["CHIN=0.35"]
PRESET_MOCK = ["NS_L=5"]
# 古巴領（2026-12-28，camp_sweep.py）：欄距、列數是為了留在引擎 4000 點以內
PRESET_CAMP = ["MAX_DU=1.7", "NF_L=5"]
SHAPE = {"turtle": "turtle_sweep", "mock": "turtle_sweep", "camp": "camp_sweep"}   # 哪些款式用別的形狀程式
# 前領口怎麼剪（step15 的參數；其他款式不剪）。高領：剪成寬而淺的圓弧（商品照的接縫），低一點才放得下筒子（人偶脖子短）
CUT_TURTLE = ["--cf-above-notch=-0.7", "--fit-cf", "--widen=1.35"]
CUT = {"turtle": CUT_TURTLE, "mock": CUT_TURTLE, "camp": ["--v=136.5"]}
CUT_CODE = {"i35": ["--widen=1.0"], "i33": ["--widen=1.25"]}      # 肩線附近會凸出來的剪窄一點
PRESET_HENLEY = ["SKIP_PLACKET=False", "RIB_W=2.0", "PW=2.8", "PL=15.0", "BUTTONS=(1.0,5.5,10.0)"]
STYLE_OF = {"z02": "shirt", "h05": "shirt", "i43": "shirt", "i44": "shirt", "i45": "shirt", "i37": "henley", "i38": "henley", "i39": "henley",
            "i32": "turtle", "i34": "turtle", "i36": "turtle", "h09": "turtle", "i33": "mock", "i35": "mock", "c01": "camp"}
# z02：照片是一般尖領（沒有領尖扣）。2026-12-23 使用者一步步調出來的版本：整體改短、只有前面 6.5 cm 變長（側面才不會碰到肩膀往外折）、
#   更貼脖子、領口張開角度照參考照片（約 70°）、前面再短 10%。翻領布長：後 4.1、前 6.66 cm
#   （WC＝翻領長＋領座高＋π·0.22，所以小數很長）。前一版（12-22）：WC_END=12 TIP_TWIST=50 TIP_ZONE=10，其他照 PRESET_SHIRT
PRESET_CODE = {"z02": ["BTN_TIP=False", "BUTTONS=(7.0,)", "BTN_SPACE=11.0", "HS_FRONT=2.1", "HS_BACK=2.7", "FALL_STRAIGHT=True",
                       "NECK_GAP=0.2", "OFF_B=0.25", "NECK_BLEND=0.6", "GAMMA_BACK=12.0", "GAMMA_END=12.0", "TIP_TWIST=33.0", "TIP_ZONE=7.0",
                       "WC=7.4912", "WC_END=9.4512", "FALL_ZONE=6.5", "FALL_POW=1.3"],
               "i39": ["PW=3.3", "PL=17.0", "BUTTONS=(1.0,4.6,8.0,11.4)"],
               # 翻折高領：外層蓋到接縫（前 5.2、後 7.6 cm），開口貼脖子，帶一點不規則
               "i36": ["H_FRONT=6.5", "H_BACK=7.5", "FALL=7.6", "FALL_F=5.2", "SLOUCH=0.35", "GAP_F=0.7", "GAP_S=0.45", "GAP_B=0.45", "OFF_B=0.45", "FLARE=0.35"],
               "i32": ["H_FRONT=6.5", "H_BACK=7.5", "FALL=7.6", "FALL_F=5.2", "SLOUCH=0.45", "GAP_F=0.9", "GAP_S=0.55", "GAP_B=0.5", "OFF_B=0.45", "FLARE=0.45"],
               # 立高領：一層；h09 頂端自然捲一小圈
               "i34": ["NS_L=5", "H_FRONT=7", "H_BACK=7.5", "GAP_F=0.8", "GAP_S=0.6", "GAP_B=0.6", "SLOUCH=0.15", "OFF_B=0.4"],
               "h09": ["H_FRONT=5.2", "H_BACK=5.5", "FALL=0.9", "ROLL_R=0.32", "FLARE=0", "SLOUCH=0.15", "OFF_B=0.4", "GAP_F=0.6", "GAP_S=0.45", "GAP_B=0.45"],
               "i33": ["H_FRONT=4", "H_BACK=4.3"], "i35": ["H_FRONT=3.8", "H_BACK=4"]}   # 照片：4 顆扣、門襟較長較寬
# 款式 → ChatGarment 衣身重縫的 (批次, 領口寬, 其他參數)
CG_SEW = {"polo": ("u-0.35_r", "-0.35", ["--tag=_r"]),
          "shirt": ("u-0.35_rs0.04", "-0.35", ["--tag=_rs0.04", "collar.fc_depth=0.04"]),
          "henley": ("u0.1_r", "0.1", ["--tag=_r"])}
# 個別件換重縫的參數：i45 領深 0.04 時肩膀的摺子會頂進翻領（衣身是 AI 給的，本來就穿進身體 1.8%），0.06 沒有
CG_SEW_CODE = {"i45": ("u-0.35_rs0.06", "-0.35", ["--tag=_rs0.06", "collar.fc_depth=0.06"])}
Z04_BASE = "_polo_base/u-0.35"
# 有尺寸表的襯衫：領口改窄重縫（標準身體）＋改到尺寸表 ±0：
#   set DROP_ARMHOLE_SCALE=1.2
#   spec_batch.py z02_襯衫 --drop b --grade --neck-u -0.3 --out _shirt_base/u-0.3
#   spec_fix.py --batch _shirt_base/u-0.3
SPEC_BASE = {"z02": "_shirt_base/u-0.3_fix"}
# 高領、古巴領的衣身：同樣做法（spec_batch.py <衣服> --sizes … --drop b --grade --neck-u -0.3 --out _collar_base/u-0.3，再 spec_fix.py）
SPEC_BASE.update({c: "_collar_base/u-0.3_fix" for c in ("i32", "i33", "i34", "i35", "i36", "h09", "c01")})
SIZES = {"z04": ["S", "M", "L"], "z02": ["S", "M", "L", "XL"], "i32": ["XL"], "i36": ["L"], "i35": ["L"]}   # 沒給 --sizes 時做哪些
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


def prepare(code, sz, src=None, style="polo"):
    """回傳 step15 的 --src。"""
    if src == "_polo_src" and code != "z04":
        return prepare_src_raw(code, sz)
    if src:
        if not (SP / src / code / sz / f"{code}_{sz}.obj").exists():
            raise SystemExit(f"沒有 {src}/{code}/{sz}/{code}_{sz}.obj（ChatGarment 的先跑 polo_neck_cg.py）")
        return src
    if code == "z04":
        return Z04_BASE
    if code in SPEC_BASE:
        return SPEC_BASE[code]
    batch, width, more = CG_SEW_CODE.get(code) or CG_SEW[style]
    CG_BASE = f"_polo_base_cg/{batch}"
    if not (SP / CG_BASE / code / sz / f"{code}_{sz}.obj").exists():
        if sz != "M":
            raise SystemExit("ChatGarment 的只有 M 號")
        print(f"  重縫：領口寬參數 {width}＋圓領", flush=True)
        print("   ", run([str(HERE / "polo_neck_cg.py"), f"--codes={code}", width, "--round"] + more).strip().splitlines()[-1])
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
    code, sizes, vto, extra, export, src0, style = "z04", None, None, [], True, None, None
    for a in sys.argv[1:]:
        if a.startswith("--code="):
            code = a.split("=", 1)[1]
        elif a.startswith("--sizes="):
            sizes = a.split("=", 1)[1].split(",")
        elif a.startswith("--vto="):
            vto = a.split("=", 1)[1]
        elif a.startswith("--src="):
            src0 = a.split("=", 1)[1]
        elif a.startswith("--style="):
            style = a.split("=", 1)[1]
        elif a == "--skip-export":
            export = False
        elif "=" in a and a.split("=", 1)[0].isupper():
            extra.append(a)
    sizes = sizes or SIZES.get(code, ["M"])
    style = style or STYLE_OF.get(code, "polo")
    preset = {"polo": PRESET + (PRESET_CG if code != "z04" else []), "shirt": PRESET_SHIRT, "henley": PRESET_HENLEY,
              "turtle": PRESET_TURTLE, "mock": PRESET_MOCK, "camp": PRESET_CAMP}[style]
    preset = preset + PRESET_CODE.get(code, [])
    report = []
    for sz in sizes:
        print(f"== {code} {sz}（{style}）", flush=True)
        src = prepare(code, sz, src0, style)
        run([str(HERE / "step15_cut_neckline.py"), f"--code={code}", f"--size={sz}", f"--src={src}",
             "--dst=_polo_nocut"] + (CUT[style] + CUT_CODE.get(code, []) if style in CUT else ["--no-cut"]))
        out = run([str(HERE / ("rib_neck.py" if style == "henley" else "alt_attach.py")), "--batch=_polo_nocut", f"--code={code}", f"--size={sz}",
                   "--tag=nocut"] + ([f"--shape={SHAPE[style]}"] if style in SHAPE else []) + preset + extra)
        keys = ("領口一圈", "翻領讓開衣服", "領子三角形最小角", "衣服三角形翻面", "合併後", "羅紋", "門襟到", "扣子")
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
