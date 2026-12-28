# -*- coding: utf-8 -*-
r"""把 alt_attach.py 接好領子的 POLO（S／M／L）匯出給 engine，並列進試穿頁清單（格式同 flows/size_chart/spec_batch_export.py）。

- 只放衣身＋領子（alt_attach 的 garment、collar 群組，同一塊網格）。門襟、車縫線、扣子、扣眼是貼在表面的另外零件，
  沒有跟布連在一起，放進物理會自己掉下去，這裡不放。
- 公分 → 公尺、往下移回 SMPL-X 原始座標（和 engine 的身體同座標）；三角形方向統一、朝身體外面
- 固定點：neck_shoulder_band（同 export_neutral 規則）
- 代號＝z04<號>polo（例 z04Mpolo），資料夾 z04<號>polo_charcoal_knit_polo；舊的 z04S／M／L（GarmentCode 立領）不動，可以並排比較
執行（newfashion_VT 根目錄，先跑過 alt_attach.py --size=<號>）：
  .venv\Scripts\python tools\polo_collar\export_polo_engine.py [VTO_PROJ 根目錄] [--sizes=S,M,L] [--tag=nocut] [--code=h04]
2026-12-08：--code＝別件 POLO（代號 <code><號>nc，資料夾名稱照 output/chatgarment/nx_<code>_<顏色>_polo）；
  只有 z 開頭的會加進 garments.json（那是趙丞章的清單，別件要先問過），其他只複製網格
輸出：output/physics_export/polo_alt/<資料夾>/；給了 VTO_PROJ 就複製到 garment/meshes/neutral/，並加進 Complete_System/garments.json
"""
import json
import shutil
import sys
from pathlib import Path

import igl
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CWD = Path.cwd()   # 下面匯入時會切換工作目錄，相對路徑要照執行時的位置算
sys.path.insert(0, str(ROOT / "flows" / "body_fit"))
import smplx_body  # noqa: E402
from export_for_physics import prepare_smplx_body  # noqa: E402
from export_neutral import CONTACT_M, band_pins  # noqa: E402  （匯入時會切到 GarmentCodeRC 根目錄，這裡都用絕對路徑）
from sew import orient_faces  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SRC = ROOT / "output" / "polo_collar"
OUT = ROOT / "output" / "physics_export" / "polo_alt"
STAND_PINS = {"i32", "i33", "i34", "i35", "i36", "h09", "c01"}   # 高領、古巴領（2026-12-28）：內層整圈固定
CUT = ROOT / "output" / "spec_to_pattern" / "_polo_cut" / "z04"


def read_groups(path, keep=("garment", "collar")):
    """alt_attach 的 obj：回傳 (頂點, keep 群組的三角形)。"""
    V, F, cur = [], [], None
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("v "):
            V.append([float(t) for t in ln.split()[1:4]])
        elif ln.startswith("o "):
            cur = ln.split()[1]
        elif ln.startswith("f ") and cur in keep:
            F.append([int(t.split("/")[0]) - 1 for t in ln.split()[1:4]])
    return np.array(V), np.array(F, dtype=np.int64)


def write_obj(path, v, f):
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines("v %.6f %.6f %.6f\n" % tuple(p) for p in v)
        fh.writelines("f %d %d %d\n" % tuple(t + 1) for t in f)


def list_in_tryon(gpath, code0, entries, label, tag):
    """加進試穿清單最後面，別筆的內容、順序都不動。2026-12-17 起清單是一款一筆、尺碼放在 wear：
    尺寸表、版型、顏色照同一款的 <代號>Mgr 那筆抄，只換代號、名稱、網格、說明。已經有這款就不改（可能是趙丞章調過的）。"""
    text = gpath.read_text(encoding="utf-8")
    garments = json.loads(text)
    mid = next((e for e in entries if e["size"] == "M"), entries[0])
    if any(g["code"] == mid["code"] for g in garments):
        print(f"試穿清單已經有 {mid['code']}，沒有改", flush=True)
        return
    base = next((g for g in garments if g["code"] == f"{code0}Mgr"), None)
    if base is None:
        print(f"試穿清單沒有 {code0}Mgr 可以抄尺寸表，沒有加", flush=True)
        return
    e = dict(base)
    e.update(code=mid["code"], name=label + ("不挖" if code0 == "z04" and tag == "nocut" else ""), mesh=mid["mesh"],
             wear={x["size"]: x["code"] for x in entries},
             note=f"新領子接在衣身上（衣身＋領子 {mid['n']} 頂點；門襟、扣子貼片沒放進物理）")
    garments.append(e)
    gpath.write_text(json.dumps(garments, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"試穿清單加入 {e['code']}（{'／'.join(e['wear'])}），共 {len(garments)} 筆", flush=True)


def main(vto=None, sizes=("S", "M", "L"), tag="", code0="z04"):
    """tag＝"nocut"：不挖前領口的版本（2026-12-08；alt_attach_<號>_nocut.obj、衣身 _polo_nocut），代號 z04<號>nc"""
    cut = CUT.parent.parent / ("_polo_nocut" if tag == "nocut" else "_polo_cut") / code0
    if code0 == "z04":
        look, label = "charcoal_knit_polo", "POLO 新領子"
    elif code0 == "z02":
        look, label = "blue_cropped_shirt", "襯衫（新領子）"
    elif code0 == "c01":
        look, label = "blue_camp_collar_shirt", "古巴領襯衫"
    else:   # 例 nx_h04_navy_polo → navy_polo
        cg = [d for d in (ROOT / "output" / "chatgarment").glob(f"nx_{code0}_*") if not d.name.endswith("_base")]
        look, label = (cg[0].name.split("_", 2)[2] if cg else "polo"), f"{code0} POLO 新領子"
    _, _, lift = prepare_smplx_body("neutral")
    bv, bf, weights = smplx_body.make_body("neutral")
    bn = igl.per_face_normals(bv, bf, np.array([0, 0, 1.0]))
    entries = []
    for sz in sizes:
        name = sz if code0 == "z04" else f"{code0}_{sz}"
        V, F = read_groups(SRC / f"alt_attach_{name}{'_' + tag if tag else ''}.obj")
        _, FG = read_groups(SRC / f"alt_attach_{name}{'_' + tag if tag else ''}.obj", keep=("garment",))
        used = np.unique(F)
        remap = -np.ones(len(V), dtype=np.int64)
        remap[used] = np.arange(len(used))
        x, f = V[used], remap[F]
        f, _ = orient_faces(f)
        xm = x / 100.0 - [0.0, lift, 0.0]
        # 面朝身體外面（engine 的碰撞靠面的方向）：多數面朝內就全部翻過來
        cen = xm[f].mean(1)
        n = np.cross(xm[f[:, 1]] - xm[f[:, 0]], xm[f[:, 2]] - xm[f[:, 0]])
        _, fi, cp = igl.point_mesh_squared_distance(cen, bv, bf)
        out = ((cen - cp) * n).sum(1) > 0
        if out.mean() < 0.5:
            f = f[:, ::-1]
            out = ~out
        code = f"{code0}{sz}nc" if tag == "nocut" else f"{code0}{sz}polo"
        folder = f"{code}_{look}"
        dst = OUT / folder
        dst.mkdir(parents=True, exist_ok=True)
        write_obj(dst / f"{folder}.obj", xm, f)
        band = band_pins(xm, bv, bf, weights)
        # 2026-12-08：兩個領子端點中間（前中心 ±PW/2）那段領口邊沒有領子，真的 POLO 這裡是門襟頂端、縫在領座上不會垂；
        #   引擎裡沒有門襟（只是貼片），那個點離身體超過 1 cm 沒被固定的話（h04、i40、i42），衣服前片的重量會把它往下拉
        #   0.8～0.9 cm，拉出 V 形缺口 → 加進固定點
        bl = np.unique(np.concatenate([np.array(l) for l in igl.all_boundary_loop(f)]))
        on_garment = np.zeros(len(xm), bool)
        on_garment[remap[np.unique(FG)]] = True   # 只看衣身的點（縫線點也算）；領子翻領的點不固定
        near_neck = xm[:, 1] > xm[on_garment, 1].max() - 0.15
        front = bl[(np.abs(xm[bl, 0]) < 0.02) & (xm[bl, 2] > 0) & on_garment[bl] & near_neck[bl]]
        if not len(front):
            # 2026-12-22：領座兩端在前中心接起來的款式（襯衫領），前中心領口不是開口了（沒加 near_neck 會抓到下襬、
            #   把下襬吊起來）→ 用領子縫線（衣身、領子共用的點）在前中心那幾點
            _, FC = read_groups(SRC / f"alt_attach_{name}{'_' + tag if tag else ''}.obj", keep=("collar",))
            sm = remap[np.intersect1d(np.unique(FG), np.unique(FC))]
            front = sm[(np.abs(xm[sm, 0]) < 0.02) & (xm[sm, 2] > 0)]
        if len(F) == len(FG):
            # 亨利領（沒有領子）：真的羅紋有彈性、會把整圈領口撐住；只固定離身體 1 cm 內的點，中間的會被衣服重量拉成一個一個缺角
            #   → 整圈領口都固定
            ring = max((np.array(l) for l in igl.all_boundary_loop(f)), key=lambda l: xm[l, 1].mean())
            extra = sorted(set(ring.tolist()) - set(band))
            band = sorted(set(band) | set(ring.tolist()))
        elif len(front):
            top = front[xm[front, 1] > xm[front, 1].max() - 0.02]
            extra = sorted(set(top.tolist()) - set(band))
            band = sorted(set(band) | set(top.tolist()))
        else:
            extra = []
        stand = SRC / f"alt_attach_{name}{'_' + tag if tag else ''}_stand.json"
        if code0 in STAND_PINS:
            # 高領的筒子（內層）是羅紋、自己站得住，古巴領的 V 邊和後面領座有襯：引擎的布沒有這種硬度，不固定會整圈塌下來
            more = {int(remap[v]) for v in json.loads(stand.read_text(encoding="utf-8")) if remap[v] >= 0}
            extra = sorted(more - set(band))
            band = sorted(set(band) | more)
        inside = igl.fast_winding_number_for_meshes(bv, bf, xm) > 0.5
        (dst / f"{folder}_pins.json").write_text(json.dumps({
            "units": "m", "up_axis": "+y", "front_axis": "+z",
            "coordinates": "SMPL-X 原始座標（neutral、θ=0、β 全 0，和 engine 的身體相同，不用再平移對齊）",
            "pose": "T-pose（SMPL-X θ=0）",
            "n_vertices": int(len(xm)), "n_faces": int(len(f)), "has_uv": False,
            "pins": {"neck_shoulder_band": band},
            "check": {"穿進身體的頂點%": round(100 * float(inside.mean()), 2), "固定點距離上限 m": CONTACT_M},
            "note": "新領子（tools/polo_collar）：POLO、襯衫領是衣身＋領子同一塊網格；亨利領只有衣身（圓領）；"
                    "羅紋、門襟、車縫線、扣子是表面貼片，沒放進來。頂點編號 0 起算，順序和 OBJ 的 v 行相同",
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        if (cut / sz / "量測.json").exists():
            shutil.copy(cut / sz / "量測.json", dst / "量測.json")
        entries.append({"code": code, "size": sz, "mesh": f"garment/meshes/neutral/{folder}", "n": len(xm)})
        print(f"[{code}] {len(xm)} 頂點、{len(f)} 三角形、固定點 {len(band)}（前中心領口補 {len(extra)} 個）、穿進身體 {100 * inside.mean():.2f}%、"
              f"面朝外 {100 * out.mean():.1f}%", flush=True)

    if vto:
        vto = (CWD / vto).resolve()
        neutral = vto / "garment" / "meshes" / "neutral"
        for e in entries:
            src = OUT / Path(e["mesh"]).name
            d = neutral / src.name
            if d.exists():
                shutil.rmtree(d)
            shutil.copytree(src, d)
        print(f"複製 {len(entries)} 件到 {neutral}", flush=True)
        if not code0.startswith("z"):
            print("garments.json 沒動（不是 z 開頭；要放進試穿頁要先問趙丞章）", flush=True)
            return
        list_in_tryon(vto / "Complete_System" / "garments.json", code0, entries, label, tag)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sz = next((a.split("=", 1)[1].split(",") for a in sys.argv[1:] if a.startswith("--sizes=")), ["S", "M", "L"])
    tg = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--tag=")), "")
    cd = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--code=")), "z04")
    main(args[0] if args else None, sizes=sz, tag=tg, code0=cd)
