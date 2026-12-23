# -*- coding: utf-8 -*-
r"""替已經匯出的衣服補縫線貼圖（2026-12-23）。衣服的 OBJ、固定點、試穿清單都不動，只在同一個資料夾多放：
  <資料夾>_uv.json、_color.png、_normal.png；z01 帽繩、z02 扣子再加 parts.obj、parts_attach.json（格式見 docs/需求_試穿頁貼圖.md），
  並把 _pins.json 的 has_uv 改成 true。

每件先核對：來源網格（--batch 的那批）和資料夾裡的 OBJ 是同一件（頂點只差一個平移、三角形一樣），對不上就停；
寫完再讀回來，核對每個三角形三個角的（頂點, UV）都跟縫合時的一樣（匯出時有些面會翻方向，UV 的角要跟著翻）。
跑法（newfashion_VT 根目錄；三個一起開比較快）：
    .venv\Scripts\python flows\size_chart\spec_batch_textures.py ../VTO_PROJ --batch _batch_v3_fix --suffix gr [--only z01M,z01L]
縫合資料夾 output/chatgarment/specb_<代號>_<尺碼> 要是同一次縫的（被別的試驗蓋掉的話 UV 對不上，會說「要重縫」）。
"""
import json
import sys
from pathlib import Path

CWD = Path.cwd()   # 下面匯入時會切換工作目錄
import igl  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spec_batch_export as ex  # noqa: E402

sys.path.insert(0, str(ex.ROOT / "tools" / "texture"))


def one(sdir, folder):
    from neck_trim import read_obj
    g, s = sdir.parent.name, sdir.name
    x, f = igl.read_triangle_mesh(str(sdir / f"{g}_{s}.obj"))
    f1, flip = ex.orient_faces(f)
    obj = folder / f"{folder.name}.obj"
    before = obj.read_bytes()
    xv, fv = igl.read_triangle_mesh(str(obj))
    if len(xv) != len(x) or not np.array_equal(fv, f1):
        raise SystemExit(f"{folder.name}：OBJ 和 {sdir} 的三角形不一樣")
    t = xv * 100 - x
    if np.abs(t - t.mean(0)).max() > 0.01:
        raise SystemExit(f"{folder.name}：OBJ 和 {sdir} 的形狀不一樣")
    lift = -float(t.mean(0)[1]) / 100      # 零件（扣子、帽繩）跟著衣服平移；export_textures 只移 y，前後另外補
    note = ex.export_textures(g, sdir, folder, folder.name, flip, lift)
    if not note.startswith("縫線"):
        raise SystemExit(f"{folder.name}：{note}")
    dz = float(t.mean(0)[2]) / 100
    if (folder / "parts.obj").exists():
        out = []
        for ln in (folder / "parts.obj").read_text().splitlines():
            if ln.startswith("v "):
                p = [float(q) for q in ln.split()[1:4]]
                ln = "v %.6f %.6f %.6f" % (p[0], p[1], p[2] + dz)
            out.append(ln)
        (folder / "parts.obj").write_text("\n".join(out) + "\n")
    # 讀回來核對：每個三角形的（頂點, UV）組合跟縫合時一樣
    chat = ex.sp.dm.OUT_ROOT / f"specb_{g}_{s}"
    _, vt, bf, bt = read_obj(chat / f"specb_{g}_{s}_boxmesh.obj")
    uv = json.loads((folder / f"{folder.name}_uv.json").read_text(encoding="utf-8"))
    ft = np.array(uv["ft"])
    k0, k1 = np.sort(np.asarray(bf, np.int64) * 10 ** 6 + bt, 1), np.sort(fv.astype(np.int64) * 10 ** 6 + ft, 1)
    if not np.array_equal(k0, k1):
        raise SystemExit(f"{folder.name}：UV 和三角形的角對不上")
    pins = folder / f"{folder.name}_pins.json"
    d = json.loads(pins.read_text(encoding="utf-8"))
    d["has_uv"] = True
    pins.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    assert obj.read_bytes() == before
    return note


def main(vto, batch, suffix, only=None):
    neutral = (CWD / vto).resolve() / "garment" / "meshes" / "neutral"
    for sdir in sorted((ex.ROOT / "output" / "spec_to_pattern" / batch).glob("z*/*")):
        code = f"{sdir.parent.name}{sdir.name}"
        if not sdir.is_dir() or (only and code not in only):
            continue
        folder, = neutral.glob(f"{code}{suffix}_*")
        print(f"[{code}{suffix}] {one(sdir, folder)}", flush=True)


if __name__ == "__main__":
    args, opt = sys.argv[1:], {}
    for k in ("--batch", "--suffix", "--only"):
        if k in args:
            i = args.index(k)
            opt[k] = args[i + 1]
            del args[i:i + 2]
    main(args[0], opt["--batch"], opt.get("--suffix", ""), set(opt["--only"].split(",")) if "--only" in opt else None)
