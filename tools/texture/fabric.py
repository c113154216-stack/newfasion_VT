# -*- coding: utf-8 -*-
r"""布料顏色＋紋路（2026-12-24）：疊在已經匯出的縫線貼圖上，衣服網格、UV 都不動，不用重縫。

  顏色：商品照上一塊平整的布（FABRICS 的 box）取中位數
  混色：同一塊扣掉大片明暗後，剩下的深淺起伏（標準差）→ 每一針隨機深淺
  針目：照片解析度不夠（一針不到 2 像素），用公式畫（knit＝平針 V 字、weave＝平織）；針距是估的，不是量的
身體的針目直的，袖子沿手臂方向（袖片在 UV 上是橫的，要轉 90 度）。

布料種類（FABRICS）跟衣服分開：任何有 UV 的衣服都能選任何一種布。反光、透光不是貼圖，寫在 fabric.json 的 material，給 Three.js 用。

跑法（newfashion_VT 根目錄）：
    .venv\Scripts\python tools\texture\fabric.py <已匯出的衣服資料夾> <輸出資料夾> --fabric jersey --color #8FA3BF [--mix 0.03]
    .venv\Scripts\python tools\texture\fabric.py <衣服資料夾> <輸出資料夾> --code z03      （顏色、混色從商品照取）
    .venv\Scripts\python tools\texture\fabric.py <衣服資料夾> <輸出資料夾> --fabric jersey --colorway <照片名>_colorway.json
        （撞色：每個部位各自的顏色，colorway.py 從商品照判斷；2026-12-26）
輸出：<資料夾名>_color.png、_normal.png（檔名跟原本一樣，可以直接換）、fabric.json（顏色、混色、材質參數）
看效果：tools/texture/fabric_viewer.html
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
PHOTOS = ROOT / "flows" / "size_chart" / "網路衣服_尺寸資料"
# pitch＝(一針寬, 一針高) cm；bump＝凹凸；dark＝針縫變暗多少；mix＝沒量照片時的混色；mat＝Three.js MeshPhysicalMaterial 的參數
FABRICS = {
    "jersey": dict(name="T 恤布", kind="jersey", pitch=(0.13, 0.10), bump=0.006, dark=0.05, mix=0.018,
                   mat=dict(roughness=0.95, sheen=0.25, sheenRoughness=0.8)),
    "shirt": dict(name="襯衫布", kind="weave", pitch=(0.22, 0.22), bump=0.006, dark=0.04, mix=0.014,
                  mat=dict(roughness=0.72)),
    "chiffon": dict(name="雪紡", kind="crepe", pitch=(0.10, 0.10), bump=0.010, dark=0.04, mix=0.012,
                    mat=dict(roughness=0.62, sheen=0.4, sheenRoughness=0.5, opacity=0.5)),
    "satin": dict(name="緞面", kind="satin", pitch=(0.10, 0.10), bump=0.0015, dark=0.0, mix=0.010,
                  mat=dict(roughness=0.34, sheen=0.6, sheenRoughness=0.3)),
    "knit": dict(name="平針毛衣", kind="knit", pitch=(0.55, 0.42), bump=0.075, dark=0.30, mix=0.06, mat=dict(roughness=1.0)),
    "rib": dict(name="羅紋", kind="rib", pitch=(0.26, 0.22), bump=0.085, dark=0.26, mix=0.02, mat=dict(roughness=0.95, sheen=0.2, sheenRoughness=0.8)),
    "pique": dict(name="POLO 網眼", kind="pique", pitch=(0.34, 0.28), bump=0.055, dark=0.42, mix=0.012, mat=dict(roughness=0.9)),
    "denim": dict(name="牛仔", kind="denim", pitch=(0.25, 0.25), bump=0.030, dark=0.22, mix=0.05, weft=0.55, mat=dict(roughness=0.9)),
    "sweat": dict(name="衛衣布", kind="sweat", pitch=(0.17, 0.14), bump=0.008, dark=0.05, mix=0.045, mat=dict(roughness=1.0, sheen=0.45, sheenRoughness=0.9)),
    "wool": dict(name="毛呢", kind="wool", pitch=(0.20, 0.20), bump=0.020, dark=0.10, mix=0.07, mat=dict(roughness=1.0, sheen=0.7, sheenRoughness=0.7)),
}
# 商品照取色範圍 box（像素，左上右下）和那件的布；改自動切衣服之後就不用了
PHOTO = {
    "z02": dict(fabric="shirt", box=(178, 245, 242, 365)),
    "z03": dict(fabric="knit", box=(170, 150, 250, 280)),
    "z05": dict(fabric="knit", box=(240, 170, 340, 300), pitch=(0.42, 0.32), bump=0.05, dark=0.28),
}


def from_photo(path, box):
    a = np.asarray(Image.open(path).convert("RGB").crop(box)).astype(float) / 255
    base = np.median(a.reshape(-1, 3), 0)
    lum = a.mean(2)
    big = ndimage.gaussian_filter(lum, 5)
    return base, float(np.std((lum / big - 1)[5:-5, 5:-5]))


def pattern(kind, a, b):
    """a、b：橫的第幾針、直的第幾針（小數）→ 高度 0～1。"""
    if kind == "knit":     # 平針：每針兩條斜的紗，合成 V 字
        t = np.abs((a % 1) - 0.5) * 2
        return np.abs(np.sin(np.pi * (b - 0.55 * t))) ** 0.7 * np.sin(np.pi * t) ** 0.5
    if kind == "jersey":   # 細平針：遠看只剩一條一條很細的直紋
        return 0.5 + 0.5 * np.cos(2 * np.pi * a) * (0.8 + 0.2 * np.cos(2 * np.pi * b))
    if kind == "sweat":
        return pattern("jersey", a, b)
    if kind == "rib":      # 2×2 羅紋：兩排正針凸起來、兩排反針凹下去
        up = 1 / (1 + np.exp(-9 * np.sin(np.pi * a / 2)))
        return 0.62 * up + 0.38 * np.where(up > 0.5, pattern("knit", a, b), 0.35 + 0.3 * np.cos(2 * np.pi * b))
    if kind == "pique":    # 交錯排列的小凹洞
        d = lambda x, y: ((x % 1) - 0.5) ** 2 + ((y % 1) - 0.5) ** 2   # noqa: E731
        return 1 - np.exp(-d(a, b) / 0.045) - np.exp(-d(a + 0.5, b + 0.5) / 0.045)
    if kind == "denim":    # 斜紋：直紗浮在上面，一條一條往右上斜
        return 0.5 + 0.5 * np.sin(2 * np.pi * (a + b))
    if kind in ("crepe", "satin", "wool"):   # 沒有規律的針目；雪紡的細皺、緞面的紗另外用亂數做（run）
        return np.zeros_like(a)
    over = (np.floor(a) + np.floor(b)) % 2 == 0   # 平織：橫紗、直紗輪流在上面
    return np.where(over, np.sin(np.pi * (a % 1)), np.sin(np.pi * (b % 1)))


def run(folder, out, fabric, base, mix=None, size=4096, colorway=None, **change):
    """colorway：colorway.py 的 _colorway.json（2026-12-26 撞色）：每個部位用自己的顏色，base 不用（給 None 也可以）。"""
    folder, out, cfg = Path(folder), Path(out), {**FABRICS[fabric], **change}
    mix = cfg["mix"] if mix is None else mix
    out.mkdir(parents=True, exist_ok=True)
    name = folder.name
    uv = json.loads((folder / f"{name}_uv.json").read_text(encoding="utf-8"))
    vt, ft = np.array(uv["vt"]), np.array(uv["ft"])
    v, f = [], []
    for ln in open(folder / f"{name}.obj", encoding="utf-8"):
        if ln.startswith("v "):
            v.append([float(t) for t in ln.split()[1:4]])
        elif ln.startswith("f "):
            f.append([int(t.split("/")[0]) - 1 for t in ln.split()[1:4]])
    v, f = np.array(v) * 100, np.array(f)
    px = np.stack([vt[:, 0], 1 - vt[:, 1]], 1) * size
    e = [(f[:, i], f[:, j], ft[:, i], ft[:, j]) for i, j in ((0, 1), (1, 2))]
    cm = float(np.median(np.concatenate([np.linalg.norm(v[a] - v[b], axis=1) / np.maximum(np.linalg.norm(px[c] - px[d], axis=1), 1e-6)
                                         for a, b, c, d in e])))
    im, sl = Image.new("L", (size, size)), Image.new("L", (size, size))
    d1, d2 = ImageDraw.Draw(im), ImageDraw.Draw(sl)
    arm = np.abs(v[f].mean(1)[:, 0])
    isl = None
    for t in ft:
        d1.polygon([tuple(p) for p in px[t]], fill=255)
    mask = np.asarray(im) > 0
    isl, n = ndimage.label(mask)
    c = np.clip(px[ft].mean(1).astype(int), 0, size - 1)
    ids = isl[c[:, 1], c[:, 0]]
    sleeve = [k for k in range(1, n + 1) if (ids == k).any() and arm[ids == k].mean() > 30]
    turn = np.isin(isl, sleeve)
    yy, xx = np.mgrid[0:size, 0:size] * cm
    a = np.where(turn, yy, xx) / cfg["pitch"][0]
    b = np.where(turn, xx, yy) / cfg["pitch"][1]
    h = pattern(cfg["kind"], a, b)
    # 混色：細紗的隨機深淺（針織＝小點，平織＝沿橫紗、直紗的細條），標準差＝照片量到的，不做大塊的斑
    rng = np.random.default_rng(0)
    W = rng.normal(size=(size, size)).astype(np.float32)
    g = lambda sy, sx, w=W: ndimage.gaussian_filter(w, (sy / cm, sx / cm))   # noqa: E731
    if cfg["kind"] == "knit":
        noise = g(0.07, 0.07)
    elif cfg["kind"] == "jersey":      # 紗的粗細不均：沿直紋的短條
        noise = np.where(turn, g(0.03, 0.25), g(0.25, 0.03)) + 0.5 * g(0.05, 0.05) * 2
    elif cfg["kind"] == "crepe":       # 強撚紗縮起來的細皺，沒有方向
        noise = g(0.05, 0.05)
        c = g(0.045, 0.045, W[:, ::-1])
        h = np.clip(0.5 + 0.25 * c / c.std(), 0, 1)
    elif cfg["kind"] == "satin":       # 浮在表面的長紗：很細很長的條
        noise = np.where(turn, g(0.02, 1.2), g(1.2, 0.02))
        h = np.clip(0.5 + 0.25 * noise / noise.std(), 0, 1)
    elif cfg["kind"] in ("rib", "pique"):
        noise = g(0.05, 0.05)
    elif cfg["kind"] == "denim":       # 直紗粗細不均（竹節），長短條混在一起
        long_, short = np.where(turn, g(0.025, 0.6), g(0.6, 0.025)), np.where(turn, g(0.02, 0.10, W[::-1]), g(0.10, 0.02, W[::-1]))
        noise = 0.6 * long_ / long_.std() + short / short.std()
        h = np.clip(h + 0.12 * short / short.std(), 0, 1)
    elif cfg["kind"] == "sweat":       # 棉紗混色＋一點毛
        noise = np.where(turn, g(0.04, 0.12), g(0.12, 0.04))
    elif cfg["kind"] == "wool":        # 縮絨：四個方向的短纖維疊在一起，看不到針目
        fib = [ndimage.rotate(ndimage.gaussian_filter(np.roll(W, 700 * i, 0), (0.016 / cm, 0.16 / cm)), 45 * i + 10, reshape=False, order=1, mode="wrap") for i in range(4)]
        fib = sum(x / x.std() for x in fib)
        noise = fib + 1.2 * g(0.12, 0.12) / g(0.12, 0.12).std()
        h = np.clip(0.5 + 0.12 * fib, 0, 1)
    else:
        noise = g(0.02, 0.3) + g(0.3, 0.02, W[::-1])
    noise = noise / noise[mask].std() * mix
    old = np.asarray(Image.open(folder / uv["color"]).convert("RGB").resize((size, size), Image.BICUBIC)).astype(float) / 255
    old_base = np.median(old[mask], 0)
    ratio = old / old_base
    # 羅紋（領口、袖口、下襬）：縫線貼圖那邊整片稍暗 → 找出來，針目畫淡、原本的羅紋加深
    soft = ndimage.gaussian_filter(ratio.mean(2), 0.35 / cm)
    rib = ndimage.binary_opening(mask & (soft < 0.972) & (soft > 0.90), iterations=int(0.5 / cm)) if cfg["kind"] == "knit" else np.zeros_like(mask)
    keep = np.clip(1 - 0.75 * ndimage.gaussian_filter(rib.astype(float), 1), 0, 1)
    ribline = np.where(rib, ratio.mean(2) - soft, 0)
    # 扣子這種不是布色的地方保持原樣
    other = ndimage.binary_dilation((np.ptp(ratio, axis=2) > 0.15) & mask, iterations=2)
    h = h * keep
    shade = 1 + noise + cfg["dark"] * (h - h[mask].mean()) * keep + 5 * ribline
    part_info = None
    if colorway is not None:
        import colorway as cw
        rec = json.loads(Path(colorway).read_text(encoding="utf-8"))
        pc = cw.part_colors(rec)
        lab_, part_info = cw.part_image(v, f, vt, ft, size // 2)
        lab_ = np.asarray(Image.fromarray(lab_.astype(np.uint8) + 1).resize((size, size), Image.NEAREST)).astype(int) - 1
        base_img = np.zeros((size, size, 3))
        base_img[...] = pc["body"]
        for i, p in enumerate(cw.PARTS):
            base_img[lab_ == i] = pc[p]
        base_img = ndimage.gaussian_filter(base_img, (0.4, 0.4, 0))     # 色塊交界不要鋸齒
        part_info = {**part_info, "各部位顏色": {cw.NAMES[p]: "#%02X%02X%02X" % tuple(int(round(t * 255)) for t in pc[p]) for p in cw.PARTS}}
        base = pc["body"]
    else:
        base_img = base
    col = np.clip(ratio * base_img * shade[..., None], 0, 1)
    if cfg.get("weft"):                # 牛仔：凹下去的地方露出白色橫紗
        w = cfg["weft"] * np.clip(1 - 1.6 * h, 0, 1)[..., None]
        col = col * (1 - w) + np.array([0.86, 0.87, 0.86]) * np.minimum(ratio, 1) * w
    col[other] = old[other]
    h[other] = 0
    h = h + 40 * ribline * (0.03 / cfg["bump"])
    nrm = np.asarray(Image.open(folder / uv["normal"]).convert("RGB").resize((size, size), Image.BICUBIC)).astype(float) / 127.5 - 1
    gy, gx = np.gradient(ndimage.gaussian_filter(h * cfg["bump"], 0.6), cm)
    nz = np.maximum(nrm[..., 2], 0.05)
    m = np.dstack([nrm[..., 0] / nz - gx * mask, nrm[..., 1] / nz + gy * mask, np.ones_like(h)])   # OpenGL：+y 往上
    m /= np.linalg.norm(m, axis=2, keepdims=True)
    Image.fromarray((col * 255).astype(np.uint8)).save(out / uv["color"])
    Image.fromarray(((m * 0.5 + 0.5) * 255).astype(np.uint8)).save(out / uv["normal"])
    info = {"布料": cfg["name"], "material": cfg["mat"], "布的顏色": "#%02X%02X%02X" % tuple(int(round(t * 255)) for t in base), "原本顏色": "#%02X%02X%02X" % tuple(int(round(t * 255)) for t in old_base),
            "混色起伏 %": round(mix * 100, 1), "一像素 mm": round(cm * 10, 2), "一針幾像素": [round(p / cm, 1) for p in cfg["pitch"]],
            "版片數": int(n), "轉向的袖片": len(sleeve)}
    if part_info:
        info["撞色"] = part_info
    (out / "fabric.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(name, json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder"); ap.add_argument("out")
    ap.add_argument("--fabric", choices=FABRICS); ap.add_argument("--color"); ap.add_argument("--mix", type=float)
    ap.add_argument("--code", choices=PHOTO); ap.add_argument("--photo")
    ap.add_argument("--colorway", help="colorway.py 的 _colorway.json：每個部位各自的顏色（撞色）")
    A = ap.parse_args()
    if A.code:
        c = dict(PHOTO[A.code])
        col_, mix_ = from_photo(A.photo or glob.glob(str(PHOTOS / f"{A.code}_*" / "*_front.jpg"))[0], c.pop("box"))
        run(A.folder, A.out, A.fabric or c["fabric"], col_, mix_, **{k: w for k, w in c.items() if k != "fabric"})
    elif A.colorway:
        run(A.folder, A.out, A.fabric, None, A.mix, colorway=A.colorway)
    else:
        run(A.folder, A.out, A.fabric, np.array([int(A.color.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]), A.mix)
