# -*- coding: utf-8 -*-
r"""一張商品照 → 自動切出衣服、量顏色、選布料，套到衣服上（2026-12-24）。中間沒有手動的步驟。

  1 切衣服：SCHP（人體分割，CatVTON 附的權重）→ 只留衣服，去掉頭髮、皮膚、褲子、背景
  2 量顏色：衣服裡最大的一群顏色（印花、扣子是小群，不算）；亮度取第 60 百分位，避開皺褶的影子
  3 量混色：一小塊一小塊量深淺起伏，取平整的那些
  4 選花樣、布料：FashionCLIP（classify_test.py 測過的選項）→ 對應 fabric.py 的布
跑法（newfashion_VT 根目錄；要有 torch、open_clip、opencv 的 python）：
    python tools/texture/auto_fabric.py <輸出資料夾> <照片>=<衣服資料夾> [<照片>=<衣服資料夾> …] [--only-measure]
CatVTON 的位置：環境變數 CATVTON_DIR（預設在隔壁的 catvton-private/CatVTON）
"""
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import classify_test as ct  # noqa: E402
import fabric as fb  # noqa: E402

CATVTON = Path(os.environ.get("CATVTON_DIR", ct.ROOT.parent / "catvton-private" / "CatVTON"))
CLOTH = {"Upper-clothes", "Dress", "Coat", "Jumpsuits"}
SKIN = {"Hair", "Face", "Left-arm", "Right-arm", "Left-leg", "Right-leg", "Pants", "Bag", "Left-shoe", "Right-shoe", "Sunglasses"}
# FashionCLIP 的布料 → fabric.py 的布；沒有的（皮革、蕾絲、毛皮、鋪棉）先用最淡的 T 恤布當通用細紋
TO_FABRIC = {"毛衣針織": "knit", "T恤布": "jersey", "襯衫布": "shirt", "牛仔布": "denim", "衛衣布": "sweat", "呢料西裝布": "wool", "緞面": "satin"}


def flat_mask(rgb, lab, names, schp):
    """平拍、背景單純的照片：跟背景不一樣的就是衣服（SCHP 遇到條紋、格紋、黑衣服常切破）。不適用回傳 None。"""
    import cv2
    person = np.isin(lab, [names.index(n) for n in ("Face", "Hair")]).mean()
    L = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    b = max(3, int(0.02 * min(lab.shape)))
    edge = np.concatenate([L[:b].reshape(-1, 3), L[-b:].reshape(-1, 3), L[:, :b].reshape(-1, 3), L[:, -b:].reshape(-1, 3)])
    med = np.median(edge, 0)
    if person > 0.005 or np.percentile(np.linalg.norm(edge - med, axis=1), 90) > 12:
        return None
    near = np.linalg.norm(ndimage.gaussian_filter(L, (1, 1, 0)) - med, axis=2) < 10
    k, _ = ndimage.label(np.pad(near, 1, constant_values=True))      # 從照片邊緣連得到的背景
    m = ndimage.binary_opening((k != k[0, 0])[1:-1, 1:-1], iterations=2)
    k, n = ndimage.label(m)
    if not n:
        return None
    m = k == 1 + int(np.argmax(np.bincount(k.ravel())[1:]))
    new = m & ~schp
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(int)
    skin = (y[..., 1] >= 138) & (y[..., 1] <= 170) & (y[..., 2] >= 90) & (y[..., 2] <= 125) & (y[..., 0] > 80)
    if m.mean() > 0.85 or (m & schp).sum() < 0.9 * schp.sum() or (new.sum() > 0.02 * m.size and (skin & new).sum() > 0.4 * new.sum()):
        return None
    return m


def segment(photos):
    """每張照片的衣服遮罩。"""
    import torch
    sys.path.insert(0, str(CATVTON))
    from huggingface_hub import hf_hub_download
    from model.SCHP import SCHP
    net = SCHP(hf_hub_download("zhengchong/CatVTON", "SCHP/exp-schp-201908301523-atr.pth", local_files_only=True), "cuda" if torch.cuda.is_available() else "cpu")
    out = []
    for im in photos:
        with torch.no_grad():
            lab = np.array(net(Image.fromarray(np.asarray(im)[..., ::-1])))   # SCHP 要 BGR
        m = np.isin(lab, [i for i, n in enumerate(net.label) if n in CLOTH])
        if m.mean() < 0.05:   # 平拍的衣服認不出來：不是背景、不是人的都算
            m = (lab > 0) & ~np.isin(lab, [i for i, n in enumerate(net.label) if n in SKIN])
        n_, k = ndimage.label(m)
        m = n_ == 1 + int(np.argmax(np.bincount(n_.ravel())[1:])) if k else m
        f = flat_mask(np.asarray(im), lab, net.label, m)
        m = m if f is None else f
        out.append(m)
    return out


def color(rgb, mask):
    """rgb 0～1。回傳 (布的顏色, 混色起伏, 主色占衣服的比例)。"""
    import cv2
    inner = ndimage.binary_erosion(mask, iterations=max(2, int(0.012 * min(mask.shape))))
    lab = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2LAB)
    p = lab[inner]
    cv2.setRNGSeed(0)                         # 分群的起點固定，同一張照片每次結果一樣
    q = p * [0.35, 1, 1]                      # 分群時亮度的影響小一點，影子才不會被當成另一種顏色
    _, l, _ = cv2.kmeans(q.astype(np.float32), 4, None, (3, 30, 0.2), 3, cv2.KMEANS_PP_CENTERS)
    l = l.ravel()
    cen = np.array([np.median(q[l == i], 0) if (l == i).any() else [1e3] * 3 for i in range(4)])
    big = np.argmax(np.bincount(l, minlength=4))
    same = np.linalg.norm(cen - cen[big], axis=1) < 9   # 同一塊布的亮面、暗面合起來
    main = p[same[l]]
    c = np.array([np.percentile(main[:, 0], 60), *np.median(main[:, 1:], 0)], np.float32)
    base = np.clip(cv2.cvtColor(c[None, None], cv2.COLOR_LAB2RGB)[0, 0], 0, 1)
    lum = rgb.mean(2)
    w = ndimage.gaussian_filter(inner.astype(float), 5)
    hp = lum / np.maximum(ndimage.gaussian_filter(lum * inner, 5) / np.maximum(w, 1e-6), 1e-3) - 1
    s = max(16, int(0.05 * min(mask.shape)))
    st = [hp[y:y + s, x:x + s].std() for y in range(0, mask.shape[0] - s, s) for x in range(0, mask.shape[1] - s, s) if inner[y:y + s, x:x + s].all()]
    return base, float(np.percentile(st, 30)) if st else 0.02, float(same[l].mean())


def classify(photos):
    import open_clip
    import torch
    name = "hf-hub:Marqo/marqo-fashionCLIP"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, _, prep = open_clip.create_model_and_transforms(name)
    m, tk = m.to(dev).eval(), open_clip.get_tokenizer(name)
    norm = lambda x: x / x.norm(dim=-1, keepdim=True)   # noqa: E731
    out = []
    with torch.no_grad():
        I = norm(m.encode_image(torch.stack([prep(p) for p in photos]).to(dev)))
        for d in (ct.PAT, ct.MAT):
            T = norm(torch.stack([norm(m.encode_text(tk([s.format(g) for s in v for g in (("shirt", "top", "jacket") if "{}" in s else ("",))]).to(dev))).mean(0) for v in d.values()]))
            P = (m.logit_scale.exp() * I @ T.T).softmax(-1).cpu().numpy()
            out.append([(list(d)[i], float(r[i])) for r, i in zip(P, P.argmax(1))])
    return out


def paint(job):
    folder, out, fab, base, mix = job
    fb.run(folder, out, fab, np.array(base), mix)
    n = Path(folder).name                     # 網格、UV 也放一份，fabric_viewer.html?set=1 直接看
    for s in (".obj", "_uv.json"):
        shutil.copy(Path(folder) / (n + s), Path(out) / (n + s))


def main(out, pairs, measure=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pairs = [p.rsplit("=", 1) for p in pairs]
    photos = [Image.open(a).convert("RGB") for a, _ in pairs]
    masks, (pat, mat) = segment(photos), classify(photos)
    rec, jobs = [], []
    for (ph, g), im, m, a, b in zip(pairs, photos, masks, pat, mat):
        rgb = np.asarray(im).astype(float) / 255
        base, mix, share = color(rgb, m)
        fab = TO_FABRIC.get(b[0], "jersey")
        r = {"衣服": Path(g).name, "顏色": "#%02X%02X%02X" % tuple(int(round(t * 255)) for t in base), "混色 %": round(mix * 100, 1), "主色占比 %": round(share * 100),
             "花樣": a[0], "花樣信心 %": round(a[1] * 100), "布料": b[0], "布料信心 %": round(b[1] * 100), "用的布紋": fab, "請確認": bool(min(a[1], b[1]) < 0.9)}
        rec.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        vis = np.asarray(im).copy()
        vis[~m] = (vis[~m] * 0.25 + 190).astype(np.uint8)
        Image.fromarray(vis).save(out / f"{Path(g).name}_切出.png")
        jobs.append((g, str(out / Path(g).name), fab, base.tolist(), mix))
    (out / "結果.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    if not measure:
        with ProcessPoolExecutor(2) as ex:
            list(ex.map(paint, jobs))


if __name__ == "__main__":
    a = [t for t in sys.argv[1:] if t != "--only-measure"]
    main(a[0], a[1:], "--only-measure" in sys.argv)
