# -*- coding: utf-8 -*-
r"""測 FashionCLIP 看照片選「花樣」「布料」準不準（2026-12-24）。答案是先看照片標好的（LABEL），再讓模型作答。
跑法（newfashion_VT 根目錄，要有 torch、open_clip 的 python）：python tools/texture/classify_test.py
輸出：output/花樣判斷/結果.json、錯題.png"""
import glob
import json
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output" / "花樣判斷"
PAT = {"素色": ["a plain solid color {}", "a {} with no pattern"], "條紋": ["a striped {}", "a {} with stripes"],
       "格紋": ["a plaid {}", "a checkered {}"], "滿版圖案": ["a {} with an all-over floral or geometric pattern", "a polka dot {}", "an all-over printed {}"],
       "單一印花文字": ["a {} with a graphic print on the chest", "a {} with text or a logo on it"]}
MAT = {"毛衣針織": ["a knitted wool sweater", "chunky knit fabric"], "T恤布": ["a cotton jersey t-shirt", "smooth cotton jersey fabric"],
       "襯衫布": ["a woven cotton shirt", "a chiffon blouse"], "牛仔布": ["a denim jacket", "denim fabric"],
       "衛衣布": ["a cotton fleece sweatshirt", "a fleece hoodie"], "呢料西裝布": ["a wool coat", "a tailored suit blazer"],
       "皮革": ["a leather jacket", "leather fabric"], "緞面": ["a shiny satin top", "satin fabric"], "蕾絲": ["a lace top", "lace fabric"],
       "毛皮": ["a fur coat", "faux fur fabric"], "羽絨鋪棉": ["a quilted puffer jacket", "a padded nylon jacket"]}
P = dict(S="素色", T="條紋", C="格紋", A="滿版圖案", P="單一印花文字")
M = dict(k="毛衣針織", j="T恤布", s="襯衫布", d="牛仔布", h="衛衣布", w="呢料西裝布", l="皮革", n="緞面", c="蕾絲", f="毛皮", q="羽絨鋪棉")
# 花樣＋布料；x＝看不清楚、混搭，不計分。順序＝編號
POLY = """Sl Sl Ss Sk Sk Sw Ph Ts Pj Sk Sc Sw xx Pd Sx As Sw As Pk Sk Ss Ax Sk Sk Sk xx Cs Pj xx Ph Ax Px Sn Sq Ss Ax
Ss Sj Sw Sk xx As Tf Ss Cs Cw xw Ss xf Ss Px Sw Sx Cs xs Pj Sk Sk xj Sk Sx Ak Sf Ss Sl Sw Sq Pj Sn Sk Sx Sk
Sx Sx Cs As Tx Sl Sx Pj Ss As Ss Sx xl Sk Cw Ss Sw Sk xk Ss Sx xk Tx Sw Tx Sk Sx Sw As xx Ss Sk Sw Sx Tw Sw
Sk Sx Pj Sw xw Ax Sk Sq Ss Sx Sk Sx""".split()
OURS = """Sj Sh Sj Sj Sj Sh xj Sj Sj Sj Sj Sj Sj Sj Sj Sj Sj Sj Sk Sj Sj Sj Sk Sj Sj Sj Sj Sj Sk Sj Sx Sk Sj Sk Sj Sk
xj Sj Sj Sx Sx Sx Ss Ss Ss Sh Sh Sh Sx Sj Pj Sj Sj Sh Ss Sk Tj Sj Sx Sk Sj Sj Ph Ss Sk Sk Sk Sj Sj""".split()


def files():
    d = ROOT.parent
    a = sorted((OUT / "polyvore").glob("*.png"))
    b = sorted((d / "newcloth3").glob("*.jpg")) + sorted(p for p in (d / "newcloth2").iterdir() if "front" in p.name) + \
        sorted(Path(p) for p in glob.glob(str(ROOT / "flows/size_chart/網路衣服_尺寸資料/z0*/*_front.jpg")))
    assert len(a) == len(POLY) == 120 and len(b) == len(OURS) == 69, (len(a), len(POLY), len(b), len(OURS))
    return a + b, POLY + OURS


def main():
    name = "hf-hub:Marqo/marqo-fashionCLIP"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, _, prep = open_clip.create_model_and_transforms(name)
    m, tk = m.to(dev).eval(), open_clip.get_tokenizer(name)
    F, L = files()
    norm = lambda x: x / x.norm(dim=-1, keepdim=True)   # noqa: E731
    with torch.no_grad():
        I = torch.cat([norm(m.encode_image(torch.stack([prep(Image.open(p).convert("RGB")) for p in F[i:i + 32]]).to(dev))) for i in range(0, len(F), 32)])
        def bank(d):
            return norm(torch.stack([norm(m.encode_text(tk([s.format(g) for s in v for g in (("shirt", "top", "jacket") if "{}" in s else ("",))]).to(dev))).mean(0) for v in d.values()]))
        scale = m.logit_scale.exp().item()
        sims = {"花樣": (I @ bank(PAT).T).cpu().numpy(), "布料": (I @ bank(MAT).T).cpu().numpy()}
    res, wrong = {}, []
    src = np.array(["Polyvore"] * 120 + ["我們的"] * 69)
    for k, (names, code, pos) in {"花樣": (list(PAT), P, 0), "布料": (list(MAT), M, 1)}.items():
        y = np.array([names.index(code[l[pos]]) if l[pos] != "x" else -1 for l in L])
        s = sims[k]; pr = s.argmax(1); ok = y >= 0
        pb = np.exp(scale * (s - s.max(1, keepdims=True))); pb = (pb / pb.sum(1, keepdims=True)).max(1)
        r = {"整體": f"{(pr == y)[ok].sum()}/{ok.sum()}", **{t: f"{(pr == y)[ok & (src == t)].sum()}/{(ok & (src == t)).sum()}" for t in ("Polyvore", "我們的")}}
        r["每類"] = {n: f"{(pr[y == i] == i).sum()}/{(y == i).sum()}  錯成 " + "、".join(names[j] for j in pr[(y == i) & (pr != i)]) for i, n in enumerate(names)}
        r["有把握時"] = {f"信心≥{t}": f"答 {(ok & (pb >= t)).sum()} 件，對 {((pr == y) & ok & (pb >= t)).sum()}" for t in (.5, .7, .9)}
        res[k] = r
        wrong += [(F[i], k, names[y[i]], names[pr[i]], pb[i]) for i in np.where(ok & (pr != y))[0]]
    # 清單外的材質：選項只留常見 6 類，皮革、緞面、蕾絲、毛皮、鋪棉當「沒看過」
    s = sims["布料"][:, :6]; known = np.array([l[1] in "kjsdhw" for l in L]); unk = np.array([l[1] in "lncfq" for l in L])
    pb = np.exp(scale * (s - s.max(1, keepdims=True))); pb = (pb / pb.sum(1, keepdims=True)).max(1)
    auc = lambda q: float(np.mean((q[known][:, None] > q[unk][None]) + .5 * (q[known][:, None] == q[unk][None])))   # noqa: E731
    res["清單外"] = {"常見": int(known.sum()), "沒看過": int(unk.sum()), "AUC 信心": round(auc(pb), 3), "AUC 原始分數": round(auc(s.max(1)), 3),
                  "沒看過但信心≥0.7": int((pb[unk] >= .7).sum())}
    (OUT / "結果.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    ft = ImageFont.truetype("msjh.ttc", 13)
    c = 11; o = Image.new("RGB", (c * 170, -(-len(wrong) // c) * 215), "white"); d = ImageDraw.Draw(o)
    for i, (p, k, a, b, q) in enumerate(wrong):
        im = Image.open(p).convert("RGB"); im.thumbnail((160, 160)); x, y0 = i % c * 170, i // c * 215
        o.paste(im, (x, y0)); d.text((x, y0 + 162), f"{k} 答案:{a}\nAI:{b} {q:.0%}", fill="black", font=ft)
    o.save(OUT / "錯題.png")


if __name__ == "__main__":
    main()
