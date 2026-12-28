# -*- coding: utf-8 -*-
r"""條紋、格紋：商品照 → 自動切一塊布 → FabricDiffusion 拉平、去影子 → 能重複鋪的花紋（2026-12-27）。

  1 切衣服：SCHP（同 auto_fabric.py）
  2 選布塊：衣身裡一塊正方形，整塊都在衣服裡面、避開正中間的門襟，
             取「扣掉直線、橫線後剩下最少」的那塊（皺褶、口袋、斜的袖子剩很多）
  3 FabricDiffusion（SIGGRAPH Asia 2024，第三方程式 third_party/fabric-diffusion）→ 256×256、四邊接得起來的布，出 N 張
  4 出 8 張挑一張：顏色分布、線條間距跟原布塊最接近，而且只有直線、橫線的
花紋密（一塊布重複 4 次以上）最準；大格紋只能做到像，不會一模一樣。
輸出：<輸出資料夾>/<照片名>_布塊.png、_候選N.png、_花紋.png、_花紋.json（布塊多寬＝衣服寬的幾成，鋪到衣服上時算公分用）
跑法（.venv-fabric；CATVTON_DIR 同 auto_fabric.py）：
    .venv-fabric\Scripts\python tools\texture\tile_fabric.py <輸出資料夾> <照片> [<照片> …]
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[2]
SIDE = (0.34, 0.28, 0.22)     # 布塊邊長＝衣身寬的幾成，大的放不下才用小的
BIG = (0.5, 0.42, 0.34)       # 花紋大（一塊布裡重複不到 4 次）時用的
N = 4


def cloth_width(mask):
    """衣身寬：衣服下半段每一列「經過中心」那一段，取偏窄的（袖子貼在衣身旁邊的那幾列會太寬）。回傳 (寬, 中心 x, 上緣 y, 下緣 y)。"""
    ys = np.where(mask.any(1))[0]
    y0, y1 = ys[0], ys[-1]
    xs = np.where(mask.any(0))[0]
    c0, rows = int((xs[0] + xs[-1]) / 2), []
    for y in range(int(y0 + 0.4 * (y1 - y0)), int(y0 + 0.97 * (y1 - y0))):
        if mask[y, c0]:
            l = np.where(~mask[y, :c0])[0]
            r = np.where(~mask[y, c0:])[0]
            rows.append(((r[0] + c0 if len(r) else mask.shape[1]) - (l[-1] if len(l) else 0), y))
    rows.sort()
    w, y = rows[len(rows) // 8]
    l = np.where(~mask[y, :c0])[0]
    return float(w), float((l[-1] if len(l) else 0) + w / 2), y0, y1


def pick(rgb, mask, side=SIDE, middle=False, solid=False):
    """自動選布塊：回傳 (x, y, 邊長, 衣身寬)。"""
    w, cx, y0, y1 = cloth_width(mask)
    g = rgb.mean(2)
    inner = ndimage.binary_erosion(mask, iterations=max(2, int(0.02 * w)))
    I = np.pad(np.cumsum(np.cumsum(inner, 0), 1), ((1, 0), (1, 0)))
    for frac in side:
        s, best = int(round(frac * w)), None
        step = max(1, s // 12)
        for y in range(int(y0 + 0.22 * (y1 - y0)), int(y1 - s), step):
            for x in range(max(0, int(cx - 0.44 * w)), int(cx + 0.44 * w - s), step):
                if not middle and x < cx + 0.04 * w and x + s > cx - 0.04 * w:      # 壓到正中間（門襟、拉鍊）
                    continue
                if I[y + s, x + s] - I[y, x + s] - I[y + s, x] + I[y, x] < 0.995 * s * s:
                    continue
                p = g[y:y + s, x:x + s]
                r = p - p.mean(0) - p.mean(1)[:, None] + p.mean()    # 扣掉直線、橫線之後剩下的＝皺褶、口袋、斜的布
                score = r.std() / (p.std() + 0.03) + 0.5 * np.ptp([p[:, :s // 3].mean(), p[:, s // 3:-(s // 3)].mean(), p[:, -(s // 3):].mean()])
                if solid:                                            # 素色：深淺最平均的（沒有影子、皺褶、口袋、印花）
                    k = max(1, s // 6)
                    score = p[:s // k * k, :s // k * k].reshape(s // k, k, s // k, k).mean((1, 3)).std() / (p.mean() + 0.05)
                if best is None or score < best[0]:
                    best = (score, x, y, s)
        if best:
            return (*best[1:], w)
    raise ValueError("衣身找不到夠大的一塊布")


def periods(p):
    """直的、橫的方向各多久重複一次（占邊長的比例；0＝沒有重複）。p 灰階。"""
    out = []
    for ax in (0, 1):                 # 0：沿 y（橫條紋）、1：沿 x（直條紋）
        s = p.mean(1 - ax)
        s = s - ndimage.gaussian_filter1d(s, len(s) / 4, mode="nearest")
        if s.std() < 0.012:
            out.append(0.0)
            continue
        m = 4 * len(s)
        a = np.fft.irfft(np.abs(np.fft.rfft(s * np.hanning(len(s)), m)) ** 2)[:len(s) * 3 // 4]
        a = a / a[0]
        k = [i for i in range(3, len(a) - 1) if a[i] > a[i - 1] and a[i] >= a[i + 1] and a[i] > 0.15]
        out.append(round(k[int(np.argmax(a[k]))] / len(s), 3) if k else 0.0)
    return out


def spectrum(p):
    """直向、橫向的線條分布（不管從哪裡開始，只看間距和深淺）。p 灰階 256×256。"""
    return np.concatenate([np.abs(np.fft.rfft(p.mean(1 - ax) - p.mean()))[1:40] / p.shape[0] for ax in (0, 1)])


def main(out, photos):
    import torch
    import auto_fabric as af
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ims = [Image.open(p).convert("RGB") for p in photos]
    masks, (pat, mat) = af.segment(ims), af.classify(ims)
    torch.cuda.empty_cache()
    sys.path.insert(0, str(ROOT / "third_party" / "fabric-diffusion"))
    from pipeline import FabricDiffusionPipeline
    fd = FabricDiffusionPipeline("cuda:0", "Yuanhao-Harry-Wang/fabric-diffusion-texture", None)
    fd.texture_model.set_progress_bar_config(disable=True)
    import time
    for ph, im, m, pt, mt in zip(photos, ims, masks, pat, mat):
        lines = pt[0] in ("條紋", "格紋")          # FashionCLIP 判斷；其他（素色、印花的底布）當素色處理
        n = Path(ph).stem
        rgb = np.asarray(im).astype(np.float32) / 255
        w0 = pick(rgb, m) if lines else pick(rgb, m, (0.3, 0.24, 0.18), solid=True)
        opts = [w0]
        rep = 0.1 if not lines else max(periods(rgb[w0[1]:w0[1] + w0[2], w0[0]:w0[0] + w0[2]].mean(2)))
        if not 0 < rep <= 0.25:                      # 一塊布裡重複不到 4 次，模型容易做錯 → 也試大一點的，壓到門襟沒關係（會被清掉）
            opts.append(pick(rgb, m, BIG, True))
        t, sc, k = time.time(), [], 0
        torch.manual_seed(0)
        for x, y, s, w in opts:
            patch = im.crop((x, y, x + s, y + s)).resize((256, 256), Image.BICUBIC)
            a = np.asarray(patch).astype(float) / 255
            for _ in range(N * 2 // len(opts)):
                with torch.no_grad():
                    g = fd.flatten_texture(patch, n_samples=1)[0]
                g = g.crop((3, 3, 253, 253)).resize((256, 256), Image.BICUBIC)      # 最外圈常有一條淡淡的邊
                b = np.asarray(g).astype(float) / 255
                c = np.abs(np.sort(a.reshape(-1, 3), 0) - np.sort(b.reshape(-1, 3), 0)).mean()      # 顏色的分布
                line = np.abs(spectrum(a.mean(2)) - spectrum(b.mean(2))).sum()                      # 線條的間距
                q = b - b.mean(0) - b.mean(1)[:, None] + b.mean((0, 1))
                odd = q.std() / (b.std() + 0.03)                                                     # 不是直線、橫線的部分（模型亂編的）
                if not lines:                       # 素色：顏色、布紋深淺要像，而且不能有大塊的斑（重複鋪會看出來）
                    fine = lambda u: (u.mean(2) - ndimage.gaussian_filter(u.mean(2), 6, mode="wrap")).std()   # noqa: E731
                    line, odd = abs(fine(a) - fine(b)), 2 * ndimage.gaussian_filter(b.mean(2), 12, mode="wrap").std()
                    c = np.abs(np.median(a, (0, 1)) - np.median(b, (0, 1))).mean()
                sc.append((round(float(c + 1.5 * line + odd), 3), k, periods(b.mean(2)), g, patch, (x, y, s, w), [round(float(u), 3) for u in (c, line, odd)]))
                g.save(out / f"{n}_候選{k}.png")
                k += 1
        b = min(sc, key=lambda u: u[0])
        x, y, s, w = b[5]
        b[4].save(out / f"{n}_布塊.png")
        b[3].save(out / f"{n}_花紋.png")
        r = {"照片": Path(ph).name, "花樣": pt[0], "花樣信心 %": round(pt[1] * 100), "布料": mt[0], "用的布紋": af.TO_FABRIC.get(mt[0], "jersey"), "布塊": [x, y, s], "布塊占衣身寬": round(s / w, 3), "照片的重複（直向, 橫向）": periods(np.asarray(b[4]).mean(2) / 255), "花紋的重複": b[2],
             "選第幾張": b[1], "差距": b[0], "顏色、間距、非直橫線": b[6], "每張的差距": [u[0] for u in sc], "秒": round(time.time() - t, 1), "顯示卡 GB": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
        (out / f"{n}_花紋.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(r, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
