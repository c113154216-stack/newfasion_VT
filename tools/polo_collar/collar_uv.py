# -*- coding: utf-8 -*-
r"""新領子的衣服（代號 …nc）補上 UV 和縫線貼圖，布料（顏色、織法、條紋格紋）才鋪得上去（2026-12-27）。

為什麼：alt_attach.py 把新領子接到衣身後，輸出的網格沒有 UV，測布料時只能拿舊領子（GarmentCode 立領）那版來穿。
做法（網格、頂點、固定點都不動，只多 UV 和貼圖）：
  衣身  三角形是從縫好的網格留下來的 → 一個一個對回原本的版片，UV 直接沿用（比例、方向跟舊的一樣）
  領子  攤平成一片布（ARAP，盡量不拉伸），跟衣身同一個比例，放進貼圖的空位
  縫線  seam_trim.py（袖籠、肩線、下襬、袖口…）；門襟、車縫線、扣子照 alt_attach 做好的 3D 位置畫到貼圖上
執行（newfashion_VT 根目錄）：
  .venv\Scripts\python tools\polo_collar\collar_uv.py z02 M,L [輸出資料夾]
輸出 <輸出資料夾，預設 output/physics_export/polo_alt>/<資料夾>/：<資料夾>_uv.json、_color.png、_normal.png（格式同 spec_batch_export.py --textures）
z04 縫合時的中間檔沒留下來，先跑一次（只切版片、不縫）： … collar_uv.py --rebuild-z04
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import igl
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools" / "texture")]
from neck_trim import GRAY, read_obj  # noqa: E402

CG, SP = ROOT / "output" / "chatgarment", ROOT / "output" / "spec_to_pattern"
ALT = ROOT / "output" / "physics_export" / "polo_alt"
SIZE = 2048
GAP = 10                 # 領子和別片至少隔幾像素
THREAD = 0.045           # 車縫線半寬 cm
# 布的底色（fabric.py 上布料時會換掉；沒上布料的人直接用這張也有顏色），照資料夾名稱裡的顏色字
CLOTH = {"navy": "#23283A", "frenchblue": "#7F9CC4", "blue": "#7394C7", "grey": "#A9ABAE", "indigo": "#2F3A5A", "red": "#A8232B",
         "charcoal": "#3A3B3E", "green": "#3F5A45", "burgundy": "#5E1F2B"}
CLOTH.update({"olive": "#6B6F55"})
# 高領／半高領的領子是羅紋：一條多寬 cm、深淺（2026-12-28，照商品照：毛衣的寬、棉 T 的細到幾乎看不出來）
COLLAR_RIB = {"i36": (0.38, 1.0), "i32": (0.38, 1.0), "i34": (0.50, 1.3), "h09": (0.62, 1.5), "i33": (0.30, 0.45), "i35": (0.30, 0.45)}
SWEATER = {"i32", "i34", "i36", "h09"}      # 毛衣：下襬、袖口、袖籠是連著織的，沒有車縫線
BUTTON = {"c01": (0.80, 0.84, 0.90), "z02": (0.93, 0.93, 0.90), "h05": (0.93, 0.93, 0.90)}   # 扣子顏色；沒寫的＝布色調暗（黑 POLO 配黑扣）


def groups(path):
    """alt_attach 的 obj：回傳 (頂點 cm, {群組: 三角形}, 領子的 vt)。"""
    v, g, cur, vt, cft = [], {}, None, [], []
    for ln in open(path, encoding="utf-8"):
        if ln.startswith("v "):
            v.append([float(t) for t in ln.split()[1:4]])
        elif ln.startswith("vt "):
            vt.append([float(t) for t in ln.split()[1:3]])
        elif ln.startswith("o "):
            cur = ln.split()[1]
            g[cur] = []
        elif ln.startswith("f "):
            t = [q.split("/") for q in ln.split()[1:4]]
            g[cur].append([int(q[0]) - 1 for q in t])
            if cur == "collar":
                cft.append([int(q[1]) - 1 for q in t])
    return np.array(v), {k: np.array(f, dtype=np.int64).reshape(-1, 3) for k, f in g.items()}, np.array(vt), np.array(cft)


def plain(path):
    v, f = igl.read_triangle_mesh(str(path))
    return v, f.astype(np.int64)


def find_box(code, size, f):
    """縫合時的版片資料夾：頂點編號、三角形要跟這件衣身對得上。"""
    fs = set(map(tuple, np.sort(f, 1).tolist()))
    for p in sorted(CG.glob(f"*{code}*/*_boxmesh.obj")):
        if p.parent.name.startswith("specb_") and f"_{code}_{size}" not in p.parent.name:
            continue
        _, vt, fv, ft = read_obj(p)
        fv = np.asarray(fv, dtype=np.int64)
        if len(fs & set(map(tuple, np.sort(fv, 1).tolist()))) >= 0.98 * len(fs):
            return p.parent, np.asarray(vt), fv, np.asarray(ft)
    raise SystemExit(f"{code} {size}：找不到對得上的版片資料夾（z04 先跑 --rebuild-z04）")


def body_uv(V, GF, CF, vn, fn, loop, fv, ft, vt):
    """接好領子的衣身三角形 → 原本版片的 UV。回傳 (n,3,2) 的 UV、直接對到的比例。"""
    seam = np.intersect1d(GF, CF)
    own = np.setdiff1d(np.unique(GF), seam)
    # alt_attach 留下的衣身頂點照原本的順序排；領口上被領子縫線點取代的那些不在裡面
    used = np.unique(fn)
    gone = np.array([k for k in loop if k in set(used.tolist())])
    d = np.linalg.norm(vn[gone][:, None] - V[own][None], axis=2).min(1)
    nd = len(used) - len(own)
    kept = np.setdiff1d(used, gone[np.argsort(-d)[:nd]])
    assert len(kept) == len(own) and np.median(np.linalg.norm(vn[kept] - V[own], axis=1)) < 1e-3, "衣身頂點對不回去"
    back = {int(a): int(b) for a, b in zip(own, kept)}
    # 縫線點：跟原本的三角形逐一比（順序一樣），看它取代了誰
    q, pairs = 0, {}
    for t in fn:
        if q >= len(GF):
            break
        s = GF[q]
        if all(back.get(int(a), int(b)) == int(b) for a, b in zip(s, t)) and all((int(a) in back) or (int(b) in gone) for a, b in zip(s, t)):
            for a, b in zip(s, t):
                if int(a) not in back:
                    pairs.setdefault(int(a), []).append(int(b))
            q += 1
    back.update({a: max(set(b), key=b.count) for a, b in pairs.items()})
    look = {tuple(sorted(t)): k for k, t in enumerate(fv.tolist())}
    corner = {}                                     # (頂點, 版片) → UV；版片＝UV 上相連的一塊
    comp = igl.facet_components(ft)
    comp = np.asarray(comp[0] if isinstance(comp, tuple) else comp).ravel()
    for k in range(len(fv)):
        for c in range(3):
            corner[int(fv[k, c]), int(comp[k])] = vt[ft[k, c]]
    # 高領、古巴領的領口剪過（step15）：多出來的切點不在版片上 → 切開的三角形整個落在原本某個三角形裡，用重心座標內插
    n0 = int(fv.max()) + 1
    cut = fn[(fn >= n0).any(1)]
    if len(cut):
        _, src, _ = igl.point_mesh_squared_distance(vn[cut].mean(1), vn[:n0], fv)
        for t, j in zip(cut, np.asarray(src).ravel()):
            tri = vn[fv[j]]
            for a in t:
                if a >= n0:
                    w = np.linalg.lstsq(np.vstack([(tri[1:] - tri[0]).T]), vn[a] - tri[0], rcond=None)[0]
                    corner[int(a), int(comp[j])] = vt[ft[j]][0] * (1 - w.sum()) + w @ vt[ft[j]][1:]
    of = {}
    for (a, c) in corner:
        of.setdefault(a, set()).add(c)
    P = vn[np.r_[loop, loop[:1]]]
    out, direct = np.zeros((len(GF), 3, 2)), 0
    for k, t in enumerate(GF):
        b = [back.get(int(a)) for a in t]
        if None not in b and tuple(sorted(b)) in look:
            j = look[tuple(sorted(b))]
            m = {int(fv[j, c]): vt[ft[j, c]] for c in range(3)}
            out[k] = [m[a] for a in b]
            direct += 1
            continue
        # 領口邊多插了縫線點的三角形：看它在哪片版片，插進來的點在領口那條邊上內插
        know = [of[a] for a in b if a is not None]
        cand = set.intersection(*know) if know else set()
        assert cand, "找不到三角形屬於哪片版片"
        fits = []
        for pc in cand:            # 整個三角形用同一片（頸側點旁邊的三角形，三個角各選各的會前片、後片混在一起，貼圖上拉出一條長線）
            tri, far = [], 0.0
            for c in range(3):
                if b[c] is not None:
                    tri.append(corner[b[c], pc])
                    continue
                best = None
                for i in range(len(loop)):
                    i0, i1 = int(loop[i]), int(loop[(i + 1) % len(loop)])
                    if (i0, pc) in corner and (i1, pc) in corner:
                        e = P[i + 1] - P[i]
                        r = np.clip((V[t[c]] - P[i]) @ e / (e @ e), 0, 1)
                        dd = np.linalg.norm(P[i] + r * e - V[t[c]])
                        if best is None or dd < best[0]:
                            best = (dd, corner[i0, pc] * (1 - r) + corner[i1, pc] * r)
                if best is None:
                    break
                far += best[0]
                tri.append(best[1])
            if len(tri) == 3:
                fits.append((far, np.array(tri)))
        assert fits, "找不到三角形的 UV"
        out[k] = min(fits, key=lambda q: q[0])[1]
    return out, direct / len(GF)


def flatten(V, F, uv0):
    """把領子攤平（cm）。uv0＝照格子排的大概位置（cm），當起點和方向。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import factorized
    p = V[F]
    e1 = p[:, 1] - p[:, 0]
    l1 = np.linalg.norm(e1, axis=1)
    x2 = ((p[:, 2] - p[:, 0]) * e1).sum(1) / l1
    y2 = np.linalg.norm(np.cross(e1, p[:, 2] - p[:, 0]), axis=1) / l1
    loc = np.zeros((len(F), 3, 2))
    loc[:, 1, 0], loc[:, 2, 0], loc[:, 2, 1] = l1, x2, y2
    a = uv0[F]
    if np.median(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])) < 0:      # 三角形順序跟格子相反
        loc[:, 2, 1] *= -1
    cot = np.zeros((len(F), 3))
    for c in range(3):
        u, w = loc[:, (c + 1) % 3] - loc[:, c], loc[:, (c + 2) % 3] - loc[:, c]
        cot[:, c] = np.clip((u * w).sum(1) / np.maximum(np.abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]), 1e-6), 0.05, 20)
    n = len(V)
    I, J, W, D, T = [], [], [], [], []
    for c in range(3):
        i, j = (c + 1) % 3, (c + 2) % 3
        I.append(F[:, i]); J.append(F[:, j]); W.append(cot[:, c] / 2); D.append(loc[:, i] - loc[:, j]); T.append(np.arange(len(F)))
    I, J, W, D, T = map(np.concatenate, (I, J, W, D, T))
    L = coo_matrix((np.r_[W, W, -W, -W], (np.r_[I, J, I, J], np.r_[I, J, J, I])), (n, n)).tolil()
    L[0, 0] += 1e3
    solve, x = factorized(L.tocsc()), uv0.copy()
    for _ in range(200):
        S = np.zeros((len(F), 2, 2))
        np.add.at(S, T, W[:, None, None] * (x[I] - x[J])[:, :, None] * D[:, None, :])
        u, _, vh = np.linalg.svd(S)
        u[:, :, 1] *= np.sign(np.linalg.det(u @ vh))[:, None]
        r = np.einsum("nij,nj->ni", (u @ vh)[T], D) * W[:, None]
        b = np.zeros((n, 2))
        np.add.at(b, I, r); np.add.at(b, J, -r)
        b[0] += 1e3 * x[0]
        x = np.stack([solve(b[:, 0]), solve(b[:, 1])], 1)
    s = np.linalg.norm(x[I] - x[J], axis=1) / np.linalg.norm(D, axis=1)
    c0, c1 = x - x.mean(0), uv0 - uv0.mean(0)                              # 轉回水平
    u, _, vh = np.linalg.svd(c0.T @ c1)
    R = u @ np.diag([1, np.sign(np.linalg.det(u @ vh))]) @ vh
    return c0 @ R, s


def place(mask, w, h):
    """貼圖空位裡找一個放得下 w×h 像素的地方（左上角）。"""
    full = np.pad(np.cumsum(np.cumsum(mask.astype(np.int64), 0), 1), ((1, 0), (1, 0)))
    W, H = w + 2 * GAP, h + 2 * GAP
    s = full[H:, W:] - full[:-H, W:] - full[H:, :-W] + full[:-H, :-W]
    ok = np.argwhere(s == 0)
    if not len(ok):
        return None
    y, x = ok[0]
    return int(x) + GAP, int(y) + GAP


def position_map(V, F, uvc):
    """每個像素對到衣服上的哪一點（cm）。"""
    pos, has, fid = np.full((SIZE, SIZE, 3), np.nan, np.float32), np.zeros((SIZE, SIZE), bool), np.zeros((SIZE, SIZE), int)
    P = np.stack([uvc[..., 0], 1 - uvc[..., 1]], -1) * SIZE
    for k, (t, p) in enumerate(zip(F, P)):
        x0, y0 = np.maximum(np.floor(p.min(0)).astype(int) - 1, 0)
        x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int) + 2, SIZE)
        d = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1])
        if abs(d) < 1e-9:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1] + 0.5
        b = ((xx - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (yy - p[0, 1])) / d
        c = ((p[1, 0] - p[0, 0]) * (yy - p[0, 1]) - (xx - p[0, 0]) * (p[1, 1] - p[0, 1])) / d
        m = (b >= -0.02) & (c >= -0.02) & (b + c <= 1.02)
        pos[y0:y1, x0:x1][m] = (V[t[0]] + b[m][:, None] * (V[t[1]] - V[t[0]]) + c[m][:, None] * (V[t[2]] - V[t[0]]))
        has[y0:y1, x0:x1][m] = True
        fid[y0:y1, x0:x1][m] = k
    return pos, has, fid


def near(pts, V, F, step=0.02):
    """每個點到一片零件網格的距離。"""
    d2, _, c = igl.point_mesh_squared_distance(pts.astype(float), V, F)
    return np.sqrt(d2), c


def pieces(F):
    c = igl.facet_components(F)
    c = np.asarray(c[0] if isinstance(c, tuple) else c).ravel()
    return [F[c == k] for k in np.unique(c)]


def one(code, sz, out):
    name = f"{'' if code == 'z04' else code + '_'}{sz}"
    V, G, cvt, cft = groups(ROOT / "output" / "polo_collar" / f"alt_attach_{name}_nocut.obj")
    base = SP / "_polo_nocut" / code / sz
    vn, fn = plain(base / f"{code}_{sz}.obj")
    loop = np.array(json.loads((base / "neck_loop.json").read_text(encoding="utf-8"))["loop"])
    box, vt, fv, ft = find_box(code, sz, fn)
    GF, CF = G["garment"], G.get("collar", np.zeros((0, 3), np.int64))
    ub, direct = body_uv(V, GF, CF, vn, fn, loop, fv, ft, vt)

    # 縫線貼圖：沿用原本那套（舊領子那幾塊之後清掉）
    import seam_trim
    if code in COLLAR_RIB:
        seam_trim.RIB_PITCH_CM = COLLAR_RIB[code][0]      # 袖口、下襬的羅紋跟領子一樣寬
    if code in SWEATER:
        seam_trim.STITCHED = ()
    with tempfile.TemporaryDirectory() as tmp:
        sewn = Path(tmp) / "g.obj"
        igl.write_triangle_mesh(str(sewn), vn[:fv.max() + 1], fv)   # 剪領口多出來的切點不要
        design = next(iter(sorted(box.glob("design*.yaml"))), None) if not len(CF) else None
        seam_trim.main(str(sewn), str(box), tmp, SIZE, str(design) if design else None)
        color = np.asarray(Image.open(Path(tmp) / "seam_color.png").convert("RGB")).astype(float) / 255
        normal = np.asarray(Image.open(Path(tmp) / "seam_normal.png").convert("RGB")).astype(float) / 255
    e3 = np.linalg.norm(V[GF[:, 0]] - V[GF[:, 1]], axis=1)
    cm = float(np.median(e3 / np.maximum(np.linalg.norm(ub[:, 0] - ub[:, 1], axis=1) * SIZE, 1e-9)))
    im = Image.new("L", (SIZE, SIZE))
    d = ImageDraw.Draw(im)
    for t in ub:
        d.polygon([(u * SIZE, (1 - w) * SIZE) for u, w in t], fill=255)
    body = np.asarray(im) > 0
    color[~ndimage.binary_dilation(body, iterations=4)] = GRAY
    normal[~ndimage.binary_dilation(body, iterations=4)] = (0.5, 0.5, 1.0)

    info, uvs, faces = {}, [ub], [GF]
    if len(CF):
        # 襯衫領座的兩端在前中心接成一圈：從那裡剪開（跨過去的三角形，另一端的點複製一份）才攤得平
        u = cvt[cft][..., 0]
        far = (np.ptp(u, axis=1) > 0.5)[:, None] & (u < 0.25)
        key = CF + far * len(V)
        ids, lf = np.unique(key, return_inverse=True)
        lf = lf.reshape(-1, 3)
        uv0 = np.zeros((len(ids), 2))
        uv0[lf.ravel()] = np.stack([u + far, cvt[cft][..., 1]], -1).reshape(-1, 2)
        L = np.linalg.norm(np.diff(V[loop_cols(V, CF, GF)], axis=0), axis=1).sum()
        uv0 *= [L, 10.0]
        flat, st = flatten(V[ids % len(V)], lf, uv0)
        # 正反面跟衣身一樣（法線貼圖才不會反過來）
        s = lambda q: np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])   # noqa: E731
        same = turn_sign(GF, CF)
        if np.sign(np.median(s(flat[lf]))) * same != np.sign(np.median(s(ub))):
            flat[:, 0] *= -1
        px = flat / cm
        px -= px.min(0)
        w, h = np.ceil(px.max(0)).astype(int)
        busy = ndimage.binary_dilation(body, iterations=2)
        at = place(busy, w, h)
        if at is None:                 # 橫的放不下 → 轉 90°（布紋方向會跟衣身差 90°，條紋、格紋的布要注意）
            px = np.stack([px[:, 1].max() - px[:, 1], px[:, 0]], 1)
            w, h = h, w
            at = place(busy, w, h)
            info["領子轉 90°"] = True
        if at is None:
            raise SystemExit("貼圖沒有空位放領子")
        x, y = at
        cu = np.stack([(px[:, 0] + x) / SIZE, 1 - (h - px[:, 1] + y) / SIZE], 1)
        uvs.append(cu[lf])
        faces.append(CF)
        info["領子攤平"] = {"cm": [round(w * cm, 1), round(h * cm, 1)], "拉伸 5%～95%": [round(float(t), 3) for t in np.percentile(st, [5, 95])]}
    uvc, F = np.concatenate(uvs), np.concatenate(faces)

    # 門襟、車縫線、扣子：照 3D 位置畫
    # （只畫在前面：後片比前片長，門襟最下面那排會落到後片上）
    nz = np.concatenate([np.cross(V[t_[:, 1]] - V[t_[:, 0]], V[t_[:, 2]] - V[t_[:, 0]])[:, 2] * g for t_, g in zip(faces, (1, turn_sign(GF, CF) if len(CF) else 1))])
    mid = V[F].mean(1)
    nz *= np.sign(np.median(nz[:len(GF)] * np.sign(mid[:len(GF), 2] - np.median(mid[:len(GF), 2]))))
    pos, has, fid = position_map(V, F, uvc)
    fwd = nz[fid[has]] > 0
    ij = np.argwhere(has)
    pts = pos[has]
    shade, hgt = np.ones(len(pts)), np.zeros(len(pts))
    if len(CF) and code in COLLAR_RIB:   # 高領：直的羅紋繞一圈（照領子格子的橫向位置算，翻折的外層跟內層對齊）；跟衣身的接縫一條溝；頂端、外層下緣是收邊、沒有車縫線
        pitch, deep = COLLAR_RIB[code]
        uv_, on, _ = position_map(np.c_[uv0 / [L, 10.0], np.zeros(len(uv0))], lf, uvs[1])
        k = (ij[:, 0], ij[:, 1])
        on = on[k]
        rib = 0.5 + 0.5 * np.cos(2 * np.pi * np.round(L / pitch) * uv_[k][on][:, 0])
        # 毛衣：平均亮度 0.945＝fabric.py 認得的「這裡是羅紋」（針目畫淡、羅紋加深）；棉 T 直接畫淡淡的
        shade[on] *= (0.945 + 0.05 * deep * (rib - 0.5)) if code in SWEATER else (0.98 + 0.05 * deep * (rib - 0.5))
        hgt[on] += 0.5 * deep * rib
        sm = V[loop_cols(V, CF, GF)]
        sm = np.vstack([sm, sm[:1]])
        q = np.concatenate([sm[:-1] + r * (sm[1:] - sm[:-1]) for r in np.linspace(0, 1, 60)])
        de = cKDTree(q).query(pts)[0]
        shade -= 0.22 * np.exp(-(de / 0.10) ** 2)
        hgt -= 0.8 * np.exp(-(de / 0.10) ** 2)
    elif len(CF):          # 領子外緣：反摺的圓邊＋離邊 0.5 cm 一條車縫
        b = igl.boundary_facets(CF)
        b = np.asarray(b[0] if isinstance(b, tuple) else b)
        nk = np.intersect1d(CF, GF)
        b = b[~np.isin(b, nk).all(1)]
        q = np.concatenate([V[b[:, 0]] + r * (V[b[:, 1]] - V[b[:, 0]]) for r in np.linspace(0, 1, 60)])
        on = np.asarray(island(uvs[1]))[ij[:, 0], ij[:, 1]]
        de = np.full(len(pts), 99.0)
        de[on] = cKDTree(q).query(pts[on])[0]
        shade -= 0.15 * np.exp(-((de - 0.05) / 0.1) ** 2)
        hgt -= 0.6 * np.exp(-((de - 0.05) / 0.12) ** 2)
        m = np.abs(de - 0.5) < THREAD
        shade[m] *= 0.80
        hgt -= 0.35 * np.exp(-((de - 0.5) / 0.06) ** 2)
    else:                # 亨利領：領口往下 2 cm 的羅紋（同 rib_neck.py），一條一條直的，下緣一條接縫
        ring = max((np.array(q) for q in igl.all_boundary_loop(GF)), key=lambda q: V[q, 1].mean())
        a, b = V[ring], V[np.roll(ring, -1)]
        r = np.linspace(0, 1, 40, endpoint=False)[None, :, None]
        q = (a[:, None] + r * (b - a)[:, None]).reshape(-1, 3)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        de, k = cKDTree(q).query(pts)
        m = de < 2.0
        rib = 0.5 + 0.5 * np.cos(2 * np.pi * arc[k] / 0.3)
        shade[m] *= 0.80 + 0.20 * rib[m]
        hgt[m] += 0.35 + 0.5 * rib[m]
        shade -= 0.30 * np.exp(-((de - 2.0) / 0.07) ** 2)
        hgt -= 0.9 * np.exp(-((de - 2.0) / 0.08) ** 2)
    # 只看前面、離門襟近的像素
    if len(G.get("placket", [])) and code != "c01":      # c01 的 placket 是口袋布，邊線在下面的 stitch 畫
        pf = G["placket"]
        c = V[np.unique(pf)]
        sel = np.flatnonzero(fwd & (np.abs(pts - c.mean(0)) < np.ptp(c, axis=0) / 2 + 1.5).all(1))
        dp, _ = near(pts[sel], V, pf)
        b = igl.boundary_facets(pf)
        b = np.asarray(b[0] if isinstance(b, tuple) else b)
        q = np.concatenate([V[b[:, 0]] + r * (V[b[:, 1]] - V[b[:, 0]]) for r in np.linspace(0, 1, 40)])
        de = np.sqrt(np.maximum(cKDTree(q).query(pts[sel])[0] ** 2 - np.minimum(dp, 0.12) ** 2, 0))
        ok = dp < 1.0
        shade[sel] -= np.where(ok, 0.26 * np.exp(-(de / 0.10) ** 2), 0)
        hgt[sel] -= np.where(ok, 1.0 * np.exp(-(de / 0.12) ** 2), 0)
        hgt[sel] += np.where(dp < 0.3, 0.3, 0)
    if len(G.get("stitch", [])):
        sf = G["stitch"]
        c = V[np.unique(sf)]
        sel = np.flatnonzero(fwd & ((pts > c.min(0) - 1) & (pts < c.max(0) + 1)).all(1))
        dp, _ = near(pts[sel], V, sf)
        m = dp < 0.19
        if code == "c01":      # 口袋是直線縫的：照 3D 投影會跟著皺褶歪 → 每條短線在版片上拉直重畫
            for pc in pieces(sf):
                if np.ptp(V[np.unique(pc)], axis=0).max() > 20:      # 前襟邊線不動
                    continue
                on_ = near(pts[sel], V, pc)[0] < 0.19
                if on_.sum() < 20:
                    continue
                m &= ~on_
                xy = ij[sel].astype(float)
                c0 = xy[on_].mean(0)
                ax = np.linalg.svd(xy[on_] - c0, full_matrices=False)[2][0]
                r = (xy[on_] - c0) @ ax
                t_, o_ = (xy - c0) @ ax, (xy - c0) @ np.array([-ax[1], ax[0]])
                dst_line = (t_ >= r.min()) & (t_ <= r.max()) & (np.abs(o_) * cm < 0.07)
                shade[sel[dst_line]] *= 0.80
                hgt[sel[dst_line]] -= 0.4
        shade[sel[m]] *= 0.80
        hgt[sel[m]] -= 0.3
    im_c, im_h = np.ones((SIZE, SIZE)), np.zeros((SIZE, SIZE))
    im_c[has], im_h[has] = shade, hgt
    dst = next(ALT.glob(f"{code}{sz}nc_*"))
    cloth = next((h for w, h in CLOTH.items() if w in dst.name.split("_")), None)
    cloth = GRAY if cloth is None else np.array([int(cloth[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    color = np.clip(color / GRAY * cloth * im_c[..., None], 0, 1)
    parts = []
    for pc in pieces(G["buttons"]) if len(G.get("buttons", [])) else []:
        p = V[np.unique(pc)]
        c = p.mean(0)
        r = np.linalg.norm(p - c, axis=1).max()
        u, _, vh = np.linalg.svd(p - c)
        n = vh[2]
        sel = np.flatnonzero(fwd & (np.linalg.norm(pts - c, axis=1) < r + 0.5))
        q = pts[sel] - c
        q -= (q @ n)[:, None] * n
        dr = np.linalg.norm(q, axis=1)
        e1, e2 = vh[0], vh[1]
        hole = np.min([np.linalg.norm(np.stack([q @ e1, q @ e2], 1) - 0.27 * r * np.array(s), axis=1) for s in ((1, 1), (1, -1), (-1, 1), (-1, -1))], 0) < 0.11 * r
        inb = dr < r
        k = (ij[sel, 0], ij[sel, 1])
        lum = np.where(hole, 0.45, np.where(np.abs(dr - 0.78 * r) < 0.07 * r, 0.86, 1.0))
        base_c = np.array(BUTTON[code]) if code in BUTTON else None
        col = (base_c * lum[:, None]) if base_c is not None else color[k] * 0.62 * lum[:, None]
        soft = np.clip(1 - 0.35 * np.exp(-((dr - r) / 0.12) ** 2), 0, 1)[:, None]      # 扣子邊的影子
        color[k] = np.where(inb[:, None], col, color[k] * soft)
        im_h[k] = np.where(inb, 1.2 - 0.8 * hole, im_h[k])
        parts.append([round(float(t), 2) for t in c])
    gy, gx = np.gradient(ndimage.gaussian_filter(im_h, 0.7), cm)
    nr = normal * 2 - 1
    nz = np.maximum(nr[..., 2], 0.05)
    m = np.dstack([nr[..., 0] / nz - 0.16 * gx * has, nr[..., 1] / nz + 0.16 * gy * has, np.ones_like(gx)])
    m /= np.linalg.norm(m, axis=2, keepdims=True)

    # 跟引擎用的 OBJ 對三角形、角的順序
    ev, ef = plain(dst / f"{dst.name}.obj")
    order = np.unique(F)
    new = np.full(len(V), -1)
    new[order] = np.arange(len(order))
    ff = new[F]
    assert len(ev) == len(order) and np.array_equal(np.sort(ef, 1), np.sort(ff, 1)), "跟引擎的網格對不上"
    dv = (ev * 100 - V[order])
    assert np.abs(dv - dv.mean(0)).max() < 0.01, "跟引擎的網格位置不同"
    col = np.array([[list(a).index(t) for t in e] for a, e in zip(ff.tolist(), ef.tolist())])
    uvc = np.take_along_axis(uvc, col[..., None], 1)
    flat_uv, inv = np.unique(np.round(uvc.reshape(-1, 2), 6), axis=0, return_inverse=True)
    out = Path(out) / dst.name
    out.mkdir(parents=True, exist_ok=True)
    if out.resolve() != dst.resolve():
        for p in dst.glob("*.obj"):
            shutil.copy(p, out / p.name)
    Image.fromarray((color * 255).round().astype(np.uint8)).save(out / f"{dst.name}_color.png")
    Image.fromarray(((m * 0.5 + 0.5) * 255).round().astype(np.uint8)).save(out / f"{dst.name}_normal.png")
    (out / f"{dst.name}_uv.json").write_text(json.dumps({
        "vt": flat_uv.tolist(), "ft": inv.reshape(-1, 3).tolist(),
        "note": "ft[k] 是 OBJ 第 k 個面三個角的 UV 編號（順序同 OBJ 的 f 行）；UV 原點左下、v 往上（同 OBJ 慣例）",
        "color": f"{dst.name}_color.png", "normal": f"{dst.name}_normal.png", "normal_space": "切線空間（OpenGL，+y 往上）",
    }), encoding="utf-8")
    r3 = np.linalg.norm(ev[ef[:, 0]] - ev[ef[:, 1]], axis=1) * 100
    r2 = np.linalg.norm(uvc[:, 0] - uvc[:, 1], axis=1) * SIZE * cm
    q = r3 > 0.3
    info.update({"衣身直接對回版片 %": round(100 * direct, 2), "3D／貼圖長度比 1%～99%": [round(float(t), 2) for t in np.percentile(r3[q] / np.maximum(r2[q], 1e-6), [1, 99])],
                 "扣子": len(parts), "版片": box.name})
    print(dst.name, json.dumps(info, ensure_ascii=False), flush=True)


def loop_cols(V, CF, GF):
    """領子縫線上的點照順序排（從一端走到另一端）。"""
    b = igl.boundary_facets(CF)
    b = np.asarray(b[0] if isinstance(b, tuple) else b)
    s = set(np.intersect1d(CF, GF).tolist())
    nb = {}
    for a, c in b.tolist():
        if a in s and c in s:
            nb.setdefault(a, []).append(c)
            nb.setdefault(c, []).append(a)
    cur = next((a for a in nb if len(nb[a]) == 1), next(iter(nb)))
    out, prev = [cur], None
    while True:
        n = [t for t in nb[cur] if t != prev and t not in out]
        if not n:
            return np.array(out)
        prev, cur = cur, n[0]
        out.append(cur)


def turn_sign(GF, CF):
    """衣身和領子的三角形繞向一不一樣：共用的縫線邊，方向相反＝一樣（+1），方向相同＝相反（-1）。"""
    e = {(int(t[i]), int(t[(i + 1) % 3])) for t in GF for i in range(3)}
    n = [((int(t[i]), int(t[(i + 1) % 3])) in e, (int(t[(i + 1) % 3]), int(t[i])) in e) for t in CF for i in range(3)]
    return 1 if sum(b for _, b in n) >= sum(a for a, _ in n) else -1


def island(uvc):
    im = Image.new("L", (SIZE, SIZE))
    d = ImageDraw.Draw(im)
    for t in uvc:
        d.polygon([(u * SIZE, (1 - w) * SIZE) for u, w in t], fill=255)
    return ndimage.binary_dilation(np.asarray(im) > 0, iterations=2)


def rebuild_z04(sz):
    """z04 新領子的衣身（_polo_base/u-0.35）縫合時的中間檔被後來的蓋掉了：用留下的版型、打版身體重新切一次版片（不縫）。
    網格切出來一樣，只有縫線上的點編號順序不同（縫線的順序每次執行會變）→ 照旁邊的點對回原本的編號，存成 specb_z04_<號>_neck-0.35。"""
    src = SP / "_polo_base" / "u-0.35"
    d = src / "z04" / sz
    sys.path[:0] = [str(ROOT / "flows" / "body_fit"), str(ROOT / "flows" / "size_chart")]
    import yaml
    import design_to_mesh as dm
    import spec_batch  # noqa: F401  註冊落肩版型
    x, f = plain(d / f"z04_{sz}.obj")
    seg0 = (d / "segmentation.txt").read_text().splitlines()
    rec = json.loads((d / "量測.json").read_text(encoding="utf-8"))
    design = yaml.safe_load((d / "design.yaml").read_text(encoding="utf-8"))["design"]
    os.chdir(dm.GC_ROOT)
    name = f"specb_z04_{sz}_neck-0.35"
    _, _, p = dm.generate(design, src / "_bodies" / f"z04_{sz}.yaml", name, resolution=rec["頂點間距cm"])
    folder = p.g_box_mesh.parent
    seg = (folder / f"{name}_sim_segmentation.txt").read_text().splitlines()[:len(x)]
    _, g = plain(p.g_box_mesh)
    assert len(g) == len(f), "重新切的版片面數不同"
    # 不在縫線上的點編號一樣；縫線上的點照「旁邊是哪些已知的點」對
    to = {i: i for i in range(len(x)) if not seg0[i].startswith("stitch") and seg0[i] == seg[i]}
    done0 = {i for i in to}
    for _ in range(30):
        def sig(F, known, tr):
            nb = {}
            for t in F.tolist():
                for a in t:
                    if a not in known:
                        nb.setdefault(a, set()).update(tr.get(b, b) for b in t if b != a and b in known)
            return nb
        A, B = sig(g, to, to), sig(f, done0, {})
        inv = {}
        for a, s in B.items():
            inv.setdefault(frozenset(s), []).append(a)
        n0 = len(to)
        for a, s in A.items():
            c = inv.get(frozenset(s), [])
            if s and len(c) == 1:
                to[a] = c[0]
        done0 = set(to.values())
        if len(to) == n0 or len(to) == len(x):
            break
    P = np.array([to.get(i, -1) for i in range(len(x))])
    ok = (P >= 0).all() and set(map(tuple, np.sort(P[g], 1).tolist())) == set(map(tuple, np.sort(f, 1).tolist()))
    print(f"z04 {sz}：{len(to)}／{len(x)} 個點對上，三角形完全一樣：{ok}")
    if not ok:
        raise SystemExit("對不回去，沒有存")
    lines, vs = p.g_box_mesh.read_text().splitlines(), []
    vs = [ln for ln in lines if ln.startswith("v ")]
    re_v = [None] * len(vs)
    for i, ln in enumerate(vs):
        re_v[P[i]] = ln
    out, k = [], 0
    for ln in lines:
        if ln.startswith("v "):
            out.append(re_v[k])
            k += 1
        elif ln.startswith("f "):
            t = [q.split("/") for q in ln.split()[1:]]
            out.append("f " + " ".join("/".join([str(P[int(q[0]) - 1] + 1)] + q[1:]) for q in t))
        else:
            out.append(ln)
    p.g_box_mesh.write_text("\n".join(out) + "\n")
    s2 = [""] * len(x)
    for i, s in enumerate(seg):
        s2[P[i]] = s
    (folder / f"{name}_sim_segmentation.txt").write_text("\n".join(s2) + "\n")
    lp = folder / f"{name}_vertex_labels.yaml"
    lab = yaml.safe_load(lp.read_text())
    lp.write_text(yaml.safe_dump({k: [int(P[i]) for i in v] for k, v in lab.items()}))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "--rebuild-z04":
        if len(sys.argv) > 2:
            rebuild_z04(sys.argv[2])
        else:                              # 每個尺碼各開一個程式（袖籠設定是讀環境變數，要在載入前設好）
            env = {**os.environ, "DROP_ARMHOLE_SCALE": "1.2"}
            ps = [subprocess.Popen([sys.executable, __file__, "--rebuild-z04", s], env=env) for s in ("S", "M", "L")]
            sys.exit(max(p.wait() for p in ps))
    else:
        for s_ in sys.argv[2].split(","):
            one(sys.argv[1], s_, sys.argv[3] if len(sys.argv) > 3 else ALT)
