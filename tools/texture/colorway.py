# -*- coding: utf-8 -*-
r"""自動上色第 1 步（2026-12-26）：白平衡＋撞色。一張商品照 → 每個部位的布色，判斷哪些部位撞色。

  1 白平衡：商品照的背景通常是白、淺灰（中性色）。量照片外框一圈的背景色，
           背景亮、只是淡淡的偏色 → 在線性 RGB 裡把背景校正成中性灰（von Kries），整張照片一起校正。
           不校正（寫原因）：背景太暗（常是故意的色調）、背景本身是彩色的、外框顏色不一致（不是單色背景）。
  2 分部位：用 DeepFashion2 的 25 個關鍵點（garment_keypoints.py）把衣服切成
           身體、領子、門襟、左右袖、左右袖口、下襬；每個部位只取衣服遮罩裡的像素。
  3 取色：每個部位在 Lab 分 4 群（亮度權重小一點，影子不會被當成另一種顏色），亮面暗面距離近的合成一群，
           最大那群＝這個部位的布色（亮度取第 60 百分位，避開皺褶的影子；同 auto_fabric.color）。
  4 判斷：部位顏色和身體顏色的色差 ΔE2000：
           < SAME_DE → 同色；≥ DIFF_DE 且像素夠多 → 撞色；中間 → 不確定（問商家）
           另外看部位裡「跟身體差很多的那群」佔多少：佔 15～50% → 可能是滾邊、細條（不確定，問商家）
           陰影：部位裡「色度跟身體一樣、只是比較暗」的那幾群當陰影、不算顏色（光只改亮度、不改 r:g:b 比例）；
           顏色從剩下照到光的部分取（佔 LIT_MIN 以上才算）；身體是黑白灰時不用（色度分不出陰影和深色布）。
           同色系深一號的布也會被當陰影 → 陰影佔一半以上時問商家
           模特兒照：膚色像素不算（衣服本身是膚色的除外）；袖子的關鍵點不合理（落在身體裡、兩邊大小差很多）→ 那邊當看不到
  限制：關鍵點用 DeepFashion2 短袖上衣的模型，平拍照準；模特兒照常跑掉，長袖衣服更不準（袖子判斷不可靠）
  5 上到衣服（part_image）：在 3D 網格上找開口（領口、袖口、下襬），UV 每個像素依「離開口多遠」分部位
           （領子＝離領口 BAND_CM 內，同 neck_trim 的羅紋帶；袖口、下襬＝離開口 HEM_CM 內，同 seam_trim 反摺車縫），
           袖子＝離身體中線遠的 UV 島（同 fabric.py）。照片左邊＝穿的人的右手＝網格 x < 0。背面跟著正面同一個部位。
           fabric.py --colorway <json> 會照這張圖每個部位用自己的顏色；判斷不是「撞色」的部位用身體的顏色。
輸入：照片、衣服遮罩（白＝衣服；SCHP、SAM 或 GrabCut 都可以）、關鍵點 JSON（[[x, y, 信心], …] × 25）
輸出：<輸出資料夾>/<照片名>_colorway.json、_colorway.png（檢查圖）
跑法（只要 numpy、scipy、opencv、Pillow；遮罩和關鍵點要先用 sam_masks.py、garment_keypoints.py 做好）：
    .venv\Scripts\python tools\texture\colorway.py <照片> [--mask <遮罩.png>] [--kp <關鍵點.json>] [--out <資料夾>]
    沒給 --mask、--kp 時找照片旁邊的 <照片名>_garment.png、<照片名>_keypoints.json（sam_masks.py、garment_keypoints.py 的檔名）
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

BORDER = 0.05        # 照片外框幾成當背景樣本
BG_COLORFUL = 18.0   # 背景色度（Lab 的 √(a²+b²)）超過這個＝彩色背景，不校正
BG_NEUTRAL = 1.5     # 背景色度低於這個＝本來就是中性色，不用校正
BG_SPREAD = 12.0     # 外框顏色的離散（Lab 距離的中位數）超過這個＝不是單色背景，不校正
GAIN_MAX = 1.35      # 每個顏色通道最多放大／縮小幾倍
BG_BRIGHT = 70.0     # 背景亮度（Lab L）低於這個不校正：深色背景常是故意調的色調，打光也跟衣服不同（test_white 深紫灰背景，校正後白 T 變綠）
SAME_DE, DIFF_DE = 6.0, 12.0
PART_SHARE = (0.15, 0.50)   # 部位裡跟身體差很多的那群佔多少算「可能有滾邊」
MIN_PX = 150         # 部位至少幾個像素才判斷
SHADOW_CHROMA = 0.06 # 陰影：線性 RGB 的色度（r,g,b 各除以總和）跟身體差不到這麼多、只是比較暗 → 同一塊布照到比較少光
LIT_MIN = 0.05       # 扣掉陰影後，照到光的部分至少佔這麼多才用它的顏色，不然當同一塊布
SHADOW_MIN_C = 8.0   # 身體的彩度（Lab √(a²+b²)）至少這麼多才用陰影規則：黑白灰的色度都一樣，分不出陰影和深色布
SOLID_SHARE = 0.70   # 身體的主色佔不到這麼多＝不是素色（條紋、印花），撞色交給花紋那一步
MASK_COVER = 0.80    # 遮罩蓋住關鍵點圍出的身體不到這麼多＝遮罩切錯（例如切到背景），改用 GrabCut 從關鍵點重切
PARTS = ("body", "collar", "placket", "sleeve_l", "sleeve_r", "cuff_l", "cuff_r", "hem")
NAMES = {"body": "身體", "collar": "領子", "placket": "門襟", "sleeve_l": "左袖", "sleeve_r": "右袖",
         "cuff_l": "左袖口", "cuff_r": "右袖口", "hem": "下襬"}


# ---------- 顏色 ----------
def to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def lab(rgb):
    """sRGB 0～1 → Lab（OpenCV，float 輸入時 L 0～100）。"""
    a = np.asarray(rgb, np.float32)
    return cv2.cvtColor(a.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(a.shape)


def lab2rgb(L):
    a = np.asarray(L, np.float32)
    return np.clip(cv2.cvtColor(a.reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(a.shape), 0, 1)


def de2000(l1, l2):
    """CIEDE2000 色差（Sharma 2005 的公式）。"""
    L1, a1, b1 = np.asarray(l1, float).T
    L2, a2, b2 = np.asarray(l2, float).T
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cm = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p, h2p = np.degrees(np.arctan2(b1, a1p)) % 360, np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    dh = np.where(C1p * C2p == 0, 0, np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh)))
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lpm, Cpm = (L1 + L2) / 2, (C1p + C2p) / 2
    hs = h1p + h2p
    hpm = np.where(C1p * C2p == 0, hs, np.where(np.abs(h1p - h2p) <= 180, hs / 2, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)))
    T = (1 - 0.17 * np.cos(np.radians(hpm - 30)) + 0.24 * np.cos(np.radians(2 * hpm))
         + 0.32 * np.cos(np.radians(3 * hpm + 6)) - 0.20 * np.cos(np.radians(4 * hpm - 63)))
    dtheta = 30 * np.exp(-(((hpm - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cpm ** 7 / (Cpm ** 7 + 25.0 ** 7))
    Sl = 1 + 0.015 * (Lpm - 50) ** 2 / np.sqrt(20 + (Lpm - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cpm, 1 + 0.015 * Cpm * T
    Rt = -np.sin(np.radians(2 * dtheta)) * Rc
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


def hexs(rgb):
    return "#%02X%02X%02X" % tuple(int(round(t * 255)) for t in np.clip(rgb, 0, 1))


# ---------- 1 白平衡 ----------
def white_balance(rgb, mask):
    """回傳 (校正後的照片, 資訊)。只用外框一圈、而且不在衣服附近的像素當背景。"""
    h, w = mask.shape
    b = max(4, int(BORDER * min(h, w)))
    frame = np.zeros_like(mask)
    frame[:b], frame[-b:], frame[:, :b], frame[:, -b:] = True, True, True, True
    near = ndimage.binary_dilation(mask, iterations=max(3, b // 2))
    bg = frame & ~near
    info = {"背景像素": int(bg.sum())}
    if bg.sum() < 200:
        return rgb, {**info, "校正": False, "原因": "外框幾乎都是衣服，量不到背景"}
    L = lab(rgb[bg])
    med = np.median(L, 0)
    spread = float(np.median(np.linalg.norm(L - med, axis=1)))
    chroma = float(np.hypot(med[1], med[2]))
    bg_rgb = lab2rgb(med)
    info.update({"背景顏色": hexs(bg_rgb), "背景色度": round(chroma, 1), "背景離散": round(spread, 1)})
    if spread > BG_SPREAD:
        return rgb, {**info, "校正": False, "原因": "外框顏色不一致（不是單色背景）"}
    if med[0] < BG_BRIGHT:
        return rgb, {**info, "校正": False, "原因": f"背景太暗（亮度 {med[0]:.0f}），可能是故意的色調"}
    if chroma > BG_COLORFUL:
        return rgb, {**info, "校正": False, "原因": "背景本身是彩色的"}
    if chroma < BG_NEUTRAL:
        return rgb, {**info, "校正": False, "原因": "背景已經是中性色"}
    lin = to_linear(np.median(rgb[bg], 0))
    gain = np.clip(lin.mean() / np.maximum(lin, 1e-4), 1 / GAIN_MAX, GAIN_MAX)
    out = to_srgb(to_linear(rgb) * gain)
    after = lab(np.median(out[bg], 0))
    return out, {**info, "校正": True, "增益 RGB": [round(float(g), 3) for g in gain],
                 "校正後背景色度": round(float(np.hypot(after[1], after[2])), 1)}


# ---------- 2 分部位 ----------
def poly_mask(shape, pts):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(pts, float)).astype(np.int32)], 1)
    return m.astype(bool)


def near_line(shape, pts, r):
    m = np.zeros(shape, np.uint8)
    cv2.polylines(m, [np.round(np.asarray(pts, float)).astype(np.int32)], False, 1, thickness=max(1, int(round(2 * r))))
    return m.astype(bool)


def regions(mask, kp):
    """DeepFashion2 短袖上衣 25 點（0 起算）：0 後領中心、1～5 領口（左頸側→前中心 3→右頸側）、
    6／24 肩、7／23 袖外緣中間、8／22 袖口外側、9／21 袖口內側、10／20 袖下、11／19 腋下、13／17 腰側、14／16 下襬角、15 下襬中心。
    左右以照片為準（l＝照片左邊）。"""
    k = np.asarray(kp, float)[:, :2]
    sh = mask.shape
    neck_w = float(np.linalg.norm(k[5] - k[1]))
    height = float(k[15, 1] - k[3, 1])
    neck = k[[1, 2, 3, 4, 5]]
    # 只取領口線兩側一條帶：領口裡面那塊在平拍照是後片內側、在模特兒照是脖子，都不是領子
    collar = near_line(sh, np.vstack([neck, k[[5, 0, 1]]]), 0.16 * neck_w)
    x3, y3 = k[3]
    xx, yy = np.meshgrid(np.arange(sh[1]), np.arange(sh[0]))
    placket = (np.abs(xx - x3) < 0.07 * neck_w) & (yy > y3) & (yy < y3 + 0.75 * neck_w)
    torso = poly_mask(sh, np.vstack([k[6], neck, k[24], k[19], k[17], k[16], k[15], k[14], k[13], k[11]]))
    hem = near_line(sh, k[[14, 15, 16]], 0.05 * height) & torso
    out, bad = {}, []
    area = {}
    for s, (a, b, c, d, e, f) in (("l", (6, 7, 8, 9, 10, 11)), ("r", (24, 23, 22, 21, 20, 19))):
        area[s] = poly_mask(sh, k[[a, b, c, d, e, f]])
    for s, (a, b, c, d, e, f) in (("l", (6, 7, 8, 9, 10, 11)), ("r", (24, 23, 22, 21, 20, 19))):
        sleeve = area[s]
        o = area["r" if s == "l" else "l"]
        # 關鍵點跑掉（模特兒照常見：袖子的點落在胸口）：袖子一半以上在身體裡、或比另一邊小很多 → 這邊當看不到
        if sleeve.sum() == 0 or (sleeve & torso).sum() > 0.5 * sleeve.sum() or sleeve.sum() < 0.35 * o.sum():
            bad.append(s)
            sleeve = np.zeros(sh, bool)
        cuff = near_line(sh, k[[c, d]], 0.22 * np.linalg.norm(k[c] - k[d])) & sleeve
        out[f"cuff_{s}"], out[f"sleeve_{s}"] = cuff, sleeve & ~cuff
    out.update(collar=collar, placket=placket & ~collar, hem=hem)
    out["body"] = torso & ~collar & ~placket & ~hem & ~out["sleeve_l"] & ~out["sleeve_r"]
    inner = ndimage.binary_erosion(mask, iterations=2)
    geo = {"領寬像素": round(neck_w, 1), "衣長像素": round(height, 1)}
    if bad:
        geo["關鍵點不合理的袖子"] = ["照片左邊" if b == "l" else "照片右邊" for b in bad]
    return {p: out[p] & inner for p in PARTS}, geo


def chroma(rgb):
    """線性 RGB 各通道佔總和的比例：光變強變弱（陰影）時不變，換成別的顏色才會變。"""
    l = to_linear(rgb)
    return l / max(float(l.sum()), 1e-6)


def cw_luma(rgb):
    return float(to_linear(rgb).mean())


def skin(rgb):
    """膚色像素（YCrCb 常用範圍）：模特兒照的脖子、手臂會混進領子、袖口。"""
    y = cv2.cvtColor((np.clip(rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2YCrCb).astype(int)
    return (y[..., 0] > 50) & (y[..., 1] >= 135) & (y[..., 1] <= 175) & (y[..., 2] >= 85) & (y[..., 2] <= 135)


def torso_poly(shape, kp):
    k = np.asarray(kp, float)[:, :2]
    return poly_mask(shape, k[[6, 1, 2, 3, 4, 5, 24, 19, 17, 16, 15, 14, 13, 11]])


def grabcut_from_kp(rgb, kp):
    """關鍵點圍出的身體（縮一點）＝一定是衣服；關鍵點外框放大 15% 以外＝一定是背景；中間交給 GrabCut。"""
    k = np.asarray(kp, float)[:, :2]
    sh = rgb.shape[:2]
    gc = np.full(sh, cv2.GC_PR_BGD, np.uint8)
    hull = poly_mask(sh, cv2.convexHull(k.astype(np.float32))[:, 0])
    span = int(0.15 * max(np.ptp(k[:, 0]), np.ptp(k[:, 1])))
    gc[~ndimage.binary_dilation(hull, iterations=max(span, 3))] = cv2.GC_BGD
    gc[hull] = cv2.GC_PR_FGD
    gc[ndimage.binary_erosion(torso_poly(sh, kp), iterations=max(3, span // 4))] = cv2.GC_FGD
    img = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)[..., ::-1].copy()
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, gc, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    m = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD))
    lab_, n = ndimage.label(m)
    return lab_ == 1 + int(np.argmax(np.bincount(lab_.ravel())[1:])) if n else m


def check_mask(rgb, mask, kp):
    """回傳 (遮罩, 資訊)。"""
    tp = torso_poly(mask.shape, kp)
    cover = float(mask[tp].mean()) if tp.any() else 0.0
    if cover >= MASK_COVER:
        return mask, {"來源": "給的遮罩", "蓋住身體 %": round(100 * cover)}
    m = grabcut_from_kp(rgb, kp)
    c2 = float(m[tp].mean())
    return m, {"來源": "GrabCut（給的遮罩切錯）", "給的遮罩蓋住身體 %": round(100 * cover), "蓋住身體 %": round(100 * c2)}


# ---------- 3 取色 ----------
def dominant(rgb_px):
    """回傳 (布色 sRGB, 布色 Lab, 每群 [(Lab, 佔比)])。"""
    p = lab(rgb_px)
    q = (p * [0.35, 1, 1]).astype(np.float32)
    K = min(4, len(q))
    _, lbl, _ = cv2.kmeans(q, K, None, (3, 30, 0.2), 3, cv2.KMEANS_PP_CENTERS)
    lbl = lbl.ravel()
    cen = np.array([np.median(q[lbl == i], 0) if (lbl == i).any() else [1e3] * 3 for i in range(K)])
    # 距離近的合成一群（同一塊布的亮面、暗面）
    group = list(range(K))
    for i in range(K):
        for j in range(i):
            if np.linalg.norm(cen[i] - cen[j]) < 9:
                group[i] = group[j]
    group = np.array(group)[lbl]
    groups = []
    for g in np.unique(group):
        sel = p[group == g]
        c = np.array([np.percentile(sel[:, 0], 60), *np.median(sel[:, 1:], 0)])
        groups.append((c, len(sel) / len(p)))
    groups.sort(key=lambda t: -t[1])
    return lab2rgb(groups[0][0]), groups[0][0], groups


# ---------- 4 判斷 ----------
def analyse(rgb, mask, kp):
    reg, geo = regions(mask, kp)
    res = {}
    body = reg["body"]
    if body.sum() < MIN_PX:
        body = mask
    b_rgb, b_lab, b_groups = dominant(rgb[body])
    sk = skin(rgb)
    if not skin(b_rgb[None, None])[0, 0]:      # 衣服本身不是膚色（米色、卡其）才排除膚色像素
        reg = {p: m & ~sk if p != "body" else m for p, m in reg.items()}
        geo["排除膚色像素"] = int(sum((m & sk).sum() for m in reg.values()))
    res["body"] = {"部位": NAMES["body"], "顏色": hexs(b_rgb), "像素": int(body.sum()), "判斷": "主色",
                   "主色佔比 %": round(100 * b_groups[0][1])}
    ask = []
    b_chroma = chroma(b_rgb)
    use_shadow = float(np.hypot(b_lab[1], b_lab[2])) >= SHADOW_MIN_C
    b_Y = float(cw_luma(b_rgb))

    def is_shadow(c_lab):
        r = lab2rgb(c_lab)
        return use_shadow and np.linalg.norm(chroma(r) - b_chroma) < SHADOW_CHROMA and cw_luma(r) < b_Y
    if b_groups[0][1] < SOLID_SHARE:
        res["body"]["判斷"] = "不是素色"
        for p in PARTS[1:]:
            res[p] = {"部位": NAMES[p], "像素": int(reg[p].sum()), "判斷": "略過（身體不是素色）"}
        return res, reg, geo, ask
    for p in PARTS[1:]:
        n = int(reg[p].sum())
        if n < MIN_PX:
            res[p] = {"部位": NAMES[p], "像素": n, "判斷": "看不到"}
            continue
        c_rgb, c_lab, groups = dominant(rgb[reg[p]])
        # 陰影：色度跟身體一樣、只是暗的那幾群不算顏色（領子內側、袖子下面）；剩下的重新算佔比
        dark = [bool(is_shadow(g[0]) and de2000(g[0][None], b_lab[None])[0] >= SAME_DE) for g in groups]
        shade = [g for g, d in zip(groups, dark) if d]
        lit = [g for g, d in zip(groups, dark) if not d]
        shadow_share = sum(g[1] for g in shade)
        if shade:
            tot = sum(g[1] for g in lit)
            # 扣掉陰影後剩下的就是這個部位照到光的布色（淺藍 POLO 的中藍領子：陰影佔 89%，照到光的只有 11%，但那才是領子的顏色）
            all_dark = tot < LIT_MIN or tot * n < MIN_PX
            if all_dark:                               # 幾乎全是陰影 → 同一塊布
                lit = [(b_lab, 1.0)]
            else:
                lit = sorted([(c, w / tot) for c, w in lit], key=lambda t: -t[1])
            groups = lit
            c_lab = groups[0][0]
            c_rgb = lab2rgb(c_lab)
        de = float(de2000(c_lab[None], b_lab[None])[0])
        far = sum(s for c, s in groups if de2000(c[None], b_lab[None])[0] >= DIFF_DE)
        if de >= DIFF_DE:
            verdict = "撞色"
        elif de < SAME_DE and far < PART_SHARE[0]:
            verdict = "同色"
        else:
            verdict = "不確定"
        r = {"部位": NAMES[p], "顏色": hexs(c_rgb), "像素": n, "ΔE": round(de, 1), "差很多的那群佔 %": round(100 * far), "判斷": verdict}
        if shade:
            r["當成陰影 %"] = round(100 * shadow_share)
            if shadow_share >= 0.5 and all_dark:
                ask.append(f"{NAMES[p]}幾乎都在陰影裡，判斷跟身體同一塊布；如果是深一號的同色系請改")
            elif shadow_share >= 0.5:
                ask.append(f"{NAMES[p]}大半在陰影裡（{round(100 * shadow_share)}%），顏色是從照到光的部分取的（{hexs(c_rgb)}）；不對的話請改")
        if verdict == "不確定":
            other = max((g for g in groups if de2000(g[0][None], b_lab[None])[0] >= DIFF_DE), key=lambda g: g[1], default=None)
            if other is not None:
                r["另一個顏色"] = hexs(lab2rgb(other[0]))
            ask.append(f"{NAMES[p]}是不是跟身體不同顏色（可能是滾邊或細條）？")
        res[p] = r
    # 左右袖、左右袖口：照片一邊被手擋住時，兩邊判斷不一樣 → 用像素多的那邊
    for a, b in (("sleeve_l", "sleeve_r"), ("cuff_l", "cuff_r")):
        va, vb = res[a].get("判斷"), res[b].get("判斷")
        if va != vb and "看不到" not in (va, vb):
            ask.append(f"{NAMES[a]}和{NAMES[b]}判斷不一樣（{va}／{vb}），兩邊是不是同一個顏色？")
    return res, reg, geo, ask


def figure(rgb0, rgb, reg, res, wb, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
    cols = {"body": (0.6, 0.6, 0.6), "collar": (0.9, 0.2, 0.2), "placket": (0.9, 0.6, 0.1), "sleeve_l": (0.2, 0.5, 0.9),
            "sleeve_r": (0.2, 0.7, 0.9), "cuff_l": (0.5, 0.2, 0.9), "cuff_r": (0.7, 0.3, 0.9), "hem": (0.2, 0.8, 0.3)}
    ov = rgb.copy()
    for p, m in reg.items():
        ov[m] = ov[m] * 0.45 + np.array(cols[p]) * 0.55
    fig = plt.figure(figsize=(16, 6.4))
    for j, (im, t) in enumerate(((rgb0, "原圖"), (rgb, "白平衡後" if wb["校正"] else f"沒有校正：{wb['原因']}"), (ov, "部位"))):
        ax = fig.add_axes([j * 0.25, 0.08, 0.24, 0.82])
        ax.imshow(np.clip(im, 0, 1))
        ax.set_title(t, fontsize=12)
        ax.axis("off")
    ax = fig.add_axes([0.76, 0.08, 0.23, 0.82])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(len(PARTS), 0)
    for i, p in enumerate(PARTS):
        r = res[p]
        if "顏色" in r:
            ax.add_patch(plt.Rectangle((0.0, i + 0.1), 0.18, 0.8, color=r["顏色"]))
        ax.add_patch(plt.Rectangle((0.2, i + 0.35), 0.04, 0.3, color=cols[p]))
        txt = f"{r['部位']}：{r['判斷']}"
        if "ΔE" in r:
            txt += f"（ΔE {r['ΔE']}）"
        ax.text(0.27, i + 0.5, txt, va="center", fontsize=11, color="crimson" if r["判斷"] in ("撞色", "不確定", "不是素色") else "black")
    ax.set_title("各部位的布色", fontsize=12)
    fig.savefig(path, dpi=80)
    plt.close(fig)


# ---------- 5 上到衣服 ----------
BAND_CM = 2.12       # 領子：neck_trim.BAND_CM＋車縫
HEM_CM = 2.6         # 袖口、下襬：seam_trim.HEM_STITCH_CM 外側那條
ARM_CM = 30          # UV 島平均離中線超過這個＝袖子（同 fabric.py）


def boundary_loops(f):
    """網格的開口：只有一個面的邊串成的圈。回傳 [頂點編號陣列]。"""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    u, c = np.unique(e, axis=0, return_counts=True)
    b = u[c == 1]
    nb = {}
    for a, d in b:
        nb.setdefault(a, []).append(d)
        nb.setdefault(d, []).append(a)
    seen, loops = set(), []
    for s0 in nb:
        if s0 in seen:
            continue
        loop, prev, cur = [s0], None, s0
        seen.add(s0)
        while True:
            nxt = [t for t in nb[cur] if t != prev and t not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            loop.append(cur)
            seen.add(cur)
        loops.append(np.array(loop))
    return loops


def raster(px, ft, vals, size):
    """每個三角形用重心座標把三個角的值（面數, 3, k）內插到 UV 像素上。回傳 (size, size, k)、有沒有蓋到。"""
    out = np.zeros((size, size, vals.shape[2]), np.float32)
    hit = np.zeros((size, size), bool)
    for t, (a, b, c) in enumerate(px[ft]):
        x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)).astype(int)
        x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, size - 1), min(y1, size - 1)
        if x1 < x0 or y1 < y0:
            continue
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1] + 0.5
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        w0 = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / den
        w1 = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / den
        w2 = 1 - w0 - w1
        ins = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not ins.any():
            continue
        tri = vals[t]
        val = w0[ins, None] * tri[0] + w1[ins, None] * tri[1] + w2[ins, None] * tri[2]
        out[y0:y1 + 1, x0:x1 + 1][ins] = val
        hit[y0:y1 + 1, x0:x1 + 1][ins] = True
    return out, hit


def part_image(v, f, vt, ft, size, band=BAND_CM, hem=HEM_CM):
    """v：頂點（cm，SMPL-X 座標：y 往上、x＝穿的人的左邊）。回傳 (size, size) 的部位編號（PARTS 的順序，-1＝不是布）、資訊。"""
    from scipy.spatial import cKDTree
    loops = boundary_loops(f)
    cen = np.array([v[l].mean(0) for l in loops])
    big = [i for i, l in enumerate(loops) if len(l) >= 8]
    mid = [i for i in big if abs(cen[i, 0]) < ARM_CM]
    neck = max(mid, key=lambda i: cen[i, 1]) if mid else None
    bottom = min(mid, key=lambda i: cen[i, 1]) if len(mid) > 1 else None
    arms = [i for i in big if abs(cen[i, 0]) >= ARM_CM]

    def dense(l):          # 沿開口每 2 mm 一點
        p = v[np.r_[l, l[:1]]]
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        return np.concatenate([p[i] + np.outer(np.linspace(0, 1, max(2, int(s / 0.2)), endpoint=False), p[i + 1] - p[i])
                               for i, s in enumerate(seg)])
    px = np.stack([vt[:, 0], 1 - vt[:, 1]], 1) * size
    pos, hit = raster(px, ft, v[f], size)
    # 袖子：UV 島（同 fabric.py 的判斷）
    isl, n = ndimage.label(hit)
    c = np.clip(px[ft].mean(1).astype(int), 0, size - 1)
    ids = isl[c[:, 1], c[:, 0]]
    arm = np.abs(v[f].mean(1)[:, 0])
    sleeve_isl = [k for k in range(1, n + 1) if (ids == k).any() and arm[ids == k].mean() > ARM_CM]
    lab_ = np.full((size, size), -1, np.int8)
    P = {p: i for i, p in enumerate(PARTS)}
    q = pos[hit]
    out = np.full(len(q), P["body"], np.int8)
    is_sleeve = np.isin(isl[hit], sleeve_isl)
    left = q[:, 0] < 0                       # 照片左邊＝穿的人的右手＝x < 0
    out[is_sleeve & left], out[is_sleeve & ~left] = P["sleeve_l"], P["sleeve_r"]
    if bottom is not None:
        out[~is_sleeve & (cKDTree(dense(loops[bottom])).query(q)[0] < hem)] = P["hem"]
    for i in arms:
        d = cKDTree(dense(loops[i])).query(q)[0] < hem
        out[d & is_sleeve & (left if cen[i, 0] < 0 else ~left)] = P["cuff_l" if cen[i, 0] < 0 else "cuff_r"]
    if neck is not None:
        out[cKDTree(dense(loops[neck])).query(q)[0] < band] = P["collar"]
    lab_[hit] = out
    info = {"開口": {"領口": neck is not None, "下襬": bottom is not None, "袖口": len(arms)}, "袖子 UV 島": len(sleeve_isl),
            "部位像素 %": {NAMES[p]: round(100 * float((lab_ == P[p]).sum()) / max(hit.sum(), 1), 1) for p in PARTS}}
    return lab_, info


def part_colors(rec):
    """colorway.json → {部位: sRGB 0～1}；不是撞色的部位用身體的顏色。"""
    rgb = lambda h: np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])   # noqa: E731
    R = rec["部位"]
    body = rgb(R["body"]["顏色"])
    out = {p: rgb(r["顏色"]) if r.get("判斷") == "撞色" else body for p, r in R.items()}
    for a, b in (("sleeve_l", "sleeve_r"), ("cuff_l", "cuff_r")):   # 一邊看不到（被手擋住、關鍵點跑掉）→ 衣服左右對稱，用另一邊的
        for x, y in ((a, b), (b, a)):
            if R[x].get("判斷") == "看不到" and R[y].get("判斷") == "撞色":
                out[x] = out[y]
    return out


def run(photo, mask_path=None, kp_path=None, out=None):
    photo = Path(photo)
    mask_path = Path(mask_path) if mask_path else photo.with_name(f"{photo.stem}_garment.png")
    kp_path = Path(kp_path) if kp_path else photo.with_name(f"{photo.stem}_keypoints.json")
    out = Path(out) if out else photo.parent
    out.mkdir(parents=True, exist_ok=True)
    rgb0 = np.asarray(Image.open(photo).convert("RGB")).astype(np.float32) / 255
    mask = np.asarray(Image.open(mask_path).convert("L").resize(rgb0.shape[1::-1], Image.NEAREST)) > 127
    kp = json.loads(kp_path.read_text(encoding="utf-8"))
    mask, minfo = check_mask(rgb0, mask, kp)
    rgb, wb = white_balance(rgb0, mask)
    res, reg, geo, ask = analyse(rgb, mask, kp)
    rec = {"照片": photo.name, "遮罩": minfo, "白平衡": wb, "部位": res, "請商家確認": ask, "尺度": geo,
           "門檻": {"同色 ΔE <": SAME_DE, "撞色 ΔE ≥": DIFF_DE}}
    (out / f"{photo.stem}_colorway.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    figure(rgb0, rgb, reg, res, wb, out / f"{photo.stem}_colorway.png")
    print(photo.name, json.dumps({"遮罩": minfo["來源"], "白平衡": wb.get("校正"), "原因": wb.get("原因", ""), "增益": wb.get("增益 RGB"),
                                  **{NAMES[p]: f"{r.get('顏色', '-')} {r['判斷']}" for p, r in res.items()}, "問": ask}, ensure_ascii=False))
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("--mask")
    ap.add_argument("--kp")
    ap.add_argument("--out")
    A = ap.parse_args()
    run(A.photo, A.mask, A.kp, A.out)
