# -*- coding: utf-8 -*-
"""共用：從縫好的衣服網格找出領口那一圈（領子和衣身之間的縫線），排好順序。

為什麼用縫線找：segmentation.txt 記每個頂點在哪片版片／哪條縫線上，
specification.json 記每條縫線把哪兩片縫在一起 → 「一邊是領子、一邊是衣身」的縫線就是領口。
（第 1 步原本的「拿掉領子三角形、找開口邊」會混進領子側縫殘留的點，造成尖角。）
沒有領子的衣服（例如 z06）沒有這種縫線，之後再補「找最高那圈開口邊」的做法。
"""
import json
from pathlib import Path

import igl
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# 預設讀哪一批衣服（output/spec_to_pattern/ 下）。第 15 步裁過前領口的衣身放在 "_polo_cut"，
# 那裡有 neck_loop.json（裁好的領口順序），neck_loop 直接用，不再照縫線找。
BATCH = "_batch"
# 預設哪件衣服、哪個尺碼（2026-12-03：試 S／L 時由 step15／step17 的 --size= 改）
CODE, SIZE = "z04", "M"


def stitch_pairs(stitches):
    """縫線清單 → (編號, 第一片, 第二片)；跳過格式不對的（同 spec_measure._pairs）。"""
    for i, st in enumerate(stitches):
        if len(st) >= 2 and isinstance(st[0], dict) and isinstance(st[1], dict):
            yield i, st[0]["panel"], st[1]["panel"]


def spec_path(d, code, size):
    """縫線表：衣服資料夾裡有 _spec.json（另外重縫的那件，例如 _polo_base）就用它，不然用 build 的中間檔。
    縫線編號跟著那一次 build 走，用錯的話標籤對不上。"""
    for own in (d / "_spec.json", d.parent.parent / "_spec.json"):   # 衣服資料夾、或批次最上層（polo_neck_width.py 存在那裡）
        if own.exists():
            return own
    return ROOT / "output" / "chatgarment" / f"specb_{code}_{size}" / f"specb_{code}_{size}_specification.json"


def _open_neck(x, f, seg, stitches):
    """沒有領子的衣服（圓領；2026-12-22 亨利領 i38、i39）：領口＝最高的那圈開口邊。
    回傳 (領口順序：前中心出發先往 +x, 後中心在第幾個, 左頸側點, 右頸側點)。前／後中心、頸側點照縫線標籤找。"""
    lp = np.array(max(igl.all_boundary_loop(f.astype(np.int64)), key=lambda l: x[l, 1].mean()))
    tags = [set(t.split(",")) for t in seg]

    def on(a, b):
        ids = {f"stitch_{i}" for i, p, q in stitch_pairs(stitches) if {p, q} == {a, b}}
        return [k for k, v in enumerate(lp) if tags[v] & ids]

    cf = on("left_ftorso", "right_ftorso")[0]
    lp = np.roll(lp, -cf)
    if x[lp[1], 0] < x[lp[0], 0]:
        lp = np.r_[lp[0], lp[1:][::-1]]
    return lp, on("left_btorso", "right_btorso")[0], lp[on("left_ftorso", "left_btorso")[0]], lp[on("right_ftorso", "right_btorso")[0]]


def neck_loop(code=None, size=None, batch=None):
    """回傳 (頂點座標 cm, 領口頂點編號, 每點沿領口的累積長度 cm, 周長 cm, 後中心在 loop 裡的位置)。
    順序：從前中心出發，先往身體左邊（+x），經過後中心，再回到前中心。"""
    batch, code, size = batch or BATCH, code or CODE, size or SIZE
    d = ROOT / "output" / "spec_to_pattern" / batch / code / size
    x, f_ = igl.read_triangle_mesh(str(d / f"{code}_{size}.obj"))
    if (d / "neck_loop.json").exists():  # 第 15 步裁過的衣身：領口順序已經存好
        nl = json.loads((d / "neck_loop.json").read_text(encoding="utf-8"))
        loop = np.array(nl["loop"])
        p = x[loop]
        seglen = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        return x, loop, np.r_[0.0, np.cumsum(seglen)[:-1]], float(seglen.sum()), int(nl["cb"])
    seg = (d / "segmentation.txt").read_text().splitlines()
    spec = spec_path(d, code, size)
    stitches = json.loads(spec.read_text(encoding="utf-8"))["pattern"]["stitches"]
    # 領口縫線依「哪一片衣身」分：left_ftorso、right_ftorso、left_btorso、right_btorso
    side = {}
    for i, p_, q_ in stitch_pairs(stitches):
        if ("collar" in p_) != ("collar" in q_) and "torso" in p_ + q_:
            side[f"stitch_{i}"] = p_ if "torso" in p_ else q_
    tags = [set(t.split(",")) for t in seg]
    loop = np.array([v for v, t in enumerate(tags) if t & side.keys()])
    if len(loop) == 0:   # 沒有領子
        loop, cb, _, _ = _open_neck(x, f_, seg, stitches)
        p = x[loop]
        seglen = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        return x, loop, np.r_[0.0, np.cumsum(seglen)[:-1]], float(seglen.sum()), cb

    def junction(a, b):
        """同時在 a 片和 b 片領口縫線上的點（兩條縫線交會處）"""
        hit = [v for v in loop if {side[t] for t in tags[v] & side.keys()} >= {a, b}]
        return hit[0] if hit else None

    cf, cb = junction("left_ftorso", "right_ftorso"), junction("left_btorso", "right_btorso")
    # 從上往下看，繞中心點的角度排序
    c = x[loop].mean(axis=0)
    loop = loop[np.argsort(np.arctan2(x[loop, 2] - c[2], x[loop, 0] - c[0]))]
    # 起點＝前中心；方向＝先往左前片（身體左邊）
    loop = np.roll(loop, -list(loop).index(cf))
    if "left" not in "".join(side[t] for t in tags[loop[1]] & side.keys()):
        loop = np.r_[loop[0], loop[1:][::-1]]
    p = x[loop]
    seglen = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    s = np.r_[0.0, np.cumsum(seglen)[:-1]]
    return x, loop, s, float(seglen.sum()), list(loop).index(cb)


def snp_points(code=None, size=None, batch=None):
    """頸側點（左、右）：同時在「前片領口縫線」和「後片領口縫線」上的點（前後片在肩線交會處）。
    沒有尺寸表量測（量測.json）的衣服用這個（2026-12-08 h04：後領縫得很高，「領口最高點」會落在後面，不能用）。
    找不到交會點的那一邊回傳 None。"""
    batch, code, size = batch or BATCH, code or CODE, size or SIZE
    d = ROOT / "output" / "spec_to_pattern" / batch / code / size
    seg = (d / "segmentation.txt").read_text().splitlines()
    stitches = json.loads(spec_path(d, code, size).read_text(encoding="utf-8"))["pattern"]["stitches"]
    side = {}
    for i, p_, q_ in stitch_pairs(stitches):
        if ("collar" in p_) != ("collar" in q_) and "torso" in p_ + q_:
            side[f"stitch_{i}"] = p_ if "torso" in p_ else q_
    if not side:   # 沒有領子
        x, f = igl.read_triangle_mesh(str(d / f"{code}_{size}.obj"))
        return [int(v) for v in _open_neck(x, f, seg, stitches)[2:]]
    out = []
    for s_ in ("left", "right"):
        hit = [v for v, t in enumerate(seg) if {side[k] for k in set(t.split(",")) & side.keys()} >= {f"{s_}_ftorso", f"{s_}_btorso"}]
        out.append(hit[0] if hit else None)
    return out


def old_collar_faces(f, seg, stitches):
    """舊領子的三角形（布林陣列）。
    有頂點標著 collar 的；或有頂點「只」在領子自己的縫線上（領片和領片之間，例如 z04 的 stitch_6、13、28）。
    只看 collar 標籤會漏掉領子側縫上的那幾個三角形，拿掉舊領子後在脖子兩側留下小翹片。
    頸側點那種「領子側縫＋衣身縫線」交會的點不算（它也是衣身的點）。"""
    inner = {f"stitch_{i}" for i, p, q in stitch_pairs(stitches) if "collar" in p and "collar" in q}
    tags = [set(t.split(",")) for t in seg]
    only_collar = np.array([("collar" in s) or (bool(t) and t <= inner) for s, t in zip(seg, tags)])
    return only_collar[f].any(axis=1)


def load_garment(code=None, size=None, batch=None):
    """回傳 (頂點, 三角形, 標籤, 縫線清單)。"""
    batch, code, size = batch or BATCH, code or CODE, size or SIZE
    d = ROOT / "output" / "spec_to_pattern" / batch / code / size
    x, f = igl.read_triangle_mesh(str(d / f"{code}_{size}.obj"))
    seg = (d / "segmentation.txt").read_text().splitlines()
    spec = spec_path(d, code, size)
    return x, f, seg, json.loads(spec.read_text(encoding="utf-8"))["pattern"]["stitches"]


def clean_neck_faces(x, f, band=15.0, rounds=10):
    """拿掉舊領子後，領口附近（最高點往下 band 公分內）的開口邊界可能「捏」在一點上：
    有的三角形兩條以上的邊都在開口上（尖刺），或兩片布只在一個頂點相碰（蝴蝶結）。
    找邊界圈時一圈會被拆成好幾小段，所以把這些三角形拿掉，重複到乾淨。回傳 (新的三角形, 拿掉幾個)。
    （2026-12-02：領口改窄重縫的 z04 M 遇到；原本那件沒有。）"""
    removed = 0
    top = x[:, 1].max()
    for _ in range(rounds):
        e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        u, inv, c = np.unique(e, axis=0, return_inverse=True, return_counts=True)
        nb = (c[inv] == 1).reshape(3, -1).T.sum(1)
        bnd = u[c == 1]
        deg = np.bincount(bnd.ravel(), minlength=len(x))
        bow = deg > 2                                   # 開口邊在這點交會超過一次＝蝴蝶結
        near = x[f].mean(axis=1)[:, 1] > top - band
        bad = near & ((nb >= 2) | bow[f].any(axis=1))
        if not bad.any():
            break
        removed += int(bad.sum())
        f = f[~bad]
    return f, removed


def fix_flat_triangles(x, f, max_angle=178.0):
    """被壓成一條線的三角形（三個點幾乎排成一直線、最大角 > max_angle 度）：面積≈0、法向量亂指，
    物理模擬和算折角都會出錯。修法＝把最長那條邊翻過來（跟隔壁三角形換對角線）：頂點不動、領口不動，只改兩個三角形怎麼連。
    最長那條邊在開口上（沒有隔壁三角形）或翻了會更糟的就不動。回傳 (新的三角形, 修了幾個)。
    2026-12-07：_polo_cut z04 M 右肩靠脖子那個角有一個：領口第 20 點 → 第 21 點 → 舊頂點 1749 排成一直線
      （邊 0.67＋0.92＝1.59 cm，面積 0.0003 cm²，正常的約 1.5 cm²）。那件 M 是 12-02 較早版本的第 15 步做的，
      用現在的程式重跑對不上，怎麼切出來的沒追到；第 15 步現在剪完會呼叫這個，舊的那件用 fix_flat_triangles.py 修。"""
    f = np.array(f, dtype=np.int64)

    def angles(F):
        A = x[F]
        out = []
        for q in range(3):
            e1, e2 = A[:, (q + 1) % 3] - A[:, q], A[:, (q + 2) % 3] - A[:, q]
            cs = (e1 * e2).sum(1) / np.maximum(np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1), 1e-12)
            out.append(np.degrees(np.arccos(np.clip(cs, -1, 1))))
        return np.stack(out, 1)

    def normal(F):
        return np.cross(x[F[:, 1]] - x[F[:, 0]], x[F[:, 2]] - x[F[:, 0]])

    n = 0
    for k in np.flatnonzero(angles(f).max(1) > max_angle):
        tri = f[k]
        q = int(np.argmax(angles(f[[k]])[0]))        # 最大角那個點＝夾在中間的點
        r, p_, s_ = tri[q], tri[(q + 1) % 3], tri[(q + 2) % 3]   # 最長邊 p_–s_（f[k] 裡是 p_→s_）
        nb = [j for j in np.flatnonzero((f == p_).any(1) & (f == s_).any(1)) if j != k]
        if len(nb) != 1:
            continue                                # 最長邊在開口上，翻不了
        j = nb[0]
        t = int(next(v for v in f[j] if v not in (p_, s_)))
        ref = normal(f[[j]])[0]
        new = np.array([[r, p_, t], [r, t, s_]])
        nn = normal(new)
        new[(nn @ ref) < 0] = new[(nn @ ref) < 0][:, ::-1]
        if angles(new).min() <= angles(f[[k, j]]).min():
            continue                                # 翻了沒有比較好
        f[k], f[j] = new
        n += 1
    return f, n
