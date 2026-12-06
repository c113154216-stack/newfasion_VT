# -*- coding: utf-8 -*-
r"""沿衣服網格的領口長出一個 Polo 領（立體零件，不改衣服網格）。

網路上找得到的 Polo 領素材都是整件衣服、或照別人的領口做的，套不上我們每件、每種體型都不同的領口，
所以直接沿領口那一圈產生：
  領台（stand）：從領口往上 STAND_CM，稍微往脖子靠
  翻領（fall） ：從領台上緣翻下來，往外、往下蓋在肩膀上，寬 FALL_CM；兩端在前中心兩側是尖角（領尖）
  前中心留 GAP_CM 不接（門襟的位置）
翻領每一點都貼回衣服表面再往外 OFFSET_CM（像 Blender 的 Shrinkwrap），所以會順著肩膀的形狀。
另外輸出 collar_attach.json：每個頂點掛在衣服哪個三角形（重心座標）、離布多遠，和 detail_trim.py 的零件同一套，
engine／試穿頁可以讓領子跟著布動。

跑法（GarmentCode 的 .venv）：
    python tools\texture\polo_collar.py <衣服.obj（公尺或 cm）> <vertex_labels.yaml> <輸出資料夾>
輸出：polo_collar.obj（單位和輸入相同、帶 UV）、collar_color.png、collar_normal.png、collar_attach.json
"""
import json
import sys
from pathlib import Path

import igl
import numpy as np
import yaml
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neck_trim import neckline_edges, order_loop, read_obj  # noqa: E402

STAND_CM = 3.0      # 領台高
FALL_CM = 6.5       # 翻領寬（後中心）
TIP_CM = 1.0        # 領尖比後中心多長出來的長度
TIP_SPREAD = 0.9    # 領尖往兩側張開的程度（前中心附近翻領往外側偏）
GAP_CM = 1.8        # 前中心兩側不接（半寬）
OFFSET_CM = 0.35    # 翻領離衣服表面
N_ALONG = 120
N_STAND, N_FALL = 5, 10
RIB_PITCH_CM = 0.30
GRAY = np.array([0.62, 0.63, 0.64])


def resample_loop(pts, n, gap):
    """領口一圈（cm）從前中心算弧長，去掉前中心兩側 gap，均勻取 n 點。回傳 (點, 每點弧長比例 0～1)。"""
    front = np.argmax(pts[:, 2])                       # +z 是前面，最前面的點當前中心
    pts = np.roll(pts, -front, axis=0)
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    total = s[-1]
    want = np.linspace(gap, total - gap, n)
    out = np.array([[np.interp(w, s, closed[:, k]) for k in range(3)] for w in want])
    return out, (want - gap) / (total - 2 * gap), total


def project_out(p, gv, gf, gn_face, offset):
    """點貼回衣服表面，再沿那個三角形的法向往外 offset。"""
    d2, face, c = igl.point_mesh_squared_distance(p, gv, gf)
    n = gn_face[face]
    outward = np.sign(np.einsum("ij,ij->i", p - c, n))   # 法向可能朝內，用點在哪一側決定
    outward[outward == 0] = 1
    return c + n * (outward * offset)[:, None], face


def main(obj, labels, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    v, vt, fv, ft = read_obj(obj)
    meters = np.ptp(v[:, 1]) < 5
    gv = v * (100 if meters else 1)
    gf = fv.astype(np.int64)
    lab = yaml.safe_load(open(labels, encoding="utf-8"))
    collar_ids = {i for k, ids in lab.items() if "collar" in k for i in ids}
    loop = [e[0] for e in order_loop(neckline_edges(fv, ft, collar_ids))]
    ring, frac, total = resample_loop(gv[loop], N_ALONG, GAP_CM)

    # 每一點的方向：往上、往外（離領口中心）
    center = gv[loop].mean(0)
    up = np.array([0, 1.0, 0])
    outv = ring - center
    outv[:, 1] = 0
    outv /= np.linalg.norm(outv, axis=1, keepdims=True)
    gn_face = igl.per_face_normals(gv, gf, np.array([0, 0, 1.0]))

    # 領台：領口 → 上緣（往脖子靠一點）
    top = ring + up * STAND_CM - outv * 0.4
    rows = [ring + (top - ring) * t for t in np.linspace(0, 1, N_STAND)]
    # 翻領：從上緣翻下來、往外往下；兩端（前中心）加長成領尖
    tip = (np.abs(frac - 0.5) * 2) ** 3                    # 0＝後中心，1＝前中心
    width = FALL_CM + TIP_CM * tip
    side = np.zeros_like(outv)
    side[:, 0] = np.sign(ring[:, 0] - center[0])           # 往兩側（離前中心）
    spread = outv + side * (TIP_SPREAD * tip)[:, None]     # 前中心附近翻領往外側偏，領尖斜斜張開
    spread /= np.linalg.norm(spread, axis=1, keepdims=True)
    for t in np.linspace(0, 1, N_FALL + 1)[1:]:
        ang = np.radians(15 + 75 * t)                     # 一開始往外，越外面越往下貼肩膀
        d = (width * t)[:, None]
        p = top + spread * (d * np.sin(ang) * 0.9 + 0.6) - up[None] * (d * np.cos(ang) * 0.35 + d * 0.55)
        p += spread * 0.15 * np.sin(np.pi * t)            # 翻折處微微鼓起
        p, _ = project_out(p, gv, gf, gn_face, OFFSET_CM + 0.4 * (1 - t))
        rows.append(p)
    grid = np.stack(rows, axis=1)                         # (N_ALONG, 列數, 3)
    nr = grid.shape[1]

    # 網格、UV（u 沿領口、v 從領口往外）
    verts = grid.reshape(-1, 3)
    idx = np.arange(len(verts)).reshape(N_ALONG, nr)
    faces = []
    for i in range(N_ALONG - 1):
        for j in range(nr - 1):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            faces += [[a, b, c], [a, c, d]]
    faces = np.array(faces)
    along_cm = frac * (total - 2 * GAP_CM)
    across = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(grid, axis=1), axis=2), axis=1).mean(0)])
    uv = np.stack(np.meshgrid(along_cm / along_cm.max(), across / across.max(), indexing="ij"), -1).reshape(-1, 2)

    scale = 0.01 if meters else 1
    lines = ["mtllib polo_collar.mtl", "usemtl collar"]
    lines += [f"v {x * scale:.6f} {y * scale:.6f} {z * scale:.6f}" for x, y, z in verts]
    lines += [f"vt {a:.6f} {b:.6f}" for a, b in uv]
    lines += [f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}" for a, b, c in faces]
    (out / "polo_collar.obj").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "polo_collar.mtl").write_text("newmtl collar\nmap_Kd collar_color.png\n", encoding="utf-8")

    # 貼圖：羅紋（沿領口方向一條一條）＋外緣一圈車縫＋領台和翻領的折線
    W, H = 2048, 256
    uu, vv = np.meshgrid(np.linspace(0, along_cm.max(), W), np.linspace(0, across.max(), H))
    rib = 0.5 + 0.5 * np.cos(2 * np.pi * uu / RIB_PITCH_CM)
    stand_top = across[N_STAND - 1]
    h = 0.3 * rib - 0.8 * np.exp(-((vv - stand_top) / 0.12) ** 2)         # 翻折線
    edge = np.abs(vv - (across.max() - 0.5)) < 0.05                        # 外緣往內 0.5 cm 一條車縫
    edge &= (uu % 0.42) < 0.30
    h -= 0.35 * np.exp(-((vv - (across.max() - 0.5)) / 0.06) ** 2)
    shade = 0.92 + 0.06 * rib - 0.2 * np.exp(-((vv - stand_top) / 0.08) ** 2)
    color = np.clip(GRAY[None, None] * shade[..., None], 0, 1)
    color[edge] = [0.48, 0.49, 0.50]
    h = h + 0.25 * edge
    cm_px = along_cm.max() / W
    gy, gx = np.gradient(ndimage.gaussian_filter(h, 0.6), cm_px)
    nrm = np.dstack([-gx * 0.08, -gy * 0.08, np.ones_like(h)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    Image.fromarray((color[::-1] * 255).astype(np.uint8)).save(out / "collar_color.png")       # 圖的上方是 v＝1
    Image.fromarray(((nrm[::-1] * 0.5 + 0.5) * 255).astype(np.uint8)).save(out / "collar_normal.png")

    # 掛在衣服上：每個頂點最近的三角形、重心座標、沿法向離布多遠（cm）
    d2, face, c = igl.point_mesh_squared_distance(verts, gv, gf)
    tri = gv[gf[face]]
    bary = igl.barycentric_coordinates_tri(c, tri[:, 0].copy(), tri[:, 1].copy(), tri[:, 2].copy())
    offset = np.einsum("ij,ij->i", verts - c, gn_face[face])
    (out / "collar_attach.json").write_text(json.dumps({
        "units": "cm 換成和衣服 OBJ 相同", "n_vertices": int(len(verts)),
        "face": face.tolist(), "bary": np.round(bary, 5).tolist(), "offset_cm": np.round(offset, 3).tolist(),
    }), encoding="utf-8")
    print(f"領口一圈 {total:.1f} cm（前中心留 {2 * GAP_CM} cm）；Polo 領 {len(verts)} 頂點、{len(faces)} 面 → {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
