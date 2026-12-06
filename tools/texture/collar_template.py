# -*- coding: utf-8 -*-
r"""手工做的領子（例如在 Blender 做的 Polo 領）→ 模板 → 自動套到任何衣服的領口上。

好不好看交給人：領子在 Blender 照參考衣服的領口手工做一次。
貼不貼合交給程式：每個頂點記成「沿領口的位置（0～1）＋在那一點的局部座標（沿領口、往上、往外，cm）」，
換一件衣服、換一種體型，就沿新的領口曲線照同樣的比例重建。

領口曲線：網格邊界圈中含最多 *_collar 頂點的那一圈（和 neck_trim.py 相同），從前中心（最前面的點）開始、
由上往下看逆時針排列，長度正規化成 0～1。每一點的局部座標軸：沿領口 T、往上 U（世界 +y）、往外 O（T×U，朝離開領口中心的方向）。

跑法（GarmentCode 的 .venv）：
    python tools\texture\collar_template.py reference <衣服.obj> <vertex_labels.yaml> <輸出資料夾>
        給 Blender 的參考：ref_garment.obj（衣服）、ref_neckline.obj（領口曲線，一條折線），單位公尺、和衣服同座標
    python tools\texture\collar_template.py bind <手工領子.obj> <參考衣服.obj> <vertex_labels.yaml> <模板.npz>
    python tools\texture\collar_template.py apply <模板.npz> <衣服.obj> <vertex_labels.yaml> <輸出資料夾>
        輸出 collar.obj（和衣服同單位）、collar_attach.json（每個頂點掛在哪個三角形，和 detail_trim.py 的零件同一套）
"""
import json
import shutil
import sys
from pathlib import Path

import igl
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neck_trim import neckline_edges, order_loop, read_obj  # noqa: E402

N_CURVE = 400  # 領口曲線取樣點數
MIN_GAP_CM = 0.25  # 套到別件衣服時，領子至少離衣服表面這麼遠


def load_obj_cm(path):
    v, vt, fv, ft = read_obj(path)
    meters = np.ptp(v[:, 1]) < 5
    return v * (100 if meters else 1), vt, fv, ft, meters


def neckline_curve(garment, labels):
    """回傳 (曲線點 N×3 cm，前中心開始、由上往下看逆時針；總長 cm；衣服頂點 cm；面)。"""
    gv, vt, fv, ft, meters = load_obj_cm(garment)
    lab = yaml.safe_load(open(labels, encoding="utf-8"))
    collar = {i for k, ids in lab.items() if "collar" in k for i in ids}
    loop = gv[[e[0] for e in order_loop(neckline_edges(fv, ft, collar))]]
    xz = loop[:, [0, 2]]
    area = np.sum(xz[:, 0] * np.roll(xz[:, 1], -1) - np.roll(xz[:, 0], -1) * xz[:, 1])
    if area < 0:  # 統一方向
        loop = loop[::-1]
    loop = np.roll(loop, -int(np.argmax(loop[:, 2])), axis=0)  # 前中心開始
    closed = np.vstack([loop, loop[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    t = np.linspace(0, s[-1], N_CURVE, endpoint=False)
    curve = np.stack([np.interp(t, s, closed[:, k]) for k in range(3)], 1)
    return curve, float(s[-1]), gv, fv, meters


def frames(curve):
    """每一點的 T（沿領口）、U（往上）、O（往外）。"""
    T = np.roll(curve, -1, 0) - np.roll(curve, 1, 0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    U = np.tile([0, 1.0, 0], (len(curve), 1))
    O = np.cross(T, U)
    O /= np.linalg.norm(O, axis=1, keepdims=True)
    center = curve.mean(0)
    flip = np.einsum("ij,ij->i", O, curve - center) < 0
    O[flip] *= -1
    # 領口是斜的，T 和世界 +y 不垂直；U 改成和 T、O 都垂直（三軸正交，拆開再組回去才會一模一樣）
    U = np.cross(O, T)
    U *= np.sign(U[:, 1:2])
    return T, U, O


def write_obj(path, verts, faces, vt=None, ft=None, scale=1.0):
    lines = [f"v {x * scale:.6f} {y * scale:.6f} {z * scale:.6f}" for x, y, z in verts]
    if vt is not None:
        lines += [f"vt {a:.6f} {b:.6f}" for a, b in vt]
        lines += [f"f {a + 1}/{p + 1} {b + 1}/{q + 1} {c + 1}/{r + 1}" for (a, b, c), (p, q, r) in zip(faces, ft)]
    else:
        lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def reference(garment, labels, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    curve, total, gv, fv, _ = neckline_curve(garment, labels)
    shutil.copy(garment, out / "ref_garment.obj")
    lines = [f"v {x / 100:.6f} {y / 100:.6f} {z / 100:.6f}" for x, y, z in curve]
    lines += [f"l {i + 1} {(i + 1) % len(curve) + 1}" for i in range(len(curve))]
    (out / "ref_neckline.obj").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"領口一圈 {total:.1f} cm；參考檔 → {out}（Blender 匯入 OBJ 時選 Y up、-Z forward 以外的軸請保持原樣）")


def bind(collar, garment, labels, template):
    cv, cvt, cfv, cft, _ = load_obj_cm(collar)
    curve, total, _, _, _ = neckline_curve(garment, labels)
    T, U, O = frames(curve)
    # 每個領子頂點：最近的曲線點（取鄰近兩段內插出精確的位置）
    d = np.linalg.norm(cv[:, None, :] - curve[None], axis=2)
    k = d.argmin(1)
    s = k / N_CURVE
    rel = cv - curve[k]
    local = np.stack([np.einsum("ij,ij->i", rel, T[k]), np.einsum("ij,ij->i", rel, U[k]), np.einsum("ij,ij->i", rel, O[k])], 1)
    np.savez(template, s=s, local=local, faces=cfv, vt=cvt if len(cvt) else np.zeros((0, 2)), ft=cft if len(cft) else cfv,
             ref_total=total)
    print(f"領子 {len(cv)} 頂點綁到領口（一圈 {total:.1f} cm）→ {template}")


def apply(template, garment, labels, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t = np.load(template)
    curve, total, gv, gf, meters = neckline_curve(garment, labels)
    T, U, O = frames(curve)
    pos = t["s"] * N_CURVE
    i0 = np.floor(pos).astype(int) % N_CURVE
    i1 = (i0 + 1) % N_CURVE
    w = (pos - np.floor(pos))[:, None]
    lerp = lambda a: a[i0] * (1 - w) + a[i1] * w
    base, Tk, Uk, Ok = lerp(curve), lerp(T), lerp(U), lerp(O)
    loc = t["local"]
    # 沿領口的偏移照領口長度等比例縮放（領口短的衣服，領子沿領口也跟著短）；往上、往外維持 cm
    verts = base + Tk * loc[:, 0:1] * (total / float(t["ref_total"])) + Uk * loc[:, 1:2] + Ok * loc[:, 2:3]
    # 換了衣服，肩膀形狀不同，翻領可能陷進衣服：沿衣服表面法向推回外面 MIN_GAP_CM（只動陷進去的點）
    gf64 = gf.astype(np.int64)
    gn = igl.per_face_normals(gv, gf64, np.array([0, 0, 1.0]))
    stand = loc[:, 2] < 0.5  # 領台（貼著領口往上的那圈）不推
    for _ in range(3):
        _, face, c = igl.point_mesh_squared_distance(verts, gv, gf64)
        side = np.einsum("ij,ij->i", verts - c, gn[face])
        out_dir = np.sign(np.einsum("ij,ij->i", gn[face], c - curve.mean(0)))  # 法向朝外的那一側才是衣服外面
        h = side * out_dir
        sink = (h < MIN_GAP_CM) & ~stand
        if not sink.any():
            break
        verts[sink] = c[sink] + (gn[face] * out_dir[:, None])[sink] * MIN_GAP_CM
    faces = t["faces"]
    has_uv = len(t["vt"]) > 0
    write_obj(out / "collar.obj", verts, faces, t["vt"] if has_uv else None, t["ft"] if has_uv else None,
              scale=0.01 if meters else 1.0)
    gn = igl.per_face_normals(gv, gf.astype(np.int64), np.array([0, 0, 1.0]))
    d2, face, c = igl.point_mesh_squared_distance(verts, gv, gf.astype(np.int64))
    tri = gv[gf[face]]
    bary = igl.barycentric_coordinates_tri(c, tri[:, 0].copy(), tri[:, 1].copy(), tri[:, 2].copy())
    offset = np.einsum("ij,ij->i", verts - c, gn[face])
    (out / "collar_attach.json").write_text(json.dumps({
        "n_vertices": int(len(verts)), "face": face.tolist(), "bary": np.round(bary, 5).tolist(),
        "offset_cm": np.round(offset, 3).tolist()}), encoding="utf-8")
    print(f"領口一圈 {total:.1f} cm（模板 {float(t['ref_total']):.1f} cm）→ {out / 'collar.obj'}")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    {"reference": reference, "bind": bind, "apply": apply}[cmd](*args)
