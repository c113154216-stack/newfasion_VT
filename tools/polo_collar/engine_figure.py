# -*- coding: utf-8 -*-
r"""新領子在引擎裡靜置後的樣子，和商品照並排（2026-12-22）。
門襟、車縫線、扣子是貼片，沒有參加模擬：每個點記住在衣服哪個三角形上、離表面多遠，跟著那個三角形搬到模擬後的位置。
先用引擎那邊的 python 跑：flows/size_chart/experiments/engine_fit_sim.py h05Mnc,i37Mnc 60 lab:turn:1 <資料夾>
執行：.venv\Scripts\python tools\polo_collar\engine_figure.py <那個資料夾> <輸出.png> h05 i37 z02:XL …（沒寫號碼＝M）
圖裡有商品照（有版權），輸出只放 output/（不進 repo）。
"""
import sys
from pathlib import Path

import igl
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
import render_textured as rt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
# 顏色照商品照目測（衣身、扣子）
COLOR = {"z02": ((0.42, 0.55, 0.72), (0.93, 0.93, 0.93)), "h05": ((0.33, 0.55, 0.86), (0.95, 0.95, 0.93)), "i43": ((0.42, 0.08, 0.17), (0.93, 0.93, 0.93)),
         "i44": ((0.62, 0.69, 0.57), (0.45, 0.28, 0.20)), "i45": ((0.55, 0.57, 0.60), (0.92, 0.92, 0.92)),
         "i37": ((0.68, 0.68, 0.69), (0.40, 0.26, 0.15)), "i38": ((0.28, 0.32, 0.52), (0.20, 0.23, 0.40)),
         "i39": ((0.47, 0.10, 0.17), (0.38, 0.07, 0.13))}
VIEWS = [("正面", 0, 4, 0.13, -0.03), ("斜前方", 35, 8, 0.13, -0.03), ("側面", -90, 5, 0.13, -0.02), ("背面", 180, 8, 0.13, -0.02),
         ("整件", 0, 3, 0.46, -0.31)]


def read_alt(path):
    V, F, cur = [], {}, None
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("v "):
            V.append([float(t) for t in ln.split()[1:4]])
        elif ln.startswith("o "):
            cur = ln.split()[1]
            F[cur] = []
        elif ln.startswith("f "):
            F[cur].append([int(t.split("/")[0]) - 1 for t in ln.split()[1:4]])
    return np.array(V), {k: np.array(v, dtype=np.int64).reshape(-1, 3) for k, v in F.items()}


def fnorm(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def cam_at(c, yaw, pitch, half):
    cam = rt.Camera(yaw=yaw, pitch=pitch)
    q = cam.R @ c
    return rt.Camera(yaw=yaw, pitch=pitch, window=(q[0] - half, q[0] + half, q[1] - half * 0.95, q[1] + half * 1.05),
                     px_per_m=1500 * 0.13 / half)


def main(simdir, out, codes):
    fig, axes = plt.subplots(len(codes), len(VIEWS) + 1, figsize=(3.6 * (len(VIEWS) + 1), 3.75 * len(codes)), squeeze=False)
    for i, item in enumerate(codes):
        code, _, sz = item.partition(":")
        sz = sz or "M"
        z = np.load(Path(simdir) / f"{code}{sz}nc.npz")
        pre, post, f = z["rest"].astype(float), z["settled"].astype(float), z["faces"].astype(np.int64)
        V, G = read_alt(ROOT / "output" / "polo_collar" / f"alt_attach_{code}_{sz}_nocut.obj")
        used = np.unique(np.vstack([G["garment"], G["collar"]]))
        assert len(used) == len(pre), (len(used), len(pre))
        lift = (V[used] / 100 - pre).mean(0)       # 匯出時的平移（公尺）
        assert np.abs(V[used] / 100 - pre - lift).max() < 1e-4, "頂點順序對不上"
        remap = -np.ones(len(V), int)
        remap[used] = np.arange(len(used))
        is_col = np.zeros(len(pre), bool)
        is_col[remap[np.unique(G["collar"])]] = True
        cf = is_col[f].all(1)
        base, bcol = COLOR.get(code, ((0.8, 0.8, 0.8), (0.95, 0.95, 0.93)))
        base = np.array(base)
        neck = is_col
        if not is_col.any():                       # 亨利領沒有領子 → 看領口那圈
            lp = max((np.array(l_) for l_ in igl.all_boundary_loop(f)), key=lambda l_: pre[l_, 1].mean())
            neck = np.zeros(len(pre), bool)
            neck[lp] = True
        cols = {"rib": base * 1.06, "rib_groove": base * 0.72, "placket": base * 0.93, "stitch": base * 0.6, "buttons": np.array(bcol), "button_holes": np.array(bcol) * 0.35}
        n0, n1 = fnorm(pre, f), fnorm(post, f)
        decals = []
        for name, col in cols.items():
            if name not in G or not len(G[name]):
                continue
            idx = np.unique(G[name])
            p = V[idx] / 100 - lift
            _, fi, cp = igl.point_mesh_squared_distance(p, pre, f)
            bc = igl.barycentric_coordinates_tri(cp, pre[f[fi, 0]], pre[f[fi, 1]], pre[f[fi, 2]])
            off = ((p - cp) * n0[fi]).sum(1)
            q = (bc[:, :, None] * post[f[fi]]).sum(1) + off[:, None] * n1[fi]
            loc = -np.ones(len(V), int)
            loc[idx] = np.arange(len(idx))
            ff = loc[G[name]]
            if name.startswith("button"):   # 扣子是硬的：每一顆照整體的位移、轉動搬，不跟著布拉長
                lab = igl.vertex_components(ff)
                for c_ in np.unique(lab):
                    k = lab == c_
                    a0, b0 = p[k] - p[k].mean(0), q[k] - q[k].mean(0)
                    U_, _, Vt = np.linalg.svd(a0.T @ b0)
                    D_ = np.diag([1, 1, np.sign(np.linalg.det(U_ @ Vt))])
                    q[k] = a0 @ (U_ @ D_ @ Vt) + q[k].mean(0)
            decals.append((q, ff, col))
        e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        e = np.unique(e, axis=0)
        ce = e[neck[e].all(1)]
        ratio = np.linalg.norm(post[ce[:, 0]] - post[ce[:, 1]], axis=1) / np.linalg.norm(pre[ce[:, 0]] - pre[ce[:, 1]], axis=1)
        inb = igl.fast_winding_number_for_meshes(z["body"].astype(float), z["body_faces"].astype(np.int64), post) > 0.5
        dcol = np.linalg.norm(post[neck] - z["init"][neck], axis=1) * 100
        print(f"[{code} {sz}] NaN {int(np.isnan(post).sum())}、穿進身體 {100 * inb.mean():.2f}%（領子 {int(inb[neck].sum())} 點）、"
              f"領子移動 中位數 {np.median(dcol):.1f}／最多 {dcol.max():.1f} cm、領子邊長比 5～95% {np.percentile(ratio, 5):.2f}～{np.percentile(ratio, 95):.2f}")
        top = post[neck].mean(0)
        photo = next(iter((ROOT / "output" / "chatgarment_ai").glob(f"inputs_*/{code}_*.png")))
        axes[i, 0].imshow(plt.imread(str(photo)))
        axes[i, 0].set_title(f"{code} {sz} 號｜商品照", fontsize=13)
        for j, (vn, yaw, pitch, half, dy) in enumerate(VIEWS, 1):
            sc = rt.Scene(cam_at(top + [0, dy, 0], yaw, pitch, half))
            sc.add_mesh(z["body"].astype(float), z["body_faces"], color=(0.85, 0.76, 0.68))
            sc.add_mesh(post, f[~cf], color=tuple(base))
            sc.add_mesh(post, f[cf], color=tuple(np.clip(base * 1.06, 0, 1)))
            for q, ff, col in decals:
                sc.add_mesh(q, ff, color=tuple(col), flat=bool(col is cols["buttons"]))
            axes[i, j].imshow(sc.image(ao=0.7))
            axes[i, j].set_title(vn, fontsize=13)
        for a in axes[i]:
            a.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=75)
    print("圖：", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
