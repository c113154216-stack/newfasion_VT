# -*- coding: utf-8 -*-
r"""亨利領：圓領的羅紋＋半門襟（2026-12-22，使用者：不需要領座）。

領口不另外長出一圈布，衣身就是原本的圓領 T 恤：
  1. 衣身領口的頂點順到平滑的領口線上（縫出來的領口邊是鋸齒的），附近的布跟著移一點（FALLOFF）
  2. 羅紋：從領口線沿著布面往下 RIB_W 公分，貼一條一條直的凸紋（間距 PITCH）；下緣一條車縫線
  3. 門襟、車縫線、扣子：沿用 alt_sweep_collar.py（同 POLO）
羅紋、門襟、車縫線、扣子都是表面貼片，不進引擎；進引擎的只有衣身，頂點數不變。
執行（newfashion_VT 根目錄；一般由 run_polo.py 叫）：
  .venv\Scripts\python tools\polo_collar\rib_neck.py --batch=_polo_nocut --code=i37 --size=M --tag=nocut SKIP_PLACKET=False PW=2.8 PL=15.0 [RIB_W=2.0]
輸出：output/polo_collar/alt_attach_<號>_nocut.obj（檔名、群組同 alt_attach，後面的匯出共用；collar 群組是空的）、.png
"""
import sys
from pathlib import Path

import igl
import numpy as np
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RIB_W, PITCH, FALLOFF = 2.0, 0.3, 2.5   # 羅紋寬、一條凸紋的間距、領口附近跟著移的範圍（cm）
for _a in [a for a in sys.argv[1:] if a.startswith("RIB_W=")]:
    RIB_W = float(_a.split("=", 1)[1])
    sys.argv.remove(_a)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import alt_sweep_collar as m  # noqa: E402

unit, gf = m.unit, m.gf
# ---- 1. 領口順成平滑曲線 ----
P = m.gv[m.loop]
s0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
ul = np.interp(s0, np.r_[m.t, m.Ltot0], m.s)
curve = lambda q: np.stack([np.interp(q, m.s[:-1], m.R0[:, k], period=m.Ltot) for k in range(3)], 1)   # noqa: E731
d_loop = curve(ul) - P
D = np.linalg.norm(m.gv[:, None] - P[None], axis=2)
w = np.exp(-(D / (FALLOFF / 2)) ** 2)
V = m.gv + (w[:, :, None] * d_loop[None]).sum(1) / np.maximum(w.sum(1), 1e-9)[:, None] * np.exp(-(D.min(1) / FALLOFF) ** 2)[:, None]
V[m.loop] = P + d_loop


def fn(v):
    return np.cross(v[gf[:, 1]] - v[gf[:, 0]], v[gf[:, 2]] - v[gf[:, 0]])


flip = int(((fn(m.gv) * fn(V)).sum(1) < 0).sum())
_, fi, cc = igl.point_mesh_squared_distance(V, m.bv, m.bf)
inbody = int((((V - cc) * m.bn[fi]).sum(1) < 0).sum())

# ---- 2. 羅紋：每一欄從領口線沿布面往下走 ----
SUB = 6                                                   # 一條凸紋分幾欄
nc = int(round(m.Ltot / PITCH)) * SUB
q = np.arange(nc) * m.Ltot / nc
X = curve(q)
T = unit(np.roll(X, -1, 0) - np.roll(X, 1, 0))
Rh = X - X.mean(0)
Rh[:, 1] = 0
Rh = unit(Rh)
sm = lambda a: gaussian_filter1d(a, 1.0 / (m.Ltot / nc), axis=0, mode="wrap")   # noqa: E731  沿領口抹平 1 cm
nv_out = igl.per_vertex_normals(V, gf)
if (nv_out[m.loop] * (P - P.mean(0) + [0, 5.0, 0])).sum(1).mean() < 0:
    nv_out = -nv_out


def on_cloth(p):
    """最近的布面點和朝外的法向。"""
    _, k, c = igl.point_mesh_squared_distance(p, V, gf)
    b = igl.barycentric_coordinates_tri(c, V[gf[k, 0]], V[gf[k, 1]], V[gf[k, 2]])
    return c, unit((b[:, :, None] * nv_out[gf[k]]).sum(1))


def down(n):
    d = np.cross(n, T)
    d[(d * (Rh - np.array([0, 1.0, 0]))).sum(1) < 0] *= -1
    return unit(sm(d))


STEP = 0.25
rows = np.arange(0, RIB_W + 0.5 + 1e-6, STEP)
cur, nn = on_cloth(X)
path, nrm = [X.copy()], [unit(sm(nn))]
for _ in rows[1:]:
    cur, nn = on_cloth(path[-1] + down(nrm[-1]) * STEP)
    cur, nn = on_cloth(sm(cur) * 0.5 + cur * 0.5)          # 抹平後要再落回布面，不然會陷進去
    path.append(cur)
    nrm.append(unit(sm(nn)))
path, nrm = np.array(path), np.array(nrm)                  # (列, 欄, 3)
kr = int(round(RIB_W / STEP)) + 1
ph = 2 * np.pi * np.arange(nc) / SUB
lift = 0.08 + 0.025 * np.cos(ph)
rv = (path[:kr] + nrm[:kr] * lift[None, :, None]).reshape(-1, 3)
ribF, grvF = [], []
for i in range(kr - 1):
    for j in range(nc):
        a, b, c, d = i * nc + j, i * nc + (j + 1) % nc, (i + 1) * nc + (j + 1) % nc, (i + 1) * nc + j
        (grvF if np.cos(ph[j] + np.pi / SUB) < -0.4 else ribF).extend([[a, b, c], [a, c, d]])
ribF, grvF = np.array(ribF), np.array(grvF)
# 羅紋下緣外側 0.2 cm 的車縫線
f_ = (RIB_W + 0.2) / STEP
i0, a_ = int(f_), f_ - int(f_)
ln, nl = path[i0] * (1 - a_) + path[i0 + 1] * a_, nrm[i0]
ln, nl = np.vstack([ln, ln[:1]])[::3], np.vstack([nl, nl[:1]])[::3]
stitch = m.merge([m.stitch, m.strip(ln, nl, w=0.05, lift=0.06)])

parts = [("garment", V, gf), ("collar", np.zeros((0, 3)), np.zeros((0, 3), int)), ("rib", rv, ribF), ("rib_groove", rv, grvF),
         ("placket", *m.placket), ("stitch", *stitch), ("buttons", *m.buttons), ("button_holes", *m.holes)]
outp = m.OUT / f"alt_attach_{m.NAME}{m.TAG}.obj"
with open(outp, "w", encoding="utf-8") as fh:
    fh.write(f"# rib_neck.py 產生｜{m.CODE} {m.SZ}{m.TAG}｜圓領羅紋＋門襟貼片｜單位 cm\n")
    o = 0
    for name, v, f in parts:
        fh.write(f"o {name}\n")
        fh.writelines("v %.5f %.5f %.5f\n" % tuple(p) for p in v)
        fh.writelines("f %d %d %d\n" % tuple(t + o + 1) for t in np.asarray(f))
        o += len(v)
print(f"羅紋：寬 {RIB_W} cm、{nc // SUB} 條；領口邊移動最多 {np.linalg.norm(d_loop, axis=1).max():.2f} cm")
print(f"衣服三角形翻面：{flip} 個；頂點在身體裡：{inbody} 個；翻領三角形中心陷進衣服：0 / 0（沒有翻領）")
print(f"合併後：{len(V)} 頂點（只有衣身）、{len(gf)} 三角形；貼片 {sum(len(v) for _, v, _ in parts[2:])} 頂點")
print("網格：", outp)

if __name__ == "__main__":
    c0 = X[0] / 100
    BLUE = np.array(m.BLUE)
    fig, ax = plt.subplots(1, 4, figsize=(20, 5.4))
    for a, (vn, yaw, pitch, cen, half) in zip(ax, [("正面", 0, 4, c0, 0.11), ("斜前方", 35, 10, c0, 0.11),
                                                    ("側面", -90, 5, X.mean(0) / 100, 0.11), ("背面", 180, 10, X.mean(0) / 100, 0.12)]):
        sc = m.rt.Scene(m.cam_at(cen, yaw, pitch, half, 1600))
        sc.add_body()
        sc.add_mesh(V / 100, m.plain, color=m.WHITE)
        for (name, v, f), col in zip(parts[2:], (BLUE, BLUE * 0.75, BLUE, m.THREAD, m.BTN, m.DARK)):
            if len(f):
                sc.add_mesh(v / 100, f, color=tuple(col))
        a.imshow(sc.image(ao=0.7))
        a.set_title(vn)
        a.axis("off")
    fig.suptitle(f"{m.CODE} {m.SZ}{m.TAG} 圓領羅紋＋門襟｜領口 {m.Ltot:.1f} cm")
    fig.tight_layout()
    fig.savefig(outp.with_suffix(".png"), dpi=70)
