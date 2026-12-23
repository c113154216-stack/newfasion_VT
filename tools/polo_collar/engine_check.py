# -*- coding: utf-8 -*-
r"""新領子的衣服在引擎裡「站著＋動起來」的檢查（2026-12-23）。先用 MOVE=1 跑 flows/size_chart/experiments/engine_fit_sim.py。
每件一行：整段動作裡最差的一格——穿進身體的頂點比例（整件、領子）、布邊最多拉長幾倍、領子離脖子最多移動多少。
執行：.venv\Scripts\python tools\polo_collar\engine_check.py <engine_fit_sim 的輸出資料夾>
"""
import sys
from pathlib import Path

import igl
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine_figure import read_alt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def collar_mask(code, sz, n):
    """每個引擎頂點是不是領子；亨利領沒有領子 → 領口往下 3 cm 那一帶不分，回傳全 False。"""
    V, G = read_alt(ROOT / "output" / "polo_collar" / f"alt_attach_{code}_{sz}_nocut.obj")
    used = np.unique(np.vstack([G["garment"], G["collar"]])) if len(G.get("collar", [])) else np.unique(G["garment"])
    assert len(used) == n, (code, sz, len(used), n)
    return np.isin(used, G["collar"]) if len(G.get("collar", [])) else np.zeros(n, bool)


def rigid(a, b):
    """a → b 的剛體轉換（最小平方）。"""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    r = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return lambda x: (x - ca) @ r + cb


def main(d):
    print(f"{'衣服':8}{'格數':>5}{'穿進身體% 站著':>12}{'動作最差':>9}{'領子最差(點)':>12}{'邊長比99% 最差':>14}{'領子相對脖子移動cm 中位／最多':>22}")
    for p in sorted(Path(d).glob("*.npz")):
        z = np.load(p)
        code, sz = p.stem[:3], p.stem[3:-2]
        f, bf, rest = z["faces"].astype(np.int64), z["body_faces"].astype(np.int64), z["rest"].astype(float)
        col = collar_mask(code, sz, len(rest))
        e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
        l0 = np.linalg.norm(rest[e[:, 0]] - rest[e[:, 1]], axis=1)
        st, b0 = z["settled"].astype(float), z["body"].astype(float)
        neck = np.linalg.norm(b0 - st[col if col.any() else rest[:, 1] > rest[:, 1].max() - 0.03].mean(0), axis=1) < 0.10
        inside = lambda x, b: igl.fast_winding_number_for_meshes(b, bf, x) > 0.5  # noqa: E731
        s0 = inside(st, b0)
        rows = []
        for x, b in zip(z["frames"].astype(float), z["bodies"].astype(float)):
            if not np.isfinite(x).all():
                rows.append((999, 999, 999, 999, 999))
                continue
            i = inside(x, b)
            r = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1) / l0
            m = np.linalg.norm(rigid(b0[neck], b[neck])(st[col]) - x[col], axis=1) * 100 if col.any() else np.zeros(1)
            rows.append((100 * i.mean(), i[col].sum(), np.percentile(r, 99), np.median(m), m.max()))
        w = np.array(rows).max(0)
        print(f"{p.stem:8}{len(rows):>7}{100 * s0.mean():>14.2f}{w[0]:>13.2f}{int(w[1]):>12}{w[2]:>16.2f}{w[3]:>16.1f}／{w[4]:.1f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
