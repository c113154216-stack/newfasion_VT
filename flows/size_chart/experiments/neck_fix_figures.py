# -*- coding: utf-8 -*-
r"""落肩款領口修正（keep_neck_width／keep_neck_depth，2026-12-02）的對比圖：
  1. z04 M 修正前後：2D 版片的前片、後片領口疊在一起；下面是版片上量的領口寬、前後領深
  2. 重跑結果：四件落肩款 16 個尺碼，各尺寸項目和尺寸表的差（修正前 vs 修正後）

修正前的結果在 output/spec_to_pattern/_batch_before_neckwidth_1201（備份），z04 M 另外複製到 _cmp_old（含當時的縫線表）。
執行（newfashion_VT 根目錄）：
  set DROP_ARMHOLE_SCALE=1.2
  .venv\Scripts\python flows\size_chart\experiments\neck_fix_figures.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.stdout.reconfigure(encoding="utf-8")
import spec_batch as sb  # noqa: E402  （會切到 GarmentCodeRC 目錄）
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from assets.bodies.body_params import BodyParameters  # noqa: E402
from assets.garment_programs.meta_garment import MetaGarment  # noqa: E402

ROOT = sb.sp.ROOT
SP = ROOT / "output" / "spec_to_pattern"
OUT = ROOT / "docs" / "images" / "週記12"
sys.path.insert(0, str(ROOT / "tools" / "polo_collar"))
sys.path.insert(0, str(ROOT / "docs" / "驗證_貼圖"))
plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
OLD_C, NEW_C = "#888780", "#1D9E75"
# 目標：原本身體（沒做落肩技巧）上，同一組領口參數的領口寬、前／後領深（cm）
TARGET_W, TARGET_FD, TARGET_BD = 21.9, 8.8, 1.9


def panels(batch_dir, body_yaml):
    d = yaml.safe_load(open(batch_dir / "design.yaml", encoding="utf-8"))["design"]
    body = BodyParameters(str(body_yaml))
    return MetaGarment("cmp", body, d).assembly().pattern["panels"]


def neck_outline(panel):
    """版片外框；以「中心線上方那點」為原點（x＝0 是前／後中心，y＝0 是中心線最上面那點）。"""
    pts, edges = sb.sp.sample_panel(panel)
    v = np.asarray(panel["vertices"], float)
    center = v[np.abs(v[:, 0]) < 1e-6]
    y0 = center[:, 1].max() if len(center) else v[:, 1].max()
    return [e - [0, y0] for e in edges], v[:, 1].max() - y0


def fig_before_after():
    import igl
    import neck
    import render_textured as rt
    cases = [("修正前", SP / "_cmp_old" / "z04" / "M", SP / "_batch_before_neckwidth_1201" / "_bodies" / "z04_M.yaml", OLD_C, "_cmp_old"),
             ("修正後", SP / "_batch" / "z04" / "M", SP / "_batch" / "_bodies" / "z04_M.yaml", NEW_C, "_batch")]
    fig = plt.figure(figsize=(14, 10))
    # 上排：2D 版片（右前片、右後片的領口附近）
    for j, part in enumerate(("right_ftorso", "right_btorso")):
        ax = fig.add_axes([0.05 + j * 0.48, 0.55, 0.42, 0.38])
        for name, d, yml, c, _ in cases:
            pn = panels(d, yml)
            key = next(k for k in pn if k.endswith(part.split("_", 1)[1]) and k.startswith("right"))
            edges, snp_h = neck_outline(pn[key])
            for k, e in enumerate(edges):
                ax.plot(np.abs(e[:, 0]), e[:, 1], c=c, lw=2.5 if c == NEW_C else 2, ls="-" if c == NEW_C else "--",
                        label=f"{name}（頸側點比中心高 {snp_h:.1f} cm）" if k == 0 else None)
        ax.set_xlim(-1, 22)
        ax.set_ylim(-6, 12)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.axvline(0, c="k", lw=0.6)
        ax.set_title(("前片" if "f" in part.split("_")[1][:1] else "後片") + "的領口（2D 版片，0＝中心線最上面那點）", fontsize=13)
        ax.set_xlabel("離中心線（cm）")
        ax.legend(fontsize=10, loc="upper right")
    # 下排：直接從 2D 版片量的三個數字（領口寬＝2×頸側點離中心線；前／後領深＝頸側點比中心高）
    #   目標＝原本身體（沒做落肩技巧）上同一組參數會得到的值（fix_neck_depth 量的 8.8／1.9）
    vals = {}
    for name, d, yml, c, _ in cases:
        pn = panels(d, yml)
        row = []
        for part in ("ftorso", "btorso"):
            key = next(k for k in pn if k.startswith("right") and k.endswith(part))
            v = np.asarray(pn[key]["vertices"], float)
            center = v[np.abs(v[:, 0]) < 1e-6]
            y0 = center[:, 1].max()
            top = v[np.argmax(v[:, 1])]
            row.append((abs(top[0]), top[1] - y0))
        vals[name] = [2 * row[0][0], row[0][1], row[1][1]]
    target = [TARGET_W, TARGET_FD, TARGET_BD]
    ax = fig.add_axes([0.08, 0.06, 0.86, 0.36])
    labels = ["領口寬（左右頸側點距離）", "前領深", "後領深"]
    xs = np.arange(3)
    for k, (name, c, hatch) in enumerate((("修正前", OLD_C, None), ("目標（原本身體）", "#D9C3B0", None), ("修正後", NEW_C, None))):
        y = vals[name] if name in vals else target
        b = ax.bar(xs + (k - 1) * 0.26, y, 0.24, color=c, label=name)
        ax.bar_label(b, fmt="%.1f", fontsize=11)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("cm")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=11, loc="upper right")
    ax.set_title("2D 版片上量到的數字：修正前被撐寬、吃淺；修正後回到目標", fontsize=13)
    fig.suptitle("z04 POLO M：落肩款領口修正前後（2D 版片）", fontsize=15)
    fig.savefig(OUT / "領口修正前後.png", dpi=90)
    print("圖：", OUT / "領口修正前後.png")


def fig_rerun():
    names = {"chest": "胸寬", "shoulder": "肩寬", "length": "衣長", "sleeve": "袖長", "hem": "下襬圍"}
    rows = []
    for code in ("z01", "z02", "z04", "z06"):
        for d in sorted((SP / "_batch" / code).iterdir()):
            if not (d / "量測.json").exists():
                continue
            new = json.loads((d / "量測.json").read_text(encoding="utf-8"))
            old = json.loads((SP / "_batch_before_neckwidth_1201" / code / d.name / "量測.json").read_text(encoding="utf-8"))
            for k, t in new["尺寸表"].items():
                if k in names:
                    rows.append((f"{code} {d.name}", names[k], old["縫好量到"][k] - t, new["縫好量到"][k] - t))
    items = [n for n in names.values() if any(r[1] == n for r in rows)]
    fig, axes = plt.subplots(1, len(items), figsize=(3.4 * len(items), 6.4), sharey=True)
    labels = list(dict.fromkeys(r[0] for r in rows))
    yy = {lab: i for i, lab in enumerate(labels)}
    for ax, it in zip(axes, items):
        sel = [r for r in rows if r[1] == it]
        for lab, _, o, n in sel:
            y = yy[lab]
            ax.plot([o, n], [y, y], c="#B4B2A9", lw=1)
            ax.scatter(o, y, s=36, facecolors="none", edgecolors=OLD_C, zorder=3)
            ax.scatter(n, y, s=36, c=NEW_C, zorder=4)
        ax.axvline(0, c="k", lw=0.8)
        ax.axvspan(-1, 1, color=NEW_C, alpha=0.07)
        ax.set_title(it, fontsize=13)
        ax.set_xlabel("縫好量到 − 尺寸表（cm）")
        ax.grid(axis="x", alpha=0.3)
        ax.set_xlim(-3, 3)
    axes[0].set_yticks(range(len(labels)))
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    axes[0].scatter([], [], s=36, facecolors="none", edgecolors=OLD_C, label="修正前")
    axes[0].scatter([], [], s=36, c=NEW_C, label="修正後")
    fig.legend(loc="lower center", ncol=2, fontsize=11, frameon=False)
    diffs = [abs(n - o) for *_, o, n in rows]
    fig.suptitle(f"落肩款 4 件、16 個尺碼重跑：和尺寸表的差（淺綠底＝1 cm 內）；修正前後最大變動 {max(diffs):.1f} cm", fontsize=14)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(OUT / "重跑結果.png", dpi=90)
    print("圖：", OUT / "重跑結果.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_before_after()
    fig_rerun()
