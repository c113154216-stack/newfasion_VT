"""量 engine_fit_sim.py 存的頂點：原本網格／剛穿上／靜置後的胸寬、肩寬（spec_measure 正式量法）＋邊長比（2026-12-17）。
結果（β=0 身體、90 格）：T 字靜置肩寬胸寬都在 ±1 cm；A 字（手臂放下）肩寬 +1.4～+4.5（剛穿上 +2.4～+8.7），
拉長集中在上背和肩膀＝引擎穿衣時布點跟著最近的手臂三角形走；z07 胸 +6.2（胸圍 82 比 β=0 身體小，被撐開）。
用法：.venv/Scripts/python engine_fit_measure.py z06Mgr,z04Mgr <輸出資料夾>
"""
import sys, json; from pathlib import Path; import numpy as np
NF = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(NF / "flows/size_chart")); import spec_measure as sm
out = Path(sys.argv[2])
for code in sys.argv[1].split(","):
    g, size = code[:3], code[3:-2]
    D = NF / "output/spec_to_pattern/_batch_v3_fix" / g / size
    seg = np.array((D / "segmentation.txt").read_text(encoding="utf-8").split())
    rec = json.loads((D / "量測.json").read_text(encoding="utf-8"))
    lm = {k: {s: int(v) for s, v in d.items()} for k, d in rec["量測點"].items()}
    z = np.load(out / f"{code}.npz"); gf = z["faces"]
    row = []
    for k in ("rest", "init", "settled"):
        x = z[k] * 100; ap = sm.armpit(x, seg)
        row.append((sm.chest(x, gf, seg, ap)[0], sm.shoulder(x, gf, seg, lm)))
    e = lambda X: np.linalg.norm(X[gf[:, [0, 1, 2]]] - X[gf[:, [1, 2, 0]]], axis=2)
    r = (e(z["settled"]) / e(z["rest"])).ravel()
    t = rec["尺寸表"]
    print(f"{code}: 尺寸表 胸{t['chest']} 肩{t['shoulder']} | 原本 胸{row[0][0]:.1f} 肩{row[0][1]:.1f} | 剛穿上 胸{row[1][0]:.1f} 肩{row[1][1]:.1f} | 靜置後 胸{row[2][0]:.1f} 肩{row[2][1]:.1f} | 邊長比 中位{np.median(r):.3f} 95%{np.percentile(r,95):.3f}")
