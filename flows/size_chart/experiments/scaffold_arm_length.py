import sys, json; from pathlib import Path; import numpy as np, igl
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R / "flows/size_chart")); sys.path.insert(0, str(R / "flows/body_fit"))
from scaffold_body import make_scaffold; import smplx_body
v, f, _ = make_scaffold("neutral", np.load(R / "flows/size_chart/betas_very_thin.npy")); v = v * 100
M = smplx_body.load_model("neutral"); J = M["J_regressor"] @ (v / 100) * 100
if J.shape[0] < 22: print("J", J.shape)
for side, acr, sh, el, wr in (("左", 4447, 16, 18, 20), ("右", 7183, 17, 19, 21)):
    a = v[acr]; tip = v[np.argmax(v[:, 0] * (1 if a[0] > 0 else -1))]
    print(f"{side} 肩峰 x={a[0]:.1f}  肩關節 x={J[sh,0]:.1f}  手肘 x={J[el,0]:.1f}  手腕 x={J[wr,0]:.1f}  指尖 x={tip[0]:.1f}")
    print(f"   肩峰→手腕 {np.linalg.norm(J[wr]-a):.1f}  肩峰→指尖 {np.linalg.norm(tip-a):.1f}  肩峰→手肘 {np.linalg.norm(J[el]-a):.1f}")
# 衣服
D = R / "output/spec_to_pattern/_batch_v3_fix/z06/L"
x, ff = igl.read_triangle_mesh(str(D / "z06_L.obj")); seg = np.array((D / "segmentation.txt").read_text(encoding="utf-8").split())
rec = json.loads((D / "量測.json").read_text(encoding="utf-8")); lm = rec["量測點"]
st = np.char.startswith(seg, "stitch")
for side, c in lm["肩點"].items():
    arm = np.array([s.startswith((f"{side}_sleeve", f"sl_{side}")) for s in seg])
    loops = igl.all_boundary_loop(ff)
    cand = [lp for lp in loops if np.mean(arm[lp] | st[lp]) > 0.8 and np.sign(x[lp, 0].mean()) == np.sign(x[c, 0])]
    cuff = np.asarray(max(cand, key=lambda lp: abs(x[lp, 0].mean())))
    print(f"衣服 {side}: 肩點 x={x[c,0]:.1f}  袖口布邊 x={x[cuff,0].mean():.1f} (最外 {np.abs(x[cuff,0]).max():.1f})")
print("縫好量到", rec["縫好量到"]); print("尺寸表", rec["尺寸表"])
