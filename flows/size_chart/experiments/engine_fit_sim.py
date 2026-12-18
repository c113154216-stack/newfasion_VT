"""gr 衣服放進紀泓宇的引擎（只讀，不改 engine/）：穿上、靜置 HOLD 格，存頂點給 engine_fit_measure.py 量（2026-12-17）。
要用裝了引擎套件（warp）的 python 跑，不是 .venv。環境變數 TPOSE=1：身體停在 T 字，否則停在動作第一格（A 字，手臂往下 45°）。
用法：python engine_fit_sim.py z06Mgr,z04Mgr 90 lab:turn:1 <輸出資料夾> [VTO_PROJ 路徑]"""
import sys, os
from pathlib import Path
import numpy as np
VTO = Path(sys.argv[5]) if len(sys.argv) > 5 else Path(__file__).resolve().parents[4] / "VTO_PROJ"
ENG = VTO / "engine"; os.chdir(ENG); sys.path.insert(0, str(ENG))
from tools.viewer import load_motion, build_dressed
from cloth import constraints as cons
from cloth.xpbd import ClothState, SolverParams, XPBDSolver
codes, HOLD, motion, out = sys.argv[1].split(","), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
m = load_motion(motion); first = (m.rest if os.environ.get("TPOSE") else m.frames[0]).astype(np.float64)
for code in codes:
    d = build_dressed(code, m)
    gv, gf = np.asarray(d.garment.vertices), np.asarray(d.garment.faces)
    solver = XPBDSolver(constraints=cons.build(gv, gf), params=SolverParams(), body_vertices=first, body_faces=m.faces, attachment=d.binding)
    init = d.follow.positions(first)
    solver.set_state(ClothState(positions=init, velocities=np.zeros_like(init)))
    for _ in range(HOLD):
        st = solver.step(body_vertices=first)
    np.savez(out / f"{code}.npz", rest=gv, faces=gf, init=init, settled=st.positions, body=first, body_faces=m.faces)
    print("saved", code, flush=True)
