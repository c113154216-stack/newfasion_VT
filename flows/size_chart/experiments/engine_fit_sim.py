"""衣服放進紀泓宇的引擎（只讀，不改 engine/）：照引擎自己的開場方式穿上、靜置 HOLD 格，存頂點給 engine_fit_measure.py、
tools/polo_collar/engine_figure.py 用（2026-12-17；2026-12-23 改成跟 12-23 版引擎一樣：先穿 T 字再放下手臂、手臂留在自己的袖子裡）。
要用裝了引擎套件（warp）的 python 跑，不是 .venv。環境變數：
  TPOSE=1  身體停在 T 字，否則停在動作第一格（A 字，手臂往下 45°）
  MOVE=1   靜置後接著跑完整段動作，每 5 格存一次（frames、bodies）
用法：python engine_fit_sim.py z06Mgr,z04Mgr 90 lab:turn:1 <輸出資料夾> [VTO_PROJ 路徑]"""
import sys, os
from pathlib import Path
import numpy as np
VTO = Path(sys.argv[5]).resolve() if len(sys.argv) > 5 else Path(__file__).resolve().parents[4] / "VTO_PROJ"
codes, HOLD, motion, out = sys.argv[1].split(","), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]).resolve()
ENG = VTO / "engine"; os.chdir(ENG); sys.path.insert(0, str(ENG)); sys.dont_write_bytecode = True
from tools.viewer import load_motion, build_dressed
from cloth import constraints as cons
from cloth.dress import DRESSING, opening, run_opening
from cloth.regions import solver_regions
from cloth.xpbd import ClothState, SolverParams, XPBDSolver
m = load_motion(motion); first = (m.rest if os.environ.get("TPOSE") else m.frames[0]).astype(np.float64)
for code in codes:
    d = build_dressed(code, m)
    gv, gf = np.asarray(d.garment.vertices), np.asarray(d.garment.faces)
    start, init, bodies = opening(d.follow, gv, m.rest, first, m.gender, DRESSING)
    solver = XPBDSolver(constraints=cons.build(gv, gf), params=SolverParams(), body_vertices=start, body_faces=m.faces, attachment=d.binding,
                        **solver_regions(m.rest, gv, gf, m.faces, m.gender, d.regions))
    solver.set_state(ClothState(positions=init, velocities=np.zeros_like(init)))
    run_opening(solver, bodies, lambda b: solver.step(body_vertices=b))
    st = solver.step(body_vertices=first); dressed = np.array(st.positions)
    for _ in range(HOLD):
        st = solver.step(body_vertices=first)
    settled = np.array(st.positions); keep, kb, kt = [], [], []
    if os.environ.get("MOVE"):
        for t, b in enumerate(m.frames):
            st = solver.step(body_vertices=b.astype(np.float64))
            if t % 5 == 0:
                keep.append(np.array(st.positions, dtype=np.float32)); kb.append(b); kt.append(t)
    np.savez(out / f"{code}.npz", rest=gv, faces=gf, init=dressed, settled=settled, body=first, body_faces=m.faces,
             frames=np.array(keep), bodies=np.array(kb), at=np.array(kt), regions=np.asarray(d.regions) if d.regions is not None else [])
    print("saved", code, len(m.frames), flush=True)
