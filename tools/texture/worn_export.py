# -*- coding: utf-8 -*-
r"""引擎穿好的結果（engine_fit_sim.py 的 npz，要 MOVE=1）→ worn_viewer.html 讀的檔案（2026-12-24）。
跑法：.venv\Scripts\python tools\texture\worn_export.py <npz 資料夾> <auto_fabric.py 的輸出資料夾>
每件衣服的資料夾多放 worn.json（面、格數）和 worn.bin（float32：每格衣服頂點接著身體頂點）。"""
import json
import sys
from pathlib import Path

import numpy as np

src, out = Path(sys.argv[1]), Path(sys.argv[2])
for z in sorted(src.glob("*.npz")):
    d = next(out.glob(z.stem + "_*/"), None)
    if d is None:
        continue
    q = np.load(z, allow_pickle=True)
    v, f = [], []
    for ln in open(d / f"{d.name}.obj", encoding="utf-8"):
        if ln.startswith("v "):
            v.append([float(t) for t in ln.split()[1:4]])
        elif ln.startswith("f "):
            f.append([int(t.split("/")[0]) - 1 for t in ln.split()[1:4]])
    v, f = np.array(v), np.array(f)
    t = q["rest"] - v
    assert np.array_equal(f, q["faces"]) and np.abs(t - t.mean(0)).max() < 1e-3, f"{d.name}：引擎的衣服和 OBJ 對不上"
    C = np.concatenate([q["settled"][None], q["frames"]]).astype(np.float32)
    B = np.concatenate([q["body"][None], q["bodies"]]).astype(np.float32)
    np.concatenate([C.reshape(len(C), -1), B.reshape(len(B), -1)], 1).tofile(d / "worn.bin")
    (d / "worn.json").write_text(json.dumps({"n": len(C), "nv": len(v), "nb": B.shape[1], "bf": q["body_faces"].ravel().tolist()}))
    print(d.name, "格數", len(C))
