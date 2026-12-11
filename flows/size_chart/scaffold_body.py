# -*- coding: utf-8 -*-
r"""縫衣服用的「架子」身體（2026-12-10）：瘦的軀幹 ＋ β=0 身體的肩膀和手臂。

為什麼：縫衣服的身體只用來決定衣服縫好的形狀（引擎裡衣服還是穿在使用者身上），它要做到兩件事：
  1. 軀幹比衣服小：尺寸表胸圍比身體小的合身款（z05、z07）才不會被撐開 → 用瘦的 betas 身體
  2. 肩膀、手臂夠寬：落肩款（z06）的肩線和袖子要靠肩膀、上臂撐住
很瘦的 betas 身體（胸圍 69）手臂只剩約 2.4 cm 粗（β=0 是 11.9），z06 縫上去肩角被壓 1～2.5 cm、
肩寬短 0.6～1.9、袖子皺成一團短 1～2.4。SMPL-X 的 betas 沒有單獨管肩寬的，所以直接混合頂點：
同一套拓樸，軀幹中間（|x| < X_IN）用瘦身體，往外到 X_OUT 漸變成 β=0；高度上腋下以下用瘦身體，
腋下往上 Y_HI 內漸變。手臂整條、肩膀都是 β=0，脖子、頭、腋下以下的軀幹和腿是瘦身體。
結果（_batch_hybrid）：z06 肩寬差 −0.2～−0.6、袖長 −0.7～+0.2，z07 照舊，布都沒被拉長。不像人沒關係。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "body_fit"))
import measure_body as mb  # noqa: E402
import smplx_body  # noqa: E402

X_IN, X_OUT = 6.0, 12.0  # cm，離身體中線多遠開始／完全換成 β=0
Y_LO, Y_HI = 0.0, 4.0    # cm，腋下往上多高開始／完全換成 β=0


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def make_scaffold(gender, betas):
    """回傳 (頂點 m, 面, 蒙皮權重)，介面和 smplx_body.make_body 一樣。"""
    v0, f, _ = smplx_body.make_body(gender)
    v1, _, wts = smplx_body.make_body(gender, betas)
    c1 = v1 * 100
    armpit = mb.measure(c1, f)["_levels"]["腋下（胸圍）"]
    w = _smooth((np.abs(c1[:, 0]) - X_IN) / (X_OUT - X_IN)) * _smooth((c1[:, 1] - armpit - Y_LO) / (Y_HI - Y_LO))
    return v1 + w[:, None] * (v0 - v1), f, wts
