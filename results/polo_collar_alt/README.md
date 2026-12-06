# POLO 領幾何搭法：成果網格（z04，S／M／L）

由 `tools/polo_collar/alt_sweep_collar.py` 產生（預設參數，2026-12-06）。原理和規則：`docs/筆記_POLO領_幾何搭法.md`。

| 檔案 | 內容 |
|---|---|
| `z04_<號>_polo_full.obj` | 整件 POLO：衣身＋領子＋門襟＋車縫線＋扣子＋扣眼，用 `o` 分群組；單位 cm；領子帶 UV（u 沿領子、v 從縫線往外，羅紋方向沿 u） |
| `z04_<號>.png` | 五個角度的渲染（正面特寫、斜前方、側面、背面、全身正面） |

- 衣身是第 15 步裁好前領口的 `_polo_cut/z04/<號>`（GarmentCode 版型生成、縫合），衣身本身沒被剪開，門襟、扣子是貼在衣身表面的零件。
- 不含身體網格（SMPL-X 授權不能公開散布）。
- 群組名稱：`garment`、`collar`、`placket`、`stitch`、`buttons`、`button_holes`。
