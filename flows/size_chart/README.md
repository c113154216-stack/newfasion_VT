# size_chart：照廠商尺寸表打版

照商品頁的尺寸表（平放量的 cm）直接打版，不靠 AI 的長度、寬度參數；每個尺碼（S／M／L…）各做一件，縫到同一個身體上比較。
款式（領型、袖型、袖口…）仍沿用 `body_fit` 流程的 design，只改尺寸相關的參數。

| 尺寸表欄位 | 改哪個參數 | 怎麼改 |
|---|---|---|
| 胸寬 | `shirt.width` | 胸寬 × 2 ÷ 身體胸圍，公式直接算；版片在腋下往下 1 cm 量 |
| 衣長 | `shirt.length` | 在 2D 版片上量後片「後領中心到下襬」，按比例修到差 0.2 cm 內 |
| 袖長 | `sleeve.length` | 在 2D 版片上量袖片「肩點到袖口」，按比例修到差 0.2 cm 內 |
| 肩寬 | 打版用身體的 `shoulder_w` | 比身體寬就做成落肩：上衣換成落肩版型 `DropShoulderShirt`（`drop_shoulder.py`，袖籠是腋下到肩點的斜直線，肩點可以超出側縫）、肩斜放平、袖子角度 0、袖山不抽皺。見 `spec_batch.py` 的 `fit2` |

整批（`spec_batch.py`）照上面打好版就縫一次，3D 只量、不回頭修版片（2026-11-24 起）。
3D 量法在 `spec_measure.py`：肩點用 GarmentCode 的縫線資料找（後片袖籠縫線最上端），距離用精確的布面最短距離。

**量法（2026-12-16 定，照 ZOZO 尺寸表「着丈＝後襟ぐり中心～裾」和 NET 尺寸圖）：**

| 欄位 | 從哪量到哪 | 3D 怎麼量 |
|---|---|---|
| 衣長 | 後領中心 → 下襬 | 沿後片布面（`spec_measure.length`、`back_neck_center`） |
| 胸寬 | 腋下往下 1 cm，平放 | 橫切衣身，布實際繞的長度 ÷ 2，皺褶攤平也算（`spec_measure.chest`）；開襟衫一樣（＝扣起來平放） |
| 肩寬 | 左肩點 → 右肩點 | 沿後片布面 |
| 袖長 | 肩點 → 袖口 | 沿袖子上緣 |

12-16 前：衣長從肩頸點量（比後領中心高，衣服做短 0.7～2.4 cm）；胸寬用腋下 2.5 cm 的凸包（皺褶不算，比布長小 0～1.8 cm）。`_batch_v3` 起是新量法；`_batch_grade`、`_batch_rib` 和 gr 舊版是舊量法。
驗證過程和圖在 `docs/驗證_尺寸/`。

## 程式（照順序跑）

| 程式 | 做什麼 | 輸出 |
|---|---|---|
| `spec_to_pattern.py` | 照尺寸表打版，只在 2D 版片上量，每輪不到 1 秒 | `output/spec_to_pattern/<衣服>/` 各尺碼的 design、版片圖 |
| `spec_sew_compare.py` | 縫到 SMPL-X 中性身體上，比較三種肩寬 | `縫合_<尺碼>.png` |
| `spec_sizes.py` | 多個尺碼一起縫（預設 S、M、L）並排比較 | `尺碼_<S-M-L>.png`、`尺碼/<尺碼>/` |
| `spec_flatlay.py` | 各尺碼攤平成 2D 疊在一起，像商品平拍照 | `平放_<S-M-L>.png` |
| `spec_batch.py` | 整批：7 件網路衣服、每個尺碼打版＋縫合＋量 3D | `_batch/<代號>/<尺碼>/`（`.obj`、`量測.json`） |
| `spec_measure.py` | 3D 量測點（肩點、肩頸點）和精確布面距離，`spec_batch.py` 用 | — |
| `spec_batch_textures.py` | 替已經匯出的衣服補縫線貼圖（網格、試穿清單不動）；縫合資料夾被蓋掉時先重縫，再用 `experiments/remap_boxmesh.py` 對回原本的頂點編號 | — |
| `scaffold_body.py` | 縫衣服用的架子身體：瘦軀幹＋β=0 肩膀手臂（`--betas … --scaffold`） | — |
| `spec_fix.py` | 縫好的衣服直接改網格，把尺寸表欄位補到 ±0（三角形不動，只搬點） | `<批次>_fix/<代號>/<尺碼>/`（格式同 `spec_batch`，可直接匯出） |
| `experiments/z03_drop_grade.py` | z03（尺寸表沒肩寬）補估計肩寬「肩幅＝身幅」，落肩＋放碼重縫 | `_batch_grade/z03/` |
| `drop_shoulder.py` | 落肩版型 `DropShoulderShirt`（GarmentCode 原本的檔案沒改，import 時註冊進 MetaGarment） | — |
| `experiments/drop_compare.py` | 舊做法（Shirt）和落肩版型的對照表 | `對照表.json` |
| `experiments/measure_demo_hem.py`、`measure_demo_chart.py` | 量法示範圖：下襬一圈怎麼切、尺寸表四項實際量的那條路（z01 M） | `_measure_demo/*.png` |
| `experiments/scaffold_arm_length.py` | 架子身體手長檢查：混合權重看高度，T-pose 前臂和手還是很瘦身體的，肩峰→手腕 42.2（β=0 是 48.8） | 只印數字 |
| `experiments/engine_fit_sim.py`、`engine_fit_measure.py`、`engine_fit_figure.py` | gr 衣服放進引擎（只讀）靜置後量胸寬、肩寬：T 字 ±1；手臂放下肩寬 +1.4～+4.5（引擎穿衣時肩膀的布跟著手臂走被拉長） | 自己指定的資料夾 |
| `spec_batch_figure.py`、`spec_batch_export.py` | 整批出圖、匯出給 engine 和試穿頁 | |

在 repo 根目錄：

整批（2026-11-25 的 `_batch` 就是這樣跑的：落肩款用落肩版型、袖籠深 ×1.2）：

```bash
set DROP_ARMHOLE_SCALE=1.2
.venv\Scripts\python flows\size_chart\spec_batch.py --drop b
.venv\Scripts\python flows\size_chart\spec_batch.py --summary
.venv\Scripts\python flows\size_chart\spec_batch_figure.py
.venv\Scripts\python flows\size_chart\spec_batch_export.py C:/Users/User/Desktop/VTO_PROJ
```

`--drop b`：判定是落肩款就用落肩版型（`--drop a`＝Shirt 推不到才換；不加＝全部用 Shirt）。`DROP_ARMHOLE_SCALE` 程式預設還是 1.0，1.2 是從 z04 M、z06 M 試出來的（還沒定成預設）。

換縫衣服的身體（2026-12-09～10）：

```bash
:: 瘦身體（尺寸表胸圍比 β=0 身體小的合身款，z05、z07）
.venv\Scripts\python flows\size_chart\spec_batch.py z07_U領長袖T --drop b --out _batch_smallbody --betas <betas.npy>
:: 架子身體：瘦軀幹＋一般人的肩膀和手臂（落肩款的肩寬才推得出去）
.venv\Scripts\python flows\size_chart\spec_batch.py z06_長袖T z07_U領長袖T --drop b --out _batch_hybrid --betas C:/Users/User/Desktop/newfashion_VT/flows/size_chart/betas_very_thin.npy --scaffold
.venv\Scripts\python flows\size_chart\spec_batch_export.py C:/Users/User/Desktop/VTO_PROJ --batch _batch_hybrid --betas C:/Users/User/Desktop/newfashion_VT/flows/size_chart/betas_very_thin.npy --scaffold --suffix sc --label 架子身體
```

縫衣服的身體只決定衣服縫好的形狀（引擎裡衣服還是穿在使用者身上），要做到：軀幹比衣服小（不被撐開）、肩膀手臂夠寬（落肩撐得住）。
很瘦的 betas 身體（胸圍 69）手臂只剩約 2.4 cm 粗，z06 肩角被壓 1～2.5 cm、肩寬短到 −1.9、袖長短到 −2.4；
換架子身體後 z06 肩寬 −0.2～−0.6、袖長 −0.7～+0.2，z07 照舊，布都沒被拉長（`scaffold_body.py` 開頭有說明）。
`betas_very_thin.npy`：很瘦身體的 8 個 betas（胸圍 69、腰 52.8、臀 74.1，身高 172），路徑要給絕對路徑（spec_to_pattern 會切換工作目錄）。
架子身體上 z06 的頸肩固定點只剩 0～4 個（領口離細脖子超過 1 cm），engine 試穿 z06 M（0 個）領口還在脖子上、沒有滑掉。

放碼＋直接改到尺寸表（2026-12-15，試穿頁代號尾巴 `gr`）：

```bash
set DROP_ARMHOLE_SCALE=1.2
.venv\Scripts\python flows\size_chart\spec_batch.py z01_帽T z02_襯衫 z04_POLO z05_開襟衫 z06_長袖T z07_U領長袖T --drop b --out _batch_grade --betas C:/Users/User/Desktop/newfashion_VT/flows/size_chart/betas_very_thin.npy --scaffold --grade
.venv\Scripts\python flows\size_chart\experiments\z03_drop_grade.py
.venv\Scripts\python flows\size_chart\spec_fix.py --batch _batch_grade
.venv\Scripts\python flows\size_chart\spec_batch_export.py C:/Users/User/Desktop/VTO_PROJ --batch _batch_grade_fix --betas C:/Users/User/Desktop/newfashion_VT/flows/size_chart/betas_very_thin.npy --scaffold --suffix gr --label 放碼＋照尺寸表
```

- `--grade`（放碼）：尺寸表只給胸寬、肩寬、衣長、袖長，以前領口寬、袖籠深、袖子粗細每個尺碼都一樣。現在尺寸表中間那一碼當基準，
  每差一碼（平放胸寬差 2 cm）領口寬 +0.6、打版身體袖籠深 +0.5 cm（袖子接在袖籠上，上臂、袖口跟著變粗），是一般針織上衣放碼的常見值，
  不是品牌的真實數字（`spec_batch.grade_for`）。z06 縫好量：上臂一圈 XXS→L 33.6→37.8（沒放碼 35.0～35.9 沒規律），領口一圈 46.4→50.4。
- `spec_fix.py`：縫好的 3D 和尺寸表差 ±1 cm 左右（布皺、被身體壓），engine 把匯出時的邊長當布原長，所以直接改網格補到 ±0。
  每個欄位只沿一個方向、只動一個區域（見程式開頭），領口、袖口、袖子粗細不動。25 件改完：翻面 0、穿模 ≤0.22%（z05 0.4～0.6%）、
  95% 的邊變化 ≤3.3%（z05 7.5～8%：胸要縮 3～4 cm，最長一條邊 +31%）。開襟量法（胸寬＝胸線那段布長 ÷ 2）只給 z05，
  其他件會被縫線附近的斷點誤判成開襟。
- z03 尺寸表沒有肩寬，照片是落肩：估「肩幅＝身幅」（M 68，試過 62／68／74，68 最像），只寫在暫存複本，不改資料檔。
- 袖口／下襬羅紋（2026-12-16，`spec_batch.CUFF`、`HEM_RIB`）：照商品照補，高度是目測。AI 給的 7 件袖子末端都是 39～47 cm 一圈（`end_width` 0.89～0.94＝直筒），
  縮口全靠袖口布收。z03 袖口羅紋 12 cm、收 2 倍＋下襬羅紋 8 cm；z04 袖口 7 cm、收 1.6 倍＋下襬羅紋 7 cm；z05 窄袖（`end_width` 0.55）＋袖口 3 cm；
  z07 窄袖（0.5）、拿掉袖口布。z05 是開襟，GarmentCode 的下襬羅紋是一整圈（會把前襟縫起來），不加。領口羅紋 GarmentCode 沒有，還沒做。
  這 4 件重縫在 `_batch_rib`（z03：`experiments/z03_drop_grade.py _batch_rib`），`spec_fix.py --batch _batch_rib`，再照上面匯出（代號一樣是 gr、原地換掉）。
- 匯出的頸肩固定點（2026-12-16）照 β=0 身體挑（`spec_batch_export.neck_pins`），1 cm 內少於 30 個放寬到 3 cm；照架子身體挑只有 0～3 個，engine 裡衣服整件往下滑。
- 量法改成後領中心／腋下 1 cm 布長之後（2026-12-16），7 件 25 個尺碼全部重縫在 `_batch_v3`（指令同上，`--out _batch_v3`；z03：`experiments/z03_drop_grade.py _batch_v3`），
  `spec_fix.py --batch _batch_v3`，再用 `--batch _batch_v3_fix` 匯出，代號一樣是 gr、原地換掉。縫好還沒改前：衣長、肩寬、袖長大多 ±1 cm，
  胸寬 +0.3～+2.0（布長含皺褶）；改完 4 項全部 ±0.07 內（腋下重找再量）、左右袖長各 ±0.00；95% 的邊變化 1.7～3.7%、最長一條 2.7～10.4%
  （z05 從 15～20% 降到 7～10%）、翻面 0、穿模 ≤0.32%（z07 M 0.51%）。用舊量法量新衣服：衣長（肩頸點）長 0.7～2.7、胸寬（凸包）小 0.1～1.6。
  過程中修了兩個問題：後領中心原本用位置猜（肩頸點正中間 ±0.5 cm），z04 後中心偏 0.6 cm 抓到下面 3 cm 的點，改成照後中心縫線找；
  胸寬修正往上 2.5 cm 就漸變到 0，T-pose 橫的袖子下半收、上半不動被剪切（單條邊 20%），改成 10 cm（`spec_fix.CHEST_TAPER_UP`）。
- `spec_fix` 的腋下高度第一輪量到後固定（2026-12-16）：改胸寬會推袖子，腋下的點換一個就跳 0.45 cm，胸寬來回震盪（z04 S 一直差 0.4）。

單件、單尺碼：

```bash
.venv\Scripts\python flows\size_chart\spec_to_pattern.py flows\size_chart\網路衣服_尺寸資料\z06_長袖T
.venv\Scripts\python flows\size_chart\spec_sizes.py flows\size_chart\網路衣服_尺寸資料\z06_長袖T S,M,L
```

款式目前借 `body_fit` 匯出的 i10 紅色圓領長袖 T（`output/physics_export/neutral/i10_red_crew_long_sleeve_tee/design_used.yaml`），要先跑過 `body_fit/export_neutral.py`。
打版、縫合直接用 `body_fit/` 的程式（`design_to_mesh.py`、`export_neutral.py` 的 `build()`）。

## 資料

[`網路衣服_尺寸資料/`](網路衣服_尺寸資料/README.md)：ZOZOTOWN 7 件衣服的尺寸表（`尺寸.json`、`全部尺寸.json`）。商品照只放本機，不上傳。
