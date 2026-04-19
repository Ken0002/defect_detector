# Defect Detector

這個專案目前在做兩件事：

1. 對乾淨影片注入少量、短暫、類似 TV output glitch 的 defect。
2. 在沒有 golden reference 的前提下，偵測影片中的瞬時異常幀。

目前狀態摘要：

- 已有 defect injector。
- 已有 no-reference video detector。
- 已有 defect 說明圖與文件。
- 已有 batch evaluation 工具。
- detector 已改成 sliding buffer，不再把整支影片全載進記憶體。
- `case1` 目前 clean baseline 可做到 `0 false positive`。

## 先看這 3 點

- `freeze bad_region` 不是整張畫面 freeze，而是只有局部區塊卡住。那塊區域顯示的是前幾幀的舊內容，其他區域仍正常更新。
- README 圖片裡的紅框，以及 detector 輸出影片裡的紅框，都是工具加上的位置標註，用來告訴你異常在哪裡。紅框本身不是 defect 現象。
- 目前 pipeline 的主要優先順序是 `anomaly detection + localization`。`defect_type` 與 `defect_subtype` 先當作 hint，不是最終判定。以 `case1` 的 batch eval 來看，偵測能力明顯強於分類能力，但 recall 還沒有高到可以說「異常已經完全抓乾淨」。

## 目錄結構

```text
.
├── README.md
├── requirements-video.txt
├── docs/
│   └── images/
│       ├── defect_types_overview.png
│       ├── detector_overlay_example.png
│       └── freeze_bad_region_explained.png
├── scripts/
│   ├── batch_evaluate_defects.py
│   ├── compare_image_with_gt.py
│   ├── detect_video_defects.py
│   ├── generate_doc_images.py
│   └── inject_video_defects.py
├── inputs/
│   ├── case1/
│   │   └── case1.mp4
│   └── synthetic/
│       └── sample_clean.mp4
└── experiments/
    ├── case1/
    │   ├── batch_eval_v2/
    │   ├── clean_baseline/
    │   ├── seed2_partial_recall/
    │   └── seed3_full_recall/
    └── synthetic/
        ├── flicker_smoke/
        └── mixed_smoke/
```

## 這個專案裡用到的 defect 類型

目前 injector 會產生 3 類 defect：

1. `noise`
   - 在單幀或少數幀加入高頻雜訊與少量 speckle。
   - 類似 TV output 瞬間出現雪花點、抖動雜訊。
2. `flicker`
   - 單幀或少數幀出現亮度 / 色彩增益瞬時飄動。
   - 類似畫面閃一下、偏亮、偏暗、偏色。
3. `bad_region`
   - 只有局部區域壞掉，不是整張畫面都有問題。
   - 目前有 3 個 subtype：
     - `blank`
     - `pixelate`
     - `freeze`

### Defect 示意圖

下圖是用專案內實際 defect 注入邏輯生成的說明圖：

![Defect Types Overview](docs/images/defect_types_overview.png)

補充：

- 圖中的紅框只是標註異常位置，不是 defect 本體。
- `noise` 與 `flicker` 常常是整幀異常，所以示意圖裡不一定會有局部框。

### `freeze bad_region` 是什麼

`freeze bad_region` 指的是：

- 畫面大部分都正常往前更新
- 但某個局部區塊卡住
- 那塊區域顯示的是幾幀之前的舊內容，而不是目前正確內容

這種現象常被稱作：

- stale block
- frozen patch
- 局部畫面停住

下圖是 `freeze bad_region` 的直觀說明：

![Freeze Bad Region Explained](docs/images/freeze_bad_region_explained.png)

這張圖的看法是：

- 左圖：前一個乾淨時間點，同一塊區域的舊內容來源
- 中圖：目前時間點的正確畫面，這塊區域本來應該更新成這個樣子
- 右圖：目前時間點的 defect 畫面，只有紅框內那塊區域還停留在舊內容

所以 `freeze bad_region` 的意思不是「整張影片停住」，而是「局部 patch 沒跟著更新」。

補充：

- 現在 injector 的 `freeze` 不再只複製上一幀，而是可用 `freeze_lookback` 取幾幀以前的內容。
- 這樣做的原因是，若 stale block 只差一幀，而且剛好落在低運動區域，缺陷可能幾乎不可見，也很難被 no-reference detector 抓到。

### 偵測輸出影片怎麼看

detector 現在的 annotated output 會用紅框直接把異常區域標出來，這是目前最重要的輸出型態：

![Detector Overlay Example](docs/images/detector_overlay_example.png)

判讀方式：

- 紅框代表 detector 認為這一幀的異常位置
- 如果是 `noise` 或 `flicker` 這種接近全幀的異常，框可能會接近整張畫面
- overlay 上的 type 文字只是 hint，真正應該優先看的資訊是 `frame_idx / time_sec / bbox`
- 這份專案目前是 anomaly-first，不是 subtype-first

## 每種檔案代表什麼

- `*.mp4`
  - 原始輸入影片、注入 defect 後的影片，或 detector 標註過的影片。
- `*.manifest.json`
  - injector 的 ground truth。
  - 會寫明哪幾幀被改動、defect 類型、時間點、參數、區域位置。
- `*.detect.json`
  - detector 的結構化輸出。
  - 會列出被判定為異常的 frame、時間、`defect_type`、`defect_subtype`、信心分數、bbox。
  - 其中 `defect_type` / `defect_subtype` 目前先視為 hint；主輸出重點是異常時間點與位置。
- `*.detect.csv`
  - 與 `detect.json` 同一批結果的表格版。
- `summary.json`
  - batch evaluation 的總結檔。
  - 會包含 clean baseline、各 seed trial、整體平均/最小/最大指標。
- `summary.csv`
  - batch evaluation 的扁平表格版。
- `*.annotated.mp4`
  - detector 疊框後的影片。
  - 紅框是標註異常位置，不是 defect 本體。

補充：

- 歷史實驗資料夾中的 `input_video` / `output_video` 字串，可能保留舊路徑或舊檔名。
- 真正檔案位置請以目前 repo 資料夾結構為準。

## 腳本說明

### `scripts/inject_video_defects.py`

用途：

- 對輸入影片注入少量 transient defect。
- 預設 defect ratio 是 `1%`。
- 安全上限是整段影片 `10%`。

目前改進：

- `bad_region` 的區塊位置不再完全亂選。
- 會優先挑比較有活動量或紋理的區域。
- 事件起始幀也會依活動量加權抽樣，而不是完全均勻亂抽。
- `freeze` 支援 `freeze_lookback`，讓 stale block 可以取更早幾幀的內容。
- `freeze` 事件現在至少會持續 2 幀，避免過於輕微。

輸出：

- defected video
- `manifest.json`

### `scripts/detect_video_defects.py`

用途：

- 不依賴 golden reference，直接從影片時間序列找異常幀。

目前方法：

- 用 temporal buffer 建立前後鄰近幀的參考。
- 萃取 `diff_mean`、`diff_p99`、`brightness_jump`、`highfreq_excess`、connected components、local patch score 等特徵。
- 以 robust z-score 判斷異常。
- 額外輸出 `defect_subtype`，目前主要針對 `bad_region`。

目前定位：

- 這支 detector 目前的主目標是把異常幀與異常位置抓出來。
- 類型判斷目前先當輔助資訊，不應拿來取代人工複判。

目前改進：

- 不再將整支影片全載入 RAM。
- 只保留 `2 * temporal_radius + 1` 幀的 sliding buffer。
- clean baseline 誤報已壓到 `0`。

輸出：

- `detect.json`
- `detect.csv`
- `annotated.mp4`
  - 預設會輸出帶紅框的標註影片

### `scripts/batch_evaluate_defects.py`

用途：

- 對同一支 clean video 跑多個 seed。
- 自動完成：
  - 注入 defect
  - 執行 detector
  - 計算 frame / event / precision / recall
  - 匯總成 `summary.json` 與 `summary.csv`

### `scripts/generate_doc_images.py`

用途：

- 產生 README 用的 defect 說明圖。
- 圖是直接用 injector 的真實邏輯生成，不是手畫的示意圖。

### `scripts/compare_image_with_gt.py`

用途：

- 舊的單張圖像對比工具。
- 它需要 reference image。
- 目前不是 no-reference video pipeline 的主流程，但保留做單幀分析用。

## 實驗結果總覽

## A. 目前最重要的基準

### `experiments/case1/batch_eval_v2/`

這是目前應該優先參考的實驗資料夾。

用途：

- 用改良後的 injector + detector，在 `case1.mp4` 上跑 8 個 seed 的批次評估。

關鍵檔案：

- [summary.json](experiments/case1/batch_eval_v2/summary.json)
- [summary.csv](experiments/case1/batch_eval_v2/summary.csv)
- [clean.detect.json](experiments/case1/batch_eval_v2/clean_baseline/clean.detect.json)

設定：

- seeds: `1 ~ 8`
- defect ratio: `0.02`
- freeze lookback: `8`
- detector threshold: `4.5`

結果：

- clean baseline false positive: `0`
- frame recall exact: mean `0.6000`, min `0.4000`, max `1.0000`
- frame recall tol1: mean `0.6250`, min `0.4000`, max `1.0000`
- frame precision exact: mean `0.8354`
- event recall full tol1: mean `0.5938`, min `0.3333`, max `1.0000`
- type accuracy exact: mean `0.6375`
- bad_region subtype accuracy exact: `0.0`

這組結果直接回答了「defect 落點會不會大幅影響成功率」：

- 會，而且目前仍然很明顯。
- 即使已經加入 activity-aware 的事件抽樣與區域選擇，`case1` 在不同 seed 上的 frame recall exact 仍然落在 `0.4 ~ 1.0`。
- 這表示位置與時間點敏感度已經比以前更可量化，但還沒有被徹底解掉。

### `experiments/case1/batch_eval_v2/clean_baseline/`

用途：

- 驗證改良後 detector 在真實乾淨影片上的 false positive。

結果：

- `0 detection`

結論：

- 目前 clean baseline 是穩的。

## B. 歷史單點實驗

這些資料夾保留作為歷史比對，方便回頭看舊版 detector / injector 的單點行為。

### `experiments/synthetic/flicker_smoke/`

用途：

- 最早期 smoke test。
- 驗證單純 flicker 能不能被抓到。

結果：

- `4 / 4` 幀抓到。

### `experiments/synthetic/mixed_smoke/`

用途：

- 驗證多種 defect 混合時的基本能力。

結果：

- 歷史結果是 `8 / 9` 幀抓到。
- 這批資料是改版前留下來的對照組。

### `experiments/case1/clean_baseline/`

用途：

- 舊版 detector 對 `case1` 的 clean baseline 測試。

### `experiments/case1/seed2_partial_recall/`

用途：

- 舊版在 `case1` 上的 hard case。

結果：

- 舊版只有 `2 / 5` 幀抓到。

### `experiments/case1/seed3_full_recall/`

用途：

- 舊版在 `case1` 上的代表性成功案例。

結果：

- 舊版可以抓到 `5 / 5` 幀。
- 但 `bad_region(blank)` 當時常被歸成 `transient_artifact`。

## 你前一輪提到的 5 個問題，現在改善到哪裡

### 1. `freeze bad_region` 很難抓

已做的改善：

- injector 不再把 `freeze` 放在完全隨機區域。
- injector 會依 frame activity 加權抽樣起始幀。
- injector 會依活動量與紋理做區域選擇。
- `freeze` 可使用更長的 `freeze_lookback`。
- `freeze` 事件至少持續 2 幀。

目前狀態：

- 這仍然是最難的 defect。
- 根本原因是：如果 stale block 落在低運動、低紋理區域，no-reference detector 幾乎沒有足夠訊號。
- 所以這題是「有改善，但未完全解決」。

### 2. `bad_region` 的細分類不穩

已做的改善：

- detector 現在會輸出 `defect_subtype`。
- 文件已明確區分 `blank / pixelate / freeze`。
- README 已加入 freeze bad_region 視覺說明圖。

目前狀態：

- 分類能力仍明顯弱於偵測能力。
- batch eval 的 `bad_region subtype accuracy exact` 目前仍是 `0.0`。
- 也就是：
  - anomaly 能抓到一部分
  - 但 subtype 還不夠穩

### 3. defect 落在的位置與時間點會大幅影響成功率嗎

答案：

- 會。

證據：

- 在 `experiments/case1/batch_eval_v2/summary.json` 裡，
  - `frame_recall_exact` 從 `0.4` 到 `1.0`
  - `event_recall_full_tol1` 從 `0.3333` 到 `1.0`

已做的改善：

- event start 不再完全均勻亂抽
- `bad_region` 區域不再完全亂選
- 加入 batch eval，可以量化這件事，而不是只靠 seed2 / seed3 的單點印象

目前狀態：

- 位置敏感度已被「量化且部分改善」
- 但還沒被完全消除

### 4. 缺 batch evaluation

已完成：

- 新增 [scripts/batch_evaluate_defects.py](scripts/batch_evaluate_defects.py)
- 已實際產生 [experiments/case1/batch_eval_v2/summary.json](experiments/case1/batch_eval_v2/summary.json) 與 [summary.csv](experiments/case1/batch_eval_v2/summary.csv)

這個問題目前算是已解決。

### 5. detector 會把整支影片載進記憶體

已完成：

- detector 已改成 sliding buffer
- 目前只保留 `2 * temporal_radius + 1` 幀
- batch eval 與單次檢測都已經用這版在跑

這個問題目前算是已解決。

## 目前還沒完全解掉的核心問題

1. `freeze bad_region` 在低運動區域仍然很難
2. `bad_region subtype` 目前仍弱
3. recall 在不同 seed 上仍有明顯波動
4. `noise` 和 `flicker` 的細分類仍偶爾會互相混淆
5. batch evaluation 目前是逐 seed 串行，耗時仍偏高

## 執行方式

安裝：

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-video.txt
```

單次注入：

```bash
.venv/bin/python scripts/inject_video_defects.py \
  --input inputs/case1/case1.mp4 \
  --output experiments/case1/my_trial/injected.mp4 \
  --manifest experiments/case1/my_trial/manifest.json \
  --defect-ratio 0.02 \
  --seed 3 \
  --freeze-lookback 8
```

單次偵測：

```bash
.venv/bin/python scripts/detect_video_defects.py \
  --input experiments/case1/my_trial/injected.mp4 \
  --report-json experiments/case1/my_trial/detect.json \
  --report-csv experiments/case1/my_trial/detect.csv \
  --annotated-video experiments/case1/my_trial/annotated.mp4 \
  --threshold-z 4.5
```

補充：

- 如果不指定 `--annotated-video`，預設會輸出 `<input>.annotated.mp4`
- 除非你明確使用 `--no-annotated`，不然 detector 會同時產生標註影片

batch evaluation：

```bash
.venv/bin/python scripts/batch_evaluate_defects.py \
  --input inputs/case1/case1.mp4 \
  --output-dir experiments/case1/batch_eval_v2 \
  --seed-start 1 \
  --num-seeds 8 \
  --defect-ratio 0.02 \
  --freeze-lookback 8 \
  --threshold-z 4.5
```

產生 README 圖片：

```bash
.venv/bin/python scripts/generate_doc_images.py
```

## git 與版控

目前 repo 已初始化 git，並有第一個整理用 commit。

`.gitignore` 目前忽略：

- `.venv/`
- `__pycache__/`
- `*.pyc`

實驗輸出目前保留在 repo 內，因為這階段的目的就是把每一輪實驗和結果留清楚，方便你決定下一步要往哪個方向投資。
