# Defect Detector

這個專案目前的目標是做兩件事：

1. 把乾淨影片人工注入少量、短暫、類似 TV output glitch 的 defect。
2. 在沒有 golden reference 的前提下，偵測影片中的瞬時異常幀。

目前主要成果是：

- 已有一支 defect 注入工具。
- 已有一支 no-reference 影片偵測工具。
- 已整理出數個 synthetic 與 `case1` 的實驗結果。
- 目前 `case1` 乾淨片 baseline 已可做到 `0 false positive`。

## 目錄結構

```text
.
├── README.md
├── requirements-video.txt
├── scripts/
│   ├── compare_image_with_gt.py
│   ├── detect_video_defects.py
│   └── inject_video_defects.py
├── inputs/
│   ├── case1/
│   │   └── case1.mp4
│   └── synthetic/
│       └── sample_clean.mp4
└── experiments/
    ├── case1/
    │   ├── clean_baseline/
    │   ├── seed2_partial_recall/
    │   └── seed3_full_recall/
    └── synthetic/
        ├── flicker_smoke/
        └── mixed_smoke/
```

## 每種檔案代表什麼

- `*.mp4`
  - 原始輸入影片、注入 defect 後的影片，或 detector 標註過的影片。
- `*.manifest.json`
  - injector 的 ground truth。
  - 這是最重要的注入紀錄，會寫明哪幾幀被改動、defect 類型、長度、時間點、參數、區域位置。
- `*.detect.json`
  - detector 的結構化輸出。
  - 會列出被判定為異常的 frame、時間、分類、信心分數、bbox。
- `*.detect.csv`
  - 與 `detect.json` 同一批結果的平面表格版，方便 Excel 或後續分析。
- `*.annotated.mp4`
  - detector 疊框後的影片，方便肉眼核對。

補充：

- 這些 `json` 內部的 `input_video` / `output_video` 欄位，保留的是當時執行腳本時的檔名字串，不一定是現在整理後的資料夾路徑。
- 真正整理後的檔案位置，請以目前資料夾結構為準。

## 腳本說明

### `scripts/inject_video_defects.py`

用途：

- 對輸入影片注入少量 transient defect。
- 預設 defect ratio 是 `1%`。
- 安全上限是整段影片 `10%`。

目前支援的 defect 類型：

- `noise`
- `flicker`
- `bad_region`
  - `freeze`
  - `pixelate`
  - `blank`

輸出：

- defected video
- `manifest.json`

### `scripts/detect_video_defects.py`

用途：

- 不依賴 golden reference，直接從影片時間序列找異常幀。

目前方法：

- 用前後鄰近幀建立 temporal reference。
- 萃取 `diff_mean`、`diff_p99`、`brightness_jump`、`highfreq_excess`、connected components 等特徵。
- 用 robust z-score 做 outlier scoring。
- 用額外的 temporal gating 去壓掉 scene cut / duplicated-looking frame 造成的誤報。

輸出：

- `detect.json`
- `detect.csv`
- `annotated.mp4`

### `scripts/compare_image_with_gt.py`

用途：

- 這是舊的單張圖像對比工具。
- 它需要 reference image，適合 image-to-image 的 defect 比較。
- 它不是目前 no-reference video 偵測流程的主角，但暫時保留，因為後續可能用來分析單幀局部差異。

## 實驗總覽

### 1. `experiments/synthetic/flicker_smoke/`

對應目的：

- 最早期 smoke test。
- 先確認 detector 能不能抓到單純 flicker。

輸入：

- `inputs/synthetic/sample_clean.mp4`

注入結果：

- 來自 `sample_injected.manifest.json`
- seed: `11`
- 受影響幀數：`4 / 180`
- defect 類型：全部都是 `flicker`

檢測結果：

- 來自 `sample_detect.json`
- 偵測到 `4 / 4` 幀
- 類型全部判成 `flicker`

結論：

- 基本 flicker 偵測成立。

### 2. `experiments/synthetic/mixed_smoke/`

對應目的：

- 驗證 detector 是否能同時處理多種 defect。

輸入：

- `inputs/synthetic/sample_clean.mp4`

注入結果：

- 來自 `sample_mixed.manifest.json`
- seed: `2`
- 受影響幀數：`9 / 180`
- defect 類型：`noise`、`flicker`、`bad_region`

檢測結果：

- 來自 `sample_mixed.detect.json`
- 偵測到 `8 / 9` 幀
- 抓到：
  - `noise`: frames `7, 46, 47, 125, 126, 157`
  - `bad_region`: frame `94`
  - `flicker`: frame `134`
- 漏掉：
  - `bad_region` 的 `freeze` case，frame `108`

結論：

- 對 `noise`、`flicker`、明顯 `blank bad_region` 表現不錯。
- 對 `freeze bad_region` 仍偏弱。

### 3. `experiments/case1/clean_baseline/`

對應目的：

- 檢查真實乾淨影片 `case1.mp4` 本身會不會被誤報。

輸入：

- `inputs/case1/case1.mp4`

檢測結果：

- 來自 `case1.clean.detect.json`
- 偵測到 `0` 幀

結論：

- 目前這版 detector 在 `case1` 的 clean baseline 上已經壓到 `0 false positive`。
- 這是比前一版更好的狀態，因為之前曾誤把 scene transition / 畫面突變當成 defect。

### 4. `experiments/case1/seed2_partial_recall/`

對應目的：

- 在真實乾淨片 `case1.mp4` 上注入 defect，觀察 detector 在較難內容上的 recall。

輸入：

- `inputs/case1/case1.mp4`

注入結果：

- 來自 `case1.sim_defect.manifest.json`
- seed: `2`
- 受影響幀數：`5 / 261`
- defect：
  - `noise`: frame `10`
  - `noise`: frames `68-69`
  - `bad_region(freeze)`: frame `156`
  - `flicker`: frame `195`

檢測結果：

- 來自 `case1.sim_defect.detect.json`
- 偵測到 `2 / 5` 幀
- 抓到：
  - `noise`: frame `10`
  - `flicker`: frame `195`
- 漏掉：
  - `noise`: frames `68-69`
  - `bad_region(freeze)`: frame `156`

結論：

- 這是一組失敗但很有價值的 hard case。
- 它說明目前 detector 不是所有注入位置都能穩定抓到，尤其在真實內容影片上更明顯。

### 5. `experiments/case1/seed3_full_recall/`

對應目的：

- 在同一支 `case1.mp4` 上換另一組 seed，觀察 detector 在較代表性的 mixed case 上的表現。

輸入：

- `inputs/case1/case1.mp4`

注入結果：

- 來自 `case1.sim_defect_s3.manifest.json`
- seed: `3`
- 受影響幀數：`5 / 261`
- defect：
  - `noise`: frames `22-23`
  - `flicker`: frame `113`
  - `bad_region(blank)`: frames `152-153`

檢測結果：

- 來自 `case1.sim_defect_s3.detect.json`
- 偵測到 `5 / 5` 幀
- 對應事件 recall：`3 / 3`
- 但 `bad_region(blank)` 目前被分類成 `transient_artifact`，不是更細的 `bad_region`

結論：

- 目前這是最好的 `case1` 展示案例。
- 偵測有成功，但細分類還沒完全到位。

## 目前最重要的問題

### 1. `freeze bad_region` 仍然難抓

目前最弱的 case 是：

- 區域被 freeze 成前一幀或鄰近幀內容
- 但區域本身變化不夠大，或剛好落在內容較平滑的位置

這會讓 no-reference detector 很難和正常 temporal variation 區分。

### 2. `bad_region` 的細分類還不夠穩

現在有些區域 defect 雖然抓得到，但最後只被歸到：

- `transient_artifact`

而不是更明確的：

- `bad_region`

也就是 detection 比 classification 強。

### 3. 成功率仍與 defect 落點有關

同樣是 `case1.mp4`：

- seed `2` 只抓到 `2 / 5`
- seed `3` 可以抓到 `5 / 5`

這代表目前方法對 defect 發生在哪個畫面區塊、該區塊本身運動型態如何，仍然很敏感。

### 4. 目前流程還是單次實驗導向

現在已經有 injector 和 detector，但還缺：

- batch evaluation script
- 自動算 frame recall / event recall / false positive
- 同一支影片多 seed 多次實驗的總表

### 5. detector 目前會把整支影片載進記憶體

這對短片還可以，但之後影片更長時會變成限制。

## 建議下一步

如果下一階段要往更可靠的方向走，優先順序我建議是：

1. 先做 batch evaluation
   - 把同一支 clean video 跑多個 seed，自動產生統計表。
2. 強化 `bad_region` / `freeze` 特徵
   - 專門看區域 temporal inconsistency，而不是只看單幀 anomaly。
3. 把分類和偵測拆開
   - 先保證 `anomaly detected`
   - 再做第二階段 defect type classification
4. 做 streaming / sliding-buffer 版本
   - 避免整支影片全載入 RAM

## 執行方式

安裝：

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-video.txt
```

注入 defect：

```bash
.venv/bin/python scripts/inject_video_defects.py \
  --input inputs/case1/case1.mp4 \
  --output experiments/case1/my_trial/case1.injected.mp4 \
  --manifest experiments/case1/my_trial/case1.injected.manifest.json \
  --defect-ratio 0.02 \
  --seed 3
```

偵測 defect：

```bash
.venv/bin/python scripts/detect_video_defects.py \
  --input experiments/case1/my_trial/case1.injected.mp4 \
  --report-json experiments/case1/my_trial/case1.detect.json \
  --report-csv experiments/case1/my_trial/case1.detect.csv \
  --annotated-video experiments/case1/my_trial/case1.annotated.mp4
```

## git 版控說明

目前 `.gitignore` 會忽略：

- `.venv/`
- `__pycache__/`
- `*.pyc`

實驗輸出目前保留在 repo 內，因為這一版的需求是把當前結果整理清楚，方便你直接檢閱與決策。
