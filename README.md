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
    │   ├── clean_baseline/
    │   └── quick_start/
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

## 目前可直接看的結果

### `experiments/case1/clean_baseline/`

這是我剛重新跑的乾淨片 baseline。

檔案：

- [detect.json](experiments/case1/clean_baseline/detect.json)
- [detect.csv](experiments/case1/clean_baseline/detect.csv)
- [annotated.mp4](experiments/case1/clean_baseline/annotated.mp4)

結果：

- 輸入：`inputs/case1/case1.mp4`
- detector threshold：`4.5`
- `0 detection`

解讀：

- 目前這版 detector 在 `case1.mp4` 上沒有誤報。

### `experiments/case1/quick_start/`

這是我剛重新建立的一組 demo 實驗，流程是：

1. 對 `case1.mp4` 注入少量 defect
2. 再對注入後影片跑 `detect_video_defects.py`

檔案：

- [injected.mp4](experiments/case1/quick_start/injected.mp4)
- [manifest.json](experiments/case1/quick_start/manifest.json)
- [detect.json](experiments/case1/quick_start/detect.json)
- [detect.csv](experiments/case1/quick_start/detect.csv)
- [annotated.mp4](experiments/case1/quick_start/annotated.mp4)

這次注入結果：

- 受影響幀數：`5 / 261`
- 事件數：`3`
- 類型：這一輪剛好都是 `noise`

這次偵測結果：

- detector 抓到 `4` 幀
- 抓到的 frame：`24, 25, 194, 195`
- 其中 `24-25` 雖然有抓到異常，但類型被判成 `flicker`

解讀：

- 這個 quick start 很符合目前專案定位：
- 異常位置與時間點有抓到一大部分
- 但分類還不能當最終答案

### `experiments/synthetic/`

這裡保留舊的 synthetic smoke test：

- `flicker_smoke/`
- `mixed_smoke/`

它們主要是早期驗證用，現在比較推薦優先看 `experiments/case1/`。

## 使用方式

### 1. 第一次安裝

如果你還沒有建立虛擬環境，先做一次：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-video.txt
```

如果 `.venv` 已經存在，之後每次工作只要：

```bash
source .venv/bin/activate
```

### 2. 最常用流程

如果你要測一支乾淨影片，建議照這個順序：

1. 把原始影片放進 `inputs/`
2. 如果你要做模擬測試，先用 `inject_video_defects.py` 產生 defect 版影片
3. 用 `detect_video_defects.py` 跑偵測
4. 看 `detect.json`、`detect.csv`、`annotated.mp4`

### 3. 直接偵測一支影片

如果你已經有一支要檢查的影片，不一定要先做注入，可以直接跑 detector：

```bash
mkdir -p experiments/my_video

python scripts/detect_video_defects.py \
  --input inputs/case1/case1.mp4 \
  --report-json experiments/my_video/detect.json \
  --report-csv experiments/my_video/detect.csv \
  --annotated-video experiments/my_video/annotated.mp4 \
  --threshold-z 4.5
```

輸出會有：

- `detect.json`：結構化偵測結果
- `detect.csv`：表格版結果
- `annotated.mp4`：帶紅框的標註影片

補充：

- 如果不指定 `--annotated-video`，預設會輸出 `<input>.annotated.mp4`
- 除非你明確加 `--no-annotated`，不然 detector 會同時輸出標註影片

### 4. 先注入 defect，再跑偵測

這是最適合現在開發與驗證的流程。

先建立輸出資料夾：

```bash
mkdir -p experiments/case1/my_trial
```

先注入 defect：

```bash
python scripts/inject_video_defects.py \
  --input inputs/case1/case1.mp4 \
  --output experiments/case1/my_trial/injected.mp4 \
  --manifest experiments/case1/my_trial/manifest.json \
  --defect-ratio 0.02 \
  --seed 3 \
  --freeze-lookback 8
```

再跑偵測：

```bash
python scripts/detect_video_defects.py \
  --input experiments/case1/my_trial/injected.mp4 \
  --report-json experiments/case1/my_trial/detect.json \
  --report-csv experiments/case1/my_trial/detect.csv \
  --annotated-video experiments/case1/my_trial/annotated.mp4 \
  --threshold-z 4.5
```

這樣你就可以直接對照：

- `manifest.json`：你注入了哪些 defect
- `detect.json`：detector 實際抓到了什麼
- `annotated.mp4`：肉眼看 detector 標的位置對不對

### 5. 批次評估

如果你要看多個 seed 的整體表現，用 batch evaluator：

```bash
python scripts/batch_evaluate_defects.py \
  --input inputs/case1/case1.mp4 \
  --output-dir experiments/case1/batch_eval_v2 \
  --seed-start 1 \
  --num-seeds 8 \
  --defect-ratio 0.02 \
  --freeze-lookback 8 \
  --threshold-z 4.5
```

這會自動完成：

1. 注入 defect
2. 跑 detector
3. 計算 recall / precision
4. 產生 `summary.json` 和 `summary.csv`

### 6. 重新產生 README 圖片

```bash
python scripts/generate_doc_images.py
```

## 目前還沒完全解掉的核心問題

1. `freeze bad_region` 在低運動區域仍然很難
2. `bad_region subtype` 目前仍弱
3. recall 仍會受 defect 落點影響
4. `noise` 和 `flicker` 的細分類仍偶爾會互相混淆
5. batch evaluation 目前是逐 seed 串行，耗時仍偏高

## git 與版控

目前 repo 已初始化 git，並有第一個整理用 commit。

`.gitignore` 目前忽略：

- `.venv/`
- `__pycache__/`
- `*.pyc`

實驗輸出目前保留在 repo 內，因為這階段的目的就是把每一輪實驗和結果留清楚，方便你決定下一步要往哪個方向投資。
