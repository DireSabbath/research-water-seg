> [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [Français](README.fr.md) | [日本語](README.ja.md) | [Português](README.pt.md) | [한국어](README.ko.md) | [العربية](README.ar.md) | [Русский](README.ru.md) | [Italiano](README.it.md)

# rs-water-seg — 大幅面遙測影像水體語意分割

綜合實習④：在 GLH-water（250 張 12800×12800 @0.3 m，約 409.6 億像素標註）上做水體語意分割，
並附一個「多模態大模型零樣本能否取代有監督分割」的對照實驗。

主要貢獻在**工程管線**：切塊訓練 → 滑窗無縫推論（重疊平均 + TTA）→ 全幅/邊界指標 → 失敗分析。

## 結果（測試集 25 張整幅，tile 512 / stride 256 / 4 向 TTA / thresh 0.5）

| 模型 | IoU（25 張全算） | IoU（21 張含水体，均值 / 中位數） | Dice | mF1 | BIoU |
|---|---|---|---|---|---|
| UNet base32（主模型） | **0.5986** | **0.7127 / 0.7841** | 0.6767 | 0.8151 | 0.5982 |
| DeepLabV3-ResNet50 | 見 `runs/deeplab512` | — | — | — | — |
| CLIP ViT-B/32 零樣本（40 個 512² 驗證塊） | 0.1673 | — | — | 0.2866 | — |

測試集有 4 張標註全為 0（純陸地，202/204/22/68），模型全部出現誤檢，按 IoU=0 計入，
把「25 張全算」的均值從 0.713 拉到 0.599——這是本任務最值得報告的失敗模式。

同一 SegFormer-B0 權重把推論 tile 提到 **1024**（stride 512，無 TTA、不重訓）：25 張均值 **0.6419**
（配對差 95% CI [+0.0002,+0.0244]，顯著）；UNet 同樣 0.5966 → **0.6088**（CI [+0.0039,+0.0205]）。
1536 為 0.6464 但配對 CI 跨 0（難圖漲、易圖退）。多尺度縮放（0.75/1.0/1.25）反而下降。
詳見 `docs/report.html` §3.7.8 與 `runs/compare/`。

## 安裝

```bash
python -m venv .venv && . .venv/Scripts/activate
# RTX 50 系（sm_120）必須 PyTorch ≥ 2.7
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## 跑通順序（本機實際執行的指令）

```bash
PY=.venv/Scripts/python.exe
DATA=/c/baidunetdiskdownload/GLH-water

# 0) 管線自檢：合成資料 → 切塊 → 訓練 → 滑窗推論 → 指標斷言（CPU 約 2 分鐘）
$PY smoke_test.py

# 1) 資料體檢 → 印出配對/尺寸/遮罩取值/水體佔比
$PY -m scripts.check_dataset --images $DATA/train/img --masks $DATA/train/label

# 2) 切塊（512², stride 512, 負塊保留 25% / 驗證 30%）
$PY -m scripts.make_tiles --split train --tile 512 --stride 512 --neg-keep 0.25
$PY -m scripts.make_tiles --split val   --tile 512 --stride 512 --neg-keep 0.30

# 3) 訓練：兩段式（先 3 epoch 拿可用權重，再熱啟動續 6 epoch）
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 3 --bs 8 --lr 3e-4 --workers 6 --val-limit 2000 --out runs/unet512
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 6 --bs 8 --lr 2e-4 --workers 6 --val-limit 2000 \
    --init runs/unet512/best.pt --out runs/unet512_stage2

# 4) 整幅評測（--save-prob 存機率圖，後續消融不必重跑推論）
$PY -m scripts.eval_full --weights runs/unet512_stage2/best.pt \
    --images $DATA/test/img --masks $DATA/test/label \
    --out runs/unet512_stage2/eval_test --tile 512 --stride 256 --tta hflipvflip --save-prob

# 5) 消融與出圖
$PY -m scripts.postprocess  --prob runs/unet512_stage2/eval_test/prob --masks $DATA/test/label
$PY -m scripts.make_figures --prob runs/unet512_stage2/eval_test/prob --out docs/figs

# 6) 多模態零樣本對照（另建 .venv-mm，見 requirements-mm.txt）
HF_ENDPOINT=https://hf-mirror.com .venv-mm/Scripts/python.exe -m scripts.zero_shot_clip \
    --tiles data/tiles/val --limit 40
```

## 檔案

| 檔案 | 作用 |
|---|---|
| `src/data.py` | 大幅面讀寫、配對、`tile_one`（負塊取樣）、`TileDataset`、合成資料 |
| `src/models.py` | `unet`(5.1 M) / `unet_s` / `deeplabv3`(42.0 M) / `segformer`(需 smp)；BCE + soft Dice |
| `src/metrics.py` | 像素 IoU/Dice/P/R/mF1 + **邊界 IoU**（膨脹 5 px） |
| `src/train.py` | 分組劃分、OneCycle、AMP、逐輪驗證、`--init` 熱啟動、存 `best.pt` 與 `log.csv` |
| `src/infer_full.py` | 滑窗重疊平均、TTA、批次化（`--batch`）、多尺度（`--scales`）、整幅遮罩/疊加圖、整幅指標 |
| `scripts/make_tiles.py` | 切塊落盤（影像 jpg q95 + 遮罩 png） |
| `scripts/check_dataset.py` | 資料體檢，產出可寫進報告的資料卡 |
| `scripts/eval_full.py` | 整幅評測（CSV + `--save-prob`） |
| `scripts/compare_runs.py` | 多份 `eval_full.csv` 彙總：均值、95% CI、配對差（`runs/compare/`） |
| `scripts/postprocess.py` | 閾值 × 最小連通面積消融（讀機率圖） |
| `scripts/sweep_thresh.py` | 塊級閾值掃描 |
| `scripts/zero_shot_clip.py` | CLIP 零樣本對照 |
| `scripts/zero_shot_sam2.py` | SAM2 提示式分割：`--mode oracle`(點上界) / `grid`(網格+CLIP) / `pred`(模型粗定位再描邊) |
| `scripts/baseline_index.py` | 傳統 RGB 指數基線（不給 `--weights`）與滑窗 tile×stride 掃描（給出 `--weights`） |
| `scripts/gate.py` | 影像級門控：`--mode fit` 提特徵+邏輯迴歸+5 折，`--mode eval` 整幅評測；`--feats all/model/color` |
| `scripts/make_figures.py` | 報告用圖（範例三聯 + 誤差、訓練曲線、整幅疊加） |
| `smoke_test.py` | 端到端自檢（合成資料 IoU ≈ 0.8 即通過） |

## 複現擴充實驗

```bash
# 傳統指數基線（逐圖 oracle 閾值）與滑窗參數掃描
python -m scripts.baseline_index --images .../test/img --masks .../test/label --out runs/classic_baseline.csv
python -m scripts.baseline_index --weights runs/unet512_stage2/best.pt --images ... --masks ...        --configs 512x512,512x256 --out runs/sweep_infer_full.csv

# 影像級門控（先算特徵表，之後換特徵集用 --reuse-feats 免重跑推論）
python -m scripts.gate --mode fit --feats all --weights runs/unet512_stage2/best.pt
python -m scripts.gate --mode eval --feats all --prob runs/unet512_stage2/eval_test_notta/prob        --masks .../test/label

# SAM2 三種提示方式（.venv-mm 環境，需 HF_ENDPOINT=https://hf-mirror.com）
python -m scripts.zero_shot_sam2 --tiles data/tiles/val --mode pred --limit 12
```

## 三個注意點

- `Meter.update(..., from_logits=True)` 預設按 logits 處理；傳已 sigmoid 的機率圖必須寫
  `from_logits=False`，否則二次 sigmoid 會讓結果「全預測為水」。
- 邊緣塊與 stride 不對齊：`predict_full` 對最後一行/列做 `dst[:, y:y+h]` 裁切，塊數按
  `ceil((H-tile)/stride)+1` 計算，12800 / 512 / 256 正好整除，不會越界。
- `torch.load` 只載入本腳本訓練出的 checkpoint（pickle），不載入外部來源權重。
