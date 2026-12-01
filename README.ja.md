> [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [Français](README.fr.md) | [日本語](README.ja.md) | [Português](README.pt.md) | [한국어](README.ko.md) | [العربية](README.ar.md) | [Русский](README.ru.md) | [Italiano](README.it.md)

# rs-water-seg — 大規模リモートセンシング画像の水域セマンティックセグメンテーション

総合実習④：GLH-water（12800×12800 @0.3 m の画像 250 枚、約 409.6 億ピクセルのアノテーション）で水域のセマンティックセグメンテーションを行い、
「マルチモーダル大規模モデルのゼロショットが教師ありセグメンテーションを代替できるか」という対照実験を併せて行います。

主な貢献は**エンジニアリングパイプライン**にあります：タイル学習 → スライディングウィンドウによる継ぎ目のない推論（重なりの平均 + TTA）→ 全画像/境界指標 → 失敗分析。

## 結果（テストセット：25 枚の全画像、tile 512 / stride 256 / 4 方向 TTA / thresh 0.5）

| モデル | IoU（25 枚すべて） | IoU（水域を含む 21 枚、平均 / 中央値） | Dice | mF1 | BIoU |
|---|---|---|---|---|---|
| UNet base32（主モデル） | **0.5986** | **0.7127 / 0.7841** | 0.6767 | 0.8151 | 0.5982 |
| DeepLabV3-ResNet50 | `runs/deeplab512` を参照 | — | — | — | — |
| CLIP ViT-B/32 ゼロショット（512² の検証タイル 40 枚） | 0.1673 | — | — | 0.2866 | — |

テストセットにはラベルが全 0 の画像が 4 枚あり（純粋な陸地、202/204/22/68）、モデルはすべてで誤検出し、IoU=0 として数えます。
これにより「25 枚すべて」の平均が 0.713 から 0.599 に下がります。これが本タスクで最も報告に値する失敗モードです。

同じ SegFormer-B0 の重みで推論 tile を **1024** に上げると（stride 512、TTA なし、再学習なし）、25 枚平均は **0.6419**
（対応のある差の 95% CI [+0.0002,+0.0244]、有意）。UNet も同様に 0.5966 → **0.6088**（CI [+0.0039,+0.0205]）。
1536 では 0.6464 ですが対応のある CI が 0 をまたぎます（難しい画像は改善、易しい画像は悪化）。マルチスケール（0.75/1.0/1.25）はむしろ悪化します。
詳細は `docs/report.html` §3.7.8 と `runs/compare/` を参照。

## インストール

```bash
python -m venv .venv && . .venv/Scripts/activate
# RTX 50 シリーズ（sm_120）は PyTorch ≥ 2.7 が必須
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## 実行順序（本機で実際に実行したコマンド）

```bash
PY=.venv/Scripts/python.exe
DATA=/c/baidunetdiskdownload/GLH-water

# 0) パイプラインの自己検査：合成データ → タイル化 → 学習 → スライディングウィンドウ推論 → 指標のアサート（CPU で約 2 分）
$PY smoke_test.py

# 1) データ点検 → 対応/サイズ/マスク値/水域比率を出力
$PY -m scripts.check_dataset --images $DATA/train/img --masks $DATA/train/label

# 2) タイル化（512², stride 512, 負タイルを 25% 保持 / 検証は 30%）
$PY -m scripts.make_tiles --split train --tile 512 --stride 512 --neg-keep 0.25
$PY -m scripts.make_tiles --split val   --tile 512 --stride 512 --neg-keep 0.30

# 3) 学習：2 段階（まず 3 epoch で使える重みを作り、次にウォームスタートで 6 epoch 追加）
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 3 --bs 8 --lr 3e-4 --workers 6 --val-limit 2000 --out runs/unet512
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 6 --bs 8 --lr 2e-4 --workers 6 --val-limit 2000 \
    --init runs/unet512/best.pt --out runs/unet512_stage2

# 4) 全画像評価（--save-prob で確率マップを保存し、後のアブレーションで再推論を省く）
$PY -m scripts.eval_full --weights runs/unet512_stage2/best.pt \
    --images $DATA/test/img --masks $DATA/test/label \
    --out runs/unet512_stage2/eval_test --tile 512 --stride 256 --tta hflipvflip --save-prob

# 5) アブレーションと図の作成
$PY -m scripts.postprocess  --prob runs/unet512_stage2/eval_test/prob --masks $DATA/test/label
$PY -m scripts.make_figures --prob runs/unet512_stage2/eval_test/prob --out docs/figs

# 6) マルチモーダルのゼロショット対照（別途 .venv-mm を作成、requirements-mm.txt を参照）
HF_ENDPOINT=https://hf-mirror.com .venv-mm/Scripts/python.exe -m scripts.zero_shot_clip \
    --tiles data/tiles/val --limit 40
```

## ファイル

| ファイル | 役割 |
|---|---|
| `src/data.py` | 大規模画像の読み書き、対応付け、`tile_one`（負タイルのサンプリング）、`TileDataset`、合成データ |
| `src/models.py` | `unet`(5.1 M) / `unet_s` / `deeplabv3`(42.0 M) / `segformer`（smp が必要）；BCE + soft Dice |
| `src/metrics.py` | ピクセル IoU/Dice/P/R/mF1 + **境界 IoU**（5 px 膨張） |
| `src/train.py` | グループ分割、OneCycle、AMP、エポックごとの検証、`--init` ウォームスタート、`best.pt` と `log.csv` を保存 |
| `src/infer_full.py` | スライディングウィンドウの重なり平均、TTA、バッチ化（`--batch`）、マルチスケール（`--scales`）、全画像マスク/重ね合わせ図、全画像指標 |
| `scripts/make_tiles.py` | タイルの書き出し（画像 jpg q95 + マスク png） |
| `scripts/check_dataset.py` | データ点検、レポートに書けるデータカードを生成 |
| `scripts/eval_full.py` | 全画像評価（CSV + `--save-prob`） |
| `scripts/compare_runs.py` | 複数の `eval_full.csv` を集計：平均、95% CI、対応のある差（`runs/compare/`） |
| `scripts/postprocess.py` | 閾値 × 最小連結面積のアブレーション（確率マップを読む） |
| `scripts/sweep_thresh.py` | タイル単位の閾値スイープ |
| `scripts/zero_shot_clip.py` | CLIP ゼロショット対照 |
| `scripts/zero_shot_sam2.py` | SAM2 のプロンプト式セグメンテーション：`--mode oracle`（点による上限）/ `grid`（グリッド + CLIP）/ `pred`（モデルの粗い位置推定から輪郭を描く） |
| `scripts/baseline_index.py` | 従来の RGB 指数ベースライン（`--weights` なし）とスライディングウィンドウの tile×stride スイープ（`--weights` あり） |
| `scripts/gate.py` | 画像レベルのゲーティング：`--mode fit` 特徴抽出 + ロジスティック回帰 + 5 分割、`--mode eval` 全画像評価；`--feats all/model/color` |
| `scripts/make_figures.py` | レポート用の図（サンプル三連 + 誤差、学習曲線、全画像の重ね合わせ） |
| `smoke_test.py` | エンドツーエンドの自己検査（合成データの IoU ≈ 0.8 で合格） |

## 追加実験の再現

```bash
# 従来の指数ベースライン（画像ごとの oracle 閾値）とスライディングウィンドウのパラメータスイープ
python -m scripts.baseline_index --images .../test/img --masks .../test/label --out runs/classic_baseline.csv
python -m scripts.baseline_index --weights runs/unet512_stage2/best.pt --images ... --masks ...        --configs 512x512,512x256 --out runs/sweep_infer_full.csv

# 画像レベルのゲーティング（先に特徴表を計算し、以降は --reuse-feats で再推論を省く）
python -m scripts.gate --mode fit --feats all --weights runs/unet512_stage2/best.pt
python -m scripts.gate --mode eval --feats all --prob runs/unet512_stage2/eval_test_notta/prob        --masks .../test/label

# SAM2 の 3 種類のプロンプト（.venv-mm 環境、HF_ENDPOINT=https://hf-mirror.com が必要）
python -m scripts.zero_shot_sam2 --tiles data/tiles/val --mode pred --limit 12
```

## 3 つの注意点

- `Meter.update(..., from_logits=True)` は既定で logits として扱います。すでに sigmoid 済みの確率マップを渡すときは
  `from_logits=False` と書く必要があり、そうしないと二重 sigmoid で「すべて水」と予測されます。
- 端のタイルと stride は揃いません：`predict_full` は最終行/列を `dst[:, y:y+h]` で切り出し、タイル数は
  `ceil((H-tile)/stride)+1` で計算します。12800 / 512 / 256 は割り切れるため範囲外にはなりません。
- `torch.load` は本スクリプトが学習した checkpoint（pickle）のみを読み込み、外部由来の重みは読み込みません。
