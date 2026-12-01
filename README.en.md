> [English](README.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [Français](README.fr.md) | [日本語](README.ja.md) | [Português](README.pt.md) | [한국어](README.ko.md) | [العربية](README.ar.md) | [Русский](README.ru.md) | [Italiano](README.it.md)

# rs-water-seg — Water-body semantic segmentation for large-format remote-sensing imagery

Comprehensive internship ④: water-body semantic segmentation on GLH-water (250 images of 12800×12800 at 0.3 m, roughly 40.96 billion labelled pixels),
plus a control experiment asking whether a multimodal large model's zero-shot output can replace supervised segmentation.

The main contribution is the **engineering pipeline**: tiled training → seamless sliding-window inference (overlap averaging + TTA) → full-image/boundary metrics → failure analysis.

## Results (test set: 25 full images, tile 512 / stride 256 / 4-way TTA / thresh 0.5)

| Model | IoU (all 25) | IoU (21 with water, mean / median) | Dice | mF1 | BIoU |
|---|---|---|---|---|---|
| UNet base32 (main model) | **0.5986** | **0.7127 / 0.7841** | 0.6767 | 0.8151 | 0.5982 |
| DeepLabV3-ResNet50 | see `runs/deeplab512` | — | — | — | — |
| CLIP ViT-B/32 zero-shot (40 × 512² validation tiles) | 0.1673 | — | — | 0.2866 | — |

Four test images have all-zero labels (pure land, 202/204/22/68); the model predicts water in every one of them, and they count as IoU=0,
pulling the "all 25" mean from 0.713 down to 0.599 — the most reportable failure mode of this task.

Raising the inference tile of the same SegFormer-B0 weights to **1024** (stride 512, no TTA, no retraining) gives a 25-image mean of **0.6419**
(paired difference 95% CI [+0.0002,+0.0244], significant); UNet likewise moves from 0.5966 to **0.6088** (CI [+0.0039,+0.0205]).
1536 gives 0.6464 but the paired CI crosses 0 (hard images improve, easy ones regress). Multi-scale (0.75/1.0/1.25) actually degrades.
Details in `docs/report.html` §3.7.8 and `runs/compare/`.

## Installation

```bash
python -m venv .venv && . .venv/Scripts/activate
# RTX 50 series (sm_120) requires PyTorch ≥ 2.7
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Run order (the commands actually executed on this machine)

```bash
PY=.venv/Scripts/python.exe
DATA=/c/baidunetdiskdownload/GLH-water

# 0) pipeline self-check: synthetic data → tiling → training → sliding-window inference → metric assertions (about 2 min on CPU)
$PY smoke_test.py

# 1) dataset check → prints pairing/sizes/mask values/water fraction
$PY -m scripts.check_dataset --images $DATA/train/img --masks $DATA/train/label

# 2) tiling (512², stride 512, keep 25% of negative tiles / 30% for validation)
$PY -m scripts.make_tiles --split train --tile 512 --stride 512 --neg-keep 0.25
$PY -m scripts.make_tiles --split val   --tile 512 --stride 512 --neg-keep 0.30

# 3) training: two stages (3 epochs for usable weights, then warm-start for 6 more)
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 3 --bs 8 --lr 3e-4 --workers 6 --val-limit 2000 --out runs/unet512
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 6 --bs 8 --lr 2e-4 --workers 6 --val-limit 2000 \
    --init runs/unet512/best.pt --out runs/unet512_stage2

# 4) full-image evaluation (--save-prob stores probability maps so later ablations need no re-inference)
$PY -m scripts.eval_full --weights runs/unet512_stage2/best.pt \
    --images $DATA/test/img --masks $DATA/test/label \
    --out runs/unet512_stage2/eval_test --tile 512 --stride 256 --tta hflipvflip --save-prob

# 5) ablations and figures
$PY -m scripts.postprocess  --prob runs/unet512_stage2/eval_test/prob --masks $DATA/test/label
$PY -m scripts.make_figures --prob runs/unet512_stage2/eval_test/prob --out docs/figs

# 6) multimodal zero-shot control (separate .venv-mm, see requirements-mm.txt)
HF_ENDPOINT=https://hf-mirror.com .venv-mm/Scripts/python.exe -m scripts.zero_shot_clip \
    --tiles data/tiles/val --limit 40
```

## Files

| File | Purpose |
|---|---|
| `src/data.py` | Large-format I/O, pairing, `tile_one` (negative sampling), `TileDataset`, synthetic data |
| `src/models.py` | `unet`(5.1 M) / `unet_s` / `deeplabv3`(42.0 M) / `segformer` (needs smp); BCE + soft Dice |
| `src/metrics.py` | Pixel IoU/Dice/P/R/mF1 + **boundary IoU** (5 px dilation) |
| `src/train.py` | Grouped split, OneCycle, AMP, per-epoch validation, `--init` warm start, saves `best.pt` and `log.csv` |
| `src/infer_full.py` | Sliding-window overlap averaging, TTA, batching (`--batch`), multi-scale (`--scales`), full-image masks/overlays, full-image metrics |
| `scripts/make_tiles.py` | Tile export (images jpg q95 + masks png) |
| `scripts/check_dataset.py` | Dataset check, produces a data card for the report |
| `scripts/eval_full.py` | Full-image evaluation (CSV + `--save-prob`) |
| `scripts/compare_runs.py` | Summarises several `eval_full.csv`: mean, 95% CI, paired difference (`runs/compare/`) |
| `scripts/postprocess.py` | Threshold × minimum connected area ablation (reads probability maps) |
| `scripts/sweep_thresh.py` | Tile-level threshold sweep |
| `scripts/zero_shot_clip.py` | CLIP zero-shot control |
| `scripts/zero_shot_sam2.py` | SAM2 prompted segmentation: `--mode oracle` (point upper bound) / `grid` (grid + CLIP) / `pred` (rough model localisation, then trace the outline) |
| `scripts/baseline_index.py` | Classic RGB index baseline (no `--weights`) and sliding-window tile×stride sweep (with `--weights`) |
| `scripts/gate.py` | Image-level gating: `--mode fit` extracts features + logistic regression + 5-fold, `--mode eval` full-image evaluation; `--feats all/model/color` |
| `scripts/make_figures.py` | Report figures (sample triptych + error, training curves, full-image overlay) |
| `smoke_test.py` | End-to-end self-check (passes when synthetic IoU ≈ 0.8) |

## Reproducing the extension experiments

```bash
# classic index baseline (per-image oracle threshold) and sliding-window parameter sweep
python -m scripts.baseline_index --images .../test/img --masks .../test/label --out runs/classic_baseline.csv
python -m scripts.baseline_index --weights runs/unet512_stage2/best.pt --images ... --masks ...        --configs 512x512,512x256 --out runs/sweep_infer_full.csv

# image-level gating (compute the feature table first; later feature sets reuse it with --reuse-feats and skip re-inference)
python -m scripts.gate --mode fit --feats all --weights runs/unet512_stage2/best.pt
python -m scripts.gate --mode eval --feats all --prob runs/unet512_stage2/eval_test_notta/prob        --masks .../test/label

# SAM2 with three prompting modes (.venv-mm environment, needs HF_ENDPOINT=https://hf-mirror.com)
python -m scripts.zero_shot_sam2 --tiles data/tiles/val --mode pred --limit 12
```

## Three caveats

- `Meter.update(..., from_logits=True)` assumes logits by default; when passing an already-sigmoided probability map you must set
  `from_logits=False`, otherwise the second sigmoid makes the output "everything is water".
- Edge tiles do not line up with the stride: `predict_full` crops the last row/column with `dst[:, y:y+h]` and computes the tile count as
  `ceil((H-tile)/stride)+1`; 12800 / 512 / 256 divides exactly, so it never overruns.
- `torch.load` only loads checkpoints trained by this script (pickle); it does not load weights from external sources.
