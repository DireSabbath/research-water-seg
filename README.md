# rs-water-seg — 大幅面遥感影像水体语义分割

> [English](README.en.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [Español](README.es.md) | [Deutsch](README.de.md) | [Français](README.fr.md) | [日本語](README.ja.md) | [Português](README.pt.md) | [한국어](README.ko.md) | [العربية](README.ar.md) | [Русский](README.ru.md) | [Italiano](README.it.md)

综合实习④：在 GLH-water（250 张 12800×12800 @0.3 m，约 409.6 亿像素标注）上做水体语义分割，
并附一个"多模态大模型零样本能否替代有监督分割"的对照实验。

主贡献在**工程管线**：切块训练 → 滑窗无缝推理（重叠平均 + TTA）→ 全幅/边界指标 → 失败分析。

## 结果（测试集 25 张整幅，tile 512 / stride 256 / 4 向 TTA / thresh 0.5）

| 模型 | IoU（25 张全算） | IoU（21 张含水体，均值 / 中位数） | Dice | mF1 | BIoU |
|---|---|---|---|---|---|
| UNet base32（主模型） | **0.5986** | **0.7127 / 0.7841** | 0.6767 | 0.8151 | 0.5982 |
| DeepLabV3-ResNet50 | 见 `runs/deeplab512` | — | — | — | — |
| CLIP ViT-B/32 零样本（40 个 512² 验证块） | 0.1673 | — | — | 0.2866 | — |

测试集有 4 张标签全为 0（纯陆地，202/204/22/68），模型全部出现误检，按 IoU=0 计入，
把"25 张全算"的均值从 0.713 拉到 0.599——这是本任务最值得报告的失败模式。

同一 SegFormer-B0 权重把推理 tile 提到 **1024**（stride 512，无 TTA、不重训）：25 张均值 **0.6419**
（配对差 95% CI [+0.0002,+0.0244]，显著）；UNet 同样 0.5966 → **0.6088**（CI [+0.0039,+0.0205]）。
1536 为 0.6464 但配对 CI 跨 0（难图涨、易图退）。多尺度缩放（0.75/1.0/1.25）反而下降。
详见 `docs/report.html` §3.7.8 与 `runs/compare/`。

## 安装

```bash
python -m venv .venv && . .venv/Scripts/activate
# RTX 50 系（sm_120）必须 PyTorch ≥ 2.7
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## 跑通顺序（本机实际执行的命令）

```bash
PY=.venv/Scripts/python.exe
DATA=/c/baidunetdiskdownload/GLH-water

# 0) 管线自检：合成数据 → 切块 → 训练 → 滑窗推理 → 指标断言（CPU 约 2 分钟）
$PY smoke_test.py

# 1) 数据体检 → 打印配对/尺寸/掩膜取值/水体占比
$PY -m scripts.check_dataset --images $DATA/train/img --masks $DATA/train/label

# 2) 切块（512², stride 512, 负块保留 25% / 验证 30%）
$PY -m scripts.make_tiles --split train --tile 512 --stride 512 --neg-keep 0.25
$PY -m scripts.make_tiles --split val   --tile 512 --stride 512 --neg-keep 0.30

# 3) 训练：两段式（先 3 epoch 拿可用权重，再热启动续 6 epoch）
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 3 --bs 8 --lr 3e-4 --workers 6 --val-limit 2000 --out runs/unet512
$PY -m src.train --tiles data/tiles/train --val-tiles data/tiles/val \
    --model unet --epochs 6 --bs 8 --lr 2e-4 --workers 6 --val-limit 2000 \
    --init runs/unet512/best.pt --out runs/unet512_stage2

# 4) 整幅评测（--save-prob 存概率图，后续消融不必重跑推理）
$PY -m scripts.eval_full --weights runs/unet512_stage2/best.pt \
    --images $DATA/test/img --masks $DATA/test/label \
    --out runs/unet512_stage2/eval_test --tile 512 --stride 256 --tta hflipvflip --save-prob

# 5) 消融与出图
$PY -m scripts.postprocess  --prob runs/unet512_stage2/eval_test/prob --masks $DATA/test/label
$PY -m scripts.make_figures --prob runs/unet512_stage2/eval_test/prob --out docs/figs

# 6) 多模态零样本对照（另建 .venv-mm，见 requirements-mm.txt）
HF_ENDPOINT=https://hf-mirror.com .venv-mm/Scripts/python.exe -m scripts.zero_shot_clip \
    --tiles data/tiles/val --limit 40
```

## 文件

| 文件 | 作用 |
|---|---|
| `src/data.py` | 大幅面读写、配对、`tile_one`（负块采样）、`TileDataset`、合成数据 |
| `src/models.py` | `unet`(5.1 M) / `unet_s` / `deeplabv3`(42.0 M) / `segformer`(需 smp)；BCE + soft Dice |
| `src/metrics.py` | 像素 IoU/Dice/P/R/mF1 + **边界 IoU**（膨胀 5 px） |
| `src/train.py` | 分组划分、OneCycle、AMP、逐轮验证、`--init` 热启动、存 `best.pt` 与 `log.csv` |
| `src/infer_full.py` | 滑窗重叠平均、TTA、批量化（`--batch`）、多尺度（`--scales`）、整幅掩膜/叠加图、整幅指标 |
| `scripts/make_tiles.py` | 切块落盘（图像 jpg q95 + 掩膜 png） |
| `scripts/check_dataset.py` | 数据体检，产出可写进报告的数据卡片 |
| `scripts/eval_full.py` | 整幅评测（CSV + `--save-prob`） |
| `scripts/compare_runs.py` | 多份 `eval_full.csv` 汇总：均值、95% CI、配对差（`runs/compare/`） |
| `scripts/postprocess.py` | 阈值 × 最小连通面积消融（读概率图） |
| `scripts/sweep_thresh.py` | 块级阈值扫描 |
| `scripts/zero_shot_clip.py` | CLIP 零样本对照 |
| `scripts/zero_shot_sam2.py` | SAM2 提示式分割：`--mode oracle`(点上界) / `grid`(网格+CLIP) / `pred`(模型粗定位再描边) |
| `scripts/baseline_index.py` | 传统 RGB 指数基线（`--weights` 不给）与滑窗 tile×stride 扫描（`--weights` 给出） |
| `scripts/gate.py` | 影像级门控：`--mode fit` 提特征+逻辑回归+5 折，`--mode eval` 整幅评测；`--feats all/model/color` |
| `scripts/make_figures.py` | 报告用图（样例三联 + 误差、训练曲线、整幅叠加） |
| `smoke_test.py` | 端到端自检（合成数据 IoU ≈ 0.8 即通过） |

## 复现扩展实验

```bash
# 传统指数基线（逐图 oracle 阈值）与滑窗参数扫描
python -m scripts.baseline_index --images .../test/img --masks .../test/label --out runs/classic_baseline.csv
python -m scripts.baseline_index --weights runs/unet512_stage2/best.pt --images ... --masks ...        --configs 512x512,512x256 --out runs/sweep_infer_full.csv

# 影像级门控（先算特征表，之后换特征集用 --reuse-feats 免重跑推理）
python -m scripts.gate --mode fit --feats all --weights runs/unet512_stage2/best.pt
python -m scripts.gate --mode eval --feats all --prob runs/unet512_stage2/eval_test_notta/prob        --masks .../test/label

# SAM2 三种提示方式（.venv-mm 环境，需 HF_ENDPOINT=https://hf-mirror.com）
python -m scripts.zero_shot_sam2 --tiles data/tiles/val --mode pred --limit 12
```

## 三个注意点

- `Meter.update(..., from_logits=True)` 默认按 logits 处理；传已 sigmoid 的概率图必须写
  `from_logits=False`，否则二次 sigmoid 会让结果"全预测为水"。
- 边缘块与 stride 不对齐：`predict_full` 对最后一行/列做 `dst[:, y:y+h]` 裁剪，块数按
  `ceil((H-tile)/stride)+1` 计算，12800 / 512 / 256 正好整除，不会越界。
- `torch.load` 只加载本脚本训练出的 checkpoint（pickle），不加载外部来源权重。
