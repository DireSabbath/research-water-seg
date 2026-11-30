"""多模态大模型零样本对照：CLIP 逐窗分类 → 拼成水体概率图 → 与真值比 IoU。

不需要任何训练样本，用来和 UNet 有监督结果对照（报告里的"零样本基线"一节）。
在 .venv-mm 里跑（transformers + torch CPU）：
  set HF_ENDPOINT=https://hf-mirror.com
  .venv-mm/Scripts/python.exe scripts/zero_shot_clip.py --tiles data/tiles/val --limit 60
"""
# pyright: reportMissingImports=false
# 理由：pi-lens 的 LSP 工作目录是家目录，看不到本项目 .venv-mm；依赖由运行结果验证。
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WATER_PROMPTS = [
    "an aerial photo of a river",
    "an aerial photo of a lake or reservoir",
    "an aerial photo of flooded land",
    "a satellite image of open water surface",
]
LAND_PROMPTS = [
    "an aerial photo of a city with buildings and roads",
    "an aerial photo of farmland",
    "an aerial photo of forest",
    "an aerial photo of bare soil or construction site",
    "an aerial photo of a highway or bridge",
    "an aerial photo of grassland",
    "an aerial photo of a mountain slope",
    "an aerial photo of a parking lot",
]
PROMPTS = WATER_PROMPTS + LAND_PROMPTS


def _feat(out) -> torch.Tensor:
    """transformers 5.x 的 get_*_features 返回 BaseModelOutputWithPooling，取出投影向量并 L2 归一化。"""
    v = out if isinstance(out, torch.Tensor) else out.pooler_output
    return v / v.norm(dim=-1, keepdim=True)


def prob_map(model, processor, tfeat, img: Image.Image, win: int, stride: int) -> np.ndarray:
    """把窗口级 CLIP 概率按重叠平均铺回原图大小。"""
    w, h = img.size
    acc = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    ys = list(range(0, max(h - win, 0) + 1, stride))
    xs = list(range(0, max(w - win, 0) + 1, stride))
    boxes = [(x, y) for y in ys for x in xs]
    with torch.no_grad():
        for i in range(0, len(boxes), 32):
            chunk = boxes[i:i + 32]
            crops = [img.crop((x, y, x + win, y + win)) for x, y in chunk]
            inp = processor(images=crops, return_tensors="pt")
            ifeat = _feat(model.get_image_features(**inp))
            p = (100.0 * ifeat @ tfeat.T).softmax(dim=-1)[:, :len(WATER_PROMPTS)].sum(dim=-1).numpy()
            for (x, y), pv in zip(chunk, p):
                acc[y:y + win, x:x + win] += pv
                cnt[y:y + win, x:x + win] += 1
    return acc / np.maximum(cnt, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tiles", required=True)
    p.add_argument("--limit", type=int, default=60)
    p.add_argument("--win", type=int, default=224)
    p.add_argument("--stride", type=int, default=112)
    p.add_argument("--threshes", default="0.4,0.5,0.6,0.7")
    args = p.parse_args()

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    with torch.no_grad():
        tfeat = _feat(model.get_text_features(**processor(text=PROMPTS, return_tensors="pt", padding=True)))

    root = Path(args.tiles)
    names = [f.name for f in sorted((root / "images").iterdir()) if f.suffix == ".jpg"][:args.limit]
    threshes = [float(t) for t in args.threshes.split(",")]
    inter = np.zeros(len(threshes))
    union = np.zeros(len(threshes))
    tp = np.zeros(len(threshes))
    pred_pos = np.zeros(len(threshes))
    gt_pos = 0

    for i, name in enumerate(names, 1):
        img = Image.open(root / "images" / name).convert("RGB")
        gt = np.array(Image.open(root / "masks" / (Path(name).stem + ".png"))) > 127
        prob = prob_map(model, processor, tfeat, img, args.win, args.stride)
        gt_pos += gt.sum()
        for j, t in enumerate(threshes):
            pred = prob > t
            inter[j] += np.logical_and(pred, gt).sum()
            union[j] += np.logical_or(pred, gt).sum()
            tp[j] += np.logical_and(pred, gt).sum()
            pred_pos[j] += pred.sum()
        if i % 10 == 0:
            print(f"[{i}/{len(names)}] 已完成", flush=True)

    print("\n## CLIP 零样本（%d 个验证块）" % len(names))
    for j, t in enumerate(threshes):
        iou = inter[j] / max(union[j], 1)
        prec = tp[j] / max(pred_pos[j], 1)
        rec = tp[j] / max(gt_pos, 1)
        print(f"- 阈值 {t:.2f}: IoU {iou:.4f} | P {prec:.4f} | R {rec:.4f} | mF1 {(2 * prec * rec / max(prec + rec, 1e-9)):.4f}")


if __name__ == "__main__":
    main()
