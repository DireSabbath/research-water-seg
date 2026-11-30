# pyright: reportMissingImports=false
# 理由：pi-lens 的 LSP 工作目录是家目录，看不到本项目 .venv-mm；依赖已在命令行验证。
"""零样本对照：SAM2 只做"描边"，不定"哪里是水"。

两种提示来源：
- oracle：提示点取真值连通域的质心（人类会点的位置），给出的是**上界**；
- grid  ：在块上铺 g×g 网格点，把 SAM2 出的每个掩膜裁出来交给 CLIP 判"水体/陆地"，
          只保留判为水体的掩膜取并集。这才是真正不碰真值的零样本流水线。

用法（.venv-mm，GPU 版 torch）：
  HF_ENDPOINT=https://hf-mirror.com .venv-mm/Scripts/python.exe -m scripts.zero_shot_sam2 \
      --tiles data/tiles/val --mode grid --limit 12 --grid 6
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import read_image, read_mask  # noqa: E402
from src.metrics import BinaryCM  # noqa: E402
from scripts.zero_shot_clip import PROMPTS, WATER_PROMPTS, _feat  # noqa: E402

SAM2 = "facebook/sam2.1-hiera-tiny"
CLIP = "openai/clip-vit-base-patch32"


def centroids(mask: np.ndarray, max_points: int, min_area: int = 500):
    """面积最大的若干个水体连通域的质心，作为正提示点。"""
    import cv2

    n, _lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1          # 跳过背景
    pts = []
    for i in order[:max_points]:
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            break
        x, y = cent[i]
        pts.append([float(x), float(y)])
    return pts


def grid_points(h: int, w: int, g: int):
    """块内 g×g 均匀网格点（留 1/2g 的边距，避免点落在块边界上）。"""
    ys = (np.arange(g) + 0.5) * h / g
    xs = (np.arange(g) + 0.5) * w / g
    return [[float(x), float(y)] for y in ys for x in xs]


def sam2_masks(proc, model, device, img_u8, pts, size):
    """对每个提示点取分最高的掩膜，上采样到 size。返回 (P,H,W) 概率图与 (P,) 置信度。"""
    inputs = proc(images=img_u8, input_points=[[[pt] for pt in pts]], return_tensors="pt")
    inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs, multimask_output=True)
    logits = out.pred_masks[0]                       # (P, 3, h, w)，h/w 是 1/4 分辨率
    best = out.iou_scores[0].argmax(-1)              # 每个点取分最高的那个掩膜
    picked = logits[torch.arange(logits.shape[0]), best]
    picked = F.interpolate(picked[:, None], size=size, mode="bilinear", align_corners=False)[:, 0]
    return torch.sigmoid(picked), out.iou_scores[0].gather(1, best[:, None])[:, 0]


def comp_boxes(mask: np.ndarray, max_n: int, min_area: int = 500, pad: int = 8):
    """模型粗掩膜的连通域外接框（各边外扩 pad），用于给 SAM2 出 box 提示。"""
    import cv2

    n, lab, stats, _cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
    boxes = []
    for i in order[:max_n]:
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            break
        x, y, w, h = (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                      int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]))
        H, W = mask.shape
        boxes.append([max(0, x - pad), max(0, y - pad), min(W - 1, x + w + pad), min(H - 1, y + h + pad)])
    return boxes, lab


def negative_points(prob: np.ndarray, comp: np.ndarray, n: int = 2, far: int = 48):
    """在模型判为"水"概率最低、且远离粗掩膜的位置取负提示点。"""
    import cv2

    cand = np.argwhere(prob < 0.05)
    if len(cand) == 0:
        return []
    far_mask = cv2.distanceTransform((~comp).astype(np.uint8), cv2.DIST_L2, 3) if comp.any() else None
    pts = []
    step = max(1, len(cand) // 2000)
    for y, x in cand[::step]:
        if far_mask is not None and far_mask[y, x] < far:
            continue
        pts.append([float(x), float(y)])
        if len(pts) >= n:
            break
    return pts


def sam2_union(proc, model, device, img_u8, size, points=None, labels=None, boxes=None):
    """一次前向里给多组提示（点或框），返回 (并集概率图, 每个提示的置信度)。"""
    kw = {}
    if points is not None:
        kw["input_points"] = [points]
        kw["input_labels"] = [labels] if labels is not None else [[[1]] * len(points[0])]
    if boxes is not None:
        kw["input_boxes"] = [boxes]
    inputs = proc(images=img_u8, return_tensors="pt", **kw)
    inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs, multimask_output=True)
    logits = out.pred_masks[0]                       # (P, 3, h, w)
    best = out.iou_scores[0].argmax(-1)
    picked = logits[torch.arange(logits.shape[0]), best]
    picked = F.interpolate(picked[:, None], size=size, mode="bilinear", align_corners=False)[:, 0]
    prob = torch.sigmoid(picked)
    return prob.amax(0).cpu().numpy(), out.iou_scores[0].gather(1, best[:, None])[:, 0].cpu().numpy()


def clip_water_prob(clip, cproc, tfeat, img_u8, masks, thr=0.5):
    """把每个掩膜区域抠出来（背景填灰 128）丢给 CLIP，返回每个区域是水体的概率。"""
    crops = []
    for m in masks:
        comp = np.full_like(img_u8, 128)
        comp[m] = img_u8[m]
        crops.append(comp)
    if not crops:
        return np.zeros(0, np.float32)
    probs = []
    with torch.no_grad():
        for i in range(0, len(crops), 32):
            inp = cproc(images=crops[i:i + 32], return_tensors="pt")
            inp = {k: v.to(next(clip.parameters()).device) for k, v in inp.items()}
            iff = _feat(clip.get_image_features(**inp))
            p = (100.0 * iff @ tfeat.T).softmax(dim=-1)[:, :len(WATER_PROMPTS)].sum(dim=-1)
            probs.append(p.cpu().numpy())
    return np.concatenate(probs).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tiles", required=True)
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--mode", choices=["oracle", "grid", "pred", "predbox", "predneg"], default="oracle")
    p.add_argument("--max-points", type=int, default=8, help="oracle 模式最多用几个连通域质心")
    p.add_argument("--grid", type=int, default=6, help="grid 模式的每边点数")
    p.add_argument("--min-area", type=int, default=200, help="grid 模式丢弃过小的掩膜")
    p.add_argument("--water-thr", type=float, default=0.6, help="CLIP 判为水体的概率阈值")
    p.add_argument("--weights", default="runs/unet512_stage2/best.pt",
                   help="pred 模式：用有监督模型的粗掩膜生成提示点")
    p.add_argument("--max-points-pred", type=int, default=4)
    args = p.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from transformers import CLIPModel, CLIPProcessor, Sam2Model, Sam2Processor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Sam2Processor.from_pretrained(SAM2)
    model = Sam2Model.from_pretrained(SAM2).to(device).eval()
    clip = cproc = tfeat = None
    if args.mode == "grid":
        clip = CLIPModel.from_pretrained(CLIP).to(device).eval()
        cproc = CLIPProcessor.from_pretrained(CLIP)
        with torch.no_grad():
            tin = cproc(text=PROMPTS, return_tensors="pt", padding=True)
            tfeat = _feat(clip.get_text_features(**{k: v.to(device) for k, v in tin.items()}))
    print(f"设备 {device} | 模式 {args.mode}")

    root = Path(args.tiles)
    keep = [x.name for x in sorted((root / "images").iterdir())
            if read_mask(root / "masks" / (x.stem + ".png")).mean() > 0.01]
    names = keep[:args.limit]
    print(f"含水块 {len(keep)} 个，本次用 {len(names)} 个")

    sup = None
    if args.mode.startswith("pred"):   # 半自动标注：模型粗定位 → SAM2 描边
        from src.data import MEAN, STD
        from src.models import build_model

        ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
        sup = build_model(ckpt.get("model", "unet"), pretrained=False).to(device).eval()
        sup.load_state_dict(ckpt["state"])
        print(f"粗定位模型 {args.weights}")
        mean, std = np.array(MEAN, np.float32), np.array(STD, np.float32)

    cm = BinaryCM()
    cm_sup = BinaryCM()
    n = 0
    for name in names:
        img = (read_image(root / "images" / name) * 255).astype(np.uint8)
        gt = read_mask(root / "masks" / (Path(name).stem + ".png"))
        if args.mode == "oracle":
            pts = centroids(gt, args.max_points)
            if not pts:
                continue
            prob, _score = sam2_masks(proc, model, device, img, pts, gt.shape[-2:])
            pred = prob.amax(0).cpu().numpy() > 0.5
            n_prompt = len(pts)
        elif args.mode in ("pred", "predbox", "predneg"):
            x = ((img.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)[None]
            with torch.no_grad():
                p_sup = torch.sigmoid(sup(torch.from_numpy(x).to(device)))[0, 0].cpu().numpy()
            cm_sup.update(torch.from_numpy(p_sup > 0.5)[None], torch.from_numpy(gt.astype(bool))[None])
            pts = centroids((p_sup > 0.5).astype(np.uint8), args.max_points_pred, min_area=100)
            if not pts:                      # 模型没找到水：两种方法都给空
                cm.update(torch.from_numpy(np.zeros_like(gt, bool))[None],
                          torch.from_numpy(gt.astype(bool))[None])
                n += 1
                print(f"[{n}/{len(names)}] {name} 模型无预测", flush=True)
                continue
            if args.mode == "pred":
                prob, _score = sam2_masks(proc, model, device, img, pts, gt.shape[-2:])
                pred = prob.amax(0).cpu().numpy() > 0.5
                n_prompt = f"{len(pts)}点(来自模型)"
            else:
                boxes, lab = comp_boxes((p_sup > 0.5).astype(np.uint8), args.max_points_pred)
                if not boxes:
                    cm.update(torch.from_numpy(np.zeros_like(gt, bool))[None],
                              torch.from_numpy(gt.astype(bool))[None])
                    n += 1
                    print(f"[{n}/{len(names)}] {name} 无连通域", flush=True)
                    continue
                if args.mode == "predbox":
                    u, _sc = sam2_union(proc, model, device, img, gt.shape[-2:], boxes=boxes)
                    n_prompt = f"{len(boxes)}框(来自模型)"
                else:                       # 每框一个正点 + 模型判非水的负点
                    comp = (p_sup > 0.5)
                    negs = negative_points(p_sup, comp, 2)
                    pts_m = [[list(pt), *negs] for pt in pts]
                    labs = [[1, *([0] * len(negs))] for _ in pts]
                    u, _sc = sam2_union(proc, model, device, img, gt.shape[-2:], points=pts_m, labels=labs)
                    n_prompt = f"{len(pts)}点+{len(negs)}负点"
                pred = u > 0.5
        else:
            pts = grid_points(gt.shape[-2], gt.shape[-1], args.grid)
            prob, score = sam2_masks(proc, model, device, img, pts, gt.shape[-2:])
            masks = []
            for i in range(prob.shape[0]):
                if score[i] < 0.5:                       # SAM2 自己都不确定的掩膜不要
                    continue
                m = (prob[i].cpu().numpy() > 0.5)
                area = int(m.sum())
                if args.min_area <= area <= 0.7 * m.size:
                    masks.append(m)
            water = clip_water_prob(clip, cproc, tfeat, img, masks)
            keep_masks = [m for m, w in zip(masks, water) if w > args.water_thr]
            pred = np.zeros_like(gt, bool)
            for m in keep_masks:
                pred |= m
            n_prompt = f"{len(pts)}点/留{len(keep_masks)}掩膜"
        cm.update(torch.from_numpy(pred)[None], torch.from_numpy(gt.astype(bool))[None])
        n += 1
        print(f"[{n}/{len(names)}] {name} 提示 {n_prompt} "
              f"预测水体 {pred.mean() * 100:.1f}% 真值 {gt.mean() * 100:.1f}%", flush=True)

    m = cm.compute()
    print(f"\n## SAM2-{args.mode} 零样本（{n} 块）")
    for k, v in m.items():
        print(f"- {k}: {v:.4f}")
    if args.mode == "pred":
        ms = cm_sup.compute()
        print("## 仅模型粗掩膜（同批块）")
        for k, v in ms.items():
            print(f"- {k}: {v:.4f}")


if __name__ == "__main__":
    main()
