# pyright: reportMissingImports=false
# 理由：pi-lens 的 LSP 工作目录是家目录，看不到本项目 .venv；依赖已在 smoke_test.py 里运行时验证。
"""整幅推理：滑窗 + 重叠概率平均 + 可选 TTA，输出全幅掩膜与叠加图。

大图按行带处理，内存占用只与一张影像成正比（12800² float32 概率图约 655 MB）。
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from src.data import bands_cfg, read_image, read_mask, to_bands
from src.metrics import Meter
from src.models import build_model

TTA_MODES = {
    "none": [()],
    "hflip": [(), (1,)],                       # 1 = 宽度轴（块为 HWC）
    "hflipvflip": [(), (1,), (0,), (0, 1)],
}


def _norm(block, mean, std):
    return ((block.astype(np.float32) - mean) / std).transpose(2, 0, 1)


def predict_tiles(model, blocks, device, modes, mean, std, batch=8):
    """对一批块做 TTA 平均，返回与 blocks 等长的 (h,w) 概率图列表。"""
    probs = [np.zeros(b.shape[:2], np.float32) for b in blocks]
    for i in range(0, len(blocks), batch):
        chunk = blocks[i:i + batch]
        psum = np.zeros((len(chunk), *chunk[0].shape[:2]), np.float32)
        for flips in modes:
            xs = np.stack([_norm(np.flip(b, axis=flips) if flips else b, mean, std)
                           for b in chunk])
            with torch.no_grad(), torch.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(torch.from_numpy(xs).to(device))
            ps = torch.sigmoid(logits.float())[:, 0].cpu().numpy()
            for j in range(len(chunk)):
                p = ps[j]
                for ax in reversed(flips):
                    p = np.flip(p, axis=ax)          # 块与概率图的轴定义一致：0=高 1=宽
                psum[j] += p
        for j in range(len(chunk)):
            probs[i + j] = psum[j] / len(modes)
    return probs


def predict_tile(model, block, device, modes, mean=None, std=None):
    """对一个块做 TTA 平均，返回 (h,w) 概率图。"""
    if mean is None:
        mean, std = bands_cfg("rgb")[1:]
    return predict_tiles(model, [block], device, modes, mean, std, batch=1)[0]


def predict_full(model, img, device, tile=512, stride=256, tta="none", banh=1024, bands="rgb",
                 scales=(1.0,), batch=8):
    """滑窗整幅推理，重叠区域取平均。img 为 float RGB、取值 [0,1]（即 read_image 的返回），
    bands 决定是否拼伪 NDWI。scales 为多尺度列表（先缩放影像再滑窗，概率回到原尺寸平均）。"""
    modes = TTA_MODES[tta]
    _n, mean, std = bands_cfg(bands)
    h, w = img.shape[:2]
    prob = np.zeros((h, w), np.float32)
    for s in scales:
        simg = img if s == 1.0 else cv2.resize(
            img, (round(w * s), round(h * s)), interpolation=cv2.INTER_LINEAR)
        sh, sw = simg.shape[:2]
        sprob = np.zeros((sh, sw), np.float32)
        cnt = np.zeros((sh, sw), np.float32)
        tile_s = min(tile, sh, sw)
        for r0 in range(0, sh, banh):                 # 按行带推进，控制内存
            r1 = min(r0 + banh + tile_s, sh)
            coords = []
            for y in range(r0, r1, stride):
                y = min(y, sh - tile_s)
                for x in range(0, sw, stride):
                    coords.append((y, min(x, sw - tile_s)))
            blocks = [to_bands(simg[y:y + tile_s, x:x + tile_s], bands) for y, x in coords]
            for (y, x), p in zip(coords, predict_tiles(model, blocks, device, modes,
                                                       mean, std, batch)):
                sprob[y:y + tile_s, x:x + tile_s] += p
                cnt[y:y + tile_s, x:x + tile_s] += 1
        sprob /= np.maximum(cnt, 1)
        if s != 1.0:
            sprob = cv2.resize(sprob, (w, h), interpolation=cv2.INTER_LINEAR)
        prob += sprob
    return prob / len(scales)


def overlay(img_u8, mask, color=(255, 0, 0), alpha=0.45):
    out = img_u8.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    sel = mask.astype(bool)
    out[sel] = (out[sel] * (1 - alpha) + np.array(color, np.float32) * alpha).astype(np.uint8)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="pred")
    p.add_argument("--tile", type=int, default=512)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--tta", default="none", choices=list(TTA_MODES))
    p.add_argument("--scales", default="1.0", help="多尺度推理，逗号分隔，如 0.75,1.0,1.25")
    p.add_argument("--batch", type=int, default=8, help="每批前向的块数")
    p.add_argument("--thresh", type=float, default=0.5)
    p.add_argument("--gt", default=None, help="可选真值掩膜，用于整幅指标")
    p.add_argument("--save-prob", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    bands = ckpt.get("args", {}).get("bands", "rgb")
    _n, _, _ = bands_cfg(bands)
    model = build_model(ckpt.get("model", "unet"), in_ch=_n, pretrained=False,
                          variant=ckpt.get("encoder", "mit_b0")).to(device).eval()
    model.load_state_dict(ckpt["state"])

    img = read_image(args.image)
    scales = tuple(float(s) for s in args.scales.split(","))
    prob = predict_full(model, img, device, args.tile, args.stride, args.tta, bands=bands,
                        scales=scales, batch=args.batch)
    mask = (prob > args.thresh).astype(np.uint8) * 255

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    cv2.imwrite(str(out / f"{stem}_mask.png"), mask)
    img_u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(str(out / f"{stem}_overlay.png"), overlay(img_u8, mask > 0))
    if args.save_prob:
        np.save(out / f"{stem}_prob.npy", prob.astype(np.float16))
    print(f"水体占比 {(mask > 0).mean() * 100:.2f}% -> {out / (stem + '_mask.png')}")

    if args.gt:
        gt = read_mask(args.gt)
        m = Meter()
        m.update(torch.from_numpy(prob)[None], torch.from_numpy(gt)[None],
                 thresh=args.thresh, from_logits=False)
        r = m.compute()
        print(" | ".join(f"{k} {v:.4f}" for k, v in r.items()))


if __name__ == "__main__":
    main()
