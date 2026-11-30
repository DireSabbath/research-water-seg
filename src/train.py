# pyright: reportMissingImports=false
# 理由：pi-lens 的 LSP 工作目录是家目录，看不到本项目 .venv；依赖已在 smoke_test.py 里运行时验证。
"""训练：按源影像分组划分，CPU/GPU 均可，AMP 自动启用。"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import TileDataset, bands_cfg, source_stem
from src.metrics import Meter
from src.models import build_model, seg_loss


def split_by_source(names, val_ratio, seed):
    """按源影像分组，避免同一影像的相邻块同时进入训练与验证。"""
    groups = sorted({source_stem(n) for n in names})
    random.Random(seed).shuffle(groups)
    n_val = max(1, round(len(groups) * val_ratio)) if len(groups) > 1 else 0
    val_groups = set(groups[:n_val])
    val = [n for n in names if source_stem(n) in val_groups]
    train = [n for n in names if source_stem(n) not in val_groups]
    return train, val, sorted(val_groups)


AMP_DTYPE = torch.float16   # main() 里按 --amp 覆盖；bf16 不需要梯度缩放
AMP_ON = False


def ac(device):
    return torch.autocast("cuda", dtype=AMP_DTYPE, enabled=AMP_ON)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    meter = Meter()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with ac(device):
            logits = model(x)
        meter.update(logits.float().cpu(), y.cpu())
    return meter.compute()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tiles", required=True, help="切块目录（images/ 与 masks/）")
    p.add_argument("--model", default="unet", choices=["unet", "unet_s", "deeplabv3", "segformer"])
    p.add_argument("--encoder", default="mit_b0", help="segformer 的编码器（mit_b0/b2/b5）")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--val-tiles", default=None,
                   help="官方验证集切块目录；给了就用它，不再做内部划分")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="runs/unet")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--limit", type=int, default=0, help="只用前 N 个训练块（测速/调试）")
    p.add_argument("--val-limit", type=int, default=0, help="只用前 N 个验证块（测速/调试）")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--init", default=None, help="热启动：从已有 best.pt 的权重继续训练")
    p.add_argument("--bands", default="rgb", choices=["rgb", "rgb_ndwi"],
                   help="rgb_ndwi：额外拼一维伪 NDWI（仅 unet/unet_s 支持）")
    p.add_argument("--amp", default="fp16", choices=["fp16", "bf16", "none"],
                   help="混合精度：SegFormer 在 fp16 下频繁溢出（梯度缩放一直跳步），用 bf16")
    p.add_argument("--jitter", type=float, default=0.0,
                   help="光度抖动强度（0=关闭，0.2 左右用于缩小域差异）")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    global AMP_DTYPE, AMP_ON
    if args.amp == "bf16":
        AMP_DTYPE = torch.bfloat16
    AMP_ON = args.amp != "none" and torch.cuda.is_available()
    amp_on = AMP_ON
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True      # 输入尺寸固定，让 cuDNN 选算法
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    all_names = [f.name for f in sorted((Path(args.tiles) / "images").iterdir())]
    val_root = Path(args.val_tiles) if args.val_tiles else Path(args.tiles)
    if args.val_tiles:
        tr_names = all_names
        va_names = [f.name for f in sorted((val_root / "images").iterdir())]
        va_groups = [str(val_root)]
    else:
        tr_names, va_names, va_groups = split_by_source(all_names, args.val_ratio, args.seed)
    if args.limit:
        tr_names = tr_names[:args.limit]
    if args.val_limit:
        va_names = va_names[:args.val_limit]
    print(f"设备 {device} | 训练 {len(tr_names)} 块 / 验证 {len(va_names)} 块 | 验证集 {va_groups}")

    ds_tr = TileDataset(args.tiles, tr_names, augment=True, jitter=args.jitter, bands=args.bands)
    ds_va = TileDataset(val_root, va_names, augment=False, bands=args.bands) if va_names else None
    dl_tr = DataLoader(ds_tr, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                       pin_memory=device.type == "cuda", drop_last=len(ds_tr) > args.bs)
    dl_va = (DataLoader(ds_va, batch_size=args.bs, shuffle=False, num_workers=args.workers)
             if ds_va is not None else None)

    in_ch, _, _ = bands_cfg(args.bands)
    print(f"输入通道 {in_ch}（bands={args.bands}）| 混合精度 {args.amp}")
    if in_ch != 3 and args.model not in ("unet", "unet_s"):
        raise SystemExit(f"{args.model} 只支持 RGB；--bands {args.bands} 请配 unet")
    model = build_model(args.model, in_ch=in_ch, pretrained=not args.no_pretrained,
                           variant=args.encoder).to(device)
    if args.init:                # 热启动只接权重，优化器/调度器重新起步
        model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=False)["state"])
        print(f"热启动自 {args.init}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = max(1, len(dl_tr)) * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr * 10, total_steps=steps)
    scaler = torch.GradScaler("cuda", enabled=amp_on and args.amp == "fp16")

    log_path = out / "log.csv"
    with log_path.open("a" if args.init else "w", newline="") as f:
        if f.tell() == 0:
            csv.writer(f).writerow(["epoch", "loss", "lr", "iou", "dice", "mf1", "boundary_iou", "sec"])

    best = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            with ac(device):
                logits = model(x)
                loss = seg_loss(logits, y)
            if not torch.isfinite(loss):   # AMP 偶发溢出：跳过这一步，别让权重变 NaN
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            sc0 = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= sc0:   # 溢出被跳过时不推进 LR 调度
                sched.step()
            tot += float(loss.detach())
            nb += 1
        avg = tot / max(nb, 1)
        sec = time.time() - t0
        if not math.isfinite(avg):
            raise SystemExit(f"ep {ep} 训练损失为 NaN，权重已坏，停下来查 lr/AMP")
        if dl_va is not None:
            m = evaluate(model, dl_va, device)
        else:                       # 无验证集时用训练损失兜底
            m = {"iou": 1.0 / (1.0 + avg), "dice": 0.0, "mf1": 0.0, "boundary_iou": 0.0}
        print(f"ep {ep:02d} | loss {avg:.4f} | IoU {m['iou']:.4f} | Dice {m['dice']:.4f} "
              f"| mF1 {m['mf1']:.4f} | BIoU {m['boundary_iou']:.4f} | {sec:.1f}s")
        with log_path.open("a", newline="") as f:
            csv.writer(f).writerow([ep, f"{avg:.6f}", f"{sched.get_last_lr()[0]:.2e}",
                                    f"{m['iou']:.6f}", f"{m['dice']:.6f}", f"{m['mf1']:.6f}",
                                    f"{m['boundary_iou']:.6f}", f"{sec:.1f}"])
        if m["iou"] > best:
            best = m["iou"]
            torch.save({"model": args.model, "encoder": args.encoder,
                        "state": model.state_dict(), "epoch": ep,
                        "val": m, "args": vars(args)}, out / "best.pt")
    (out / "summary.json").write_text(json.dumps(
        {"best_val_iou": best, "val_images": va_groups, "train_tiles": len(tr_names),
         "val_tiles": len(va_names), "args": vars(args)}, indent=2, ensure_ascii=False))
    print(f"最佳验证 IoU {best:.4f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
