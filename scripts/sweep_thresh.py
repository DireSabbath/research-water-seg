# pyright: reportMissingImports=false
# 理由：pi-lens 的 LSP 工作目录是家目录，看不到本项目 .venv；依赖已在 smoke_test.py 里运行时验证。
"""阈值扫描：在验证块上算不同阈值下的 IoU/F1，报告里用来说明 0.5 是否合适。

用法：python -m scripts.sweep_thresh --weights runs/unet512_stage2/best.pt \
        --tiles data/tiles/val --limit 1500 --out runs/unet512_stage2/thresh.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import TileDataset  # noqa: E402
from src.metrics import Meter  # noqa: E402
from src.models import build_model  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--tiles", required=True)
    p.add_argument("--limit", type=int, default=1500)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="thresh.csv")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    model = build_model(ckpt.get("model", "unet"), pretrained=False).to(device).eval()
    model.load_state_dict(ckpt["state"])

    names = [f.name for f in sorted((Path(args.tiles) / "images").iterdir())][:args.limit]
    dl = DataLoader(TileDataset(args.tiles, names, augment=False), batch_size=args.bs,
                    shuffle=False, num_workers=args.workers)

    threshes = np.arange(0.3, 0.76, 0.05)
    meters = {float(t): Meter() for t in threshes}
    with torch.inference_mode():
        for x, y in dl:
            prob = torch.sigmoid(model(x.to(device))).float().cpu()
            for t, meter in meters.items():
                meter.update(prob, y.float(), thresh=t, from_logits=False)

    rows = []
    for t, meter in meters.items():
        m = meter.compute()
        rows.append({"thresh": f"{t:.2f}", "iou": f"{m['iou']:.4f}", "dice": f"{m['dice']:.4f}",
                     "precision": f"{m['precision']:.4f}", "recall": f"{m['recall']:.4f}",
                     "mf1": f"{m['mf1']:.4f}"})
        print(f"thresh {t:.2f} | IoU {m['iou']:.4f} | P {m['precision']:.4f} "
              f"| R {m['recall']:.4f} | mF1 {m['mf1']:.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    best = max(rows, key=lambda r: float(r["iou"]))
    print(f"最佳阈值 {best['thresh']} -> IoU {best['iou']} | -> {out}")


if __name__ == "__main__":
    main()
