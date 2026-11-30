# pyright: reportMissingImports=false
# 理由：pi-lens 的 LSP 工作目录是家目录，看不到本项目 .venv；依赖已在 smoke_test.py 里运行时验证。
"""整幅评估：滑窗推理每一对 (影像, 掩膜)，输出 CSV 与平均值——报告里的整幅指标表来自这里。

用法：
  python -m scripts.eval_full --weights runs/unet512/best.pt \
      --images C:/baidunetdiskdownload/GLH-water/test/img \
      --masks  C:/baidunetdiskdownload/GLH-water/test/label --out runs/unet512/eval_test
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import bands_cfg, pair_files, read_image, read_mask  # noqa: E402
from src.infer_full import predict_full  # noqa: E402
from src.metrics import Meter  # noqa: E402
from src.models import build_model  # noqa: E402

KEYS = ["iou", "dice", "precision", "recall", "mf1", "boundary_iou"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--masks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tile", type=int, default=512)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--tta", default="none")
    p.add_argument("--scales", default="1.0",
                   help="多尺度推理（先缩放影像再滑窗），逗号分隔，如 0.75,1.0,1.25")
    p.add_argument("--batch", type=int, default=8, help="每批前向的块数")
    p.add_argument("--thresh", type=float, default=0.5)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--only", default=None,
                   help="只评指定的影像 stem（逗号分隔），难例快速对比用")
    p.add_argument("--save-prob", action="store_true",
                   help="把整幅概率图存成 uint8 PNG（后续阈值/去小连通域消融用）")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    bands = ckpt.get("args", {}).get("bands", "rgb")
    _n, _, _ = bands_cfg(bands)
    model = build_model(ckpt.get("model", "unet"), in_ch=_n, pretrained=False,
                          variant=ckpt.get("encoder", "mit_b0")).to(device).eval()
    model.load_state_dict(ckpt["state"])

    pairs, missing = pair_files(args.images, args.masks)
    if missing:
        print(f"[警告] {len(missing)} 张影像无掩膜：{missing[:3]}")
    if args.limit:
        pairs = pairs[:args.limit]
    if args.only:
        want = {s.strip() for s in args.only.split(",") if s.strip()}
        pairs = [(i, m) for i, m in pairs if i.stem in want]
        print(f"[--only] 只评 {len(pairs)} 张：{[i.name for i, _ in pairs]}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, (ip, mp) in enumerate(pairs, 1):
        gt = read_mask(mp)
        prob = predict_full(model, read_image(ip), device, args.tile, args.stride, args.tta,
                            bands=bands, scales=tuple(float(s) for s in args.scales.split(",")),
                            batch=args.batch)
        meter = Meter()
        meter.update(torch.from_numpy(prob)[None], torch.from_numpy(gt)[None],
                     thresh=args.thresh, from_logits=False)
        r = meter.compute()
        row = {"image": ip.name, **{k: r[k] for k in KEYS},
               "water_gt": float(gt.mean()), "water_pred": float((prob > args.thresh).mean())}
        rows.append(row)
        if args.save_prob:          # 存概率图才能离线做阈值/后处理消融，不必重跑推理
            import cv2

            (out / "prob").mkdir(exist_ok=True)
            cv2.imwrite(str(out / "prob" / f"{ip.stem}.png"), (prob * 255).astype(np.uint8))
        print(f"[{i}/{len(pairs)}] {ip.name} " + " ".join(f"{k} {row[k]:.4f}" for k in KEYS), flush=True)

    csv_path = out / "eval_full.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", *KEYS, "water_gt", "water_pred"])
        w.writeheader()
        w.writerows(rows)

    print("\n## 整幅平均（%d 张）" % len(rows))
    for k in KEYS:
        print(f"- {k}: {np.mean([r[k] for r in rows]):.4f}")
    print(f"-> {csv_path}")


if __name__ == "__main__":
    main()
