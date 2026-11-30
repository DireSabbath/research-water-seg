# pyright: reportMissingImports=false
# 理由：pi-lens 的 LSP 工作目录是家目录，看不到本项目 .venv；依赖已在 smoke_test.py 里运行时验证。
"""后处理消融：读 eval_full.py --save-prob 存下的概率图，扫阈值与最小连通域面积。

全分辨率重跑推理很贵（每张约 5 min），所以阈值/去碎块这类实验都在概率图上离线做。
空真值图（GLH-water 测试集里有几张）按约定：预测也为空记 IoU=1，否则记 0。

用法：
  python -m scripts.postprocess --prob runs/unet512_stage2/eval_test/prob \
      --masks C:/baidunetdiskdownload/GLH-water/test/label --out runs/unet512_stage2/postproc.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import read_mask  # noqa: E402


def drop_small(pred: np.ndarray, min_area: int) -> np.ndarray:
    """去掉面积小于 min_area 的连通域——抑制零散假阳性。"""
    if min_area <= 0:
        return pred
    n, lab, stats, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    labels = np.asarray(lab).astype(np.int32)     # 显式 int32：cv2 stub 把标签声明得太宽
    return np.take(keep, labels)


def score(pred: np.ndarray, gt: np.ndarray) -> dict:
    if not gt.any():                     # 空真值：预测也空才算对
        ok = not pred.any()
        return {"iou": float(ok), "precision": float(ok), "recall": float(ok), "f1": float(ok)}
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    p = inter / max(pred.sum(), 1)
    r = inter / gt.sum()
    return {"iou": inter / max(union, 1), "precision": p, "recall": r,
            "f1": 2 * p * r / max(p + r, 1e-9)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", required=True, help="概率图目录（uint8 PNG）")
    ap.add_argument("--masks", required=True, help="整幅真值掩膜目录")
    ap.add_argument("--out", default="postproc.csv")
    ap.add_argument("--threshes", default="0.4,0.5,0.6,0.7")
    ap.add_argument("--min-areas", default="0,500,2000")
    args = ap.parse_args()

    threshes = [float(t) for t in args.threshes.split(",")]
    min_areas = [int(m) for m in args.min_areas.split(",")]
    stems = sorted(p.stem for p in Path(args.prob).glob("*.png"))
    rows = []
    for stem in stems:
        im = cv2.imread(str(Path(args.prob) / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(Path(args.prob) / f"{stem}.png")
        prob = im.astype(np.float32) / 255
        gt = read_mask(Path(args.masks) / f"{stem}.png")
        has_water = bool(gt.any())
        for t in threshes:
            base = prob > t
            for ma in min_areas:
                m = score(drop_small(base, ma), gt)
                rows.append({"image": stem, "thresh": f"{t:.2f}", "min_area": ma,
                             "has_water": has_water, **{k: f"{v:.4f}" for k, v in m.items()}})
        print(f"{stem} 完成", flush=True)

    with Path(args.out).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\n## 组合对比（IoU 均值）")
    print("| 阈值 | 最小面积 | 全 25 张 | 有水体 21 张 | 空图误检率 |")
    print("|---|---|---|---|---|")
    for t in threshes:
        for ma in min_areas:
            sel = [r for r in rows if float(r["thresh"]) == t and r["min_area"] == ma]
            allm = np.mean([float(r["iou"]) for r in sel])
            wet = [float(r["iou"]) for r in sel if r["has_water"]]
            empt = [float(r["iou"]) for r in sel if not r["has_water"]]
            print(f"| {t:.2f} | {ma} | {allm:.4f} | {np.mean(wet):.4f} | "
                  f"{1 - np.mean(empt) if empt else float('nan'):.4f} |")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
