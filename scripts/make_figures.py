# pyright: reportMissingImports=false
# 理由：pi-lens 的 LSP 工作目录是家目录，看不到本项目 .venv；依赖已在 smoke_test.py 里运行时验证。
"""出报告用的图：样例三联图、训练曲线、整幅叠加图。

前提是已经跑过 eval_full.py --save-prob（有整幅概率图）。
  python -m scripts.make_figures --prob runs/unet512_stage2/eval_test/prob \
      --images C:/baidunetdiskdownload/GLH-water/test/img \
      --masks C:/baidunetdiskdownload/GLH-water/test/label \
      --logs unet=runs/unet512_stage2/log.csv --out runs/figs
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import read_image, read_mask  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

SAMPLES = ["156", "180", "122"]      # 大水体 / 大水体 / 细河道（难例）
CROP = 1024


def densest_window(gt: np.ndarray, size: int) -> tuple[int, int]:
    """取“水陆交界最多”的窗口：全水或全陆的窗口没有信息量，靠边界最能看出精度。"""
    edge = (cv2.Canny((gt.astype(np.uint8)) * 255, 50, 150) > 0).astype(np.float32)
    f = cv2.resize(edge, (200, 200), interpolation=cv2.INTER_AREA)
    k = max(1, int(round(size / (gt.shape[0] / 200))))
    box = cv2.boxFilter(f, -1, (min(k, 2), min(k, 2)), normalize=True)
    cy, cx = np.unravel_index(int(box.argmax()), box.shape)
    y = int(np.clip(cy * gt.shape[0] / 200 - size / 2, 0, gt.shape[0] - size))
    x = int(np.clip(cx * gt.shape[1] / 200 - size / 2, 0, gt.shape[1] - size))
    return y, x


def load_prob(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(path)
    return im.astype(np.float32) / 255


def fig_samples(prob_dir: Path, images: Path, masks: Path, out: Path,
                samples: list[str] | None = None, name: str = "fig_samples.png",
                box: float = 3.1):
    """样例拼图：每个面板是一个 box×box 英寸的方块，手工 add_axes。

    踩过的坑：subplots + tight_layout 时 imshow 的等比方框会把 axes 撑出分配区，
    真值/预测面板下沿在下一行处冒出黑三角；改成精确正方形 axes 后 aspect 不再触发重排。
    """
    picks = samples or SAMPLES
    rows = len(picks)
    gap, pad_x, pad_top = 0.35, 0.15, 0.55
    fig_w = 4 * box + 5 * pad_x
    fig_h = rows * box + (rows + 1) * gap + pad_top
    fig = plt.figure(figsize=(fig_w, fig_h))
    for r, stem in enumerate(picks):
        img = read_image(images / f"{stem}.jpg")
        gt = read_mask(masks / f"{stem}.png")
        prob = load_prob(prob_dir / f"{stem}.png")
        # 空真值图没有水陆交界，取中心窗口（定窗函数会退化成左上角）
        y, x = densest_window(gt, CROP) if gt.any() else (
            (gt.shape[0] - CROP) // 2, (gt.shape[1] - CROP) // 2)
        sl = (slice(y, y + CROP), slice(x, x + CROP))
        pred = prob[sl] > 0.5
        iou = np.logical_and(pred, gt[sl]).sum() / max(np.logical_or(pred, gt[sl]).sum(), 1)
        err = np.zeros_like(img[sl])
        err[np.logical_and(pred, gt[sl])] = [0, 220, 0]
        err[np.logical_and(pred, ~gt[sl])] = [230, 0, 0]
        err[np.logical_and(~pred, gt[sl])] = [0, 140, 255]
        panels = [
            (img[sl], f"{stem}.jpg · 原图", None, None),
            (gt[sl].astype(np.float32), f"{stem}.jpg · 真值掩膜", "gray", None),
            (pred.astype(np.float32), f"{stem}.jpg · 预测 IoU {iou:.3f}", "gray", None),
            (img[sl], "误差图（绿=正确 红=误检 蓝=漏检）", None, err),
        ]
        for c, (data, title, cmap, overlay) in enumerate(panels):
            left = pad_x + c * (box + pad_x)
            bottom = fig_h - pad_top - (r + 1) * box - (r + 1) * gap + gap
            ax = fig.add_axes([left / fig_w, bottom / fig_h, box / fig_w, box / fig_h])
            # vmin/vmax 显式给 0/1：bool 数组若全是 True，归一化会把它压成黑色
            # aspect="auto" + 正方形 axes：否则等比方框会按 originalPosition 裁剪，图像溢出边界
            ax.imshow(data, cmap=cmap, vmin=0, vmax=1, aspect="auto")
            if overlay is not None:
                ax.imshow(overlay, alpha=0.45, aspect="auto")
            # 细边框：掩膜里白色（水体）会和纸面白底连成一片，看不出面板边界
            ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False,
                                       ec="#C9CFD6", lw=0.8, clip_on=False))
            ax.set_title(title, fontsize=10, pad=6)
            ax.axis("off")
    fig.savefig(out / name, dpi=110)
    plt.close(fig)


def fig_curve(logs: list[tuple[str, Path]], out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for name, path in logs:
        rows = list(csv.DictReader(path.open()))
        ep = [int(r["epoch"]) for r in rows]
        axes[0].plot(ep, [float(r["loss"]) for r in rows], marker="o", label=name)
        axes[1].plot(ep, [float(r["iou"]) for r in rows], marker="o", label=name)
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("训练损失"); axes[0].grid(alpha=.3); axes[0].legend()
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("验证集 IoU"); axes[1].grid(alpha=.3); axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "fig_curve.png", dpi=130)
    plt.close(fig)


def fig_full(prob_dir: Path, images: Path, masks: Path, out: Path, stem: str = "156", size: int = 1400):
    img = read_image(images / f"{stem}.jpg")
    gt = read_mask(masks / f"{stem}.png")
    prob = load_prob(prob_dir / f"{stem}.png")
    small = lambda a: cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA)  # noqa: E731
    pred = small((prob > 0.5).astype(np.float32)) > 0.5
    g = small(gt.astype(np.float32)) > 0.5
    base = small(img)
    err = base.copy()
    err[np.logical_and(pred, g)] = [0, 220, 0]
    err[np.logical_and(pred, ~g)] = [230, 0, 0]
    err[np.logical_and(~pred, g)] = [0, 140, 255]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    axes[0].imshow(base); axes[0].set_title(f"{stem}.jpg 整幅（{img.shape[1]}×{img.shape[0]}）")
    axes[1].imshow(g.astype(np.float32), cmap="gray", vmin=0, vmax=1); axes[1].set_title("真值掩膜")
    axes[2].imshow(base); axes[2].imshow(err, alpha=0.5); axes[2].set_title("滑窗推理结果与误差")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "fig_full.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--logs", nargs="*", default=[], help="name=path.csv 形式")
    ap.add_argument("--out", default="runs/figs")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prob_dir, images, masks = Path(args.prob), Path(args.images), Path(args.masks)

    fig_samples(prob_dir, images, masks, out)
    # PPT 用：只有两行（好的样例 + 空图误检），才能在一页里放到可读尺寸
    # PPT 用：每行一张影像（单行 4 面板），两行分别放到幻灯片左右
    for stem in ("156", "204"):
        fig_samples(prob_dir, images, masks, out, samples=[stem],
                    name=f"fig_row_{stem}.png", box=2.2)
    fig_full(prob_dir, images, masks, out)
    if args.logs:
        fig_curve([(n, Path(p)) for n, p in (s.split("=", 1) for s in args.logs)], out)
    print("图已生成：", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
