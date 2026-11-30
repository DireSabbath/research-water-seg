# pyright: reportMissingImports=false
# 理由：pi-lens 的 LSP 工作目录是家目录，看不到本项目 .venv；依赖已在 smoke_test.py 里运行时验证。
"""把整幅影像+掩膜切成训练块落盘：out/images/*.jpg 与 out/masks/*.png。

用法：
  python -m scripts.make_tiles --images data/GLH-water/images --masks data/GLH-water/masks \
      --out data/tiles512 --tile 512 --stride 512 --neg-keep 0.3
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import pair_files, read_image, read_mask, tile_one  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--masks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tile", type=int, default=512)
    p.add_argument("--stride", type=int, default=512)
    p.add_argument("--neg-keep", type=float, default=0.3,
                   help="无水体块保留比例；GLH 水体稀疏，0.2~0.4 较合适")
    p.add_argument("--limit", type=int, default=0, help="只处理前 N 张（调试用）")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    pairs, missing = pair_files(args.images, args.masks)
    if missing:
        print(f"[警告] {len(missing)} 张影像没有掩膜，已跳过：{missing[:5]}")
    if not pairs:
        raise SystemExit("没有找到配对文件，检查目录与文件名是否一致")
    if args.limit:
        pairs = pairs[:args.limit]

    img_out = Path(args.out) / "images"
    msk_out = Path(args.out) / "masks"
    img_out.mkdir(parents=True, exist_ok=True)
    msk_out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    n_pos = n_neg = 0
    for i, (ip, mp) in enumerate(pairs, 1):
        img = read_image(ip)
        mask = read_mask(mp)
        if img.shape[:2] != mask.shape[:2]:
            h = min(img.shape[0], mask.shape[0])
            w = min(img.shape[1], mask.shape[1])
            img, mask = img[:h, :w], mask[:h, :w]
            print(f"[警告] {ip.name} 尺寸不一致，已按左上角裁齐")
        for r, c, ib, mb in tile_one(img, mask, args.tile, args.stride, args.neg_keep, rng):
            name = f"{ip.stem}_r{r:05d}_c{c:05d}"
            cv2.imwrite(str(img_out / f"{name}.jpg"),
                        cv2.cvtColor((ib * 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(msk_out / f"{name}.png"), (mb * 255).astype(np.uint8))
            n_pos += int(mb.any())
            n_neg += int(not mb.any())
        print(f"[{i}/{len(pairs)}] {ip.name} {img.shape[1]}x{img.shape[0]} "
              f"-> 累计 {n_pos + n_neg} 块（正 {n_pos} / 负 {n_neg}）")

    print(f"完成：{n_pos + n_neg} 块 -> {args.out}（含水体 {n_pos}，纯背景 {n_neg}）")


if __name__ == "__main__":
    main()
