# pyright: reportMissingImports=false
# 理由：pi-lens 的 LSP 工作目录是家目录，看不到本项目 .venv；依赖已在 smoke_test.py 里运行时验证。
"""数据集体检：输出可直接写进报告的数据卡片（配对、尺寸、掩膜取值、水体占比）。"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import pair_files, read_image, read_mask  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--masks", required=True)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    pairs, missing = pair_files(args.images, args.masks)
    if args.limit:
        pairs = pairs[:args.limit]
    print(f"配对成功 {len(pairs)} 对，无掩膜的影像 {len(missing)} 个")
    if missing[:5]:
        print(f"  例：{[m for m in missing[:5]]}")

    sizes, ratios, vals = Counter(), [], Counter()
    for i, (ip, mp) in enumerate(pairs, 1):
        img = read_image(ip)
        mask = read_mask(mp)
        sizes[f"{img.shape[1]}x{img.shape[0]}"] += 1
        ratios.append(float(mask.mean()))
        raw = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
        if raw is not None:
            vals.update(np.unique(np.atleast_3d(raw)[:, :, 0]).tolist())
        if i == 1:
            print(f"样例 {ip.name}: 影像 {img.shape} 值域 [{img.min():.3f},{img.max():.3f}] "
                  f"| 掩膜 {mask.shape} 水体占比 {mask.mean() * 100:.2f}%")
        if i % 50 == 0:
            print(f"  已检查 {i}/{len(pairs)}")

    r = np.array(ratios)
    print("\n## 数据卡片")
    print(f"- 影像数：{len(pairs)}")
    print(f"- 尺寸分布：{dict(sizes.most_common(5))}")
    print(f"- 掩膜取值：{sorted(vals)}（>0 视为水体）")
    print(f"- 水体占比：均值 {r.mean() * 100:.2f}% | 中位 {np.median(r) * 100:.2f}% "
          f"| 最小 {r.min() * 100:.2f}% | 最大 {r.max() * 100:.2f}%")
    print(f"- 水体占比 >50% 的影像：{int((r > 0.5).sum())} 张；"
          f"完全无水的影像：{int((r == 0).sum())} 张")


if __name__ == "__main__":
    main()
