# pyright: reportMissingImports=false
# 理由：pi-lens 的 LSP 工作目录是家目录，看不到本项目 .venv；依赖已在 smoke_test.py 里运行时验证。
"""冒烟测试：合成数据 -> 切块 -> 训练 2 轮 -> 滑窗整幅推理 -> 断言 IoU。

全程 CPU，约 1-2 分钟。它验证的是"管线能跑通且能学到东西"，不代表真实精度。
用法：.venv/Scripts/python.exe smoke_test.py
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PY = sys.executable
sys.path.insert(0, str(ROOT))

from src.data import make_synthetic_pair, read_mask, tile_one  # noqa: E402
from src.infer_full import predict_full  # noqa: E402
from src.metrics import Meter  # noqa: E402
from src.models import UNet  # noqa: E402

TMP = ROOT / "tmp" / "smoke"
SIZE, TILE = 768, 256


def build_data():
    img_dir, msk_dir = TMP / "full" / "images", TMP / "full" / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        img, mask = make_synthetic_pair(SIZE, seed=i)
        cv2.imwrite(str(img_dir / f"scene{i}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(msk_dir / f"scene{i}.png"), mask)
    subprocess.run([PY, "-m", "scripts.make_tiles", "--images", str(img_dir),
                    "--masks", str(msk_dir), "--out", str(TMP / "tiles"),
                    "--tile", str(TILE), "--stride", str(TILE), "--neg-keep", "1.0"],
                   cwd=ROOT, check=True)


def quick_train(tiles, epochs=30):
    """小规模内联训练，避免冒烟测试依赖 argparse。"""
    from torch.utils.data import DataLoader

    from src.data import TileDataset
    from src.models import seg_loss

    ds = TileDataset(tiles, augment=True)
    dl = DataLoader(ds, batch_size=8, shuffle=True)
    model = UNet(3, base=16)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for x, y in dl:
            logits = model(x)
            loss = seg_loss(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach())
        print(f"  [smoke] epoch {ep + 1} loss {tot / len(dl):.4f}", flush=True)
    return model


def main():
    if TMP.exists():
        shutil.rmtree(TMP)
    torch.manual_seed(0)                 # 固定种子，避免偶发的偶发收敛到平坦解
    np.random.seed(0)
    print("1) 合成数据 + 切块")
    build_data()
    n = len(list((TMP / "tiles" / "images").iterdir()))
    assert n > 0, "切块失败"

    print(f"2) 用 {n} 个块训练 30 轮（CPU）")
    model = quick_train(TMP / "tiles").eval()

    print("3) 滑窗整幅推理 + 指标")
    src_img = TMP / "full" / "images" / "scene0.png"
    img = cv2.imread(str(src_img))
    assert img is not None, f"读取失败: {src_img}"
    img = img[:, :, ::-1].astype(np.float32) / 255.0
    gt = read_mask(TMP / "full" / "masks" / "scene0.png")
    prob = predict_full(model, img, torch.device("cpu"), TILE, TILE // 2, "hflip")
    meter = Meter()
    meter.update(torch.from_numpy(prob)[None], torch.from_numpy(gt)[None], from_logits=False)
    m = meter.compute()
    print("   " + json.dumps({k: round(v, 4) for k, v in m.items()}))

    assert prob.shape == gt.shape, "推理输出尺寸不对"
    prob_ms = predict_full(model, img, torch.device("cpu"), TILE, TILE // 2, "none",
                           scales=(0.5, 1.0))
    assert prob_ms.shape == gt.shape and bool(np.isfinite(prob_ms).all()), "多尺度推理输出异常"
    assert m["iou"] > 0.5, f"合成数据上 IoU 仅 {m['iou']:.3f}，管线有问题"
    print(f"PASS：合成数据整幅 IoU {m['iou']:.4f}，边界 IoU {m['boundary_iou']:.4f}")
    shutil.rmtree(TMP)


if __name__ == "__main__":
    main()
