# pyright: reportMissingImports=false
# 理由：pi-lens 的 LSP 工作目录是家目录，看不到本项目 .venv；依赖已在 smoke_test.py 里运行时验证。
"""经典指数基线与滑窗参数扫描（tile × stride），都用同一套 IoU/mF1 口径。

用途一：回答"比阈值法好在哪"——用三组 RGB 指数（G−R/(G+R)、ExG、亮度）扫阈值，
        给出经典方法的最好成绩作参照。
用途二：给出滑窗成本/精度曲线——tile 与 stride 换着跑，看精度怎么随重叠率变。

缩放到 1/2（6400²）评估：全分辨率逐像素指数运算要吃 1.3 GB 以上内存，而这里只比较相对水平，
真值同步缩放。整幅指标口径以 eval_full.py（全分辨率）为准。

用法：
  python -m scripts.baseline_index --images ...\test\img --masks ...\test\label
  python -m scripts.sweep_infer --weights runs/unet512_stage2/best.pt \
      --images ...\test\img --masks ...\test\label --only 156,122,180 --configs 512x256,512x384
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import bands_cfg, pair_files, read_image, read_mask  # noqa: E402
from src.metrics import BinaryCM, Meter  # noqa: E402

HALF = 2          # 统一降到 1/2 分辨率做经典指数比较


def indices(gray_u8: np.ndarray, half: int = HALF):
    """返回三张 [0,1] 的指数图：NDWI 近似（绿红差）、ExG、亮度。"""
    b, g, r = cv2.split(gray_u8)
    b, g, r = (x.astype(np.float32) / 255.0 for x in (b, g, r))
    eps = 1e-6
    ndwi = (g - r) / (g + r + eps)                     # RGB 下的水体指示：水偏绿/青、陆地偏红
    exg = 2 * g - r - b                                # 过绿指数
    lum = (0.114 * b + 0.587 * g + 0.299 * r)          # 水体通常更暗
    return {"ndwi_rgb": ndwi, "exg": exg, "lum": lum}, (b, g, r)


def sweep_one(idx_map: np.ndarray, gt: np.ndarray, threshes, positive_is_greater: bool):
    """扫描阈值，返回最好的那组 (指标, 阈值)。"""
    import torch

    best: tuple[dict, float] | None = None
    for t in threshes:
        pred = idx_map > t if positive_is_greater else idx_map < t
        cm = BinaryCM()
        cm.update(torch.from_numpy(pred)[None], torch.from_numpy(gt)[None])
        m = cm.compute()
        if best is None or m["iou"] > best[0]["iou"]:
            best = (m, t)
    assert best is not None
    return best


def baseline_main(args):
    import torch

    pairs, _ = pair_files(args.images, args.masks)
    if args.limit:
        pairs = pairs[:args.limit]
    gt_thr = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
    low_thr = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    acc = {k: BinaryCM() for k in ("ndwi_rgb", "exg", "lum")}
    macro = {k: [] for k in acc}          # 逐图 IoU 均值（macro），与报告主口径一致
    print(f"经典指数基线（1/{HALF} 分辨率，{len(pairs)} 张）")
    for i, (ip, mp) in enumerate(pairs, 1):
        img = cv2.imread(str(ip))
        if img is None:
            raise RuntimeError(f"读不到影像: {ip}")
        h, w = img.shape[:2]
        img = cv2.resize(img, (w // HALF, h // HALF), interpolation=cv2.INTER_AREA)
        gt = cv2.resize(read_mask(mp).astype(np.uint8), (img.shape[1], img.shape[0]),
                        interpolation=cv2.INTER_NEAREST).astype(bool)
        maps, _ = indices(img)
        for name, m_ in maps.items():
            greater = name != "lum"
            _best_m, best_t = sweep_one(m_, gt, gt_thr if greater else low_thr, greater)
            pred = (m_ > best_t) if greater else (m_ < best_t)
            cm_i = BinaryCM()
            cm_i.update(torch.from_numpy(pred)[None], torch.from_numpy(gt)[None])
            macro[name].append(cm_i.compute()["iou"])
            acc[name].update(torch.from_numpy(pred)[None], torch.from_numpy(gt)[None])
        if i % 5 == 0:
            print(f"  [{i}/{len(pairs)}]", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "iou_mean", "iou_pooled", "dice", "precision", "recall", "mf1"])
        print("\n## 经典指数（逐图各自取最优阈值，上限口径）")
        for name, cm in acc.items():
            m = cm.compute()
            w.writerow([name, f"{np.mean(macro[name]):.4f}", *(f"{m[k]:.4f}" for k in
                                                               ("iou", "dice", "precision", "recall", "mf1"))])
            print(f"- {name}: 逐图均值 IoU {np.mean(macro[name]):.4f} | 聚合 {m['iou']:.4f} | "
                  f"P {m['precision']:.4f} R {m['recall']:.4f}")
    print(f"-> {out}")


def sweep_main(args):
    import time

    import torch

    from src.infer_full import predict_full
    from src.models import build_model

    pairs, _ = pair_files(args.images, args.masks)
    if args.only:
        want = {s.strip() for s in args.only.split(",") if s.strip()}
        pairs = [(i, m) for i, m in pairs if i.stem in want]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    bands = ckpt.get("args", {}).get("bands", "rgb")
    _n, _, _ = bands_cfg(bands)
    model = build_model(ckpt.get("model", "unet"), in_ch=_n, pretrained=False).to(device).eval()
    model.load_state_dict(ckpt["state"])

    rows = []
    for cfg in args.configs.split(","):
        tile, stride = (int(x) for x in cfg.lower().split("x"))
        cm = Meter()
        ious: list[float] = []
        t0 = time.time()
        for ip, mp in pairs:
            prob = predict_full(model, read_image(ip), device, tile, stride, "none", bands=bands)
            gt = read_mask(mp)
            pp, gg = torch.from_numpy(prob)[None], torch.from_numpy(gt)[None]
            cm_i = Meter()
            cm_i.update(pp, gg, thresh=0.5, from_logits=False)
            ious.append(cm_i.compute()["iou"])
            cm.update(pp, gg, thresh=0.5, from_logits=False)
        m = cm.compute()
        sec = time.time() - t0
        rows.append({"config": f"{tile}x{stride}", "images": len(pairs),
                     "sec_per_image": round(sec / max(len(pairs), 1), 1),
                     "iou_mean": round(float(np.mean(ious)), 4),
                     **{k: round(m[k], 4) for k in ("iou", "mf1", "boundary_iou")}})
        print(f"[{cfg}] 逐图均值 IoU {np.mean(ious):.4f} | 聚合 {m['iou']:.4f} | mF1 {m['mf1']:.4f} "
              f"| {sec / max(len(pairs), 1):.0f} s/图", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--masks", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--only", default=None, help="sweep 模式：只跑指定影像 stem")
    p.add_argument("--weights", default=None, help="给定则跑 sweep 模式")
    p.add_argument("--configs", default="512x256,512x384,512x512")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.weights:
        sweep_main(a)
    else:
        baseline_main(a)
