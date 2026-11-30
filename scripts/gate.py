# pyright: reportMissingImports=false
# 理由：pi-lens 的 LSP 工作目录是家目录，看不到本项目 .venv；依赖已在 smoke_test.py 里运行时验证。
"""影像级“有无水体”门控：先判整幅有没有水，再决定要不要跑整幅滑窗。

动机（见报告 3.6）：4 张纯陆地测试图的成片误检来自 RGB 外观歧义，像素级后处理与
负样本采样都改不了，只能在上游多加一层“整幅判有无”的决策。

门控特征只用两类便宜信息：
  ① 把 12800² 缩到 2048²（1/6.25），切 16 个 512² 块跑一次模型，统计概率分布；
  ② 缩略图的颜色统计（均值/标准差/饱和度）。
标签来自真值是否为空。门控在 train+val 上训练（不含 test），5 折交叉验证报泛化。

用法：
  # 1) 训练门控（约 4 min，250 张缩略图推理）
  python -m scripts.gate --mode fit --weights runs/unet512_stage2/best.pt
  # 2) 用门控重算整幅指标（离线读已存的概率图，不重跑推理）
  python -m scripts.gate --mode eval --prob runs/unet512_stage2/eval_test_notta/prob \
      --masks C:/baidunetdiskdownload/GLH-water/test/label
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import MEAN, STD, read_mask  # noqa: E402
from src.metrics import BinaryCM  # noqa: E402
from src.models import build_model  # noqa: E402

DATA = Path("C:/baidunetdiskdownload/GLH-water")
THUMB = 2048          # 门控用的缩略图边长
TILE = 512
FEAT_CSV = Path("runs/gate_feats.csv")
COLS = ["p_mean", "p_max", "frac50", "frac20", "blob_frac", "r_mean", "g_mean", "b_mean", "std", "sat"]

MODEL_COLS = COLS[:5]     # 来自模型粗推理：有循环依赖风险
COLOR_COLS = COLS[5:]     # 只用颜色统计


def feat_index(feats: str) -> list[int]:
    return {"all": list(range(len(COLS))),
            "model": [COLS.index(c) for c in MODEL_COLS],
            "color": [COLS.index(c) for c in COLOR_COLS]}[feats]


def gate_npz(feats: str) -> Path:
    return Path(f"runs/gate_model_{feats}.npz")



def coarse_probs(model, device, ip: Path):
    """缩略图 16 个块的概率图（2048² 降采样后 4×4 切块），返回 (H,W)。"""
    img = cv2.imread(str(ip))
    if img is None:
        raise RuntimeError(f"读不到影像: {ip}")
    small = cv2.resize(img, (THUMB, THUMB), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    out = np.zeros((THUMB, THUMB), np.float32)
    with torch.no_grad():
        for y in range(0, THUMB, TILE):
            for x0 in range(0, THUMB, TILE):
                blk = torch.from_numpy(x[y:y + TILE, x0:x0 + TILE].transpose(2, 0, 1)).unsqueeze(0).to(device)
                p = torch.sigmoid(model(blk))[0, 0].cpu().numpy()
                out[y:y + TILE, x0:x0 + TILE] = p
    return out, small


def featurize(prob: np.ndarray, small: np.ndarray):
    """把粗概率图与缩略图压成 10 维特征。"""
    n, _lab, stats, _ = cv2.connectedComponentsWithStats((prob > 0.5).astype(np.uint8), connectivity=8)
    blob = float(stats[1:, cv2.CC_STAT_AREA].max() / prob.size) if n > 1 else 0.0
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    b, g, r = (small[:, :, i].mean() / 255.0 for i in range(3))
    return [float(prob.mean()), float(prob.max()), float((prob > 0.5).mean()), float((prob > 0.2).mean()),
            blob, b, g, r, float(small.std() / 255.0), float(hsv[:, :, 1].mean() / 255.0)]


def build_feats(model, device, split):
    rows = []
    imgs = sorted((DATA / split / "img").iterdir())
    for i, ip in enumerate(imgs, 1):
        prob, small = coarse_probs(model, device, ip)
        gt_empty = read_mask(DATA / split / "label" / (ip.stem + ".png")).mean() == 0
        rows.append([split, ip.stem, int(not gt_empty), *featurize(prob, small)])
        if i % 50 == 0:
            print(f"  {split} [{i}/{len(imgs)}]", flush=True)
    return rows


def fit_logreg(x, y, iters=3000, lr=0.5):
    """手写逻辑回归（几十行，避免为这点事装 sklearn）。"""
    w = np.zeros(x.shape[1], np.float32)
    b = 0.0
    n = len(y)
    for _ in range(iters):
        z = x @ w + b
        p = 1 / (1 + np.exp(-z))
        gw = x.T @ (p - y) / n
        gb = float((p - y).mean())
        w -= lr * gw
        b -= lr * gb
    return w, b


def predict(x, w, b):
    return 1 / (1 + np.exp(-(x @ w + b)))


def auc(y, s):
    order = np.argsort(s)
    y = y[order]
    pos = y.sum()
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = np.arange(1, len(y) + 1)
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def mode_fit(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    model = build_model(ckpt.get("model", "unet"), pretrained=False).to(device).eval()
    model.load_state_dict(ckpt["state"])

    if args.reuse_feats and FEAT_CSV.exists():      # 特征只算一次，换特征集时直接复用
        with FEAT_CSV.open(newline="") as f:
            rows = [r for r in csv.reader(f)][1:]
        rows = [[r[0], r[1], int(r[2]), *[float(x) for x in r[3:]]] for r in rows]
        print(f"复用 {FEAT_CSV}（{len(rows)} 行）")
    else:
        rows = []
        for split in ("train", "val"):
            rows += build_feats(model, device, split)
        FEAT_CSV.parent.mkdir(parents=True, exist_ok=True)
        with FEAT_CSV.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["split", "stem", "has_water", *COLS])
            w.writerows(rows)

    ci = feat_index(args.feats)
    x = np.array([r[3:] for r in rows], np.float32)[:, ci]
    y = np.array([r[2] for r in rows], np.float32)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    z = (x - mu) / sd

    # 5 折交叉验证（固定种子打散）
    rng = np.random.default_rng(2026)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, 5)
    accs, baccs = [], []
    for k in range(5):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(5) if j != k])
        wk, bk = fit_logreg(z[tr], y[tr])
        p = predict(z[te], wk, bk) > 0.5
        acc = float((p == y[te]).mean())
        tpr = float((p[y[te] == 1]).mean()) if (y[te] == 1).any() else float("nan")
        tnr = float((~p[y[te] == 0]).mean()) if (y[te] == 0).any() else float("nan")
        accs.append(acc)
        baccs.append((tpr + tnr) / 2)
        print(f"  折{k + 1}: acc {acc:.3f} | 有水体召回 {tpr:.3f} | 纯陆地判对 {tnr:.3f}")
    p_all = predict(z, *fit_logreg(z, y))
    print(f"\n5 折: acc {np.mean(accs):.4f}±{np.std(accs):.4f} | 平衡 acc {np.mean(baccs):.4f} | "
          f"AUC {auc(y, p_all):.4f} | 样本 有/无 = {int(y.sum())}/{int((1 - y).sum())}")

    w_f, b_f = fit_logreg(z, y)
    np.savez(gate_npz(args.feats), w=w_f, b=b_f, mu=mu, sd=sd)
    print(f"特征集 {args.feats}（{len(ci)} 维）| 特征表 {FEAT_CSV} | 模型 {gate_npz(args.feats)}")


def mode_eval(args):
    ci = feat_index(args.feats)
    g = np.load(gate_npz(args.feats))
    w, b, mu, sd = g["w"], float(g["b"]), g["mu"], g["sd"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    model = build_model(ckpt.get("model", "unet"), pretrained=False).to(device).eval()
    model.load_state_dict(ckpt["state"])

    prob_dir = Path(args.prob)
    files = sorted(prob_dir.glob("*.png"))
    masks = Path(args.masks)
    for thr in (0.3, 0.5, 0.7):
        cm_all, cm_water, n_gated = BinaryCM(), BinaryCM(), 0
        ious_all, ious_water = [], []
        det = []
        for f in files:
            gt = read_mask(masks / (f.stem + ".png"))
            raw = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                raise RuntimeError(f"读不到概率图: {f}")
            prob = raw.astype(np.float32) / 255.0
            coarse, small = coarse_probs(model, device, DATA / "test" / "img" / (f.stem + ".jpg"))
            gz = (np.array(featurize(coarse, small), np.float32)[ci] - mu) / sd
            gprob = float(predict(gz[None], w, b)[0])
            pred = prob > 0.5
            if gprob < thr:                     # 门控判为“无水”→ 直接输出全零
                pred = np.zeros_like(pred)
                n_gated += 1
            cm_i = BinaryCM()
            cm_i.update(torch.from_numpy(pred)[None], torch.from_numpy(gt)[None])
            ious_all.append(cm_i.compute()["iou"])
            cm_all.update(torch.from_numpy(pred)[None], torch.from_numpy(gt)[None])
            if gt.any():
                ious_water.append(cm_i.compute()["iou"])
                cm_water.update(torch.from_numpy(pred)[None], torch.from_numpy(gt)[None])
            det.append((f.stem, gprob, float(gt.mean()), float((prob > 0.5).mean()), float(pred.mean())))
        m_all, m_water = cm_all.compute(), cm_water.compute()
        print(f"\n## 门控阈值 {thr}（判为无水 {n_gated}/{len(files)} 张）")
        print(f"- 全 25 张：逐图均值 IoU {np.mean(ious_all):.4f}（对照基线 0.5966）| 聚合计 {m_all['iou']:.4f}")
        print(f"- 有水体 21 张：逐图均值 IoU {np.mean(ious_water):.4f}（对照 0.7103）| 聚合计 {m_water['iou']:.4f}")
        if thr == 0.5:
            print("  逐张（stem, 门控概率, 真值水体占比, 原始预测占比, 门控后预测占比）：")
            for d in det:
                flag = " ←空图" if d[2] == 0 else ""
                print(f"  {d[0]:>4}  p={d[1]:.3f}  gt={d[2] * 100:6.2f}%  raw={d[3] * 100:6.2f}%  "
                      f"gated={d[4] * 100:6.2f}%{flag}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["fit", "eval"], required=True)
    p.add_argument("--feats", choices=["all", "model", "color"], default="all",
                   help="model=仅模型粗推理统计（有循环依赖）；color=仅缩略图颜色统计")
    p.add_argument("--weights", default="runs/unet512_stage2/best.pt")
    p.add_argument("--prob", default="runs/unet512_stage2/eval_test_notta/prob")
    p.add_argument("--masks", default=str(DATA / "test" / "label"))
    p.add_argument("--reuse-feats", action="store_true", help="已有 runs/gate_feats.csv 时跳过推理")
    a = p.parse_args()
    mode_fit(a) if a.mode == "fit" else mode_eval(a)
