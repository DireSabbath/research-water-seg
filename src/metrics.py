# pyright: reportMissingImports=false
# 理由：pi-lens 的 LSP 工作目录是家目录，看不到本项目 .venv；依赖已在 smoke_test.py 里运行时验证。
"""二类分割的指标累积：像素 IoU / Dice / mF1 + 边界 IoU（容忍 2 px 偏移）。"""
import torch
import torch.nn.functional as F


class BinaryCM:
    """像素级混淆矩阵。update 接收同形状的 bool tensor（logits 已二值化）。"""

    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, pred, target):
        pred = pred.bool()
        target = target.bool()
        self.tp += int((pred & target).sum())
        self.fp += int((pred & ~target).sum())
        self.fn += int((~pred & target).sum())
        self.tn += int((~pred & ~target).sum())

    def compute(self):
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        eps = 1e-9
        prec = tp / (tp + fp + eps)
        rec = tp / (tp + fn + eps)
        prec_b = tn / (tn + fn + eps)
        rec_b = tn / (tn + fp + eps)
        f1 = 2 * prec * rec / (prec + rec + eps)
        f1_b = 2 * prec_b * rec_b / (prec_b + rec_b + eps)
        return {
            "iou": tp / (tp + fp + fn + eps),
            "dice": 2 * tp / (2 * tp + fp + fn + eps),
            "precision": prec,
            "recall": rec,
            "acc": (tp + tn) / (tp + tn + fp + fn + eps),
            "mf1": (f1 + f1_b) / 2,
        }


def _dilate(x, k):
    """x: (H,W) 或 (B,H,W) bool -> 膨胀 k 像素（k 为奇数）。"""
    squeeze = x.dim() == 2
    m = (x.unsqueeze(0) if squeeze else x).float().unsqueeze(1)
    out = F.max_pool2d(m, k, 1, k // 2).squeeze(1) > 0.5
    return out.squeeze(0) if squeeze else out


def boundary_mask(x, k=3):
    """形态学边界：(膨胀 - 腐蚀) 的内侧带。"""
    x = x.bool()
    return _dilate(x, k) & ~_dilate(~x, k)


class BoundaryCM:
    """边界 IoU：双方边界先各自膨胀 tol 像素，再算 IoU，避免 1 px 抖动全判错。"""

    def __init__(self, tol=5):
        self.tol = tol
        self.tp = self.fp = self.fn = 0

    def update(self, pred, target):
        bp = _dilate(boundary_mask(pred), self.tol)
        bt = _dilate(boundary_mask(target), self.tol)
        self.tp += int((bp & bt).sum())
        self.fp += int((bp & ~bt).sum())
        self.fn += int((~bp & bt).sum())

    def compute(self):
        tp, fp, fn = self.tp, self.fp, self.fn
        return {"boundary_iou": tp / (tp + fp + fn + 1e-9)}


class Meter:
    """把多个指标器合成一个方便调用的对象。"""

    def __init__(self, boundary_tol=5):
        self.cm = BinaryCM()
        self.bcm = BoundaryCM(boundary_tol)

    def update(self, logits, target, thresh=0.5, from_logits=True):
        if logits.dim() == 4:
            logits = logits.squeeze(1)
        if target.dim() == 4:
            target = target.squeeze(1)
        prob = torch.sigmoid(logits) if from_logits else logits
        pred = (prob > thresh).bool()
        target = target.bool()
        self.cm.update(pred, target)
        self.bcm.update(pred, target)

    def compute(self):
        return {**self.cm.compute(), **self.bcm.compute()}
