# pyright: reportMissingImports=false
# 理由：pi-lens 的 LSP 工作目录是家目录，看不到本项目 .venv；依赖已在 smoke_test.py 里运行时验证。
"""大幅面影像的读写、切块与数据集。

约定：切块文件名格式 `<源影像stem>_r<行号>_c<列号>.<ext>`，
同一源影像的所有块共享前缀，训练/验证按源影像分组建模，避免相邻块泄漏。
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(1)      # 每个 DataLoader worker 单线程解码，避免 24 核上线程过度订阅

IMG_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# 第 4 通道：伪 NDWI 映射到 [0,1] 后的均值/标准差（(ndwi+1)/2，ndwi=(G-R)/(G+R)）
MEAN_NDWI = np.array([*MEAN, 0.5], dtype=np.float32)
STD_NDWI = np.array([*STD, 0.25], dtype=np.float32)


def to_bands(img: np.ndarray, bands: str = "rgb") -> np.ndarray:
    """HWC float[0,1] → 额外拼一维伪 NDWI。(G-R)/(G+R) 对水体为正，对植被/裸土为负。"""
    if bands == "rgb":
        return img
    r, g = img[..., 0], img[..., 1]
    ndwi = (g - r) / (g + r + 1e-6)
    return np.concatenate([img, ((ndwi + 1.0) * 0.5)[..., None]], axis=-1)


def bands_cfg(bands: str = "rgb"):
    """(输入通道数, MEAN, STD)"""
    return (4, MEAN_NDWI, STD_NDWI) if bands != "rgb" else (3, MEAN, STD)


def read_image(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    img = img[:, :, :3][:, :, ::-1]            # BGR -> RGB
    img = img.astype(np.float32)
    if img.max() > 1.5:                        # uint8 / uint16 都归一到 [0,1]
        img /= 65535.0 if img.max() > 255 else 255.0
    return img


def read_mask(path, thresh=127):
    """返回 (H,W) bool。兼容 0/1、0/255、0..255 灰度、多波段与浮点掩膜。"""
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 3:
        m = m[:, :, 0]
    if m.dtype != np.uint8:
        mx = float(m.max()) if m.size else 0.0
        m = (m > thresh).astype(np.uint8) if mx > 1.5 else (m > 0.5).astype(np.uint8)
    else:
        m = (m > thresh).astype(np.uint8)
    return m.astype(bool)


def pair_files(img_dir, mask_dir):
    """按去扩展名的主文件名配对，返回 [(img, mask), ...]。"""
    img_dir, mask_dir = Path(img_dir), Path(mask_dir)
    imgs = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS}
    masks = {p.stem: p for p in mask_dir.iterdir() if p.suffix.lower() in IMG_EXTS}
    common = sorted(set(imgs) & set(masks))
    return [(imgs[k], masks[k]) for k in common], sorted(set(imgs) - set(masks))


def tile_one(img, mask, tile, stride, neg_keep=0.0, rng=None):
    """把一张整幅影像切成块，产出 (row, col, img_block, mask_block)。

    neg_keep: 无水体块的保留比例（控制正负样本失衡）。
    """
    rng = rng or np.random.default_rng(0)
    h, w = img.shape[:2]
    rows = list(range(0, max(h - tile, 0) + 1, stride)) or [0]
    cols = list(range(0, max(w - tile, 0) + 1, stride)) or [0]
    for r in rows:
        for c in cols:
            ib = np.ascontiguousarray(img[r:r + tile, c:c + tile])
            mb = np.ascontiguousarray(mask[r:r + tile, c:c + tile])
            if ib.shape[0] < tile or ib.shape[1] < tile:
                continue
            if neg_keep < 1.0 and not mb.any() and rng.random() > neg_keep:
                continue
            yield r, c, ib, mb


def source_stem(tile_path):
    """从切块文件名反推源影像名（分组划分用）。"""
    return Path(tile_path).stem.rsplit("_r", 1)[0]


class TileDataset(Dataset):
    """读取切块后的 tiles 目录：images/ 与 masks/ 两个子目录。"""

    def __init__(self, root, files=None, augment=False, jitter=0.0, bands="rgb"):
        self.root = Path(root)
        self.img_dir = self.root / "images"
        self.mask_dir = self.root / "masks"
        names = sorted(p.name for p in self.img_dir.iterdir())
        if files is not None:
            keep = set(files)
            names = [n for n in names if n in keep]
        if not names:
            raise RuntimeError(f"没有找到切块: {self.img_dir}")
        self.names = names
        self.augment = augment
        self.jitter = jitter
        self.bands = bands

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        img = read_image(self.img_dir / name)
        mask = read_mask(self.mask_dir / (Path(name).stem + ".png")).astype(np.float32)
        if self.augment:
            if np.random.rand() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            if np.random.rand() < 0.5:
                img, mask = img[::-1], mask[::-1]
            k = np.random.randint(4)
            if k:
                img, mask = np.rot90(img, k), np.rot90(mask, k)
            if self.jitter > 0:      # 光度抖动：亮度/对比度/饱和度各随机 ±j，保掩膜不变
                j = self.jitter
                img = img * (1 + np.random.uniform(-j, j))
                mean = float(img.mean())
                img = (img - mean) * (1 + np.random.uniform(-j, j)) + mean
                gray = img.mean(-1, keepdims=True)
                img = gray + (img - gray) * (1 + np.random.uniform(-j, j))
                img = np.clip(img, 0.0, 1.0)
        img = np.ascontiguousarray(to_bands(img, self.bands))
        _n, mean, std = bands_cfg(self.bands)
        img = (img - mean) / std
        x = torch.from_numpy(img.transpose(2, 0, 1).copy())
        y = torch.from_numpy(np.ascontiguousarray(mask)[None].copy())
        return x, y


def make_synthetic_pair(size=1024, n_water=12, seed=0):
    """合成一张"水体"样图：低频背景 + 若干椭圆水体 + 噪声（冒烟测试用）。"""
    rng = np.random.default_rng(seed)
    base = rng.random((size, size, 3)).astype(np.float32)
    base = cv2.GaussianBlur(base, (0, 0), size / 40)
    img = (base - base.min()) / (base.max() - base.min() + 1e-6)
    mask = np.zeros((size, size), np.uint8)
    for _ in range(n_water):
        cx, cy = rng.integers(60, size - 60, 2)
        ax, ay = rng.integers(25, 90, 2)
        ang = rng.integers(0, 180)
        val = rng.normal(0.15, 0.05)                        # 水体偏暗
        cv2.ellipse(mask, (int(cx), int(cy)), (int(ax), int(ay)), int(ang), 0, 360, 1, -1)
        img[mask.astype(bool)] = np.clip(val, 0, 1)
    img = np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1)
    return (img * 255).astype(np.uint8), (mask * 255).astype(np.uint8)
