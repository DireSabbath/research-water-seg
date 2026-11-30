# pyright: reportMissingImports=false
# 理由：pi-lens 的 LSP 工作目录是家目录，看不到本项目 .venv；依赖已在 smoke_test.py 里运行时验证。
"""模型工厂：UNet（自实现）/ DeepLabV3+（torchvision）/ SegFormer（可选 smp）。"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import cast


class DoubleConv(nn.Module):
    """用 GroupNorm 而非 BatchNorm：小 batch 下 BN 的运行统计在推理时会失真。"""
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(min(8, cout), cout), nn.ReLU(True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(min(8, cout), cout), nn.ReLU(True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """轻量 UNet：base 通道起步，depth 层下采样。512² 输入、base=32 约 5.1 M 参数。"""

    def __init__(self, in_ch=3, base=32, depth=4):
        super().__init__()
        chs = [base * (2 ** min(i, 3)) for i in range(depth + 1)]
        self.enc = nn.ModuleList([DoubleConv(in_ch, chs[0])])
        for i in range(depth):
            self.enc.append(nn.Sequential(nn.MaxPool2d(2), DoubleConv(chs[i], chs[i + 1])))
        self.dec = nn.ModuleList(
            [nn.ConvTranspose2d(chs[i + 1], chs[i], 2, 2) for i in range(depth)]
        )
        self.fuse = nn.ModuleList([DoubleConv(chs[i] * 2, chs[i]) for i in range(depth)])
        self.head = nn.Conv2d(chs[0], 1, 1)

    def forward(self, x):
        feats = []
        for i, block in enumerate(self.enc):
            x = block(x)
            if i < len(self.enc) - 1:
                feats.append(x)
        for i in range(len(self.dec) - 1, -1, -1):
            x = self.dec[i](x)
            skip = feats[i]
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = self.fuse[i](torch.cat([x, skip], 1))
        return self.head(x)


class SegOut(nn.Module):
    """把 torchvision 的 dict 输出收敛成单张 logits（训练/推理共用一种接口）。"""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        out = self.inner(x)
        return out["out"] if isinstance(out, dict) else out


def build_model(name, in_ch=3, pretrained=True, variant="mit_b0"):
    """name: unet | unet_s | deeplabv3 | segformer。variant 只对 segformer 生效（mit_b0/b2/b5）。"""
    name = name.lower()
    if name == "unet":
        return UNet(in_ch, base=32)
    if name == "unet_s":
        return UNet(in_ch, base=16)
    if name == "deeplabv3":
        from torchvision.models.segmentation import deeplabv3_resnet50

        # 预训练权重的分类头是 21 类：先按 21 类加载，再把头换成单通道，否则与权重不匹配会报错
        # 一律按 21 类结构构建（含 aux 头），再换单通道头：
        # 结构不能随 pretrained 变化，否则 eval 时 state_dict 的 aux 键会不匹配
        m = deeplabv3_resnet50(weights=("DEFAULT" if pretrained else None),
                               weights_backbone=None, num_classes=21, aux_loss=True)
        cast(nn.Sequential, m.classifier)[-1] = nn.Conv2d(256, 1, 1)
        if m.aux_classifier is not None:
            cast(nn.Sequential, m.aux_classifier)[-1] = nn.Conv2d(256, 1, 1)
        return SegOut(m)
    if name == "segformer":
        try:
            import segmentation_models_pytorch as smp
        except ImportError as e:  # 可选依赖
            raise SystemExit(
                "SegFormer 需要 segmentation-models-pytorch：\n"
                "  uv pip install segmentation-models-pytorch timm"
            ) from e
        return smp.create_model(
            "segformer", encoder_name=variant, encoder_weights="imagenet" if pretrained else None,
            in_channels=in_ch, classes=1,
        )
    raise SystemExit(f"未知模型: {name}")


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum((2, 3)) + eps
    den = p.sum((2, 3)) + target.sum((2, 3)) + eps
    return (1 - num / den).mean()


def seg_loss(logits, target):
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)
