"""SegResNetB (3D GroupNorm/ReLU pre-activation ResUNet) and architecture factory."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.model import ResUNet3D  # noqa: E402
from src.model_c import ConvNeXtUNet3D  # noqa: E402
from src.model_gc import ResUNetGC  # noqa: E402

ARCH_CHOICES = ("resunet", "segresnet", "resunet_gc", "convnext_unet")


class _PreActResBlock(nn.Module):
    """Pre-activation 3D residual block: GN -> ReLU -> Conv3d(k3) -> GN -> ReLU -> Conv3d(k3) + skip."""

    def __init__(self, channels: int, num_groups: int = 8) -> None:
        super().__init__()
        groups = min(num_groups, channels)
        if channels % groups != 0:
            raise ValueError(f"channels={channels} must be divisible by num_groups={groups}")
        self.norm1 = nn.GroupNorm(num_groups=groups, num_channels=channels, affine=True)
        self.act1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(num_groups=groups, num_channels=channels, affine=True)
        self.act2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(self.act1(self.norm1(x)))
        out = self.conv2(self.act2(self.norm2(out)))
        return out + x


class _SegResDecoderStage(nn.Module):
    """1x1x1 channel reduction + trilinear upsample + additive skip + 1 pre-act residual block."""

    def __init__(self, in_ch: int, out_ch: int, num_groups: int = 8) -> None:
        super().__init__()
        self.proj = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)
        self.block = _PreActResBlock(out_ch, num_groups=num_groups)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(
            self.proj(x),
            scale_factor=2,
            mode="trilinear",
            align_corners=False,
        )
        return self.block(x_up + skip)


class SegResNetB(nn.Module):
    """4-level 3D pre-activation SegResNet with GroupNorm(8), ReLU, and deep supervision.

    All weights are randomly initialized (Kaiming normal for ReLU convs, zero biases);
    no pretrained weights are used.
    """

    def __init__(
        self,
        in_ch: int = 4,
        out_ch: int = 3,
        base: int = 16,
        deep_supervision: bool = True,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.base = base
        self.channels = tuple(base * m for m in (1, 2, 4, 8))  # (16, 32, 64, 128)
        self.deep_supervision = deep_supervision
        self.use_checkpoint = use_checkpoint

        c0, c1, c2, c3 = self.channels

        self.stem = nn.Conv3d(in_ch, c0, kernel_size=3, padding=1, bias=False)

        self.enc0 = nn.Sequential(*[_PreActResBlock(c0) for _ in range(1)])
        self.down0 = nn.Conv3d(c0, c1, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc1 = nn.Sequential(*[_PreActResBlock(c1) for _ in range(2)])
        self.down1 = nn.Conv3d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc2 = nn.Sequential(*[_PreActResBlock(c2) for _ in range(2)])
        self.down2 = nn.Conv3d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc3 = nn.Sequential(*[_PreActResBlock(c3) for _ in range(4)])

        self.dec2 = _SegResDecoderStage(c3, c2)
        self.dec1 = _SegResDecoderStage(c2, c1)
        self.dec0 = _SegResDecoderStage(c1, c0)

        self.head_full = nn.Conv3d(c0, out_ch, kernel_size=1, bias=True)
        self.head_half = nn.Conv3d(c1, out_ch, kernel_size=1, bias=True)
        self.head_quarter = nn.Conv3d(c2, out_ch, kernel_size=1, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        """Randomly initialize weights with Kaiming normal (fan_out, relu) and zero biases."""
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for head in (self.head_full, self.head_half, self.head_quarter):
            if head.bias is not None:
                nn.init.zeros_(head.bias)

    def _run_stage(self, module: nn.Module, *inputs: torch.Tensor) -> torch.Tensor:
        """Execute a stage optionally wrapped with gradient checkpointing during training."""
        if self.use_checkpoint and self.training:
            return checkpoint(module, *inputs, use_reentrant=False)
        return module(*inputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        if x.ndim != 5:
            raise ValueError(f"Expected 5D input [B, C, D, H, W], got shape {tuple(x.shape)}")
        if x.shape[1] != self.in_ch:
            raise ValueError(f"Expected {self.in_ch} input channels, got {x.shape[1]}")
        d, h, w = x.shape[2], x.shape[3], x.shape[4]
        if (d % 8 != 0) or (h % 8 != 0) or (w % 8 != 0):
            raise ValueError(f"Spatial dims must be divisible by 8, got {(d, h, w)}")

        x0 = self.stem(x)
        e0 = self._run_stage(self.enc0, x0)
        e1 = self._run_stage(self.enc1, self.down0(e0))
        e2 = self._run_stage(self.enc2, self.down1(e1))
        e3 = self._run_stage(self.enc3, self.down2(e2))

        d2 = self._run_stage(self.dec2, e3, e2)
        d1 = self._run_stage(self.dec1, d2, e1)
        d0 = self._run_stage(self.dec0, d1, e0)

        out_full = self.head_full(d0)
        if self.deep_supervision and self.training:
            out_half = self.head_half(d1)
            out_quarter = self.head_quarter(d2)
            return [out_full, out_half, out_quarter]
        return out_full


def model_factory(
    arch: str = "resunet",
    in_ch: int = 4,
    out_ch: int = 3,
    base: int = 16,
    deep_supervision: bool = True,
    use_checkpoint: bool = False,
) -> nn.Module:
    """Instantiate segmentation architecture by name ('resunet', 'segresnet', or 'resunet_gc')."""
    if arch == "resunet":
        return ResUNet3D(
            in_ch=in_ch,
            out_ch=out_ch,
            base=base,
            deep_supervision=deep_supervision,
            use_checkpoint=use_checkpoint,
        )
    if arch == "segresnet":
        return SegResNetB(
            in_ch=in_ch,
            out_ch=out_ch,
            base=base,
            deep_supervision=deep_supervision,
            use_checkpoint=use_checkpoint,
        )
    if arch == "resunet_gc":
        return ResUNetGC(
            in_ch=in_ch,
            out_ch=out_ch,
            base=base,
            deep_supervision=deep_supervision,
            use_checkpoint=use_checkpoint,
        )
    if arch == "convnext_unet":
        return ConvNeXtUNet3D(
            in_ch=in_ch,
            out_ch=out_ch,
            base=base,
            deep_supervision=deep_supervision,
            use_checkpoint=use_checkpoint,
        )
    raise ValueError(f"Unsupported arch='{arch}'; expected one of {ARCH_CHOICES}")
