"""ConvNeXtUNet3D: 3D 5x5x5 depthwise ConvNeXt U-Net with trilinear upsampling and deep supervision."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _make_gn(channels: int) -> nn.GroupNorm:
    """Create GroupNorm(min(8, channels), affine=True) after verifying divisibility."""
    groups = min(8, channels)
    if channels % groups != 0:
        raise ValueError(f"channels={channels} must be divisible by num_groups={groups}")
    return nn.GroupNorm(num_groups=groups, num_channels=channels, affine=True)


class _ConvNeXtBlock3D(nn.Module):
    """3D ConvNeXt block: 5x5x5 depthwise conv -> GroupNorm -> 1x1 expand (3x) -> SiLU -> 1x1 project -> LayerScale."""

    def __init__(self, channels: int, expand_ratio: int = 3, layer_scale_init: float = 0.2) -> None:
        super().__init__()
        hidden = channels * expand_ratio
        self.dwconv = nn.Conv3d(
            channels,
            channels,
            kernel_size=5,
            padding=2,
            groups=channels,
            bias=False,
        )
        self.norm = _make_gn(channels)
        self.pw1 = nn.Conv3d(channels, hidden, kernel_size=1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.pw2 = nn.Conv3d(hidden, channels, kernel_size=1, bias=True)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.norm(self.dwconv(x))
        out = self.pw2(self.act(self.pw1(out)))
        return x + self.gamma * out


class _ConvNeXtDown(nn.Module):
    """Strided 2x2x2 patchify downsampling + GroupNorm + SiLU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=2, stride=2, bias=False)
        self.norm = _make_gn(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class _ConvNeXtUpStage(nn.Module):
    """Trilinear upsample + 1x1x1 projection + concat skip + 1x1x1 fusion + ConvNeXt block."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False),
            _make_gn(out_ch),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv3d(out_ch * 2, out_ch, kernel_size=1, bias=False),
            _make_gn(out_ch),
            nn.SiLU(inplace=True),
        )
        self.block = _ConvNeXtBlock3D(out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)
        up = self.proj(up)
        fused = self.fuse(torch.cat([up, skip], dim=1))
        return self.block(fused)


def _make_head(channels: int, out_ch: int) -> nn.Sequential:
    """Create GroupNorm + SiLU + 1x1x1 Conv3d head."""
    return nn.Sequential(
        _make_gn(channels),
        nn.SiLU(inplace=True),
        nn.Conv3d(channels, out_ch, kernel_size=1, bias=True),
    )


class ConvNeXtUNet3D(nn.Module):
    """5-level 3D depthwise-5x5x5 ConvNeXt U-Net with trilinear upsampling and deep supervision.

    Random initialization only (no pretrained weights): Kaiming normal convs,
    LayerScale=1e-2 residual scaling, and N(0, 0.01) head initialization.
    """

    def __init__(
        self,
        in_ch: int = 4,
        out_ch: int = 3,
        base: int = 32,
        deep_supervision: bool = True,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.base = int(base)
        self.channels = tuple(self.base * m for m in (1, 2, 4, 8, 12))
        self.deep_supervision = bool(deep_supervision)
        self.use_checkpoint = bool(use_checkpoint)

        c0, c1, c2, c3, c4 = self.channels

        self.stem = nn.Sequential(
            nn.Conv3d(self.in_ch, c0, kernel_size=3, padding=1, bias=False),
            _make_gn(c0),
            nn.SiLU(inplace=True),
        )
        self.enc0 = nn.Sequential(*[_ConvNeXtBlock3D(c0) for _ in range(2)])
        self.down1 = _ConvNeXtDown(c0, c1)
        self.enc1 = nn.Sequential(*[_ConvNeXtBlock3D(c1) for _ in range(2)])
        self.down2 = _ConvNeXtDown(c1, c2)
        self.enc2 = nn.Sequential(*[_ConvNeXtBlock3D(c2) for _ in range(3)])
        self.down3 = _ConvNeXtDown(c2, c3)
        self.enc3 = nn.Sequential(*[_ConvNeXtBlock3D(c3) for _ in range(3)])
        self.down4 = _ConvNeXtDown(c3, c4)
        self.enc4 = nn.Sequential(*[_ConvNeXtBlock3D(c4) for _ in range(2)])

        self.dec3 = _ConvNeXtUpStage(c4, c3)
        self.dec2 = _ConvNeXtUpStage(c3, c2)
        self.dec1 = _ConvNeXtUpStage(c2, c1)
        self.dec0 = _ConvNeXtUpStage(c1, c0)

        self.head_full = _make_head(c0, self.out_ch)
        self.head_half = _make_head(c1, self.out_ch)
        self.head_quarter = _make_head(c2, self.out_ch)

        self._init_weights()

    def _init_weights(self) -> None:
        """Random initialization with near-zero output heads (no pretrained weights)."""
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
            conv = head[-1]
            assert isinstance(conv, nn.Conv3d)
            nn.init.normal_(conv.weight, mean=0.0, std=0.01)
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)

    def _run_stage(self, module: nn.Module, *inputs: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training:
            return checkpoint(module, *inputs, use_reentrant=False)
        return module(*inputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        if x.ndim != 5:
            raise ValueError(f"Expected 5D input [B, C, D, H, W], got shape {tuple(x.shape)}")
        if x.shape[1] != self.in_ch:
            raise ValueError(f"Expected {self.in_ch} input channels, got {x.shape[1]}")
        d, h, w = x.shape[2], x.shape[3], x.shape[4]
        if (d % 16 != 0) or (h % 16 != 0) or (w % 16 != 0):
            raise ValueError(f"Spatial dims must be divisible by 16, got {(d, h, w)}")

        x0 = self._run_stage(self.stem, x)
        e0 = self._run_stage(self.enc0, x0)
        e1 = self._run_stage(self.enc1, self._run_stage(self.down1, e0))
        e2 = self._run_stage(self.enc2, self._run_stage(self.down2, e1))
        e3 = self._run_stage(self.enc3, self._run_stage(self.down3, e2))
        e4 = self._run_stage(self.enc4, self._run_stage(self.down4, e3))

        d3 = self._run_stage(self.dec3, e4, e3)
        d2 = self._run_stage(self.dec2, d3, e2)
        d1 = self._run_stage(self.dec1, d2, e1)
        d0 = self._run_stage(self.dec0, d1, e0)

        out_full = self.head_full(d0)
        if self.deep_supervision and self.training:
            out_half = self.head_half(d1)
            out_quarter = self.head_quarter(d2)
            return [out_full, out_half, out_quarter]
        return out_full
