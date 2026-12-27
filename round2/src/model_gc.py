"""ResUNetGC: 3D Residual U-Net with GroupNorm, SE gates, concat skips, and zero-gamma init."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


def _make_gn(channels: int) -> nn.GroupNorm:
    """Create GroupNorm(min(8, channels), affine=True) after verifying divisibility."""
    groups = min(8, channels)
    if channels % groups != 0:
        raise ValueError(f"channels={channels} must be divisible by num_groups={groups}")
    return nn.GroupNorm(num_groups=groups, num_channels=channels, affine=True)


class _SEBlock3D(nn.Module):
    """Squeeze-and-Excitation channel gate via 3D global average pooling."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(channels // 8, 4)
        self.fc1 = nn.Linear(channels, hidden, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden, channels, bias=True)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3, 4))
        s = self.gate(self.fc2(self.act(self.fc1(s))))
        return x * s[:, :, None, None, None]


class _GCResBlock(nn.Module):
    """Post-norm 3D residual block with GroupNorm, LeakyReLU(0.01), SE gate, and zero-gamma norm2."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = _make_gn(out_ch)
        self.act1 = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = _make_gn(out_ch)
        self.se = _SEBlock3D(out_ch)

        if in_ch == out_ch and stride == 1:
            self.skip: nn.Module = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                _make_gn(out_ch),
            )
        self.act_out = nn.LeakyReLU(negative_slope=0.01, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.norm1(self.conv1(x)))
        out = self.se(self.norm2(self.conv2(out)))
        return self.act_out(out + self.skip(x))


class _GCDecoderStage(nn.Module):
    """ConvTranspose3d upsample + concat skip + 1x1x1 GN/LReLU reduction + _GCResBlock."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2, bias=True)
        self.reduce = nn.Sequential(
            nn.Conv3d(out_ch * 2, out_ch, kernel_size=1, bias=False),
            _make_gn(out_ch),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )
        self.block = _GCResBlock(out_ch, out_ch, stride=1)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = self.up(x)
        fused = self.reduce(torch.cat([up, skip], dim=1))
        return self.block(fused)


def _make_head(channels: int, out_ch: int) -> nn.Sequential:
    """Create GN + LeakyReLU(0.01) + 1x1x1 Conv3d output head."""
    return nn.Sequential(
        _make_gn(channels),
        nn.LeakyReLU(negative_slope=0.01, inplace=True),
        nn.Conv3d(channels, out_ch, kernel_size=1, bias=True),
    )


class ResUNetGC(nn.Module):
    """5-level 3D GroupNorm SE Residual U-Net with concat skips and deep supervision.

    Random initialization only (no pretrained weights): Kaiming normal convs,
    zero-gamma on final residual-branch GroupNorms, and N(0, 0.01) head weights.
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
        self.channels = tuple(self.base * m for m in (1, 2, 4, 8, 10))
        self.deep_supervision = bool(deep_supervision)
        self.use_checkpoint = bool(use_checkpoint)

        c0, c1, c2, c3, c4 = self.channels

        # Encoder: blocks [1, 2, 2, 2, 2] with strides [1, 2, 2, 2, 2]
        self.enc0 = _GCResBlock(self.in_ch, c0, stride=1)
        self.enc1 = nn.Sequential(_GCResBlock(c0, c1, stride=2), _GCResBlock(c1, c1, stride=1))
        self.enc2 = nn.Sequential(_GCResBlock(c1, c2, stride=2), _GCResBlock(c2, c2, stride=1))
        self.enc3 = nn.Sequential(_GCResBlock(c2, c3, stride=2), _GCResBlock(c3, c3, stride=1))
        self.enc4 = nn.Sequential(_GCResBlock(c3, c4, stride=2), _GCResBlock(c4, c4, stride=1))

        # Decoder: 4 upsampling stages with concat + 1x1x1 reduction + 1 ResBlock
        self.dec3 = _GCDecoderStage(c4, c3)
        self.dec2 = _GCDecoderStage(c3, c2)
        self.dec1 = _GCDecoderStage(c2, c1)
        self.dec0 = _GCDecoderStage(c1, c0)

        # Deep supervision heads at full, 1/2, and 1/4 resolutions
        self.head_full = _make_head(c0, self.out_ch)
        self.head_half = _make_head(c1, self.out_ch)
        self.head_quarter = _make_head(c2, self.out_ch)

        self._init_weights()

    def _init_weights(self) -> None:
        """Apply Kaiming normal conv init, zero-gamma residual branch norm2, and near-zero head init."""
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, a=0.01, mode="fan_out", nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Zero-gamma on the last GroupNorm of every residual branch so blocks start as identity
        for m in self.modules():
            if isinstance(m, _GCResBlock) and m.norm2.weight is not None:
                nn.init.zeros_(m.norm2.weight)

        for head in (self.head_full, self.head_half, self.head_quarter):
            conv = head[-1]
            assert isinstance(conv, nn.Conv3d)
            nn.init.normal_(conv.weight, mean=0.0, std=0.01)
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)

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
        if (d % 16 != 0) or (h % 16 != 0) or (w % 16 != 0):
            raise ValueError(f"Spatial dims must be divisible by 16, got {(d, h, w)}")

        e0 = self._run_stage(self.enc0, x)
        e1 = self._run_stage(self.enc1, e0)
        e2 = self._run_stage(self.enc2, e1)
        e3 = self._run_stage(self.enc3, e2)
        e4 = self._run_stage(self.enc4, e3)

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
