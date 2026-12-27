"""3D Residual U-Net with deep supervision and random initialization (no pretrained weights)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def pad_to_multiple(x: torch.Tensor, multiple: int = 16) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """Zero-pad 5D tensor [B, C, D, H, W] on the right so D, H, W are divisible by multiple."""
    if x.ndim != 5:
        raise ValueError(f"Expected 5D tensor [B, C, D, H, W], got shape {tuple(x.shape)}")
    d, h, w = x.shape[2], x.shape[3], x.shape[4]
    pd = (multiple - d % multiple) % multiple
    ph = (multiple - h % multiple) % multiple
    pw = (multiple - w % multiple) % multiple
    if pd == 0 and ph == 0 and pw == 0:
        return x, (d, h, w)
    # F.pad order for last 3 dims: (w_left, w_right, h_left, h_right, d_left, d_right)
    padded = F.pad(x, (0, pw, 0, ph, 0, pd), mode="constant", value=0.0)
    return padded, (d, h, w)


def crop_back(x: torch.Tensor, orig_spatial: tuple[int, int, int]) -> torch.Tensor:
    """Crop padded 5D tensor [B, C, D', H', W'] back to orig_spatial (D, H, W)."""
    if x.ndim != 5:
        raise ValueError(f"Expected 5D tensor [B, C, D, H, W], got shape {tuple(x.shape)}")
    d, h, w = orig_spatial
    return x[:, :, :d, :h, :w]


class ResBlock(nn.Module):
    """Two-conv 3D residual block with InstanceNorm3d and LeakyReLU(0.01)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_ch, affine=True)
        self.act = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_ch, affine=True)

        if in_ch == out_ch and stride == 1:
            self.skip: nn.Module = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm3d(out_ch, affine=True),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + self.skip(x))


class _DecoderStage(nn.Module):
    """Transposed-conv upsampling + additive skip fusion + ResBlock."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2, bias=True)
        self.block = ResBlock(out_ch, out_ch, stride=1)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = self.up(x)
        return self.block(up + skip)


class ResUNet3D(nn.Module):
    """5-level 3D Residual U-Net with additive skip connections and deep supervision.

    All weights are randomly initialized (Kaiming normal for convolutions, zeros for biases);
    no pretrained weights are used.
    """

    def __init__(
        self,
        in_ch: int = 4,
        out_ch: int = 3,
        base: int = 16,
        channels: tuple[int, ...] | None = None,
        deep_supervision: bool = True,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        if channels is None:
            channels = tuple(base * m for m in (1, 2, 4, 8, 16))
        if len(channels) != 5:
            raise ValueError(f"Expected 5 channel levels, got {channels}")

        self.in_ch = in_ch
        self.out_ch = out_ch
        self.base = base
        self.channels = channels
        self.deep_supervision = deep_supervision
        self.use_checkpoint = use_checkpoint

        c0, c1, c2, c3, c4 = channels

        # Encoder: stem (stride 1) + 4 downsampling stages (stride 2 then stride 1)
        self.enc0 = ResBlock(in_ch, c0, stride=1)
        self.enc1 = nn.Sequential(ResBlock(c0, c1, stride=2), ResBlock(c1, c1, stride=1))
        self.enc2 = nn.Sequential(ResBlock(c1, c2, stride=2), ResBlock(c2, c2, stride=1))
        self.enc3 = nn.Sequential(ResBlock(c2, c3, stride=2), ResBlock(c3, c3, stride=1))
        self.enc4 = nn.Sequential(ResBlock(c3, c4, stride=2), ResBlock(c4, c4, stride=1))

        # Decoder: 4 upsampling stages with additive skip connections
        self.dec3 = _DecoderStage(c4, c3)
        self.dec2 = _DecoderStage(c3, c2)
        self.dec1 = _DecoderStage(c2, c1)
        self.dec0 = _DecoderStage(c1, c0)

        # Segmentation heads at full, 1/2, and 1/4 resolutions (raw logits)
        self.head_full = nn.Conv3d(c0, out_ch, kernel_size=1, bias=True)
        self.head_half = nn.Conv3d(c1, out_ch, kernel_size=1, bias=True)
        self.head_quarter = nn.Conv3d(c2, out_ch, kernel_size=1, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        """Randomly initialize weights with Kaiming normal (no pretrained weights)."""
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, a=0.01, mode="fan_out", nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.InstanceNorm3d):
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
