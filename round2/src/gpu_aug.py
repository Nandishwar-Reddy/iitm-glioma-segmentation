"""GPU batch 3D MRI augmentation and shared extra-channel builder."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import math

from typing import Sequence

import torch
import torch.nn.functional as F

ARTIFACT_KINDS: tuple[str, ...] = (
    "ghost",
    "blur",
    "bias",
    "rician",
    "spike",
    "misalign",
    "thick_slice",
)


def build_input_channels_torch(
    image: torch.Tensor,
    extra_channels: bool = False,
    avail_channels: bool = False,
    avail_mask: torch.Tensor | Sequence[float | bool] | None = None,
    brain_mask_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build model input channels from normalized 4-channel MRI [B, 4, D, H, W].

    Order:
      - ch0..3: [t1n, t1c, t2w, t2f]
      - if extra_channels: ch4 = (t1c - t1n) * brain, ch5 = brain mask
      - if avail_channels: 4 constant spatial planes (1=present, 0=dropped)

    If avail_mask is None and avail_channels is True, presence is auto-detected from
    non-zero voxels per modality across each sample volume.
    """
    if image.ndim != 5 or image.shape[1] != 4:
        raise ValueError(f"Expected 5D tensor [B, 4, D, H, W], got {tuple(image.shape)}")
    if not extra_channels and not avail_channels:
        return image

    parts: list[torch.Tensor] = [image]
    bsz, _, d, h, w = image.shape

    if extra_channels:
        if brain_mask_override is not None:
            brain = brain_mask_override.to(device=image.device, dtype=torch.bool)
            if brain.ndim == 4:
                brain = brain.unsqueeze(1)
        else:
            brain = (image != 0.0).any(dim=1, keepdim=True)
        brain_f = brain.to(dtype=image.dtype)
        t1c_minus_t1n = (image[:, 1:2] - image[:, 0:1]) * brain_f
        parts.extend([t1c_minus_t1n, brain_f])

    if avail_channels:
        if avail_mask is None:
            mask_t = (image != 0.0).flatten(2).any(dim=2).to(dtype=image.dtype)
        else:
            mask_t = torch.as_tensor(avail_mask, device=image.device, dtype=image.dtype)
            if mask_t.ndim == 1:
                if mask_t.shape[0] != 4:
                    raise ValueError(f"Expected length-4 avail vector, got {tuple(mask_t.shape)}")
                mask_t = mask_t.unsqueeze(0).expand(bsz, 4)
            elif mask_t.ndim == 2:
                if mask_t.shape != (bsz, 4):
                    raise ValueError(f"Expected avail_mask {(bsz, 4)}, got {tuple(mask_t.shape)}")
            else:
                raise ValueError(f"Expected 1D or 2D avail_mask, got {tuple(mask_t.shape)}")
        avail_planes = mask_t.view(bsz, 4, 1, 1, 1).expand(bsz, 4, d, h, w)
        parts.append(avail_planes)

    return torch.cat(parts, dim=1)


def add_extra_channels_torch(image: torch.Tensor) -> torch.Tensor:
    """Append ch4 (t1c - t1n, zeroed outside brain) and ch5 (brain mask) to [B, 4, D, H, W]."""
    return build_input_channels_torch(image, extra_channels=True, avail_channels=False)


def _build_affine_theta(
    angles_deg: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    """Build [K, 3, 4] inverse-mapping affine matrices from Euler degrees [K,3] and isotropic scale [K]."""
    rad = angles_deg * (math.pi / 180.0)
    cx, cy, cz = torch.cos(rad[:, 0]), torch.cos(rad[:, 1]), torch.cos(rad[:, 2])
    sx, sy, sz = torch.sin(rad[:, 0]), torch.sin(rad[:, 1]), torch.sin(rad[:, 2])

    zeros = torch.zeros_like(cx)
    ones = torch.ones_like(cx)

    rx = torch.stack(
        [
            torch.stack([ones, zeros, zeros], dim=-1),
            torch.stack([zeros, cx, -sx], dim=-1),
            torch.stack([zeros, sx, cx], dim=-1),
        ],
        dim=-2,
    )
    ry = torch.stack(
        [
            torch.stack([cy, zeros, sy], dim=-1),
            torch.stack([zeros, ones, zeros], dim=-1),
            torch.stack([-sy, zeros, cy], dim=-1),
        ],
        dim=-2,
    )
    rz = torch.stack(
        [
            torch.stack([cz, -sz, zeros], dim=-1),
            torch.stack([sz, cz, zeros], dim=-1),
            torch.stack([zeros, zeros, ones], dim=-1),
        ],
        dim=-2,
    )

    rot = torch.bmm(rz, torch.bmm(ry, rx))
    mat = rot / scales.view(-1, 1, 1)
    trans = torch.zeros((angles_deg.shape[0], 3, 1), device=angles_deg.device, dtype=angles_deg.dtype)
    return torch.cat([mat, trans], dim=-1)


def _separable_gaussian_blur_3d(x_1: torch.Tensor, sigma: float) -> torch.Tensor:
    """Apply separable 3D Gaussian blur (kernel size 5) to [1, C, D, H, W]."""
    ch = x_1.shape[1]
    coords = torch.arange(-2, 3, device=x_1.device, dtype=x_1.dtype)
    k1d = torch.exp(-0.5 * (coords / max(sigma, 1e-4)) ** 2)
    k1d = k1d / k1d.sum()

    kx = k1d.view(1, 1, 5, 1, 1).expand(ch, 1, 5, 1, 1)
    ky = k1d.view(1, 1, 1, 5, 1).expand(ch, 1, 1, 5, 1)
    kz = k1d.view(1, 1, 1, 1, 5).expand(ch, 1, 1, 1, 5)

    out = F.conv3d(x_1, kx, padding=(2, 0, 0), groups=ch)
    out = F.conv3d(out, ky, padding=(0, 2, 0), groups=ch)
    out = F.conv3d(out, kz, padding=(0, 0, 2), groups=ch)
    return out


@torch.no_grad()
def gpu_augment(
    image: torch.Tensor,
    regions: torch.Tensor,
    generator: torch.Generator,
    p_affine: float = 0.4,
    p_gamma: float = 0.3,
    p_blur: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply deterministic GPU batch augmentations keeping all-channel zero background exact.

    Args:
        image: float32 tensor [B, C, D, H, W] on CUDA (or CPU).
        regions: float32 binary region tensor [B, 3, D, H, W] on same device.
        generator: torch.Generator on the same device driving all randomness.
        p_affine: per-sample probability of random 3D rotation (-15..15 deg) + scale (0.85..1.15).
        p_gamma: per-sample probability of per-channel intensity gamma (0.7..1.5) inside brain.
        p_blur: per-sample probability of 3D Gaussian blur (sigma 0.3..1.0, kernel 5).
    """
    assert image.ndim == 5 and image.shape[1] >= 1, f"Expected [B,C,D,H,W], got {tuple(image.shape)}"
    assert regions.ndim == 5 and regions.shape[1] == 3, f"Expected [B,3,D,H,W], got {tuple(regions.shape)}"
    assert image.shape[0] == regions.shape[0] and image.shape[2:] == regions.shape[2:]
    assert image.device == regions.device
    if generator.device.type != image.device.type:
        raise ValueError(
            f"Generator device '{generator.device}' must match tensor device '{image.device}'"
        )

    dev = image.device
    bsz, ch, d, h, w = image.shape
    out_img = image.to(dtype=torch.float32).clone()
    out_reg = regions.to(dtype=torch.float32).clone()

    # 1. Per-sample 3D affine (rotation +-15 deg per axis, isotropic scale 0.85..1.15)
    apply_aff = torch.rand((bsz,), generator=generator, device=dev) < p_affine
    angles = torch.empty((bsz, 3), device=dev, dtype=torch.float32).uniform_(-15.0, 15.0, generator=generator)
    scales = torch.empty((bsz,), device=dev, dtype=torch.float32).uniform_(0.85, 1.15, generator=generator)

    aff_idx = torch.nonzero(apply_aff, as_tuple=False).squeeze(1)
    if aff_idx.numel() > 0:
        theta = _build_affine_theta(angles[aff_idx], scales[aff_idx])
        grid = F.affine_grid(theta, (aff_idx.numel(), ch, d, h, w), align_corners=False)
        img_aff = F.grid_sample(out_img[aff_idx], grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        reg_aff = (
            F.grid_sample(out_reg[aff_idx], grid, mode="bilinear", padding_mode="zeros", align_corners=False) > 0.5
        ).to(torch.float32)
        reg_aff[:, 1] = torch.minimum(reg_aff[:, 1], reg_aff[:, 0])
        reg_aff[:, 2] = torch.minimum(reg_aff[:, 2], reg_aff[:, 1])
        out_img[aff_idx] = img_aff
        out_reg[aff_idx] = reg_aff

    # 2. Per-sample per-channel gamma inside brain mask (image != 0 in any channel)
    apply_gamma = torch.rand((bsz,), generator=generator, device=dev) < p_gamma
    gammas = torch.empty((bsz, ch, 1), device=dev, dtype=torch.float32).uniform_(0.7, 1.5, generator=generator)
    for b in range(bsz):
        if not bool(apply_gamma[b].item()):
            continue
        brain_b = (out_img[b] != 0.0).any(dim=0)
        if not bool(torch.any(brain_b).item()):
            continue
        fg = out_img[b][:, brain_b]  # [C, N_fg]
        cmin = fg.min(dim=1, keepdim=True).values
        cmax = fg.max(dim=1, keepdim=True).values
        crange = (cmax - cmin).clamp_min_(1e-6)
        normed = ((fg - cmin) / crange).clamp_(0.0, 1.0)
        out_img[b][:, brain_b] = normed.pow(gammas[b]) * crange + cmin

    # 3. Per-sample 3D separable Gaussian blur (sigma 0.3..1.0, kernel 5), regions untouched
    apply_blur = torch.rand((bsz,), generator=generator, device=dev) < p_blur
    sigmas = torch.empty((bsz,), device=dev, dtype=torch.float32).uniform_(0.3, 1.0, generator=generator)
    for b in range(bsz):
        if not bool(apply_blur[b].item()):
            continue
        brain_b = (out_img[b] != 0.0).any(dim=0)
        if not bool(torch.any(brain_b).item()):
            continue
        blurred = _separable_gaussian_blur_3d(out_img[b : b + 1], float(sigmas[b].item()))[0]
        out_img[b] = torch.where(brain_b.unsqueeze(0), blurred, torch.zeros_like(blurred))

    return out_img, out_reg


def _separable_gaussian_blur_3d_radius(x_1: torch.Tensor, sigma: float, radius: int = 4) -> torch.Tensor:
    """Apply separable 3D Gaussian blur with given kernel radius to [1, C, D, H, W]."""
    ch = x_1.shape[1]
    coords = torch.arange(-radius, radius + 1, device=x_1.device, dtype=x_1.dtype)
    k1d = torch.exp(-0.5 * (coords / max(sigma, 1e-4)) ** 2)
    k1d = k1d / k1d.sum()
    klen = 2 * radius + 1

    kx = k1d.view(1, 1, klen, 1, 1).expand(ch, 1, klen, 1, 1)
    ky = k1d.view(1, 1, 1, klen, 1).expand(ch, 1, 1, klen, 1)
    kz = k1d.view(1, 1, 1, 1, klen).expand(ch, 1, 1, 1, klen)

    out = F.conv3d(x_1, kx, padding=(radius, 0, 0), groups=ch)
    out = F.conv3d(out, ky, padding=(0, radius, 0), groups=ch)
    out = F.conv3d(out, kz, padding=(0, 0, radius), groups=ch)
    return out


@torch.no_grad()
def gpu_modality_dropout(
    image: torch.Tensor,
    generator: torch.Generator,
    p_drop: float = 0.0,
    p_force_drop_t1c: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly drop 1..3 of the 4 modalities (weighted 2x for T1c and T2-FLAIR) to exact 0.

    Returns (out_img [B, 4, D, H, W], avail_mask [B, 4] float32 with 1=present, 0=dropped).
    Never drops all 4 modalities. If p_force_drop_t1c > 0, independently drops T1c (ch1)
    on top of normal dropout as long as >= 1 other modality remains present.
    """
    if image.ndim != 5 or image.shape[1] != 4:
        raise ValueError(f"Expected 5D tensor [B, 4, D, H, W], got {tuple(image.shape)}")
    dev = image.device
    bsz = image.shape[0]
    avail_mask = torch.ones((bsz, 4), device=dev, dtype=torch.float32)
    if p_drop <= 0.0 and p_force_drop_t1c <= 0.0:
        return image, avail_mask
    if generator.device.type != dev.type:
        raise ValueError(f"Generator device '{generator.device}' must match tensor device '{dev}'")

    out_img = image.clone()
    if p_drop > 0.0:
        do_drop = torch.rand((bsz,), generator=generator, device=dev) < float(p_drop)
        # k in {1: 0.55, 2: 0.30, 3: 0.15}; channel drop weights: [t1n=1, t1c=2, t2w=1, t2f=2]
        u_k = torch.rand((bsz,), generator=generator, device=dev)
        k_vals = torch.where(u_k < 0.55, 1, torch.where(u_k < 0.85, 2, 3))
        ch_weights = torch.tensor([1.0, 2.0, 1.0, 2.0], device=dev, dtype=torch.float32)
        u_ch = torch.rand((bsz, 4), generator=generator, device=dev, dtype=torch.float32).clamp_min_(1e-7)
        order = torch.argsort(-torch.log(u_ch) / ch_weights.view(1, 4), dim=1)

        if bool(torch.any(do_drop).item()):
            for b in range(bsz):
                if not bool(do_drop[b].item()):
                    continue
                k = int(k_vals[b].item())
                dropped_idx = order[b, :k]
                out_img[b, dropped_idx] = 0.0
                avail_mask[b, dropped_idx] = 0.0

    if p_force_drop_t1c > 0.0:
        force_t1c = torch.rand((bsz,), generator=generator, device=dev) < float(p_force_drop_t1c)
        for b in range(bsz):
            if not bool(force_t1c[b].item()):
                continue
            other_present = (avail_mask[b, 0] + avail_mask[b, 2] + avail_mask[b, 3]) > 0.0
            if not bool(other_present.item()):
                continue
            out_img[b, 1] = 0.0
            avail_mask[b, 1] = 0.0

    return out_img, avail_mask


def _separable_dilate_3d_bool(mask_3d: torch.Tensor, radius: int) -> torch.Tensor:
    """Fast exact Chebyshev (box) binary dilation of [D, H, W] bool using 3 orthogonal 1D max-pools."""
    if radius <= 0:
        return mask_3d
    k = 2 * int(radius) + 1
    m5 = mask_3d.to(dtype=torch.float32)[None, None]
    m5 = F.max_pool3d(m5, kernel_size=(k, 1, 1), stride=1, padding=(radius, 0, 0))
    m5 = F.max_pool3d(m5, kernel_size=(1, k, 1), stride=1, padding=(0, radius, 0))
    m5 = F.max_pool3d(m5, kernel_size=(1, 1, k), stride=1, padding=(0, 0, radius))
    return m5[0, 0] > 0.5


def _apply_channel_artifact(
    vol: torch.Tensor,
    kind: str,
    generator: torch.Generator,
    strength: float = 1.0,
) -> torch.Tensor:
    """Apply one single-channel artefact to [D, H, W] float32 keeping zero background exact."""
    dev = vol.device
    d, h, w = vol.shape
    nz = vol != 0.0
    if not bool(torch.any(nz).item()):
        return vol
    s = max(float(strength), 0.1)

    if kind == "ghost":
        pe_ax = int(torch.randint(0, 2, (1,), generator=generator, device=dev).item())
        lo_g = min(0.1 * s, 0.45)
        hi_g = min(0.2 + 0.2 * s, 0.85)  # s=1.0 -> 0.4, s=2.0 -> 0.6
        g_strength = float(torch.empty((), device=dev).uniform_(lo_g, hi_g, generator=generator).item())
        k2 = torch.fft.fft2(vol, dim=(0, 1))
        n_lines = d if pe_ax == 0 else h
        sel = torch.rand((n_lines,), generator=generator, device=dev) < g_strength
        sel[0] = False  # preserve DC line
        if bool(torch.any(sel).item()):
            phases = torch.empty((n_lines,), device=dev, dtype=torch.float32).uniform_(
                -math.pi, math.pi, generator=generator
            )
            factor = torch.where(sel, torch.polar(torch.ones_like(phases), phases), torch.ones_like(phases, dtype=torch.complex64))
            if pe_ax == 0:
                k2 = k2 * factor.view(d, 1, 1)
            else:
                k2 = k2 * factor.view(1, h, 1)
        res = torch.fft.ifft2(k2, dim=(0, 1)).real
        return torch.where(nz, res, torch.zeros_like(res))

    if kind == "blur":
        hi_sig = 1.0 + 1.0 * s  # s=1.0 -> 2.0, s=2.0 -> 3.0
        sigma = float(torch.empty((), device=dev).uniform_(0.5, hi_sig, generator=generator).item())
        rad = 4 if hi_sig <= 2.1 else 5
        res = _separable_gaussian_blur_3d_radius(vol.view(1, 1, d, h, w), sigma=sigma, radius=rad)[0, 0]
        return torch.where(nz, res, torch.zeros_like(res))

    if kind == "bias":
        hi_amp = min(0.10 + 0.20 * s, 0.75)  # s=1.0 -> 0.30, s=2.0 -> 0.50
        amp = float(torch.empty((), device=dev).uniform_(0.10, hi_amp, generator=generator).item())
        coeffs = torch.empty((9,), device=dev, dtype=torch.float32).uniform_(-1.0, 1.0, generator=generator)
        gx = torch.linspace(-1.0, 1.0, d, device=dev, dtype=torch.float32).view(d, 1, 1)
        gy = torch.linspace(-1.0, 1.0, h, device=dev, dtype=torch.float32).view(1, h, 1)
        gz = torch.linspace(-1.0, 1.0, w, device=dev, dtype=torch.float32).view(1, 1, w)
        field = (
            coeffs[0] * gx + coeffs[1] * gy + coeffs[2] * gz
            + coeffs[3] * (gx * gx - 0.33) + coeffs[4] * (gy * gy - 0.33) + coeffs[5] * (gz * gz - 0.33)
            + coeffs[6] * (gx * gy) + coeffs[7] * (gx * gz) + coeffs[8] * (gy * gz)
        )
        fmax = field.abs().max().clamp_min(1e-6)
        mult = 1.0 + amp * (field / fmax)
        return torch.where(nz, vol * mult, torch.zeros_like(vol))

    if kind == "rician":
        hi_n = min(0.05 + 0.20 * s, 0.65)  # s=1.0 -> 0.25, s=2.0 -> 0.45
        noise_std = float(torch.empty((), device=dev).uniform_(0.05, hi_n, generator=generator).item())
        vmin = vol[nz].min()
        pos = vol - vmin
        n1 = torch.randn((d, h, w), generator=generator, device=dev, dtype=torch.float32) * noise_std
        n2 = torch.randn((d, h, w), generator=generator, device=dev, dtype=torch.float32) * noise_std
        res = torch.sqrt((pos + n1) ** 2 + n2 ** 2) + vmin
        return torch.where(nz, res, torch.zeros_like(res))

    if kind == "spike":
        k3 = torch.fft.fftn(vol, dim=(0, 1, 2))
        v_std = float(vol[nz].std().clamp_min(1e-3).item())
        hi_sp = 0.35 + 0.75 * s  # s=1.0 -> 1.10, s=2.0 -> 1.85
        spatial_amp = float(torch.empty((), device=dev).uniform_(0.35, hi_sp, generator=generator).item()) * v_std
        kd = int(torch.randint(2, max(3, d // 4), (1,), generator=generator, device=dev).item())
        kh = int(torch.randint(2, max(3, h // 4), (1,), generator=generator, device=dev).item())
        kw = int(torch.randint(2, max(3, w // 4), (1,), generator=generator, device=dev).item())
        if bool(torch.rand((), generator=generator, device=dev).item() < 0.5):
            kd = d - kd
        if bool(torch.rand((), generator=generator, device=dev).item() < 0.5):
            kh = h - kh
        spike_val = 0.5 * spatial_amp * float(d * h * w)
        k3[kd % d, kh % h, kw % w] += spike_val
        k3[(-kd) % d, (-kh) % h, (-kw) % w] += spike_val
        res = torch.fft.ifftn(k3, dim=(0, 1, 2)).real
        return torch.where(nz, res, torch.zeros_like(res))

    if kind == "misalign":
        max_deg = 2.0 + 3.0 * s  # s=1.0 -> 5.0, s=2.0 -> 8.0
        max_shift = 2.0 + 2.0 * s  # s=1.0 -> 4.0, s=2.0 -> 6.0
        angles = torch.empty((1, 3), device=dev, dtype=torch.float32).uniform_(-max_deg, max_deg, generator=generator)
        scales = torch.ones((1,), device=dev, dtype=torch.float32)
        theta = _build_affine_theta(angles, scales)
        shift_vox = torch.empty((3,), device=dev, dtype=torch.float32).uniform_(-max_shift, max_shift, generator=generator)
        theta[0, 0, 3] = 2.0 * shift_vox[2] / max(w - 1, 1)
        theta[0, 1, 3] = 2.0 * shift_vox[1] / max(h - 1, 1)
        theta[0, 2, 3] = 2.0 * shift_vox[0] / max(d - 1, 1)
        grid = F.affine_grid(theta, (1, 1, d, h, w), align_corners=False)
        res = F.grid_sample(vol.view(1, 1, d, h, w), grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
        return torch.where(nz, res, torch.zeros_like(res))

    if kind == "thick_slice":
        ax = int(torch.randint(0, 3, (1,), generator=generator, device=dev).item())
        hi_ts = min(2.0 + 2.0 * s, 8.0)  # s=1.0 -> 4.0, s=2.0 -> 6.0
        factor = float(torch.empty((), device=dev).uniform_(2.0, hi_ts, generator=generator).item())
        tgt_shape = [d, h, w]
        tgt_shape[ax] = max(4, int(round(tgt_shape[ax] / factor)))
        v5 = vol.view(1, 1, d, h, w)
        down = F.interpolate(v5, size=tuple(tgt_shape), mode="trilinear", align_corners=False)
        up = F.interpolate(down, size=(d, h, w), mode="trilinear", align_corners=False)[0, 0]
        return torch.where(nz, up, torch.zeros_like(up))

    raise ValueError(f"Unknown artefact kind '{kind}'; expected one of {ARTIFACT_KINDS}")


@torch.no_grad()
def gpu_artifact_augment(
    image: torch.Tensor,
    generator: torch.Generator,
    p_artifact: float = 0.0,
    strength: float = 1.0,
    force_kind: str | None = None,
) -> torch.Tensor:
    """Apply per-sample, per-channel realistic MRI artefacts on normalized [B, 4, D, H, W].

    Zero background per channel stays exact 0. Labels are never altered.
    """
    if image.ndim != 5 or image.shape[1] != 4:
        raise ValueError(f"Expected 5D tensor [B, 4, D, H, W], got {tuple(image.shape)}")
    if p_artifact <= 0.0 and force_kind is None:
        return image
    dev = image.device
    if generator.device.type != dev.type:
        raise ValueError(f"Generator device '{generator.device}' must match tensor device '{dev}'")

    bsz = image.shape[0]
    out = image.to(dtype=torch.float32).clone()
    prob = 1.0 if force_kind is not None else float(p_artifact)
    trigger = torch.rand((bsz, 4), generator=generator, device=dev) < prob
    kind_idx = torch.randint(0, len(ARTIFACT_KINDS), (bsz, 4), generator=generator, device=dev)

    for b in range(bsz):
        for c in range(4):
            if not bool(trigger[b, c].item()):
                continue
            kind = force_kind if force_kind is not None else ARTIFACT_KINDS[int(kind_idx[b, c].item())]
            out[b, c] = _apply_channel_artifact(out[b, c], kind=kind, generator=generator, strength=strength)

    return out


@torch.no_grad()
def gpu_residue_augment(
    image: torch.Tensor,
    generator: torch.Generator,
    p_residue: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add bright smoothed extracranial shell around the brain mask (labels untouched).

    Returns (out_img [B, 4, D, H, W], true_brain_mask [B, 1, D, H, W] bool before residue).
    """
    if image.ndim != 5 or image.shape[1] != 4:
        raise ValueError(f"Expected 5D tensor [B, 4, D, H, W], got {tuple(image.shape)}")
    true_brain = (image != 0.0).any(dim=1, keepdim=True)
    if p_residue <= 0.0:
        return image, true_brain
    dev = image.device
    if generator.device.type != dev.type:
        raise ValueError(f"Generator device '{generator.device}' must match tensor device '{dev}'")

    bsz, _, d, h, w = image.shape
    out = image.to(dtype=torch.float32).clone()
    trig = torch.rand((bsz,), generator=generator, device=dev) < float(p_residue)
    if not bool(torch.any(trig).item()):
        return out, true_brain

    for b in range(bsz):
        if not bool(trig[b].item()):
            continue
        bm = true_brain[b, 0]
        if not bool(torch.any(bm).item()):
            continue
        rad = int(torch.randint(2, 9, (1,), generator=generator, device=dev).item())
        dil = _separable_dilate_3d_bool(bm, rad)
        shell = dil & (~bm)
        n_sh = int(shell.sum().item())
        if n_sh == 0:
            continue

        ch_trig = torch.rand((4,), generator=generator, device=dev) < 0.80
        sigma = float(torch.empty((), device=dev).uniform_(0.8, 1.4, generator=generator).item())
        for c in range(4):
            if not bool(ch_trig[c].item()):
                continue
            bm_c = out[b, c] != 0.0
            if not bool(torch.any(bm_c).item()):
                continue  # keep dropped/missing modality exact 0
            fg = out[b, c, bm_c]
            fg_bright = fg[fg > 0.0]
            if fg_bright.numel() < 16:
                fg_bright = fg.abs().clamp_min(0.25)
            ridx = torch.randint(0, int(fg_bright.numel()), (n_sh,), generator=generator, device=dev)
            mult = float(torch.empty((), device=dev).uniform_(1.2, 2.5, generator=generator).item())
            field = torch.zeros((1, 1, d, h, w), device=dev, dtype=torch.float32)
            field[0, 0, shell] = fg_bright[ridx] * mult
            sm = _separable_gaussian_blur_3d_radius(field, sigma=sigma, radius=2)[0, 0]
            out[b, c, shell] = sm[shell]

    return out, true_brain


@torch.no_grad()
def gpu_decoy_augment(
    image: torch.Tensor,
    regions: torch.Tensor,
    generator: torch.Generator,
    p_decoy: float = 0.0,
) -> torch.Tensor:
    """Insert plausible ring-enhancing or hyperintense brain decoy NOT overlapping tumour WT (labels untouched)."""
    if image.ndim != 5 or image.shape[1] != 4:
        raise ValueError(f"Expected 5D tensor [B, 4, D, H, W], got {tuple(image.shape)}")
    if p_decoy <= 0.0:
        return image
    dev = image.device
    if generator.device.type != dev.type:
        raise ValueError(f"Generator device '{generator.device}' must match tensor device '{dev}'")

    bsz, _, d, h, w = image.shape
    out = image.to(dtype=torch.float32).clone()
    trig = torch.rand((bsz,), generator=generator, device=dev) < float(p_decoy)
    if not bool(torch.any(trig).item()):
        return out

    for b in range(bsz):
        if not bool(trig[b].item()):
            continue
        bm = (out[b] != 0.0).any(dim=0)
        if not bool(torch.any(bm).item()):
            continue
        wt = regions[b, 0] > 0.5
        rad = float(torch.empty((), device=dev).uniform_(4.0, 14.0, generator=generator).item())
        r_dil = int(math.ceil(rad)) + 2
        wt_dil = _separable_dilate_3d_bool(wt, r_dil) if bool(torch.any(wt).item()) else wt
        valid = bm & (~wt_dil)
        if not bool(torch.any(valid).item()):
            valid = bm & (~wt)
        coords = torch.nonzero(valid, as_tuple=False)
        if coords.shape[0] == 0:
            continue

        pick = int(torch.randint(0, int(coords.shape[0]), (1,), generator=generator, device=dev).item())
        cx, cy, cz = (int(coords[pick, 0].item()), int(coords[pick, 1].item()), int(coords[pick, 2].item()))

        r_box = int(math.ceil(rad)) + 3
        x0, x1 = max(0, cx - r_box), min(d, cx + r_box + 1)
        y0, y1 = max(0, cy - r_box), min(h, cy + r_box + 1)
        z0, z1 = max(0, cz - r_box), min(w, cz + r_box + 1)

        gx = torch.arange(x0, x1, device=dev, dtype=torch.float32).view(-1, 1, 1) - float(cx)
        gy = torch.arange(y0, y1, device=dev, dtype=torch.float32).view(1, -1, 1) - float(cy)
        gz = torch.arange(z0, z1, device=dev, dtype=torch.float32).view(1, 1, -1) - float(cz)
        dist = torch.sqrt(gx * gx + gy * gy + gz * gz)

        allow = (bm[x0:x1, y0:y1, z0:z1]) & (~wt[x0:x1, y0:y1, z0:z1])
        if not bool(torch.any(allow).item()):
            continue

        # 0: T1c ring, 1: FLAIR hyperintense blob, 2: both
        u_m = float(torch.rand((), generator=generator, device=dev).item())
        do_t1c = u_m < 0.85
        do_t2f = u_m >= 0.70

        if do_t1c and bool(torch.any(out[b, 1] != 0.0).item()):
            fg1 = out[b, 1, out[b, 1] != 0.0]
            p95_1 = float(torch.quantile(fg1, 0.95).item())
            med_1 = float(torch.median(fg1).item())
            std_1 = max(float(fg1.std().item()), 0.25)
            amp = float(torch.empty((), device=dev).uniform_(1.4, 2.2, generator=generator).item()) * max(p95_1 - med_1, std_1)
            ring = torch.exp(-0.5 * ((dist - 0.78 * rad) / max(1.2, 0.16 * rad)) ** 2)
            core_w = torch.sigmoid((0.55 * rad - dist) / 0.8) * (dist <= rad).to(torch.float32)
            sub1 = out[b, 1, x0:x1, y0:y1, z0:z1]
            sub1_new = sub1 + amp * ring
            core_tgt = med_1 - 0.5 * std_1
            sub1_new = sub1_new * (1.0 - 0.75 * core_w) + core_tgt * (0.75 * core_w)
            out[b, 1, x0:x1, y0:y1, z0:z1] = torch.where(allow, sub1_new, sub1)

        if do_t2f and bool(torch.any(out[b, 3] != 0.0).item()):
            fg3 = out[b, 3, out[b, 3] != 0.0]
            p95_3 = float(torch.quantile(fg3, 0.95).item())
            std_3 = max(float(fg3.std().item()), 0.25)
            blob_peak = p95_3 + float(torch.empty((), device=dev).uniform_(0.8, 1.5, generator=generator).item()) * std_3
            blob = torch.exp(-0.5 * (dist / max(1.5, 0.45 * rad)) ** 2)
            sub3 = out[b, 3, x0:x1, y0:y1, z0:z1]
            sub3_new = torch.maximum(sub3, blob_peak * blob)
            out[b, 3, x0:x1, y0:y1, z0:z1] = torch.where(allow, sub3_new, sub3)

    return out
