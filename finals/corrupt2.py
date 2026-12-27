"""Extended MRI corruption simulator keeping realistic out-of-brain motion ghosts."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from typing import Any

import numpy as np
from scipy import ndimage

from src.corrupt import MODALITIES, _as_rng, _channel_indices, _prep_volume

_STRUCT_6 = ndimage.generate_binary_structure(3, 1)


def motion_ghost2(
    x: np.ndarray,
    idx: int | None = 1,
    strength: float = 0.3,
    variant: str = "kspace_ghost",
    axis: int | None = None,
    dilate_mm: int = 14,
    seed: int | np.random.Generator | None = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Simulate realistic MRI motion keeping out-of-brain phase-encode ghosts.

    Unlike corrupt.motion_ghost, this keeps out-of-brain ghost energy within a
    generous dilated brain mask (default +14 mm) and supports two variants:
      - 'kspace_ghost': full-volume k-space phase errors along phase-encode axis.
      - 'inplane_blur_ring': k-space high-frequency attenuation + periodic phase
        oscillations producing both in-plane blur and ringing/ghosting.
    """
    rng = _as_rng(seed)
    out, brain = _prep_volume(x)
    channels = _channel_indices(idx)
    s = float(np.clip(strength, 0.02, 0.95))
    ax = int(rng.choice([0, 1])) if axis is None else int(axis)
    if ax not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1, or 2, got {axis}")

    generous_mask = ndimage.binary_dilation(brain, structure=_STRUCT_6, iterations=max(4, int(dilate_mm)))

    for c in channels:
        vol = out[c]
        n_lines = vol.shape[ax]
        kspace = np.fft.fftn(vol)
        freqs = np.fft.fftfreq(n_lines)

        if variant == "kspace_ghost":
            # Random phase shifts on fraction s of non-DC k-space lines along phase-encode axis
            candidates = np.arange(3, n_lines - 2)
            n_corrupt = max(2, int(round(s * len(candidates))))
            chosen = rng.choice(candidates, size=min(n_corrupt, len(candidates)), replace=False)
            phases = rng.uniform(-np.pi, np.pi, size=chosen.shape[0])
            factors = np.exp(1j * phases).astype(np.complex64)

            slc: list[Any] = [slice(None), slice(None), slice(None)]
            slc[ax] = chosen
            rshape = [1, 1, 1]
            rshape[ax] = len(chosen)
            kspace[tuple(slc)] *= factors.reshape(rshape)
            n_corrupted = int(len(chosen))

        elif variant == "inplane_blur_ring":
            # Smooth high-k attenuation (in-plane blur) + periodic k-space phase modulation (ghosting/ringing)
            abs_f = np.abs(freqs)
            attenuation = np.exp(-((abs_f / max(0.18, 0.48 - 0.55 * s)) ** 2)).astype(np.float32)
            # Periodic step/sinusoidal phase error along phase-encode lines
            period = float(rng.uniform(4.0, 10.0))
            phase_mod = (s * 1.8 * np.pi) * np.sin(2.0 * np.pi * np.arange(n_lines) / period)
            # Zero DC phase error
            phase_mod[:2] = 0.0
            phase_mod[-2:] = 0.0
            line_factor = (attenuation * np.exp(1j * phase_mod)).astype(np.complex64)
            rshape = [1, 1, 1]
            rshape[ax] = n_lines
            kspace *= line_factor.reshape(rshape)
            n_corrupted = int(n_lines - 4)
        else:
            raise ValueError(f"Unknown motion_ghost2 variant: '{variant}'")

        recon = np.abs(np.fft.ifftn(kspace)).astype(np.float32)
        recon[~generous_mask] = 0.0
        out[c] = recon

    return out, {
        "corruption": "motion_ghost2",
        "variant": variant,
        "channels": [MODALITIES[c] for c in channels],
        "strength": s,
        "axis": ax,
        "dilate_mm": int(dilate_mm),
        "n_corrupted_lines": n_corrupted,
    }
