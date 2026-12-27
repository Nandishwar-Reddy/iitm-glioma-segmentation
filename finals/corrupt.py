"""Realistic MRI corruption simulator operating on raw-space [4, 240, 240, 155] volumes."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from typing import Any

import numpy as np
from scipy import ndimage

MODALITIES: tuple[str, ...] = ("t1n", "t1c", "t2w", "t2f")
_STRUCT_6 = ndimage.generate_binary_structure(3, 1)


def _as_rng(seed: int | np.random.Generator | None) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(42 if seed is None else int(seed))


def _prep_volume(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(x, dtype=np.float32).copy()
    if arr.ndim != 4 or arr.shape[0] != 4:
        raise ValueError(f"Expected shape (4, D, H, W), got {arr.shape}")
    brain = np.any(arr != 0.0, axis=0)
    return arr, brain


def _channel_indices(idx: int | None) -> list[int]:
    if idx is None:
        return [0, 1, 2, 3]
    i = int(idx)
    if i < 0 or i >= 4:
        raise ValueError(f"Channel index must be in 0..3 or None, got {idx}")
    return [i]


def drop_modality(
    x: np.ndarray,
    idx: int = 1,
    seed: int | np.random.Generator | None = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Zero out one MRI modality channel to simulate missing sequence."""
    _ = _as_rng(seed)
    out, _ = _prep_volume(x)
    c = _channel_indices(idx)[0]
    out[c] = 0.0
    return out, {"corruption": "drop_modality", "idx": c, "modality": MODALITIES[c]}


def flat_modality(
    x: np.ndarray,
    idx: int = 1,
    seed: int | np.random.Generator | None = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Replace one channel inside the brain mask with its constant brain mean."""
    _ = _as_rng(seed)
    out, brain = _prep_volume(x)
    c = _channel_indices(idx)[0]
    const_val = float(out[c, brain].mean()) if np.any(brain) else 0.0
    out[c, brain] = const_val
    out[c, ~brain] = 0.0
    return out, {
        "corruption": "flat_modality",
        "idx": c,
        "modality": MODALITIES[c],
        "constant_value": const_val,
    }


def gaussian_blur(
    x: np.ndarray,
    sigma: float = 1.5,
    idx: int | None = None,
    seed: int | np.random.Generator | None = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply 3D Gaussian blur (sigma in mm = voxels) and preserve zero background."""
    _ = _as_rng(seed)
    out, brain = _prep_volume(x)
    channels = _channel_indices(idx)
    sig = float(sigma)
    for c in channels:
        if sig > 0.0:
            blurred = ndimage.gaussian_filter(out[c], sigma=sig, mode="constant", cval=0.0)
            blurred[~brain] = 0.0
            out[c] = blurred
    return out, {
        "corruption": "gaussian_blur",
        "sigma_mm": sig,
        "channels": [MODALITIES[c] for c in channels],
    }


def motion_ghost(
    x: np.ndarray,
    idx: int = 1,
    strength: float = 0.3,
    axis: int | None = None,
    seed: int | np.random.Generator | None = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Simulate k-space motion via random phase shifts along one axis, then re-mask to brain."""
    rng = _as_rng(seed)
    out, brain = _prep_volume(x)
    c = _channel_indices(idx)[0]
    s = float(np.clip(strength, 0.01, 0.95))
    ax = int(rng.choice([0, 1])) if axis is None else int(axis)
    if ax not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1, or 2, got {axis}")

    vol = out[c]
    kspace = np.fft.fftn(vol)
    n_lines = vol.shape[ax]
    # Preserve DC and very low k lines [0..2, -2..-1] so global contrast isn't wiped out
    candidates = np.arange(3, n_lines - 2)
    n_corrupt = max(1, int(round(s * len(candidates))))
    chosen = rng.choice(candidates, size=min(n_corrupt, len(candidates)), replace=False)

    phases = rng.uniform(-np.pi, np.pi, size=chosen.shape[0])
    factors = np.exp(1j * phases).astype(np.complex64)

    slc: list[Any] = [slice(None), slice(None), slice(None)]
    slc[ax] = chosen
    reshape_shape = [1, 1, 1]
    reshape_shape[ax] = len(chosen)
    kspace[tuple(slc)] *= factors.reshape(reshape_shape)

    recon = np.abs(np.fft.ifftn(kspace)).astype(np.float32)
    recon[~brain] = 0.0
    out[c] = recon
    return out, {
        "corruption": "motion_ghost",
        "idx": c,
        "modality": MODALITIES[c],
        "strength": s,
        "axis": ax,
        "n_corrupted_lines": int(len(chosen)),
    }


def bias_field(
    x: np.ndarray,
    idx: int | None = 1,
    strength: float = 0.25,
    seed: int | np.random.Generator | None = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Multiply by smooth low-frequency bias field exp(poly), amplitude up to +/-40%."""
    rng = _as_rng(seed)
    out, brain = _prep_volume(x)
    channels = _channel_indices(idx)
    s = float(np.clip(strength, 0.01, 0.45))

    d, h, w = out.shape[1:]
    gx = np.linspace(-1.0, 1.0, d, dtype=np.float32)[:, None, None]
    gy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[None, :, None]
    gz = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, None, :]

    coeffs = rng.normal(0.0, 1.0, size=9).astype(np.float32)
    poly = (
        coeffs[0] * gx
        + coeffs[1] * gy
        + coeffs[2] * gz
        + coeffs[3] * (gx * gx - 0.33)
        + coeffs[4] * (gy * gy - 0.33)
        + coeffs[5] * (gz * gz - 0.33)
        + coeffs[6] * gx * gy
        + coeffs[7] * gy * gz
        + coeffs[8] * gx * gz
    )
    if np.any(brain):
        vals = poly[brain]
        poly = poly - float(vals.mean())
        max_abs = float(np.max(np.abs(poly[brain])))
        if max_abs > 1e-6:
            poly = poly * (np.log(1.0 + s) / max_abs)
    field = np.exp(poly).astype(np.float32)
    field[~brain] = 0.0

    for c in channels:
        out[c] = out[c] * field
        out[c, ~brain] = 0.0

    return out, {
        "corruption": "bias_field",
        "channels": [MODALITIES[c] for c in channels],
        "strength": s,
        "field_min_in_brain": float(field[brain].min()) if np.any(brain) else 1.0,
        "field_max_in_brain": float(field[brain].max()) if np.any(brain) else 1.0,
    }


def noise(
    x: np.ndarray,
    idx: int | None = 1,
    snr: float = 15.0,
    seed: int | np.random.Generator | None = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Add Rician noise sqrt((x + n1)^2 + n2^2) inside the brain mask at target SNR."""
    rng = _as_rng(seed)
    out, brain = _prep_volume(x)
    channels = _channel_indices(idx)
    snr_val = float(max(0.5, snr))

    sigmas: dict[str, float] = {}
    for c in channels:
        vb = out[c, brain]
        if vb.size == 0:
            continue
        pos = vb[vb > 0]
        ref_sig = float(np.percentile(pos, 95)) if pos.size > 0 else float(np.max(np.abs(vb)))
        sigma_n = max(ref_sig / snr_val, 1e-6)
        n1 = rng.normal(0.0, sigma_n, size=vb.shape).astype(np.float32)
        n2 = rng.normal(0.0, sigma_n, size=vb.shape).astype(np.float32)
        out[c, brain] = np.sqrt((vb + n1) ** 2 + n2 ** 2)
        out[c, ~brain] = 0.0
        sigmas[MODALITIES[c]] = float(sigma_n)

    return out, {
        "corruption": "noise",
        "snr": snr_val,
        "channels": [MODALITIES[c] for c in channels],
        "noise_sigmas": sigmas,
    }


def intensity_rescale(
    x: np.ndarray,
    idx: int = 1,
    scale: float = 10.0,
    shift: float = 0.0,
    gamma: float = 1.0,
    seed: int | np.random.Generator | None = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply gamma + global affine intensity shift/rescaling inside the brain."""
    _ = _as_rng(seed)
    out, brain = _prep_volume(x)
    c = _channel_indices(idx)[0]
    if np.any(brain):
        vb = out[c, brain]
        if abs(float(gamma) - 1.0) > 1e-6:
            vmin = float(vb.min())
            vmax = float(vb.max())
            span = max(vmax - vmin, 1e-6)
            norm = np.clip((vb - vmin) / span, 0.0, 1.0)
            vb = (norm ** float(gamma)) * span + vmin
        out[c, brain] = vb * float(scale) + float(shift)
        out[c, ~brain] = 0.0
    return out, {
        "corruption": "intensity_rescale",
        "idx": c,
        "modality": MODALITIES[c],
        "scale": float(scale),
        "shift": float(shift),
        "gamma": float(gamma),
    }


def skull_residue(
    x: np.ndarray,
    idx: int | None = None,
    thickness_mm: int = 6,
    strength: float = 1.0,
    seed: int | np.random.Generator | None = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Add a bright outer shell around brain to simulate failed skull stripping."""
    rng = _as_rng(seed)
    out, brain = _prep_volume(x)
    channels = _channel_indices(idx)
    thick = max(2, int(thickness_mm))

    dil_outer = ndimage.binary_dilation(brain, structure=_STRUCT_6, iterations=thick)
    shell = dil_outer & (~brain)
    n_shell = int(shell.sum())
    if n_shell > 0:
        tex = rng.normal(1.0, 0.12, size=n_shell).astype(np.float32)
        tex = np.clip(tex, 0.6, 1.4)
        for c in channels:
            vb = out[c, brain]
            pos = vb[vb > 0]
            scalp = float(np.percentile(pos, 95)) * float(strength) if pos.size > 0 else 100.0
            out[c, shell] = scalp * tex

    return out, {
        "corruption": "skull_residue",
        "channels": [MODALITIES[c] for c in channels],
        "thickness_mm": thick,
        "strength": float(strength),
        "shell_voxels": n_shell,
    }


def misalign(
    x: np.ndarray,
    idx: int = 1,
    shift_mm: tuple[float, float, float] = (3.0, -2.0, 1.0),
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 6.0),
    seed: int | np.random.Generator | None = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Rigid shift (mm) and Euler rotation (deg) of one modality, re-masked to brain."""
    _ = _as_rng(seed)
    out, brain = _prep_volume(x)
    c = _channel_indices(idx)[0]

    rx, ry, rz = (np.deg2rad(float(v)) for v in rot_deg)
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    r_mat = rot_z @ rot_y @ rot_x

    center = (np.array(out.shape[1:], dtype=np.float64) - 1.0) / 2.0
    shift_vec = np.asarray(shift_mm, dtype=np.float64)
    inv_r = r_mat.T
    offset = center - inv_r @ (center - shift_vec)

    warped = ndimage.affine_transform(
        out[c],
        matrix=inv_r,
        offset=offset,
        order=1,
        mode="constant",
        cval=0.0,
    ).astype(np.float32)
    warped[~brain] = 0.0
    out[c] = warped
    return out, {
        "corruption": "misalign",
        "idx": c,
        "modality": MODALITIES[c],
        "shift_mm": [float(v) for v in shift_mm],
        "rot_deg": [float(v) for v in rot_deg],
    }


def swap_modalities(
    x: np.ndarray,
    i: int = 0,
    j: int = 1,
    seed: int | np.random.Generator | None = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Swap two modality channels to simulate mislabelled MRI sequences."""
    _ = _as_rng(seed)
    out, _ = _prep_volume(x)
    ci = _channel_indices(i)[0]
    cj = _channel_indices(j)[0]
    out[[ci, cj]] = out[[cj, ci]]
    return out, {
        "corruption": "swap_modalities",
        "i": ci,
        "j": cj,
        "swapped": [MODALITIES[ci], MODALITIES[cj]],
    }


def wrong_orientation(
    x: np.ndarray,
    mode: str = "flip_ap",
    seed: int | np.random.Generator | None = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Flip or transpose spatial axes for all channels and describe the affine change."""
    _ = _as_rng(seed)
    out, _ = _prep_volume(x)
    if mode == "flip_lr":
        res = out[:, ::-1, :, :].copy()
        aff_desc = "Flipped axis 0 (L<->R): LPS -> RPS (diag(-1,1,1,1))"
    elif mode == "flip_ap":
        res = out[:, :, ::-1, :].copy()
        aff_desc = "Flipped axis 1 (P<->A): LPS -> LAS (diag(1,-1,1,1))"
    elif mode == "flip_si":
        res = out[:, :, :, ::-1].copy()
        aff_desc = "Flipped axis 2 (S<->I): LPS -> LPI (diag(1,1,-1,1))"
    elif mode == "transpose_hw":
        res = np.swapaxes(out, 1, 2).copy()
        aff_desc = "Transposed axes 0 and 1 (X<->Y): LPS -> PLS"
    elif mode == "transpose_dh":
        res = np.swapaxes(out, 1, 3).copy()
        aff_desc = "Transposed axes 0 and 2 (X<->Z): LPS -> SPL (shape (4,155,240,240))"
    else:
        raise ValueError(f"Unknown orientation mode: {mode}")

    return res, {
        "corruption": "wrong_orientation",
        "mode": mode,
        "affine_change": aff_desc,
        "output_shape": list(res.shape),
    }


def low_resolution(
    x: np.ndarray,
    factor: float = 4.0,
    axis: int = 2,
    idx: int | None = None,
    seed: int | np.random.Generator | None = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Downsample along one axis (thick slices) then upsample back to original shape."""
    _ = _as_rng(seed)
    out, brain = _prep_volume(x)
    channels = _channel_indices(idx)
    f = float(max(1.0, factor))
    ax = int(axis)
    if ax not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1, or 2, got {axis}")

    orig_len = out.shape[1 + ax]
    zoom_down = [1.0, 1.0, 1.0]
    zoom_down[ax] = 1.0 / f
    for c in channels:
        down = ndimage.zoom(out[c], zoom=zoom_down, order=1, mode="nearest")
        zoom_up = [1.0, 1.0, 1.0]
        zoom_up[ax] = float(orig_len) / float(down.shape[ax])
        up = ndimage.zoom(down, zoom=zoom_up, order=1, mode="nearest")
        # Guard exact shape match after rounding
        sl = tuple(slice(0, out.shape[1 + k]) for k in range(3))
        if up.shape != out.shape[1:]:
            fixed = np.zeros(out.shape[1:], dtype=np.float32)
            copy_sl = tuple(slice(0, min(up.shape[k], out.shape[1 + k])) for k in range(3))
            fixed[copy_sl] = up[copy_sl]
            up = fixed
        up[~brain] = 0.0
        out[c] = up

    return out, {
        "corruption": "low_resolution",
        "factor": f,
        "axis": ax,
        "channels": [MODALITIES[c] for c in channels],
    }


def lesion_insert(
    x: np.ndarray,
    kind: str = "t1c_ring",
    radius_mm: float = 12.0,
    seed: int | np.random.Generator | None = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Insert a synthetic non-glioma-like focal pathology inside the brain."""
    rng = _as_rng(seed)
    out, brain = _prep_volume(x)
    rad = float(max(3.0, radius_mm))

    margin = int(np.ceil(rad + 3.0))
    eroded = ndimage.binary_erosion(brain, structure=_STRUCT_6, iterations=margin)
    coords = np.argwhere(eroded)
    if len(coords) == 0:
        coords = np.argwhere(brain)
    if len(coords) == 0:
        raise ValueError("Cannot insert lesion into empty brain mask")

    center = coords[int(rng.integers(0, len(coords)))]
    cx, cy, cz = int(center[0]), int(center[1]), int(center[2])

    d, h, w = out.shape[1:]
    r_ceil = int(np.ceil(rad + 2))
    x0, x1 = max(0, cx - r_ceil), min(d, cx + r_ceil + 1)
    y0, y1 = max(0, cy - r_ceil), min(h, cy + r_ceil + 1)
    z0, z1 = max(0, cz - r_ceil), min(w, cz + r_ceil + 1)

    gx, gy, gz = np.ogrid[x0:x1, y0:y1, z0:z1]
    dist = np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2 + (gz - cz) ** 2).astype(np.float32)
    b_sub = brain[x0:x1, y0:y1, z0:z1]

    if kind == "t1c_ring":
        ref = float(np.percentile(out[1, brain][out[1, brain] > 0], 95))
        ring = np.exp(-0.5 * ((dist - 0.78 * rad) / max(1.2, 0.16 * rad)) ** 2)
        core = (dist < 0.55 * rad) & b_sub
        sub = out[1, x0:x1, y0:y1, z0:z1].copy()
        sub[b_sub] = sub[b_sub] + (1.8 * ref) * ring[b_sub]
        sub[core] = 0.25 * float(np.median(out[1, brain]))
        out[1, x0:x1, y0:y1, z0:z1] = sub
    elif kind == "t2f_hyper":
        ref = float(np.percentile(out[3, brain][out[3, brain] > 0], 95))
        blob = np.exp(-0.5 * (dist / max(1.5, 0.5 * rad)) ** 2)
        sub = out[3, x0:x1, y0:y1, z0:z1].copy()
        sub[b_sub] = np.maximum(sub[b_sub], (1.8 * ref) * blob[b_sub])
        out[3, x0:x1, y0:y1, z0:z1] = sub
    elif kind == "cavity_all":
        inside = (dist <= rad) & b_sub
        atten = np.clip(0.15 + 0.85 * ((dist / rad) ** 4), 0.15, 1.0)
        for c in range(4):
            sub = out[c, x0:x1, y0:y1, z0:z1].copy()
            sub[inside] = sub[inside] * atten[inside]
            out[c, x0:x1, y0:y1, z0:z1] = sub
    else:
        raise ValueError(f"Unknown lesion_insert kind: {kind}")

    return out, {
        "corruption": "lesion_insert",
        "kind": kind,
        "radius_mm": rad,
        "center_xyz": [cx, cy, cz],
    }
