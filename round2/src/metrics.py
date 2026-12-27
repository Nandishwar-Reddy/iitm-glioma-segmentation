"""Voxel-wise segmentation metrics (Dice and HD95) for glioma regions."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

BRATS_EMPTY_HD95 = 373.13
_STRUCT_6 = ndimage.generate_binary_structure(3, 1)


def dice_binary(pred_bool: np.ndarray, gt_bool: np.ndarray) -> float:
    """Compute binary Dice coefficient with standard empty-mask edge cases."""
    p = np.asarray(pred_bool, dtype=bool)
    g = np.asarray(gt_bool, dtype=bool)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch: pred {p.shape} vs gt {g.shape}")

    p_sum = int(p.sum())
    g_sum = int(g.sum())
    if p_sum == 0 and g_sum == 0:
        return 1.0
    if p_sum == 0 or g_sum == 0:
        return 0.0
    inter = int(np.logical_and(p, g).sum())
    return float(2.0 * inter / (p_sum + g_sum))


def hd95_binary(
    pred_bool: np.ndarray,
    gt_bool: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """Compute 95th-percentile Hausdorff distance on cropped union bbox (+2 margin)."""
    p = np.asarray(pred_bool, dtype=bool)
    g = np.asarray(gt_bool, dtype=bool)
    if p.shape != g.shape:
        raise ValueError(f"Shape mismatch: pred {p.shape} vs gt {g.shape}")

    p_sum = int(p.sum())
    g_sum = int(g.sum())
    if p_sum == 0 and g_sum == 0:
        return 0.0
    if p_sum == 0 or g_sum == 0:
        return BRATS_EMPTY_HD95

    union = p | g
    ax0 = np.flatnonzero(union.any(axis=(1, 2)))
    ax1 = np.flatnonzero(union.any(axis=(0, 2)))
    ax2 = np.flatnonzero(union.any(axis=(0, 1)))

    margin = 2
    x0, x1 = max(0, int(ax0[0]) - margin), min(p.shape[0], int(ax0[-1]) + 1 + margin)
    y0, y1 = max(0, int(ax1[0]) - margin), min(p.shape[1], int(ax1[-1]) + 1 + margin)
    z0, z1 = max(0, int(ax2[0]) - margin), min(p.shape[2], int(ax2[-1]) + 1 + margin)

    p_c = p[x0:x1, y0:y1, z0:z1]
    g_c = g[x0:x1, y0:y1, z0:z1]

    p_surf = p_c ^ ndimage.binary_erosion(p_c, structure=_STRUCT_6, border_value=0)
    g_surf = g_c ^ ndimage.binary_erosion(g_c, structure=_STRUCT_6, border_value=0)

    if not np.any(p_surf):
        p_surf = p_c
    if not np.any(g_surf):
        g_surf = g_c

    dt_g = ndimage.distance_transform_edt(~g_surf, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~p_surf, sampling=spacing)

    dists = np.concatenate([dt_g[p_surf], dt_p[g_surf]])
    return float(np.percentile(dists, 95))


def region_metrics(
    pred_labels: np.ndarray,
    gt_labels: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> dict[str, float]:
    """Compute Dice and HD95 for WT (>0), TC (1|3), and ET (3) from integer label maps."""
    pred = np.asarray(pred_labels)
    gt = np.asarray(gt_labels)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    regions = {
        "WT": (pred > 0, gt > 0),
        "TC": ((pred == 1) | (pred == 3), (gt == 1) | (gt == 3)),
        "ET": (pred == 3, gt == 3),
    }

    out: dict[str, float] = {}
    for name, (pm, gm) in regions.items():
        out[f"dice_{name}"] = dice_binary(pm, gm)
        out[f"hd95_{name}"] = hd95_binary(pm, gm, spacing=spacing)
    return out
