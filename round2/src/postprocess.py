"""Conservative post-processing utilities for hierarchical 3D glioma predictions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import ndimage

_STRUCT_26 = np.ones((3, 3, 3), dtype=np.int32)


@dataclass(frozen=True)
class PostprocParams:
    """ET post-processing parameters; defaults correspond to no post-processing."""

    et_thr: float = 0.5
    et_cc_min: int = 0
    et_total_min: int = 0


def params_to_dict(params: PostprocParams) -> dict[str, Any]:
    """Convert PostprocParams to a JSON-serializable dict."""
    return asdict(params)


def params_from_dict(d: dict[str, Any]) -> PostprocParams:
    """Construct PostprocParams from a dict."""
    return PostprocParams(
        et_thr=float(d.get("et_thr", 0.5)),
        et_cc_min=int(d.get("et_cc_min", 0)),
        et_total_min=int(d.get("et_total_min", 0)),
    )


def postprocess_probs(
    probs: np.ndarray,
    params: PostprocParams = PostprocParams(),
) -> np.ndarray:
    """Convert [3,D,H,W] region probabilities (WT, TC, ET) to uint8 labels {0,1,2,3}.

    Applies ET threshold, optional 26-connected small-component removal, and optional
    total ET volume gating while keeping WT and TC masks identical to baseline (thr=0.5).
    Removed ET voxels revert to label 1 (inside TC).
    """
    if not isinstance(probs, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray for probs, got {type(probs).__name__}")
    if probs.ndim != 4 or probs.shape[0] != 3:
        raise ValueError(f"Expected probs shape (3, D, H, W), got {probs.shape}")

    wt = probs[0] > 0.5
    tc = (probs[1] > 0.5) & wt
    et = (probs[2] > params.et_thr) & tc

    if params.et_cc_min > 0 and np.any(et):
        ax0 = np.flatnonzero(et.any(axis=(1, 2)))
        ax1 = np.flatnonzero(et.any(axis=(0, 2)))
        ax2 = np.flatnonzero(et.any(axis=(0, 1)))
        x0, x1 = max(0, int(ax0[0]) - 1), min(et.shape[0], int(ax0[-1]) + 2)
        y0, y1 = max(0, int(ax1[0]) - 1), min(et.shape[1], int(ax1[-1]) + 2)
        z0, z1 = max(0, int(ax2[0]) - 1), min(et.shape[2], int(ax2[-1]) + 2)

        et_crop = et[x0:x1, y0:y1, z0:z1]
        labeled, num_cc = ndimage.label(et_crop, structure=_STRUCT_26)
        if num_cc > 0:
            sizes = np.bincount(labeled.ravel())
            keep = sizes >= params.et_cc_min
            keep[0] = False
            et_filtered = np.zeros_like(et, dtype=bool)
            et_filtered[x0:x1, y0:y1, z0:z1] = keep[labeled]
            et = et_filtered

    if params.et_total_min > 0 and int(et.sum()) < params.et_total_min:
        et = np.zeros_like(et, dtype=bool)

    label = np.zeros(wt.shape, dtype=np.uint8)
    label[wt] = 2
    label[tc] = 1
    label[et] = 3

    # Verify WT/TC invariance and hierarchy ET subset TC subset WT
    wt_out = label > 0
    tc_out = (label == 1) | (label == 3)
    et_out = label == 3
    assert np.array_equal(wt_out, wt), "Post-processing altered WT mask!"
    assert np.array_equal(tc_out, tc), "Post-processing altered TC mask!"
    assert np.all(et_out <= tc_out) and np.all(tc_out <= wt_out), "Hierarchy ET subset TC subset WT violated!"
    assert label.dtype == np.uint8

    return label
