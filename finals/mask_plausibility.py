"""No-GT segmentation mask plausibility checks calibrated on 503 training GT volumes."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from typing import Any

import numpy as np
from scipy import ndimage

_STRUCT_26 = np.ones((3, 3, 3), dtype=np.int32)
_STRUCT_6 = ndimage.generate_binary_structure(3, 1)


def _count_cc_fast(mask: np.ndarray) -> tuple[int, int]:
    """Return (n_components_26, largest_component_voxels) on cropped bbox."""
    if not np.any(mask):
        return 0, 0
    ax0 = np.flatnonzero(mask.any(axis=(1, 2)))
    ax1 = np.flatnonzero(mask.any(axis=(0, 2)))
    ax2 = np.flatnonzero(mask.any(axis=(0, 1)))
    sub = mask[
        int(ax0[0]) : int(ax0[-1]) + 1,
        int(ax1[0]) : int(ax1[-1]) + 1,
        int(ax2[0]) : int(ax2[-1]) + 1,
    ]
    lbl, n_cc = ndimage.label(sub, structure=_STRUCT_26)
    if n_cc == 0:
        return 0, 0
    counts = np.bincount(lbl.ravel())[1:]
    return int(n_cc), int(counts.max()) if counts.size > 0 else 0


def extract_mask_plausibility_features(
    labels: np.ndarray,
    brain_mask: np.ndarray,
    pre_postproc_probs: np.ndarray | None = None,
    voxel_vol_mm3: float = 1.0,
) -> dict[str, Any]:
    """Compute anatomical & morphological plausibility metrics on a predicted/GT mask."""
    assert labels.shape == brain_mask.shape, f"Shape mismatch: {labels.shape} vs {brain_mask.shape}"
    bm = brain_mask.astype(bool, copy=False)
    ncr_mask = labels == 1
    ed_mask = labels == 2
    et_mask = labels == 3
    tc_mask = ncr_mask | et_mask
    wt_mask = labels > 0

    ncr_vox = int(ncr_mask.sum())
    ed_vox = int(ed_mask.sum())
    et_vox = int(et_mask.sum())
    tc_vox = ncr_vox + et_vox
    wt_vox = int(wt_mask.sum())

    ml_scale = float(voxel_vol_mm3) / 1000.0
    wt_ml = wt_vox * ml_scale
    tc_ml = tc_vox * ml_scale
    et_ml = et_vox * ml_scale

    et_tc_ratio = float(et_vox / tc_vox) if tc_vox > 0 else 0.0
    tc_wt_ratio = float(tc_vox / wt_vox) if wt_vox > 0 else 0.0
    et_wt_ratio = float(et_vox / wt_vox) if wt_vox > 0 else 0.0

    wt_n_cc, wt_max_cc = _count_cc_fast(wt_mask)
    et_n_cc, _ = _count_cc_fast(et_mask)
    wt_largest_cc_frac = float(wt_max_cc / wt_vox) if wt_vox > 0 else 1.0

    # Brain-mask inner 1-voxel border (skull-strip edge collision)
    if wt_vox > 0 and np.any(bm):
        bm_eroded = ndimage.binary_erosion(bm, structure=_STRUCT_6, border_value=0)
        bm_border = bm & (~bm_eroded)
        wt_border_frac = float((wt_mask & bm_border).sum() / wt_vox)
    else:
        wt_border_frac = 0.0

    if pre_postproc_probs is not None:
        wt_raw = pre_postproc_probs[0] > 0.5
        et_raw = pre_postproc_probs[2] > 0.5
        et_outside_wt_pre = int((et_raw & (~wt_raw)).sum())
    else:
        et_outside_wt_pre = 0

    # WT centroid location relative to brain bbox (brainstem/posterior fossa check)
    is_brainstem_post_fossa = False
    wt_z_rel = float("nan")
    wt_x_mid_offset = float("nan")
    if wt_vox > 0 and np.any(bm):
        bx = np.flatnonzero(bm.any(axis=(1, 2)))
        bz = np.flatnonzero(bm.any(axis=(0, 1)))
        bx0, bx1 = int(bx[0]), int(bx[-1])
        bz0, bz1 = int(bz[0]), int(bz[-1])
        bx_mid = 0.5 * (bx0 + bx1)
        bx_span = max(float(bx1 - bx0), 1.0)
        bz_span = max(float(bz1 - bz0), 1.0)

        w_coords = np.argwhere(wt_mask)
        cx, _, cz = w_coords.mean(axis=0)
        wt_z_rel = float((cz - bz0) / bz_span)
        wt_x_mid_offset = float(abs(cx - bx_mid) / bx_span)
        if wt_z_rel < 0.20 and wt_x_mid_offset <= 0.15:
            is_brainstem_post_fossa = True

    return {
        "wt_voxels": wt_vox,
        "tc_voxels": tc_vox,
        "et_voxels": et_vox,
        "ncr_voxels": ncr_vox,
        "ed_voxels": ed_vox,
        "wt_vol_ml": round(wt_ml, 4),
        "tc_vol_ml": round(tc_ml, 4),
        "et_vol_ml": round(et_ml, 4),
        "et_tc_ratio": round(et_tc_ratio, 4),
        "tc_wt_ratio": round(tc_wt_ratio, 4),
        "et_wt_ratio": round(et_wt_ratio, 4),
        "wt_n_cc": int(wt_n_cc),
        "et_n_cc": int(et_n_cc),
        "wt_largest_cc_frac": round(wt_largest_cc_frac, 4),
        "wt_border_frac": round(wt_border_frac, 4),
        "et_outside_wt_pre": int(et_outside_wt_pre),
        "wt_z_rel": round(wt_z_rel, 4) if np.isfinite(wt_z_rel) else None,
        "wt_x_mid_offset": round(wt_x_mid_offset, 4) if np.isfinite(wt_x_mid_offset) else None,
        "flag_empty_wt": bool(wt_vox == 0),
        "flag_tiny_et": bool(0 < et_vox < 100),
        "flag_et_no_ncr": bool(et_vox >= 50 and ncr_vox == 0),
        "flag_brainstem_post_fossa": bool(is_brainstem_post_fossa),
        "flag_multifocal_et": bool(et_n_cc >= 4),
    }


def calibrate_plausibility_ranges(gt_feature_rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Compute 1st/99th percentiles across the 503 train GT masks for continuous plausibility metrics."""
    import pandas as pd

    df = pd.DataFrame(gt_feature_rows)
    pos_wt = df[df["wt_voxels"] > 0]
    pos_tc = df[df["tc_voxels"] > 0]
    pos_et = df[df["et_voxels"] > 0]

    def _pcts(s: pd.Series) -> dict[str, float]:
        arr = s.dropna().to_numpy(dtype=np.float64)
        return {
            "p01": round(float(np.percentile(arr, 1.0)), 4),
            "p05": round(float(np.percentile(arr, 5.0)), 4),
            "median": round(float(np.percentile(arr, 50.0)), 4),
            "p95": round(float(np.percentile(arr, 95.0)), 4),
            "p99": round(float(np.percentile(arr, 99.0)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    return {
        "wt_vol_ml": _pcts(pos_wt["wt_vol_ml"]),
        "tc_vol_ml": _pcts(pos_tc["tc_vol_ml"]),
        "et_vol_ml": _pcts(pos_et["et_vol_ml"]),
        "et_tc_ratio": _pcts(pos_et["et_tc_ratio"]),
        "tc_wt_ratio": _pcts(pos_wt["tc_wt_ratio"]),
        "et_wt_ratio": _pcts(pos_wt["et_wt_ratio"]),
        "wt_n_cc": _pcts(pos_wt["wt_n_cc"]),
        "et_n_cc": _pcts(pos_et["et_n_cc"]),
        "wt_largest_cc_frac": _pcts(pos_wt["wt_largest_cc_frac"]),
        "wt_border_frac": _pcts(pos_wt["wt_border_frac"]),
    }


def evaluate_plausibility_flags(
    feats: dict[str, Any],
    ranges: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Evaluate plausibility flags against calibrated p01/p99 ranges and anatomical rules."""
    flags: dict[str, bool] = {
        "empty_wt": bool(feats["flag_empty_wt"]),
        "tiny_et": bool(feats["flag_tiny_et"]),
        "et_no_ncr": bool(feats["flag_et_no_ncr"]),
        "brainstem_post_fossa": bool(feats["flag_brainstem_post_fossa"]),
        "multifocal_et": bool(feats["flag_multifocal_et"]),
        "wt_vol_out_range": False,
        "tc_vol_out_range": False,
        "et_vol_out_range": False,
        "et_tc_ratio_low": False,
        "tc_wt_ratio_out_range": False,
        "et_wt_ratio_high": False,
        "wt_n_cc_high": False,
        "et_n_cc_high": False,
        "wt_fragmented_cc": False,
        "wt_border_collision": False,
    }

    if feats["wt_voxels"] > 0:
        w_r = ranges["wt_vol_ml"]
        flags["wt_vol_out_range"] = bool(feats["wt_vol_ml"] < w_r["p01"] or feats["wt_vol_ml"] > w_r["p99"])
        tc_wt_r = ranges["tc_wt_ratio"]
        flags["tc_wt_ratio_out_range"] = bool(
            feats["tc_voxels"] > 0 and (feats["tc_wt_ratio"] < tc_wt_r["p01"] or feats["tc_wt_ratio"] > tc_wt_r["p99"])
        )
        flags["et_wt_ratio_high"] = bool(feats["et_wt_ratio"] > ranges["et_wt_ratio"]["p99"])
        flags["wt_n_cc_high"] = bool(feats["wt_n_cc"] > ranges["wt_n_cc"]["p99"])
        flags["wt_fragmented_cc"] = bool(feats["wt_largest_cc_frac"] < ranges["wt_largest_cc_frac"]["p01"])
        flags["wt_border_collision"] = bool(feats["wt_border_frac"] > ranges["wt_border_frac"]["p99"])

    if feats["tc_voxels"] > 0:
        t_r = ranges["tc_vol_ml"]
        flags["tc_vol_out_range"] = bool(feats["tc_vol_ml"] < t_r["p01"] or feats["tc_vol_ml"] > t_r["p99"])

    if feats["et_voxels"] > 0:
        e_r = ranges["et_vol_ml"]
        flags["et_vol_out_range"] = bool(feats["et_vol_ml"] < e_r["p01"] or feats["et_vol_ml"] > e_r["p99"])
        flags["et_tc_ratio_low"] = bool(feats["et_tc_ratio"] < ranges["et_tc_ratio"]["p01"])
        flags["et_n_cc_high"] = bool(feats["et_n_cc"] > ranges["et_n_cc"]["p99"])

    fired = [k for k, v in flags.items() if v]
    return {
        "flags": flags,
        "fired_flags": fired,
        "n_plaus_flags": len(fired),
        "any_plaus_flag": len(fired) > 0,
    }
