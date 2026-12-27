#!/usr/bin/env python3
"""Input QA auto-repair module: sequence unswapping, orientation/laterality audit, and rigid NMI realignment."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import itertools
import json
import multiprocessing as mp
import pickle
import time
from pathlib import Path
from typing import Any, Sequence

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.triage import EXPECTED_SHAPE, MODALITIES, _nmi_2d  # noqa: E402

SEED = 42
_STRUCT_6 = ndimage.generate_binary_structure(3, 1)
_PAIR_LIST: tuple[tuple[int, int, str], ...] = (
    (0, 1, "t1n_t1c"),
    (0, 2, "t1n_t2w"),
    (0, 3, "t1n_t2f"),
    (1, 2, "t1c_t2w"),
    (1, 3, "t1c_t2f"),
    (2, 3, "t2w_t2f"),
)

# All 48 3D axis permutations + axis flips; index 0 is identity ((0, 1, 2), (False, False, False))
ORIENT_48: list[tuple[tuple[int, int, int], tuple[bool, bool, bool]]] = [
    (perm, flips)
    for perm in itertools.permutations((0, 1, 2))
    for flips in itertools.product((False, True), repeat=3)
]


def resolve_raw_case_dir(data_root: str | Path, case_id: str) -> Path:
    """Locate a case directory inside train/ or test_inputs/."""
    root = Path(data_root)
    for sub in ("train", "test_inputs"):
        p = root / sub / case_id
        if p.is_dir():
            return p
    raise FileNotFoundError(f"Case {case_id} not found under {root}/train or {root}/test_inputs")


def load_raw_case_any(data_root: str | Path, case_id: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Load all 4 raw NIfTI modalities [4, D, H, W] float32 plus full header audit dict."""
    cdir = resolve_raw_case_dir(data_root, case_id)
    arrs: list[np.ndarray] = []
    shapes: list[tuple[int, ...]] = []
    spacings: list[tuple[float, ...]] = []
    affines: list[np.ndarray] = []
    axcodes: list[tuple[str, ...]] = []
    qcodes: list[int] = []
    scodes: list[int] = []
    q_s_diffs: list[float] = []
    det_signs: list[int] = []
    dtypes: list[str] = []

    for m in MODALITIES:
        p = cdir / f"{case_id}_{m}.nii.gz"
        img = nib.load(str(p))
        shapes.append(tuple(int(v) for v in img.shape))
        spacings.append(tuple(round(float(v), 4) for v in img.header.get_zooms()[:3]))
        aff = np.asarray(img.affine, dtype=np.float64)
        affines.append(aff)
        axcodes.append(tuple(str(x) for x in nib.aff2axcodes(aff)))
        qcodes.append(int(img.header["qform_code"]))
        scodes.append(int(img.header["sform_code"]))
        qf = np.asarray(img.get_qform(), dtype=np.float64)
        sf = np.asarray(img.get_sform(), dtype=np.float64)
        q_s_diffs.append(float(np.max(np.abs(qf - sf))) if (qcodes[-1] > 0 and scodes[-1] > 0) else 0.0)
        det = float(np.linalg.det(aff[:3, :3]))
        det_signs.append(1 if det > 0 else (-1 if det < 0 else 0))
        dtypes.append(str(img.get_data_dtype()))
        arrs.append(img.get_fdata(dtype=np.float32))

    stacked = np.stack(arrs, axis=0).astype(np.float32, copy=False)
    header_info: dict[str, Any] = {
        "case_id": case_id,
        "shapes": shapes,
        "spacings": spacings,
        "affine": affines[0].tolist(),
        "all_affines_equal": all(np.allclose(affines[0], a, atol=1e-4) for a in affines[1:]),
        "axcodes": list(axcodes[0]),
        "all_axcodes_equal": all(ax == axcodes[0] for ax in axcodes[1:]),
        "qform_codes": qcodes,
        "sform_codes": scodes,
        "qform_vs_sform_max_diff": round(float(max(q_s_diffs)), 6),
        "det_signs": det_signs,
        "det_sign": det_signs[0],
        "dtypes": dtypes,
        "all_shapes_equal": all(s == shapes[0] for s in shapes),
    }
    return stacked, header_info


def audit_header(header_info: dict[str, Any] | None, shape: tuple[int, ...] | None = None) -> dict[str, Any]:
    """Audit NIfTI orientation/geometry header fields (axcodes, qform vs sform, det sign, voxel size, shape)."""
    if header_info is None:
        return {
            "has_header": False,
            "axcodes": None,
            "qform_vs_sform_max_diff": None,
            "det_sign": None,
            "spacings": None,
            "shape": list(shape) if shape is not None else None,
            "header_ok": True,
            "issues": [],
        }

    issues: list[str] = []
    axcodes = header_info.get("axcodes")
    if not header_info.get("all_axcodes_equal", True):
        issues.append("inconsistent_axcodes_across_modalities")
    if axcodes is not None and list(axcodes) != ["L", "P", "S"]:
        issues.append(f"non_lps_axcodes:{axcodes}")

    aff = header_info.get("affine")
    det_sign = header_info.get("det_sign")
    if det_sign is None and aff is not None:
        d = float(np.linalg.det(np.asarray(aff, dtype=np.float64)[:3, :3]))
        det_sign = 1 if d > 0 else (-1 if d < 0 else 0)
    if det_sign is not None and det_sign <= 0:
        issues.append(f"non_positive_det:{det_sign}")

    q_vs_s = header_info.get("qform_vs_sform_max_diff")
    if q_vs_s is not None and float(q_vs_s) > 1e-3:
        issues.append(f"qform_sform_mismatch:{q_vs_s}")

    if not header_info.get("all_affines_equal", True):
        issues.append("affines_differ_across_modalities")

    spacings = header_info.get("spacings", [])
    for sp in spacings:
        if not np.allclose(sp, (1.0, 1.0, 1.0), atol=0.05):
            issues.append(f"non_1mm_spacing:{sp}")
            break

    shapes = header_info.get("shapes", [])
    for sh in shapes:
        if tuple(sh) != EXPECTED_SHAPE[1:]:
            issues.append(f"unexpected_shape:{sh}")
            break

    return {
        "has_header": True,
        "axcodes": axcodes,
        "qform_codes": header_info.get("qform_codes"),
        "sform_codes": header_info.get("sform_codes"),
        "qform_vs_sform_max_diff": q_vs_s,
        "det_sign": det_sign,
        "spacings": spacings,
        "shapes": shapes,
        "header_ok": len(issues) == 0,
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# Part 1: Sequence Identity Classifier & Auto-Unswap
# ---------------------------------------------------------------------------

def _z4_channel(vol: np.ndarray, mask4: np.ndarray) -> np.ndarray:
    v4 = vol[::4, ::4, ::4]
    vals = v4[mask4]
    if vals.size < 10:
        return np.zeros_like(v4, dtype=np.float32)
    sd = max(float(vals.std()), 1e-6)
    return ((v4 - float(vals.mean())) / sd).astype(np.float32)


def extract_seq_channel_features(
    arr: np.ndarray,
    tmpl_4mm: np.ndarray,
    prior_4mm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract [4, F] permutation-invariant per-channel features and boolean present[4] mask."""
    b_any = np.any(arr != 0.0, axis=0)
    n_brain = int(b_any.sum())
    if n_brain < 1000:
        return np.zeros((4, 53), dtype=np.float32), np.zeros(4, dtype=bool)

    present = np.zeros(4, dtype=bool)
    for c in range(4):
        vc = arr[c, b_any]
        nz_f = float(np.mean(vc != 0.0))
        if nz_f >= 0.05 and float(vc.std()) > 1e-6:
            present[c] = True

    ax0 = np.flatnonzero(b_any.any(axis=(1, 2)))
    ax1 = np.flatnonzero(b_any.any(axis=(0, 2)))
    ax2 = np.flatnonzero(b_any.any(axis=(0, 1)))
    x0, x1 = int(ax0[0]), int(ax0[-1]) + 1
    y0, y1 = int(ax1[0]), int(ax1[-1]) + 1
    z0, z1 = int(ax2[0]), int(ax2[-1]) + 1

    crop = arr[:, x0:x1, y0:y1, z0:z1]
    bm = b_any[x0:x1, y0:y1, z0:z1]
    c2 = crop[:, ::2, ::2, ::2]
    b2 = bm[::2, ::2, ::2]
    er2 = ndimage.binary_erosion(b2, structure=_STRUCT_6, iterations=2)
    if int(er2.sum()) < 200:
        er2 = b2
    rim2 = b2 & (~er2)

    d2, h2, w2 = b2.shape
    cent_box = np.zeros_like(b2, dtype=bool)
    cent_box[
        int(0.32 * d2) : max(int(0.32 * d2) + 1, int(0.68 * d2)),
        int(0.28 * h2) : max(int(0.28 * h2) + 1, int(0.66 * h2)),
        int(0.34 * w2) : max(int(0.34 * w2) + 1, int(0.68 * w2)),
    ] = True
    cent_m = cent_box & b2
    if int(cent_m.sum()) < 100:
        cent_m = er2

    # 4mm template correlations
    b4 = b_any[::4, ::4, ::4]
    has_4mm_tmpl = bool(b4.shape == prior_4mm.shape)
    if has_4mm_tmpl:
        joint4 = b4 & (prior_4mm > 0.5)
        if int(joint4.sum()) < 50:
            joint4 = b4
        if int(joint4.sum()) < 50:
            has_4mm_tmpl = False

    if has_4mm_tmpl:
        t1_diff_tmpl = tmpl_4mm[1] - tmpl_4mm[0]
        tdiff_m = t1_diff_tmpl[joint4]
        tdiff_z = (tdiff_m - float(tdiff_m.mean())) / max(float(tdiff_m.std()), 1e-6)
        t_normed = []
        for t in range(4):
            vt = tmpl_4mm[t, joint4]
            t_normed.append((vt - float(vt.mean())) / max(float(vt.std()), 1e-6))
    else:
        tdiff_z = np.empty(0, dtype=np.float32)
        t_normed = []

    # Per-channel intrinsic summaries first so permutation-invariant partner comparisons can be added
    z2_list: list[np.ndarray] = [np.empty(0, dtype=np.float32)] * 4
    base_feats: list[list[float]] = []
    tail_scores = np.zeros(4, dtype=np.float32)
    rim95_scores = np.zeros(4, dtype=np.float32)
    skew_scores = np.zeros(4, dtype=np.float32)
    b25_scores = np.zeros(4, dtype=np.float32)
    cent90_scores = np.zeros(4, dtype=np.float32)

    bin_edges = np.linspace(-2.5, 3.5, 9)
    bm_flat_sub = np.flatnonzero(bm)[::4]
    if bm_flat_sub.size <= 4000:
        bm_flat_sub = np.flatnonzero(bm)

    for c in range(4):
        if not present[c]:
            base_feats.append([0.0] * 46)
            continue

        vb_sub = crop[c].ravel()[bm_flat_sub]
        pcts = np.percentile(vb_sub, [0.5, 1.0, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 99.0, 99.5, 99.9])
        p005, p01, p05, p10, p25, p50, p75, p90, p95, p99, p995, p999 = (float(x) for x in pcts)
        iqr = max(p75 - p25, 1e-6)
        med_d = max(abs(p50), 1e-6)

        vclip = np.clip(vb_sub, p005, p995)
        mu_c = float(vclip.mean())
        sd_c = max(float(vclip.std()), 1e-6)
        z_raw = (vb_sub - mu_c) / sd_c
        z_clip = (vclip - mu_c) / sd_c

        z_mean = float(z_raw.mean())
        z_std = max(float(z_raw.std()), 1e-6)
        zc_m = z_clip - float(z_clip.mean())
        zc_s = max(float(z_clip.std()), 1e-6)
        skew = float(np.mean((zc_m / zc_s) ** 3))
        kurt = float(np.mean((zc_m / zc_s) ** 4) - 3.0)

        # Robust quantile ratios (scale & shift invariant wrt iqr, plus scale-invariant wrt med)
        f: list[float] = [
            (p01 - p50) / iqr,
            (p05 - p50) / iqr,
            (p10 - p50) / iqr,
            (p25 - p50) / iqr,
            (p75 - p50) / iqr,
            (p90 - p50) / iqr,
            (p95 - p50) / iqr,
            (p99 - p50) / iqr,
            (p995 - p50) / iqr,
            (p999 - p50) / iqr,
            p05 / med_d,
            p10 / med_d,
            p25 / med_d,
            p75 / med_d,
            p90 / med_d,
            p95 / med_d,
            p99 / med_d,
            p995 / med_d,
            p999 / med_d,
            (p995 - p95) / iqr,
            (p999 - p99) / iqr,
            (p99 - p90) / iqr,
            z_mean,
            z_std,
            float(np.mean(z_raw > 1.5)),
            float(np.mean(z_raw > 2.5)),
            float(np.mean(z_raw < -1.0)),
            skew,
            kurt,
        ]

        hist, _ = np.histogram(np.clip(z_clip, -2.5, 3.5), bins=bin_edges)
        hist = hist.astype(np.float64) / max(float(hist.sum()), 1.0)
        f.extend([float(h) for h in hist])  # +8 -> 37

        # CSF-proxy & outer rim enhancement on 2mm z-scored map
        v2_full = c2[c]
        z2_map = np.clip(v2_full, p005, p995)
        z2_map = (z2_map - mu_c) / sd_c
        z2_list[c] = z2_map[b2]

        zc_vals = z2_map[cent_m]
        cp10, cp50, cp90 = (float(x) for x in np.percentile(zc_vals, [10.0, 50.0, 90.0]))
        c_dark = float(np.mean(zc_vals < -0.8))
        c_bright = float(np.mean(zc_vals > 1.5))

        zr_vals = z2_map[rim2]
        ze_vals = z2_map[er2]
        rim90 = float(np.percentile(zr_vals, 90.0)) if zr_vals.size > 10 else 0.0
        core90 = float(np.percentile(ze_vals, 90.0)) if ze_vals.size > 10 else 0.0
        rim95 = float(np.percentile(zr_vals, 95.0)) if zr_vals.size > 10 else 0.0
        core95 = float(np.percentile(ze_vals, 95.0)) if ze_vals.size > 10 else 0.0
        rim99 = float(np.percentile(zr_vals, 99.0)) if zr_vals.size > 10 else 0.0
        core99 = float(np.percentile(ze_vals, 99.0)) if ze_vals.size > 10 else 0.0

        f.extend([
            cp10,
            cp50,
            cp90,
            c_dark,
            c_bright,
            rim90 - core90,
            rim95 - core95,
            rim99 - core99,
            float(zr_vals.mean() - ze_vals.mean()) if zr_vals.size > 10 else 0.0,
        ])  # +9 -> 46

        tail_scores[c] = (p995 - p95) / iqr
        rim95_scores[c] = rim95 - core95
        skew_scores[c] = skew
        b25_scores[c] = float(np.mean(z_raw > 2.5))
        cent90_scores[c] = cp90

        # Template correlations (4 + t1_diff = 5 -> 51)
        if has_4mm_tmpl:
            vc4 = _z4_channel(arr[c], joint4)[joint4]
            vc4 = (vc4 - float(vc4.mean())) / max(float(vc4.std()), 1e-6)
            for t in range(4):
                f.append(float(np.mean(vc4 * t_normed[t])))
            f.append(float(np.mean(vc4 * tdiff_z)))
        else:
            f.extend([0.0] * 5)

        base_feats.append(f)

    # Cross-channel permutation-invariant partner comparisons (+7 feats -> total 58)
    corr_mat = np.eye(4, dtype=np.float32)
    z2_n = []
    for c in range(4):
        if present[c] and z2_list[c].size > 10:
            zz = z2_list[c]
            z2_n.append((zz - float(zz.mean())) / max(float(zz.std()), 1e-6))
        else:
            z2_n.append(np.empty(0, dtype=np.float32))
    for i in range(4):
        for j in range(i + 1, 4):
            if present[i] and present[j]:
                r = float(np.mean(z2_n[i] * z2_n[j]))
                corr_mat[i, j] = r
                corr_mat[j, i] = r
            else:
                corr_mat[i, j] = -1.0
                corr_mat[j, i] = -1.0

    full_rows: list[list[float]] = []
    for c in range(4):
        if not present[c]:
            full_rows.append([0.0] * 58)
            continue
        others = [(j, float(corr_mat[c, j])) for j in range(4) if j != c and present[j]]
        others_sorted = sorted(others, key=lambda kv: kv[1])
        corrs_s = [kv[1] for kv in others_sorted]
        while len(corrs_s) < 3:
            corrs_s.insert(0, -1.0)
        if others_sorted:
            j_star = others_sorted[-1][0]
            d_tail = float(tail_scores[c] - tail_scores[j_star])
            d_rim95 = float(rim95_scores[c] - rim95_scores[j_star])
            d_skew = float(skew_scores[c] - skew_scores[j_star])
            d_b25 = float(b25_scores[c] - b25_scores[j_star])
        else:
            d_tail = d_rim95 = d_skew = d_b25 = 0.0
        row = list(base_feats[c]) + corrs_s[-3:] + [d_tail, d_rim95, d_skew, d_b25]
        full_rows.append(row)

    return np.asarray(full_rows, dtype=np.float32), present


def predict_seq_identities(
    arr: np.ndarray,
    bundle: dict[str, Any],
) -> dict[str, Any]:
    """Predict 4x4 modality probabilities and optimal Hungarian permutation without mutating arr."""
    feats, present = extract_seq_channel_features(arr, bundle["tmpl_4mm"], bundle["prior_4mm"])
    p_idx = np.flatnonzero(present).tolist()
    prob_mat = np.zeros((4, 4), dtype=np.float64)
    if p_idx:
        clf = bundle["seq_clf"]
        probs = clf.predict_proba(feats[p_idx])
        prob_mat[p_idx] = probs

    n_pres = len(p_idx)
    if n_pres < 2:
        return {
            "present": present.tolist(),
            "prob_mat": prob_mat.tolist(),
            "perm_for_present": list(p_idx),
            "target_to_src": [0, 1, 2, 3],
            "is_identity": True,
            "margin": 0.0,
            "needs_unswap": False,
            "conf_diff_pairs": [],
        }

    # Restrict Hungarian matching to present channels & their own slots so dropped zero slots stay missing
    sub_p = np.clip(prob_mat[np.ix_(p_idx, p_idx)], 1e-6, 1.0)
    log_p = np.log(sub_p)
    row_ind, col_ind = linear_sum_assignment(-log_p)
    # col_ind[k] is the assigned true modality index (within p_idx) for input channel p_idx[k]
    assigned_true = [p_idx[int(c)] for c in col_ind]
    is_id = (assigned_true == p_idx)

    ll_best = float(np.sum(log_p[row_ind, col_ind]))
    ll_id = float(np.trace(log_p))
    margin = float(ll_best - ll_id)

    # Map output slot t -> input channel c
    target_to_src = [0, 1, 2, 3]
    for src_slot, true_slot in zip(p_idx, assigned_true):
        target_to_src[true_slot] = src_slot

    thr = float(bundle.get("seq_margin_thr", 2.0))
    needs_unswap = bool((not is_id) and (margin > thr))
    diff_pairs = [(MODALITIES[s], MODALITIES[t]) for s, t in zip(p_idx, assigned_true) if s != t]
    return {
        "present": present.tolist(),
        "prob_mat": np.round(prob_mat, 5).tolist(),
        "perm_for_present": assigned_true,
        "target_to_src": target_to_src,
        "is_identity": bool(is_id),
        "margin": round(margin, 4),
        "threshold": thr,
        "needs_unswap": needs_unswap,
        "diff_pairs": diff_pairs,
    }


def repair_sequence(
    arr: np.ndarray,
    bundle: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Auto-unswap MRI channels if Hungarian assignment differs from identity with margin > threshold."""
    pred = predict_seq_identities(arr, bundle)
    if not pred["needs_unswap"]:
        return arr, {
            **pred,
            "applied": False,
            "message": "Sequence channel order matches classifier identities.",
        }

    t2s = pred["target_to_src"]
    out = arr[t2s].copy()
    mapping_str = ", ".join(f"{MODALITIES[src]}->{MODALITIES[dst]}" for dst, src in enumerate(t2s) if src != dst)
    return out, {
        **pred,
        "applied": True,
        "message": f"auto-corrected swap ({mapping_str}; margin={pred['margin']:.2f} > {pred['threshold']:.2f})",
    }


# ---------------------------------------------------------------------------
# Part 2: Orientation / Laterality Audit & Repair
# ---------------------------------------------------------------------------

def _downsample_transform_4mm(
    vol: np.ndarray,
    perm: tuple[int, int, int],
    flips: tuple[bool, bool, bool],
    target_shape_4mm: tuple[int, int, int] = (60, 60, 39),
) -> np.ndarray:
    """Apply 3D permutation/flip to vol and bring to target 4mm grid centered."""
    v = np.transpose(vol, perm)
    slc = tuple(slice(None, None, -1 if f else None) for f in flips)
    v = v[slc]
    v4 = v[::4, ::4, ::4]
    if v4.shape == target_shape_4mm:
        return v4
    # Center-crop/pad to target_shape_4mm for aspect-changing axis transpositions
    out = np.zeros(target_shape_4mm, dtype=v4.dtype)
    slices_src = []
    slices_dst = []
    for s_dim, d_dim in zip(v4.shape, target_shape_4mm):
        if s_dim >= d_dim:
            st = (s_dim - d_dim) // 2
            slices_src.append(slice(st, st + d_dim))
            slices_dst.append(slice(0, d_dim))
        else:
            dt = (d_dim - s_dim) // 2
            slices_src.append(slice(0, s_dim))
            slices_dst.append(slice(dt, dt + s_dim))
    out[tuple(slices_dst)] = v4[tuple(slices_src)]
    return out


def _apply_orient_fullres(
    arr: np.ndarray,
    perm: tuple[int, int, int],
    flips: tuple[bool, bool, bool],
) -> np.ndarray:
    out = np.transpose(arr, (0, 1 + perm[0], 1 + perm[1], 1 + perm[2]))
    slc = (slice(None),) + tuple(slice(None, None, -1 if f else None) for f in flips)
    return out[slc].copy()


def _header_to_lps_transform(
    axcodes: Sequence[str] | None,
) -> tuple[tuple[int, int, int], tuple[bool, bool, bool]] | None:
    """Compute (perm, flips) mapping header axcodes to canonical ['L','P','S'], or None if already LPS/invalid."""
    if axcodes is None or len(axcodes) != 3:
        return None
    if list(axcodes) == ["L", "P", "S"]:
        return None
    opp = {"L": "R", "R": "L", "P": "A", "A": "P", "S": "I", "I": "S"}
    targets = ["L", "P", "S"]
    src_codes = list(axcodes)
    perm_l: list[int] = []
    flips_l: list[bool] = []
    for t in targets:
        if t in src_codes:
            idx = src_codes.index(t)
            perm_l.append(idx)
            flips_l.append(False)
        elif opp[t] in src_codes:
            idx = src_codes.index(opp[t])
            perm_l.append(idx)
            flips_l.append(True)
        else:
            return None
    return (tuple(perm_l), tuple(flips_l))  # type: ignore[return-value]


def extract_lr_asymmetry_features(
    arr: np.ndarray,
    tmpl_4mm: np.ndarray,
    prior_4mm: np.ndarray,
) -> np.ndarray:
    """Extract antisymmetric & LR-sensitive cues (template asymmetry, petalia, ventricle/falx shape).

    Every feature flips sign (approx) or reverses cleanly under flip_lr (axis 0 reflection).
    """
    b_any = np.any(arr != 0.0, axis=0)
    if arr.shape[1:] != EXPECTED_SHAPE[1:] or int(b_any.sum()) < 1000:
        return np.zeros(12, dtype=np.float32)

    # Smooth 4mm template asymmetry inside reliable brain mask (prior > 0.6)
    mask4 = (prior_4mm > 0.6) & b_any[::4, ::4, ::4]
    mask4_sym = mask4 & mask4[::-1, :, :]
    if int(mask4_sym.sum()) < 100:
        mask4_sym = b_any[::4, ::4, ::4]

    # Normalized T1n and T2w at 4mm, clipping asymmetric tumor outlier differences |d| > 1.2
    asym_corrs = []
    global_lr_margins = []
    for c in (0, 2):
        v4 = arr[c, ::4, ::4, ::4]
        vb = v4[mask4_sym]
        if vb.size < 50 or float(vb.std()) < 1e-6:
            asym_corrs.append(0.0)
            global_lr_margins.append(0.0)
            continue
        z4 = (v4 - float(vb.mean())) / max(float(vb.std()), 1e-6)
        t_pos = tmpl_4mm[c]
        t_flp = t_pos[::-1, :, :]

        # Symmetric template difference & case difference on clipped parenchyma
        d_tmpl = (t_pos - t_flp)[mask4_sym]
        d_case = np.clip((z4 - z4[::-1, :, :])[mask4_sym], -1.2, 1.2)
        dt_sd = max(float(d_tmpl.std()), 1e-6)
        dc_sd = max(float(d_case.std()), 1e-6)
        asym_corrs.append(float(np.mean((d_tmpl / dt_sd) * (d_case / dc_sd))))

        # Global normalized correlation margin (identity vs flip_lr) masked down on asymmetric tumor spikes
        z4_m = z4[mask4_sym]
        z4_f = z4[::-1, :, :][mask4_sym]
        tp_m = t_pos[mask4_sym]
        w_nontum = np.exp(-0.5 * (np.abs(z4_m - z4_f) / 1.5) ** 2)
        tp_z = (tp_m - float(tp_m.mean())) / max(float(tp_m.std()), 1e-6)
        c_id = float(np.sum(w_nontum * z4_m * tp_z) / max(float(np.sum(w_nontum)), 1.0))
        c_fl = float(np.sum(w_nontum * z4_f * tp_z) / max(float(np.sum(w_nontum)), 1.0))
        global_lr_margins.append(c_id - c_fl)

    # 2mm Brain-mask Petalia & Midline / Ventricle shape cues (Yakovlevian torque)
    b2 = b_any[::2, ::2, ::2]
    t1_2 = arr[0, ::2, ::2, ::2]
    t2_2 = arr[2, ::2, ::2, ::2]
    coords = np.argwhere(b2)
    x_mid = float(np.median(coords[:, 0]))
    y_mid = float(np.median(coords[:, 1]))
    x_idx = np.arange(b2.shape[0], dtype=np.float32)[:, None, None]
    y_idx = np.arange(b2.shape[1], dtype=np.float32)[None, :, None]
    # Note in LPS: smaller X = R-side (+anatomical right), larger X = L-side; smaller Y = Anterior, larger Y = Posterior
    L_half = b2 & (x_idx > x_mid)
    R_half = b2 & (x_idx < x_mid)
    ant_mask = y_idx < y_mid
    post_mask = y_idx >= y_mid

    # Brain volume petalia torque: (Ant_R - Ant_L) vs (Post_L - Post_R) normalized by brain size
    n_b2 = max(float(b2.sum()), 1.0)
    ant_asym = float(np.sum(R_half & ant_mask) - np.sum(L_half & ant_mask)) / n_b2
    post_asym = float(np.sum(L_half & post_mask) - np.sum(R_half & post_mask)) / n_b2
    vol_lr_asym = float(np.sum(L_half) - np.sum(R_half)) / n_b2

    y_L = coords[coords[:, 0] > x_mid, 1]
    y_R = coords[coords[:, 0] < x_mid, 1]
    y_com_diff = (float(y_L.mean()) - float(y_R.mean())) if (y_L.size > 100 and y_R.size > 100) else 0.0
    y_ant_diff = (float(np.percentile(y_L, 2.0)) - float(np.percentile(y_R, 2.0))) if (y_L.size > 100 and y_R.size > 100) else 0.0
    y_post_diff = (float(np.percentile(y_L, 98.0)) - float(np.percentile(y_R, 98.0))) if (y_L.size > 100 and y_R.size > 100) else 0.0

    # Falx / longitudinal fissure midline offset (ant vs post COM along X near midline band)
    mid_band = (np.abs(x_idx - x_mid) <= 5.0) & b2
    z_idx = np.arange(b2.shape[2], dtype=np.float32)[None, None, :]
    sup_mid = mid_band & (z_idx > 0.45 * b2.shape[2])
    if np.any(t1_2[b2] > 0) and int((sup_mid & ant_mask).sum()) > 50 and int((sup_mid & post_mask).sum()) > 50:
        t1_b = t1_2[b2]
        t1_n = (t1_2 - float(t1_b.mean())) / max(float(t1_b.std()), 1e-6)
        # CSF/falx in T1n is dark (low intensity weight = exp(-t1_n))
        m_a = sup_mid & ant_mask
        m_p = sup_mid & post_mask
        w_a = np.exp(-np.clip(t1_n[m_a], -2.0, 2.0))
        w_p = np.exp(-np.clip(t1_n[m_p], -2.0, 2.0))
        xa = np.broadcast_to(x_idx, b2.shape)[m_a]
        xp = np.broadcast_to(x_idx, b2.shape)[m_p]
        falx_ant = float(np.sum(w_a * (xa - x_mid)) / max(float(w_a.sum()), 1.0))
        falx_post = float(np.sum(w_p * (xp - x_mid)) / max(float(w_p.sum()), 1.0))
    else:
        falx_ant = falx_post = 0.0

    # Ventricle dark-T1 / bright-T2 central LR asymmetry (trimmed of extreme tumor outliers)
    if np.any(t2_2[b2] > 0):
        t2_b = t2_2[b2]
        t2_n = (t2_2 - float(t2_b.mean())) / max(float(t2_b.std()), 1e-6)
        vent_m = b2 & (np.abs(y_idx - y_mid) < 16.0) & (z_idx > 0.30 * b2.shape[2]) & (z_idx < 0.65 * b2.shape[2])
        vl = vent_m & (x_idx > x_mid + 1.5) & (x_idx < x_mid + 14.0)
        vr = vent_m & (x_idx < x_mid - 1.5) & (x_idx > x_mid - 14.0)
        if int(vl.sum()) > 50 and int(vr.sum()) > 50:
            # Median ignores unilateral bright edema better than mean
            vent_t2_lr = float(np.median(t2_n[vl]) - np.median(t2_n[vr]))
        else:
            vent_t2_lr = 0.0
    else:
        vent_t2_lr = 0.0

    return np.array(
        [
            asym_corrs[0],
            asym_corrs[1],
            global_lr_margins[0],
            global_lr_margins[1],
            ant_asym,
            post_asym,
            y_com_diff,
            y_ant_diff,
            y_post_diff,
            falx_ant,
            falx_post,
            vent_t2_lr,
        ],
        dtype=np.float32,
    )


def audit_orientation(
    arr: np.ndarray,
    header_info: dict[str, Any] | None,
    bundle: dict[str, Any],
) -> dict[str, Any]:
    """Run header audit + 48-transform 4mm template correlation + LR laterality asymmetry check."""
    hdr_res = audit_header(header_info, shape=arr.shape[1:])
    tmpl_4mm: np.ndarray = bundle["tmpl_4mm"]
    prior_4mm: np.ndarray = bundle["prior_4mm"]
    tb = prior_4mm > 0.5

    # Determine which structural channels to correlate (prefer T1n [0] & T2w [2]; fall back gracefully if dropped)
    active_c = [c for c in (0, 2) if int((arr[c] != 0).sum()) >= 1000]
    if not active_c:
        active_c = [c for c in range(4) if int((arr[c] != 0).sum()) >= 1000]
    if not active_c:
        return {
            "header": hdr_res,
            "best_transform_idx": 0,
            "best_transform": ORIENT_48[0],
            "id_corr": 0.0,
            "best_corr": 0.0,
            "margin_48": 0.0,
            "lr_flip_prob": 0.0,
            "lr_global_margin": 0.0,
            "needs_fix": False,
            "fix_reason": "empty_volume",
        }

    # Pre-normalize template values on tb (for Method A global LR correlation) and tmpl_4mm (for Method B)
    t_norms_a = {}
    for c in active_c:
        vt = tmpl_4mm[c, tb]
        t_norms_a[c] = (vt - float(vt.mean())) / max(float(vt.std()), 1e-6)

    scores_48a = np.zeros(len(ORIENT_48), dtype=np.float64)
    scores_48b = np.zeros(len(ORIENT_48), dtype=np.float64)
    tb_sum = float(tb.sum())
    for g_idx, (perm, flips) in enumerate(ORIENT_48):
        cs_a = []
        cs_b = []
        for c in active_c:
            v4 = _downsample_transform_4mm(arr[c], perm, flips, target_shape_4mm=prior_4mm.shape)
            b4 = v4 != 0.0
            n_b4 = int(b4.sum())
            if n_b4 < 200:
                cs_a.append(-1.0)
                cs_b.append(-1.0)
                continue

            va = v4[tb]
            sd = float(va.std())
            cs_a.append(float(np.mean(((va - float(va.mean())) / sd) * t_norms_a[c])) if sd >= 1e-6 else -1.0)

            dice = (2.0 * float(np.sum(b4 & tb))) / max(float(n_b4) + tb_sum, 1.0)
            jm = b4 & tb
            if int(jm.sum()) > 100:
                vj = v4[jm]
                sj = float(vj.std())
                if sj >= 1e-6:
                    tj = tmpl_4mm[c, jm]
                    tj_n = (tj - float(tj.mean())) / max(float(tj.std()), 1e-6)
                    rj = float(np.mean(((vj - float(vj.mean())) / sj) * tj_n))
                    cs_b.append(0.5 * dice + 0.5 * rj)
                else:
                    cs_b.append(-1.0)
            else:
                cs_b.append(-1.0)
        scores_48a[g_idx] = float(np.mean(cs_a))
        scores_48b[g_idx] = float(np.mean(cs_b))

    # Best gross transform modulo L/R flip, restricted to transforms yielding canonical spatial shape when possible
    in_sp = arr.shape[1:]
    id_corr = float(scores_48b[0]) if in_sp == EXPECTED_SHAPE[1:] else -1.0
    shape_ok_nolr = [
        i for i, (pm, fl) in enumerate(ORIENT_48)
        if (not fl[0]) and (in_sp[pm[0]], in_sp[pm[1]], in_sp[pm[2]]) == EXPECTED_SHAPE[1:]
    ]
    no_lr_indices = shape_ok_nolr if shape_ok_nolr else [i for i, (_, fl) in enumerate(ORIENT_48) if not fl[0]]
    best_idx = 0
    best_corr = -2.0
    for i_nolr in no_lr_indices:
        pm, fl = ORIENT_48[i_nolr]
        i_lr = ORIENT_48.index((pm, (True, fl[1], fl[2])))
        sc_pair = max(float(scores_48b[i_nolr]), float(scores_48b[i_lr]))
        if sc_pair > best_corr:
            best_corr = sc_pair
            best_idx = i_nolr

    margin_48 = float(best_corr - id_corr)
    best_perm, best_flips = ORIENT_48[best_idx]

    orient_margin_thr = float(bundle.get("orient_margin_thr", 0.08))
    shape_mismatch = arr.shape[1:] != EXPECTED_SHAPE[1:]

    non_id_gross_fix = bool(
        (best_idx != 0)
        and (shape_mismatch or (margin_48 > orient_margin_thr and best_corr > 0.30))
    )

    # Specialized LR asymmetry detector when gross axes match canonical LPS
    lr_feats = extract_lr_asymmetry_features(arr, tmpl_4mm, prior_4mm)
    lr_clf = bundle.get("lr_clf")
    lr_flip_prob = float(lr_clf.predict_proba(lr_feats.reshape(1, -1))[0, 1]) if lr_clf is not None else 0.0
    lr_prob_thr = float(bundle.get("lr_prob_thr", 0.9444))
    lr_global_margin = float(scores_48a[4] - scores_48a[0]) if arr.shape[1:] == EXPECTED_SHAPE[1:] else 0.0
    lr_global_thr = float(bundle.get("lr_global_thr", 0.0247))

    header_lps_fix = _header_to_lps_transform(hdr_res.get("axcodes"))
    needs_lr_fix = bool(
        (not non_id_gross_fix)
        and (not shape_mismatch)
        and (scores_48b[0] > 0.35)
        and (lr_global_margin > lr_global_thr or lr_flip_prob > lr_prob_thr)
    )

    return {
        "header": hdr_res,
        "best_transform_idx": best_idx,
        "best_transform": [list(best_perm), list(best_flips)],
        "id_corr": round(id_corr, 4),
        "best_corr": round(best_corr, 4),
        "margin_48": round(margin_48, 4),
        "orient_margin_thr": orient_margin_thr,
        "lr_flip_prob": round(lr_flip_prob, 4),
        "lr_prob_thr": lr_prob_thr,
        "lr_global_margin": round(lr_global_margin, 4),
        "header_lps_transform": [list(header_lps_transform[0]), list(header_lps_transform[1])] if (header_lps_transform := header_lps_fix) is not None else None,
        "non_id_gross_fix": non_id_gross_fix,
        "needs_lr_fix": needs_lr_fix,
        "needs_fix": bool(non_id_gross_fix or needs_lr_fix or (header_lps_fix is not None)),
    }


def repair_orientation(
    arr: np.ndarray,
    header_info: dict[str, Any] | None,
    bundle: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any] | None, dict[str, Any]]:
    """Audit header & pixel orientation; fix header non-LPS, 48-transform gross mismatches, and confident LR flips."""
    out = arr
    hdr = dict(header_info) if header_info is not None else None
    applied_steps: list[str] = []

    aud_init = audit_orientation(out, hdr, bundle)
    if aud_init["header_lps_transform"] is not None:
        hp, hf = aud_init["header_lps_transform"]
        out = _apply_orient_fullres(out, tuple(hp), tuple(hf))
        applied_steps.append(f"header_to_lps(perm={hp},flips={hf})")
        if hdr is not None:
            hdr["axcodes"] = ["L", "P", "S"]
            hdr["all_axcodes_equal"] = True
            hdr["shapes"] = [tuple(out.shape[1:])] * 4
            hdr["all_shapes_equal"] = True

    aud = audit_orientation(out, hdr, bundle) if applied_steps else aud_init
    if aud["non_id_gross_fix"]:
        bp, bf = aud["best_transform"]
        out = _apply_orient_fullres(out, tuple(bp), tuple(bf))
        applied_steps.append(f"pixel_48_fix(perm={bp},flips={bf},margin={aud['margin_48']:.3f})")
        if hdr is not None:
            hdr["shapes"] = [tuple(out.shape[1:])] * 4
            hdr["all_shapes_equal"] = True
        aud = audit_orientation(out, hdr, bundle)

    if aud["needs_lr_fix"]:
        out = _apply_orient_fullres(out, (0, 1, 2), (True, False, False))
        applied_steps.append(f"lr_asymmetry_fix(prob={aud['lr_flip_prob']:.3f})")

    return out, hdr, {
        **aud_init,
        "post_repair_lr_prob": aud["lr_flip_prob"],
        "applied": bool(applied_steps),
        "applied_steps": applied_steps,
        "message": ("auto-corrected orientation: " + ", ".join(applied_steps)) if applied_steps else "Orientation verified canonical LPS.",
    }


# ---------------------------------------------------------------------------
# Part 3: Misalignment Detection & Differentiable NMI Rigid Registration
# ---------------------------------------------------------------------------

def compute_pairwise_nmi_2mm(arr: np.ndarray) -> dict[str, Any]:
    """Compute 6 pairwise NMIs on 2mm brain-masked grid."""
    b_any = np.any(arr != 0.0, axis=0)
    if int(b_any.sum()) < 1000:
        return {"nmis": {p[2]: 1.0 for p in _PAIR_LIST}, "present": [False] * 4}

    ax0 = np.flatnonzero(b_any.any(axis=(1, 2)))
    ax1 = np.flatnonzero(b_any.any(axis=(0, 2)))
    ax2 = np.flatnonzero(b_any.any(axis=(0, 1)))
    x0, x1 = int(ax0[0]), int(ax0[-1]) + 1
    y0, y1 = int(ax1[0]), int(ax1[-1]) + 1
    z0, z1 = int(ax2[0]), int(ax2[-1]) + 1

    c2 = arr[:, x0:x1:2, y0:y1:2, z0:z1:2]
    b2 = b_any[x0:x1:2, y0:y1:2, z0:z1:2]
    present = [bool(np.mean(c2[c, b2] != 0.0) >= 0.05 and float(c2[c, b2].std()) > 1e-6) for c in range(4)]

    nmis: dict[str, float] = {}
    for a, b, pname in _PAIR_LIST:
        if present[a] and present[b]:
            nmis[pname] = float(_nmi_2d(c2[a, b2], c2[b, b2], bins=48))
        else:
            nmis[pname] = float("nan")
    return {"nmis": nmis, "present": present}


def _norm_01_with_zero_bg(vol: np.ndarray, brain: np.ndarray) -> np.ndarray:
    """Scale nonzero brain intensities to [0.08, 1.0] while keeping zeros at 0.0."""
    out = np.zeros_like(vol, dtype=np.float32)
    nz = brain & (vol > 0.0)
    vals = vol[nz]
    if vals.size < 100:
        nz = brain & (vol != 0.0)
        vals = vol[nz]
    if vals.size < 100:
        return out
    lo, hi = np.percentile(vals, [0.5, 99.5])
    span = max(float(hi - lo), 1e-6)
    out[nz] = 0.08 + 0.92 * np.clip((vals - float(lo)) / span, 0.0, 1.0)
    return out


def _soft_nmi_torch(
    x: torch.Tensor,
    y: torch.Tensor,
    n_bins: int = 32,
) -> torch.Tensor:
    """Differentiable Parzen-window normalized mutual information on 1D tensors in [0, 1]."""
    centers = torch.linspace(0.0, 1.0, n_bins, device=x.device, dtype=torch.float32)
    sigma = 1.0 / float(n_bins - 1)
    inv_2s2 = -0.5 / (sigma * sigma)

    wx = torch.exp(inv_2s2 * (x.unsqueeze(0) - centers.unsqueeze(1)) ** 2)
    wy = torch.exp(inv_2s2 * (y.unsqueeze(0) - centers.unsqueeze(1)) ** 2)
    # Normalise per-sample bin weights to sum to 1 (sharp Gaussian Parzen kernel)
    wx = wx / (wx.sum(dim=0, keepdim=True) + 1e-8)
    wy = wy / (wy.sum(dim=0, keepdim=True) + 1e-8)

    joint = (wx @ wy.t()) / float(x.numel())
    px = joint.sum(dim=1)
    py = joint.sum(dim=0)

    eps = 1e-9
    hx = -(px * torch.log2(px + eps)).sum()
    hy = -(py * torch.log2(py + eps)).sum()
    hxy = -(joint * torch.log2(joint + eps)).sum()
    return (hx + hy) / (hxy + 1e-8)


def _rot_mat_zyx_torch(rx: torch.Tensor, ry: torch.Tensor, rz: torch.Tensor) -> torch.Tensor:
    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)
    zero = torch.zeros_like(rx)
    one = torch.ones_like(rx)
    rx_m = torch.stack([torch.stack([one, zero, zero]), torch.stack([zero, cx, -sx]), torch.stack([zero, sx, cx])])
    ry_m = torch.stack([torch.stack([cy, zero, sy]), torch.stack([zero, one, zero]), torch.stack([-sy, zero, cy])])
    rz_m = torch.stack([torch.stack([cz, -sz, zero]), torch.stack([sz, cz, zero]), torch.stack([zero, zero, one])])
    return rz_m @ ry_m @ rx_m


def _optimize_rigid_nmi(
    mov_full: np.ndarray,
    ref_full: np.ndarray,
    brain_full: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Optimize 6-DOF rigid params (tx, ty, tz in mm; rx, ry, rz in rad) maximizing NMI on 4mm -> 2mm grids."""
    mov_01 = _norm_01_with_zero_bg(mov_full, brain_full)
    ref_01 = _norm_01_with_zero_bg(ref_full, brain_full)

    ax0 = np.flatnonzero(brain_full.any(axis=(1, 2)))
    ax1 = np.flatnonzero(brain_full.any(axis=(0, 2)))
    ax2 = np.flatnonzero(brain_full.any(axis=(0, 1)))
    x0, x1 = max(0, int(ax0[0]) - 6), min(mov_full.shape[0], int(ax0[-1]) + 7)
    y0, y1 = max(0, int(ax1[0]) - 6), min(mov_full.shape[1], int(ax1[-1]) + 7)
    z0, z1 = max(0, int(ax2[0]) - 6), min(mov_full.shape[2], int(ax2[-1]) + 7)

    # Full-res sampling reference for F.grid_sample
    mov_t = torch.from_numpy(mov_01).to(device=device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    shape_dhw = torch.tensor([float(s - 1) for s in mov_full.shape], device=device, dtype=torch.float32)
    center_full = 0.5 * shape_dhw

    def _run_stage(stride: int, init_t: np.ndarray, init_r: np.ndarray, steps: int, lr_t: float, lr_r: float) -> tuple[np.ndarray, np.ndarray, float]:
        # Evaluate inside dilated bbox brain mask on strided grid
        bm_sub = ndimage.binary_dilation(brain_full[x0:x1:stride, y0:y1:stride, z0:z1:stride], structure=_STRUCT_6, iterations=1)
        idx_sub = np.argwhere(bm_sub)
        if idx_sub.shape[0] > 45000:
            step_sub = max(1, idx_sub.shape[0] // 45000)
            idx_sub = idx_sub[::step_sub]
        pts_full_np = np.stack(
            [x0 + idx_sub[:, 0] * stride, y0 + idx_sub[:, 1] * stride, z0 + idx_sub[:, 2] * stride],
            axis=1,
        ).astype(np.float32)
        ref_vals_np = ref_01[
            x0 + idx_sub[:, 0] * stride,
            y0 + idx_sub[:, 1] * stride,
            z0 + idx_sub[:, 2] * stride,
        ].astype(np.float32)

        pts_t = torch.from_numpy(pts_full_np).to(device)  # [N, 3]
        ref_t = torch.from_numpy(ref_vals_np).to(device)  # [N]

        t_param = torch.tensor(init_t, device=device, dtype=torch.float32, requires_grad=True)
        r_param = torch.tensor(init_r, device=device, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([{"params": [t_param], "lr": lr_t}, {"params": [r_param], "lr": lr_r}])

        best_loss = 1e9
        best_t = init_t.copy()
        best_r = init_r.copy()

        for _ in range(steps):
            opt.zero_grad()
            rmat = _rot_mat_zyx_torch(r_param[0], r_param[1], r_param[2])
            # Evaluate x_src = (pts - center - t) @ R + center
            x_src = (pts_t - center_full - t_param) @ rmat + center_full
            # grid_sample expects [1, 1, 1, N, 3] in normalized (W, H, D) order
            g_norm = 2.0 * x_src[:, [2, 1, 0]] / shape_dhw[[2, 1, 0]] - 1.0
            sampled = F.grid_sample(
                mov_t,
                g_norm.view(1, 1, 1, -1, 3),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            ).view(-1)
            loss = -_soft_nmi_torch(sampled, ref_t, n_bins=32)
            loss.backward()
            opt.step()
            l_val = float(loss.item())
            if l_val < best_loss:
                best_loss = l_val
                best_t = t_param.detach().cpu().numpy().copy()
                best_r = r_param.detach().cpu().numpy().copy()
        return best_t, best_r, -best_loss

    # Coarse 4mm search with small Z-rotation multi-start to escape local minima
    best_c = (np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32), -1e9)
    for rz_deg in (0.0, 9.0, -9.0):
        tb, rb, nmi_s = _run_stage(
            stride=4,
            init_t=np.zeros(3, dtype=np.float32),
            init_r=np.array([0.0, 0.0, np.deg2rad(rz_deg)], dtype=np.float32),
            steps=55,
            lr_t=0.35,
            lr_r=0.015,
        )
        if nmi_s > best_c[2]:
            best_c = (tb, rb, nmi_s)

    # Fine 2mm refinement
    t_fin, r_fin, _ = _run_stage(stride=2, init_t=best_c[0], init_r=best_c[1], steps=65, lr_t=0.12, lr_r=0.005)
    return t_fin, r_fin


def detect_misalignment(
    arr: np.ndarray,
    bundle: dict[str, Any],
) -> dict[str, Any]:
    """Detect if a single modality is rigidly misaligned using 2mm pairwise NMI stats."""
    pw = compute_pairwise_nmi_2mm(arr)
    nmis = pw["nmis"]
    present = pw["present"]
    nmi_stats = bundle["nmi_stats"]

    pair_z: dict[str, float] = {}
    for _, _, pname in _PAIR_LIST:
        val = nmis[pname]
        if np.isfinite(val):
            st = nmi_stats[pname]
            pair_z[pname] = float((val - st["median"]) / max(st["robust_sd"], 1e-6))
        else:
            pair_z[pname] = float("nan")

    # Score each present channel by how much its 3 pairs drop compared to pairs NOT containing it
    chan_scores: list[dict[str, Any]] = []
    for c in range(4):
        if not present[c]:
            chan_scores.append({"idx": c, "z_in": 0.0, "z_out": 0.0, "isolation_drop": 0.0, "min_z": 0.0})
            continue
        z_in = [pair_z[pn] for a, b, pn in _PAIR_LIST if (a == c or b == c) and np.isfinite(pair_z[pn])]
        z_out = [pair_z[pn] for a, b, pn in _PAIR_LIST if (a != c and b != c) and np.isfinite(pair_z[pn])]
        m_in = float(np.mean(z_in)) if z_in else 0.0
        m_out = float(np.mean(z_out)) if z_out else 0.0
        min_z = float(np.min(z_in)) if z_in else 0.0
        # Isolation score: negative m_in while remaining modalities stay well aligned (m_out near >= -2)
        chan_scores.append(
            {
                "idx": c,
                "modality": MODALITIES[c],
                "z_in": round(m_in, 3),
                "z_out": round(m_out, 3),
                "isolation_drop": round(m_out - m_in, 3),
                "min_z": round(min_z, 3),
            }
        )

    best_cand = max(chan_scores, key=lambda d: (d["isolation_drop"], -d["z_in"]))
    trig_z = float(bundle.get("misalign_zin_thr", -0.55))
    trig_iso = float(bundle.get("misalign_iso_thr", 0.35))
    flagged = bool(
        best_cand["z_in"] < trig_z
        and best_cand["isolation_drop"] > trig_iso
        and best_cand["z_out"] > -2.5
    )

    # Pick reference channel: prefer T1n (0) for T1c/T2w, or T2w (2) for T2f/T1n
    c_idx = int(best_cand["idx"])
    pref = [0, 2, 3, 1] if c_idx != 0 else [2, 3, 1]
    ref_idx = next((r for r in pref if r != c_idx and present[r]), 0)

    return {
        "nmis": {k: (round(v, 5) if np.isfinite(v) else None) for k, v in nmis.items()},
        "pair_z": {k: (round(v, 3) if np.isfinite(v) else None) for k, v in pair_z.items()},
        "candidate_channel": c_idx,
        "candidate_modality": MODALITIES[c_idx],
        "ref_channel": ref_idx,
        "ref_modality": MODALITIES[ref_idx],
        "z_in": best_cand["z_in"],
        "z_out": best_cand["z_out"],
        "isolation_drop": best_cand["isolation_drop"],
        "flagged": flagged,
    }


def repair_misalignment(
    arr: np.ndarray,
    bundle: dict[str, Any],
    device: str | torch.device = "cuda",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect single-modality rigid misalignment and repair via NMI registration + single full-res resample."""
    det = detect_misalignment(arr, bundle)
    if not det["flagged"]:
        return arr, {**det, "applied": False, "message": "Inter-modality NMI within calibrated norms."}

    c_idx = int(det["candidate_channel"])
    ref_idx = int(det["ref_channel"])
    b_any = np.any(arr != 0.0, axis=0)
    b2 = b_any[::2, ::2, ::2]
    pre_nmi = float(_nmi_2d(arr[c_idx, ::2, ::2, ::2][b2], arr[ref_idx, ::2, ::2, ::2][b2], bins=48))

    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    t_est, r_est = _optimize_rigid_nmi(arr[c_idx], arr[ref_idx], b_any, device=dev)

    # Convert (t, r) to scipy.ndimage.affine_transform matching x_src = R.T @ (y - center - t) + center
    rx, ry, rz = (float(r_est[0]), float(r_est[1]), float(r_est[2]))
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    r_mat = rot_z @ rot_y @ rot_x
    center = (np.array(arr.shape[1:], dtype=np.float64) - 1.0) / 2.0
    m_mat = r_mat.T
    offset = center - m_mat @ (center + t_est.astype(np.float64))

    # Resample once at full resolution (order=3 avoids clean-blur inflation; clamp >=0 if input non-negative)
    aligned = ndimage.affine_transform(
        arr[c_idx],
        matrix=m_mat,
        offset=offset,
        order=3,
        mode="constant",
        cval=0.0,
    ).astype(np.float32)
    if float(arr[c_idx].min()) >= 0.0:
        aligned = np.maximum(aligned, 0.0)
    aligned[~b_any] = 0.0

    post_nmi = float(_nmi_2d(aligned[::2, ::2, ::2][b2], arr[ref_idx, ::2, ::2, ::2][b2], bins=48))
    delta_nmi = post_nmi - pre_nmi
    gain_thr = float(bundle.get("misalign_nmi_gain_thr", 0.014))
    shift_norm = float(np.linalg.norm(t_est))
    rot_norm_deg = float(np.rad2deg(np.linalg.norm(r_est)))
    non_trivial_motion = bool(shift_norm >= 0.85 or rot_norm_deg >= 1.0)

    if delta_nmi < gain_thr or not non_trivial_motion:
        return arr, {
            **det,
            "applied": False,
            "pre_nmi": round(pre_nmi, 5),
            "post_nmi": round(post_nmi, 5),
            "delta_nmi": round(delta_nmi, 5),
            "est_shift_mm": [round(float(v), 2) for v in t_est],
            "est_rot_deg": [round(float(np.rad2deg(v)), 2) for v in r_est],
            "message": f"Registration gate not met (dNMI={delta_nmi:+.4f}, |t|={shift_norm:.2f}mm, |r|={rot_norm_deg:.2f}deg); kept original {MODALITIES[c_idx]}.",
        }

    out = arr.copy()
    out[c_idx] = aligned
    return out, {
        **det,
        "applied": True,
        "pre_nmi": round(pre_nmi, 5),
        "post_nmi": round(post_nmi, 5),
        "delta_nmi": round(delta_nmi, 5),
        "est_shift_mm": [round(float(v), 2) for v in t_est],
        "est_rot_deg": [round(float(np.rad2deg(v)), 2) for v in r_est],
        "message": (
            f"auto-corrected misalignment on {MODALITIES[c_idx]} -> {MODALITIES[ref_idx]} "
            f"(NMI {pre_nmi:.4f}->{post_nmi:.4f} [{delta_nmi:+.4f}], "
            f"t={[round(float(v), 1) for v in t_est]}mm, rot={[round(float(np.rad2deg(v)), 1) for v in r_est]}deg)"
        ),
    }


# ---------------------------------------------------------------------------
# Unified Repair Entrypoint & Bundle Fitting on 503 Train Cases
# ---------------------------------------------------------------------------

def repair_case(
    arr: np.ndarray,
    header_info: dict[str, Any] | None,
    bundle: dict[str, Any],
    device: str | torch.device = "cuda",
) -> tuple[np.ndarray, dict[str, Any] | None, dict[str, Any]]:
    """Run orientation audit/fix -> sequence unswap -> (post-swap orientation check if needed) -> NMI realignment."""
    t0 = time.perf_counter()
    aud0 = audit_orientation(arr, header_info, bundle)
    if (
        aud0["header_lps_transform"] is None
        and aud0["non_id_gross_fix"]
        and float(aud0.get("id_corr", 1.0)) < 0.40
    ):
        cand_unswapped, cand_seq_log = repair_sequence(arr, bundle)
        if cand_seq_log["applied"]:
            aud_after = audit_orientation(cand_unswapped, header_info, bundle)
            if float(aud_after.get("id_corr", -1.0)) > float(aud0.get("best_corr", 0.0)) + 0.05:
                cur_arr, cur_hdr, ori_log = repair_orientation(cand_unswapped, header_info, bundle)
                seq_log = cand_seq_log
                cur_arr, mis_log = repair_misalignment(cur_arr, bundle, device=device)
                actions = ([ori_log["message"]] if ori_log["applied"] else []) + [seq_log["message"]] + ([mis_log["message"]] if mis_log["applied"] else [])
                return cur_arr, cur_hdr, {
                    "orientation": ori_log,
                    "sequence": seq_log,
                    "misalignment": mis_log,
                    "actions": actions,
                    "any_applied": bool(actions),
                    "repair_sec": round(time.perf_counter() - t0, 3),
                }

    cur_arr, cur_hdr, ori_log = repair_orientation(arr, header_info, bundle)
    cur_arr, seq_log = repair_sequence(cur_arr, bundle)
    if seq_log["applied"] and float(ori_log.get("id_corr", 1.0)) < 0.35:
        cur_arr, cur_hdr, ori_log2 = repair_orientation(cur_arr, cur_hdr, bundle)
        if ori_log2["applied"]:
            ori_log = ori_log2
    cur_arr, mis_log = repair_misalignment(cur_arr, bundle, device=device)

    actions: list[str] = []
    if ori_log["applied"]:
        actions.append(ori_log["message"])
    if seq_log["applied"]:
        actions.append(seq_log["message"])
    if mis_log["applied"]:
        actions.append(mis_log["message"])

    log = {
        "orientation": ori_log,
        "sequence": seq_log,
        "misalignment": mis_log,
        "actions": actions,
        "any_applied": bool(actions),
        "repair_sec": round(time.perf_counter() - t0, 3),
    }
    return cur_arr, cur_hdr, log


def load_repair_bundle(path: str | Path = "runs/repair/repair_bundle.pkl") -> dict[str, Any]:
    with open(path, "rb") as f:
        return pickle.load(f)


def _fit_pass1_worker(task: tuple[str, str]) -> tuple[str, np.ndarray, np.ndarray, dict[str, Any]]:
    data_root, cid = task
    arr, _ = load_raw_case_any(data_root, cid)
    b4 = np.any(arr[:, ::4, ::4, ::4] != 0.0, axis=0)
    z4 = np.zeros((4, *b4.shape), dtype=np.float32)
    if int(b4.sum()) > 50:
        for c in range(4):
            vb = arr[c, ::4, ::4, ::4][b4]
            z4[c, b4] = (vb - float(vb.mean())) / max(float(vb.std()), 1e-6)
    pw = compute_pairwise_nmi_2mm(arr)
    return cid, z4, b4, pw["nmis"]


_W_BUNDLE: dict[str, Any] = {}


def _init_fit_p2(tmpl_4mm: np.ndarray, prior_4mm: np.ndarray) -> None:
    _W_BUNDLE["tmpl_4mm"] = tmpl_4mm
    _W_BUNDLE["prior_4mm"] = prior_4mm


def _fit_pass2_worker(task: tuple[str, str]) -> dict[str, Any]:
    data_root, cid = task
    arr, _ = load_raw_case_any(data_root, cid)
    tmpl = _W_BUNDLE["tmpl_4mm"]
    prior = _W_BUNDLE["prior_4mm"]

    seq_f, _ = extract_seq_channel_features(arr, tmpl, prior)
    lr_clean = extract_lr_asymmetry_features(arr, tmpl, prior)
    arr_flip = _apply_orient_fullres(arr, (0, 1, 2), (True, False, False))
    lr_flip = extract_lr_asymmetry_features(arr_flip, tmpl, prior)
    return {"cid": cid, "seq_f": seq_f, "lr_clean": lr_clean, "lr_flip": lr_flip}


def fit_repair_bundle(
    data_root: str | Path = "participants/participants",
    splits_json: str | Path = "runs/guard/guard_splits.json",
    out_dir: str | Path = "runs/repair",
    n_workers: int = 4,
) -> dict[str, Any]:
    """Fit 4mm canonical templates, seq classifier, LR asymmetry classifier, and 2mm NMI stats on train_503."""
    t0 = time.perf_counter()
    splits = json.loads(Path(splits_json).read_text(encoding="utf-8"))
    train_ids = sorted(splits["train_503"])
    print(f"Fitting repair bundle on {len(train_ids)} train cases (val_69 strictly held out)...", flush=True)

    # Pass 1: compute 4mm template & 2mm NMI baseline stats
    tasks = [(str(data_root), cid) for cid in train_ids]
    z4_sum = None
    b4_sum = None
    nmi_rows: list[dict[str, float]] = []
    with mp.Pool(processes=n_workers, maxtasksperchild=20) as pool:
        for _, z4, b4, nmis in pool.imap_unordered(_fit_pass1_worker, tasks):
            if z4_sum is None:
                z4_sum = z4.astype(np.float64)
                b4_sum = b4.astype(np.float64)
            else:
                z4_sum += z4
                b4_sum += b4
            nmi_rows.append(nmis)

    assert z4_sum is not None and b4_sum is not None
    prior_4mm = (b4_sum / float(len(train_ids))).astype(np.float32)
    tmpl_4mm = (z4_sum / float(len(train_ids))).astype(np.float32)

    nmi_stats: dict[str, dict[str, float]] = {}
    for _, _, pname in _PAIR_LIST:
        vals = np.array([r[pname] for r in nmi_rows if np.isfinite(r[pname])], dtype=np.float64)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        nmi_stats[pname] = {
            "median": med,
            "mad": mad,
            "robust_sd": max(1.4826 * mad, 1e-6),
            "p005": float(np.percentile(vals, 0.5)),
            "p01": float(np.percentile(vals, 1.0)),
            "min": float(vals.min()),
            "max": float(vals.max()),
        }
    print(f"Pass 1 done in {time.perf_counter() - t0:.1f}s", flush=True)

    # Pass 2: extract seq features + LR asymmetry features (clean vs flip_lr)
    t1 = time.perf_counter()
    with mp.Pool(processes=n_workers, initializer=_init_fit_p2, initargs=(tmpl_4mm, prior_4mm), maxtasksperchild=20) as pool:
        rows = list(pool.imap_unordered(_fit_pass2_worker, tasks))
    rows.sort(key=lambda r: r["cid"])

    X_seq = np.concatenate([r["seq_f"] for r in rows], axis=0)
    y_seq = np.tile(np.arange(4, dtype=np.int64), len(rows))
    case_groups = np.repeat(np.arange(len(rows)), 4)

    # 5-fold case-stratified OOF CV to measure seq accuracy and calibrate margin threshold (<2% clean FA)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_probs = np.zeros((len(rows), 4, 4), dtype=np.float64)
    for tr_c, va_c in skf.split(np.zeros(len(rows)), np.zeros(len(rows))):
        tr_mask = np.isin(case_groups, tr_c)
        clf_cv = Pipeline([
            ("scaler", StandardScaler()),
            ("hgb", HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.07, l2_regularization=1.0, random_state=SEED)),
        ])
        clf_cv.fit(X_seq[tr_mask], y_seq[tr_mask])
        for ci in va_c:
            oof_probs[ci] = clf_cv.predict_proba(rows[ci]["seq_f"])

    # Compute OOF channel accuracy and clean non-identity margins
    oof_preds = oof_probs.argmax(axis=2)
    oof_acc = float(np.mean(oof_preds == np.arange(4)[None, :]))
    clean_margins = []
    for ci in range(len(rows)):
        log_p = np.log(np.clip(oof_probs[ci], 1e-6, 1.0))
        ri, c_ind = linear_sum_assignment(-log_p)
        if list(c_ind) != [0, 1, 2, 3]:
            clean_margins.append(float(np.sum(log_p[ri, c_ind]) - np.trace(log_p)))
    max_clean_m = max(clean_margins) if clean_margins else 0.0
    seq_margin_thr = float(max(2.0, max_clean_m + 0.5))

    seq_clf = Pipeline([
        ("scaler", StandardScaler()),
        ("hgb", HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.07, l2_regularization=1.0, random_state=SEED)),
    ])
    seq_clf.fit(X_seq, y_seq)

    # Fit LR asymmetry logistic regression with OOF threshold calibration (< 1% clean FA on train_503)
    X_lr_c = np.stack([r["lr_clean"] for r in rows], axis=0)
    X_lr_f = np.stack([r["lr_flip"] for r in rows], axis=0)
    oof_lr_c = np.zeros(len(rows), dtype=np.float64)
    oof_lr_f = np.zeros(len(rows), dtype=np.float64)
    for tr_c, va_c in skf.split(np.zeros(len(rows)), np.zeros(len(rows))):
        Xtr = np.concatenate([X_lr_c[tr_c], X_lr_f[tr_c]], axis=0)
        ytr = np.concatenate([np.zeros(len(tr_c), dtype=int), np.ones(len(tr_c), dtype=int)])
        lr_cv = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(C=0.5, max_iter=1000, random_state=SEED))])
        lr_cv.fit(Xtr, ytr)
        oof_lr_c[va_c] = lr_cv.predict_proba(X_lr_c[va_c])[:, 1]
        oof_lr_f[va_c] = lr_cv.predict_proba(X_lr_f[va_c])[:, 1]

    # Calibrate lr_prob_thr strictly below 1.2% OOF clean false alarm (p99 of clean OOF flip probs)
    lr_prob_thr = float(max(0.75, min(0.98, np.percentile(oof_lr_c, 99.0) + 0.01)))
    lr_det_oof = float(np.mean(oof_lr_f > lr_prob_thr))
    lr_fa_oof = float(np.mean(oof_lr_c > lr_prob_thr))

    lr_clf = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(C=0.5, max_iter=1000, random_state=SEED))])
    lr_clf.fit(
        np.concatenate([X_lr_c, X_lr_f], axis=0),
        np.concatenate([np.zeros(len(rows), dtype=int), np.ones(len(rows), dtype=int)]),
    )

    bundle: dict[str, Any] = {
        "seed": SEED,
        "n_train": len(train_ids),
        "tmpl_4mm": tmpl_4mm,
        "prior_4mm": prior_4mm,
        "seq_clf": seq_clf,
        "seq_margin_thr": seq_margin_thr,
        "lr_clf": lr_clf,
        "lr_prob_thr": lr_prob_thr,
        "orient_margin_thr": 0.08,
        "nmi_stats": nmi_stats,
        "misalign_zin_thr": -0.55,
        "misalign_iso_thr": 0.35,
        "misalign_nmi_gain_thr": 0.014,
        "cv_summary": {
            "seq_oof_channel_acc": round(oof_acc, 5),
            "seq_oof_non_id_clean_count": len(clean_margins),
            "seq_oof_max_clean_margin": round(max_clean_m, 4),
            "seq_margin_thr": round(seq_margin_thr, 4),
            "lr_oof_fa_at_thr": round(lr_fa_oof, 4),
            "lr_oof_det_at_thr": round(lr_det_oof, 4),
            "lr_prob_thr": round(lr_prob_thr, 4),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
    }

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    with open(out_p / "repair_bundle.pkl", "wb") as f:
        pickle.dump(bundle, f)
    (out_p / "repair_cv_summary.json").write_text(
        json.dumps({"cv_summary": bundle["cv_summary"], "nmi_stats": nmi_stats}, indent=2),
        encoding="utf-8",
    )
    print(f"Pass 2 + CV done in {time.perf_counter() - t1:.1f}s | CV summary: {bundle['cv_summary']}", flush=True)
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit or test the QA auto-repair bundle.")
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--data-root", default="participants/participants")
    parser.add_argument("--splits-json", default="runs/guard/guard_splits.json")
    parser.add_argument("--out-dir", default="runs/repair")
    parser.add_argument("--n-workers", type=int, default=4)
    args = parser.parse_args()
    if args.fit:
        fit_repair_bundle(args.data_root, args.splits_json, args.out_dir, args.n_workers)


if __name__ == "__main__":
    main()
