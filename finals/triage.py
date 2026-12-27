"""Automated MRI quality-control triage and medical diagnostic reporting."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

MODALITIES: tuple[str, ...] = ("t1n", "t1c", "t2w", "t2f")
EXPECTED_SHAPE: tuple[int, ...] = (4, 240, 240, 155)
_STRUCT_6 = ndimage.generate_binary_structure(3, 1)

_MEDICAL_MEANINGS: dict[str, str] = {
    "geometry": (
        "Non-standard volume geometry, voxel spacing, NaN/Inf, or spatial orientation breaks anatomical "
        "alignment and causes severe segmentation failure or flipped laterality."
    ),
    "dead_flat": (
        "Missing or constant MRI sequence removes essential tissue contrast "
        "(e.g., T1c loss hides enhancing tumour; FLAIR/T2 loss hides peritumoral edema)."
    ),
    "brain_mask": (
        "Abnormal intracranial volume or bounding-box aspect indicates failed brain extraction, "
        "field-of-view truncation, or axis transposition."
    ),
    "skull_residue": (
        "Bright extracranial rim outside the brain mask indicates incomplete skull stripping; "
        "scalp/fat hyperintensity mimics tumour enhancement or edema."
    ),
    "intensity_scale": (
        "Extreme intensity scaling, offset, clipping, or negative values distort post-contrast "
        "and FLAIR signal distributions outside scanner norms."
    ),
    "blur": (
        "Loss of high-frequency edge sharpness blurs the tumour core / enhancing rim boundary "
        "and reduces boundary precision (HD95)."
    ),
    "low_resolution": (
        "Anisotropic thick-slice blur along Z degrades 3D spatial continuity and masks small "
        "satellite lesions."
    ),
    "motion_ghost": (
        "Phase-encode motion ringing/ghosting smears cortical and enhancing structures across slices "
        "and induces false-positive predictions."
    ),
    "bias_field": (
        "Strong low-frequency B1 inhomogeneity creates artificial regional brightness gradients that "
        "confuse edema vs normal white matter."
    ),
    "noise": (
        "Low SNR Rician noise obscures subtle necrotic boundaries and triggers fragmented "
        "false-positive voxels."
    ),
    "alignment": (
        "Inter-modality spatial misalignment breaks voxelwise correspondence between T1c enhancement, "
        "T1n anatomy, and T2-FLAIR edema."
    ),
    "modality_mixup": (
        "Channel contrast matches a different MRI sequence (e.g., swapped T1n/T1c or T2w/FLAIR), "
        "inverting tumour sub-compartment semantics."
    ),
    "atlas_orientation": (
        "Low correlation with the canonical LPS brain atlas indicates flipped AP/SI orientation "
        "or axis transposition despite intact shape."
    ),
}


def load_raw_case(
    data_root: str | Path,
    case_id: str,
    split: str = "train",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load all 4 raw NIfTI modalities [4,D,H,W] float32 plus geometry header metadata."""
    subdir = "train" if split == "train" else "test_inputs"
    case_dir = Path(data_root) / subdir / case_id
    arrs: list[np.ndarray] = []
    shapes: list[tuple[int, ...]] = []
    spacings: list[tuple[float, ...]] = []
    affines: list[np.ndarray] = []
    axcodes: list[tuple[str, ...]] = []
    dtypes: list[str] = []

    for m in MODALITIES:
        p = case_dir / f"{case_id}_{m}.nii.gz"
        img = nib.load(str(p))
        shapes.append(tuple(int(v) for v in img.shape))
        spacings.append(tuple(round(float(v), 4) for v in img.header.get_zooms()[:3]))
        aff = np.asarray(img.affine, dtype=np.float64)
        affines.append(aff)
        axcodes.append(tuple(str(x) for x in nib.aff2axcodes(aff)))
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
        "dtypes": dtypes,
    }
    return stacked, header_info


def _nmi_2d(a: np.ndarray, b: np.ndarray, bins: int = 48) -> float:
    """Compute normalized mutual information (H(a)+H(b))/H(a,b) on 1D brain samples."""
    if a.size < 100 or b.size < 100:
        return 1.0
    a_lo, a_hi = np.percentile(a, [0.5, 99.5])
    b_lo, b_hi = np.percentile(b, [0.5, 99.5])
    if a_hi - a_lo < 1e-8 or b_hi - b_lo < 1e-8:
        return 1.0
    ac = np.clip(a, a_lo, a_hi)
    bc = np.clip(b, b_lo, b_hi)
    h2d, _, _ = np.histogram2d(ac, bc, bins=bins)
    tot = float(h2d.sum())
    if tot <= 0.0:
        return 1.0
    pxy = h2d / tot
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    hx = float(-np.sum(px[px > 0] * np.log2(px[px > 0])))
    hy = float(-np.sum(py[py > 0] * np.log2(py[py > 0])))
    hxy = float(-np.sum(pxy[pxy > 0] * np.log2(pxy[pxy > 0])))
    if hxy <= 1e-12:
        return 1.0
    return float((hx + hy) / hxy)


def _extract_features(
    arr: np.ndarray,
    atlas_prior_4mm: np.ndarray | None = None,
    atlas_tmpl_4mm: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract fast CPU QC metrics from a [4,D,H,W] float32 array."""
    feats: dict[str, Any] = {}
    brain_full = np.any(arr != 0.0, axis=0)
    n_brain = int(brain_full.sum())
    feats["brain_vol_frac"] = float(n_brain) / float(brain_full.size)

    if n_brain < 1000:
        feats["empty_brain"] = True
        return feats
    feats["empty_brain"] = False

    ax0 = np.flatnonzero(brain_full.any(axis=(1, 2)))
    ax1 = np.flatnonzero(brain_full.any(axis=(0, 2)))
    ax2 = np.flatnonzero(brain_full.any(axis=(0, 1)))
    x0, x1 = int(ax0[0]), int(ax0[-1]) + 1
    y0, y1 = int(ax1[0]), int(ax1[-1]) + 1
    z0, z1 = int(ax2[0]), int(ax2[-1]) + 1
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    feats["bbox_dx"] = float(dx)
    feats["bbox_dy"] = float(dy)
    feats["bbox_dz"] = float(dz)
    feats["bbox_dy_minus_dx"] = float(dy - dx)

    # 4mm full-space z-scored maps for atlas template correlation & skull envelope
    arr4 = arr[:, ::4, ::4, ::4]
    b4 = np.any(arr4 != 0.0, axis=0)
    z4_channels = np.zeros_like(arr4, dtype=np.float32)
    for c in range(4):
        v4_b = arr4[c, b4]
        z4_channels[c, b4] = (v4_b - float(v4_b.mean())) / max(float(v4_b.std()), 1e-6)

    # Crop to padded brain bbox (+4 margin) for ~2-3x faster 1mm and 2mm ops
    px0, px1 = max(0, x0 - 4), min(arr.shape[1], x1 + 4)
    py0, py1 = max(0, y0 - 4), min(arr.shape[2], y1 + 4)
    pz0, pz1 = max(0, z0 - 4), min(arr.shape[3], z1 + 4)
    crop = arr[:, px0:px1, py0:py1, pz0:pz1]
    brain = brain_full[px0:px1, py0:py1, pz0:pz1]

    er = ndimage.binary_erosion(brain, structure=_STRUCT_6, iterations=2)
    if int(er.sum()) < 1000:
        er = brain
    er_mid = er[1:-1, 1:-1, 1:-1]
    n_er = max(int(er_mid.sum()), 1)

    # 1mm outer 2mm shell for skull_residue rim brightness
    rim_1mm = brain & (~er)
    inner_1mm = ndimage.binary_erosion(brain, structure=_STRUCT_6, iterations=4)
    if int(inner_1mm.sum()) < 500:
        inner_1mm = er

    # 2mm cropped arrays for bias field, ghost margin, NMI, and edge alignment
    arr2 = crop[:, ::2, ::2, ::2]
    b2 = brain[::2, ::2, ::2]
    er2 = ndimage.binary_erosion(b2, structure=_STRUCT_6, iterations=2)
    if int(er2.sum()) < 100:
        er2 = b2
    margin_2 = ndimage.binary_dilation(b2, structure=_STRUCT_6, iterations=4) & (~b2)

    rim_med_ratios: list[float] = []
    grad_mags_2: list[np.ndarray] = []
    slice_aniso_vals: list[float] = []

    for c, m in enumerate(MODALITIES):
        vol = crop[c]
        vb = vol[brain]
        nz_frac = float(np.mean(vb != 0.0))
        mean_b = float(vb.mean())
        std_b = float(vb.std())
        vb_sub = vb[::2] if vb.size > 4000 else vb
        p25, med_b, p75, p99, p995 = (float(x) for x in np.percentile(vb_sub, [25.0, 50.0, 75.0, 99.0, 99.5]))
        iqr = max(p75 - p25, 1e-6)
        vmax = float(vb.max())
        neg_frac = float(np.mean(vb < -1e-5))
        sat_frac = float(np.mean(vb >= 0.999 * vmax)) if vmax > 0 else 0.0

        feats[f"nz_frac_{m}"] = nz_frac
        feats[f"std_norm_{m}"] = std_b / max(abs(mean_b), 1e-6)
        feats[f"log10_med_{m}"] = float(np.log10(max(abs(med_b), 1e-3)))
        feats[f"log10_p99_{m}"] = float(np.log10(max(abs(p99), 1e-3)))
        feats[f"dyn_range_{m}"] = float(p99 / max(abs(med_b), 1e-3))
        feats[f"tail_p995_med_{m}"] = float(p995 / max(abs(med_b), 1e-3))
        feats[f"neg_frac_{m}"] = neg_frac
        feats[f"sat_frac_{m}"] = sat_frac

        if np.any(rim_1mm) and np.any(inner_1mm):
            r_vals = vol[rim_1mm]
            i_vals = vol[inner_1mm]
            r_med = float(np.median(r_vals[::2] if r_vals.size > 2000 else r_vals))
            i_med = max(abs(float(np.median(i_vals[::2] if i_vals.size > 2000 else i_vals))), 1e-6)
            rim_med_ratios.append(r_med / i_med)

        # Fast 3D central differences inside eroded interior brain
        c_mid = vol[1:-1, 1:-1, 1:-1]
        dx1 = np.abs(vol[2:, 1:-1, 1:-1] - vol[:-2, 1:-1, 1:-1]) * 0.5
        dy1 = np.abs(vol[1:-1, 2:, 1:-1] - vol[1:-1, :-2, 1:-1]) * 0.5
        dz1 = np.abs(vol[1:-1, 1:-1, 2:] - vol[1:-1, 1:-1, :-2]) * 0.5

        mdx = float(np.sum(dx1, where=er_mid)) / float(n_er) / iqr
        mdy = float(np.sum(dy1, where=er_mid)) / float(n_er) / iqr
        mdz = float(np.sum(dz1, where=er_mid)) / float(n_er) / iqr
        feats[f"sharpness_{m}"] = float((mdx + mdy + mdz) / 3.0)
        sa = float(mdz / (0.5 * (mdx + mdy) + 1e-8))
        feats[f"slice_aniso_z_{m}"] = sa
        slice_aniso_vals.append(sa)

        d2x = np.abs(vol[2:, 1:-1, 1:-1] - 2.0 * c_mid + vol[:-2, 1:-1, 1:-1])
        d2y = np.abs(vol[1:-1, 2:, 1:-1] - 2.0 * c_mid + vol[1:-1, :-2, 1:-1])
        md2x = float(np.sum(d2x, where=er_mid)) / float(n_er) / iqr
        md2y = float(np.sum(d2y, where=er_mid)) / float(n_er) / iqr
        feats[f"ring_ratio_{m}"] = float(max(md2x / (mdx + 1e-8), md2y / (mdy + 1e-8)))

        lap = (
            6.0 * c_mid
            - vol[2:, 1:-1, 1:-1]
            - vol[:-2, 1:-1, 1:-1]
            - vol[1:-1, 2:, 1:-1]
            - vol[1:-1, :-2, 1:-1]
            - vol[1:-1, 1:-1, 2:]
            - vol[1:-1, 1:-1, :-2]
        )
        lap_vals = lap[er_mid]
        lap_sub = lap_vals[::2] if lap_vals.size > 4000 else lap_vals
        lap_med = float(np.median(lap_sub))
        mad_lap = float(np.median(np.abs(lap_sub - lap_med)))
        sigma_est = mad_lap / (0.67448975 * np.sqrt(42.0))
        feats[f"noise_rel_{m}"] = float(sigma_est / iqr)

        v2 = arr2[c]
        if np.any(margin_2):
            feats[f"bg_ghost_{m}"] = float(np.mean(np.abs(v2[margin_2]))) / iqr
        else:
            feats[f"bg_ghost_{m}"] = 0.0

        # 2mm in-plane gradient magnitude for edge alignment checks
        gx2 = np.abs(v2[2:, 1:-1, 1:-1] - v2[:-2, 1:-1, 1:-1])
        gy2 = np.abs(v2[1:-1, 2:, 1:-1] - v2[1:-1, :-2, 1:-1])
        gz2 = np.abs(v2[1:-1, 1:-1, 2:] - v2[1:-1, 1:-1, :-2])
        grad_mags_2.append((gx2 + gy2 + gz2).astype(np.float32))

        # Low-frequency bias field (20 mm sigma = 10.0 voxels at 2mm)
        pos2 = b2 & (v2 > 1e-5)
        if int(pos2.sum()) > 100 and int(er2.sum()) > 50:
            log_v = np.zeros_like(v2, dtype=np.float32)
            log_v[pos2] = np.log(v2[pos2])
            num = ndimage.gaussian_filter(log_v, sigma=10.0, mode="constant", cval=0.0)
            den = ndimage.gaussian_filter(pos2.astype(np.float32), sigma=10.0, mode="constant", cval=0.0)
            smooth_log = num / np.maximum(den, 1e-5)
            feats[f"bias_cv_{m}"] = float(np.std(smooth_log[er2]))
        else:
            feats[f"bias_cv_{m}"] = 0.0

    feats["mean_slice_aniso_z"] = float(np.mean(slice_aniso_vals)) if slice_aniso_vals else 1.0
    feats["max_slice_aniso_z"] = float(np.max(slice_aniso_vals)) if slice_aniso_vals else 1.0
    feats["rim_1mm_max_ratio"] = float(max(rim_med_ratios)) if rim_med_ratios else 0.0
    feats["t1c_t1n_tail_ratio"] = float(
        feats["tail_p995_med_t1c"] / max(feats["tail_p995_med_t1n"], 1e-6)
    )

    # T1n-T1c vs T1n-T2f similarity check (catches T1c <-> T2f swaps cleanly)
    if np.any(b2):
        v0_b = arr2[0, b2]
        v1_b = arr2[1, b2]
        v3_b = arr2[3, b2]
        s0 = float(v0_b.std())
        s1 = float(v1_b.std())
        s3 = float(v3_b.std())
        if s0 > 1e-6 and s1 > 1e-6 and s3 > 1e-6:
            z0 = (v0_b - float(v0_b.mean())) / s0
            z1 = (v1_b - float(v1_b.mean())) / s1
            z3 = (v3_b - float(v3_b.mean())) / s3
            c01 = float(np.mean(z0 * z1))
            c03 = float(np.mean(z0 * z3))
            feats["corr_t1n_t1c_minus_t2f"] = c01 - c03
        else:
            feats["corr_t1n_t1c_minus_t2f"] = 0.0
    else:
        feats["corr_t1n_t1c_minus_t2f"] = 0.0

    # Cross-channel scale ratio relative to T1n (or median channel scale)
    med_all_p99 = float(np.median([feats[f"log10_p99_{m}"] for m in MODALITIES]))
    for m in MODALITIES:
        feats[f"scale_rel_med_{m}"] = float(abs(feats[f"log10_p99_{m}"] - med_all_p99))

    # Relative bias field between T1c and T1n (cancels shared anatomy!)
    p0_2 = b2 & (arr2[0] > 1e-5) & (arr2[1] > 1e-5)
    if int(p0_2.sum()) > 100 and int(er2.sum()) > 50:
        lr = np.zeros_like(arr2[0], dtype=np.float32)
        lr[p0_2] = np.log(arr2[1, p0_2] / arr2[0, p0_2])
        num_r = ndimage.gaussian_filter(lr, sigma=10.0, mode="constant", cval=0.0)
        den_r = ndimage.gaussian_filter(p0_2.astype(np.float32), sigma=10.0, mode="constant", cval=0.0)
        sm_r = num_r / np.maximum(den_r, 1e-5)
        feats["bias_rel_t1c_t1n"] = float(np.std(sm_r[er2]))
    else:
        feats["bias_rel_t1c_t1n"] = 0.0

    # Cross-modality NMI and 2mm edge correlation
    er2_mid = er2[1:-1, 1:-1, 1:-1]
    for a_i, b_i, pname in ((0, 1, "t1n_t1c"), (2, 3, "t2w_t2f"), (1, 3, "t1c_t2f")):
        feats[f"nmi_{pname}"] = _nmi_2d(arr2[a_i, b2], arr2[b_i, b2], bins=48)
        if np.any(er2_mid):
            ga = grad_mags_2[a_i][er2_mid]
            gb = grad_mags_2[b_i][er2_mid]
            sa_std = float(ga.std())
            sb_std = float(gb.std())
            if sa_std > 1e-6 and sb_std > 1e-6:
                feats[f"edge_corr_{pname}"] = float(
                    np.mean(((ga - ga.mean()) / sa_std) * ((gb - gb.mean()) / sb_std))
                )
            else:
                feats[f"edge_corr_{pname}"] = 0.0
        else:
            feats[f"edge_corr_{pname}"] = 1.0

    # Atlas-based skull-residue and 4mm template correlations
    if atlas_prior_4mm is not None and atlas_tmpl_4mm is not None and b4.shape == atlas_prior_4mm.shape:
        outside_env = atlas_prior_4mm < 0.02
        feats["outside_atlas_frac"] = float(np.sum(b4 & outside_env)) / max(float(b4.sum()), 1.0)
        tb = atlas_prior_4mm > 0.5
        joint_m = b4 & tb
        if int(joint_m.sum()) > 100:
            corr_mat = np.zeros((4, 4), dtype=np.float64)
            for c in range(4):
                vc = z4_channels[c, joint_m]
                vc = (vc - vc.mean()) / max(float(vc.std()), 1e-6)
                for t in range(4):
                    vt = atlas_tmpl_4mm[t, joint_m]
                    vt = (vt - vt.mean()) / max(float(vt.std()), 1e-6)
                    corr_mat[c, t] = float(np.mean(vc * vt))
            for c, m in enumerate(MODALITIES):
                best_t = int(np.argmax(corr_mat[c]))
                feats[f"tmpl_diag_{m}"] = float(corr_mat[c, c])
                feats[f"tmpl_best_{m}"] = float(best_t)
                feats[f"tmpl_margin_{m}"] = float(corr_mat[c, best_t] - corr_mat[c, c])
            feats["atlas_mean_diag_corr"] = float(np.mean(np.diag(corr_mat)))
    else:
        feats["outside_atlas_frac"] = 0.0
        feats["atlas_mean_diag_corr"] = 1.0

    feats["_z4_sample"] = z4_channels
    feats["_b4_sample"] = b4
    return feats


def _ref_worker(task: tuple[str, str, str]) -> dict[str, Any]:
    data_root, cid, split = task
    arr, _ = load_raw_case(data_root, cid, split=split)
    feats = _extract_features(arr)
    return {"case_id": cid, "feats": feats}


def compute_ref_stats(
    case_ids: list[str],
    data_root: str | Path = "participants/participants",
    out_dir: str | Path = "runs/triage",
    audit_csv: str | Path = "recon/audit/audit_case_table.csv",
    n_workers: int = 4,
) -> dict[str, Any]:
    """Compute reference train distribution stats and 4mm atlas template from train cases."""
    t0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tasks = [(str(data_root), cid, "train") for cid in case_ids]
    rows: list[dict[str, Any]] = []
    z4_sum: np.ndarray | None = None
    b4_sum: np.ndarray | None = None

    if n_workers <= 1:
        outs = [_ref_worker(t) for t in tasks]
    else:
        with mp.Pool(processes=n_workers, maxtasksperchild=15) as pool:
            outs = list(pool.imap_unordered(_ref_worker, tasks))

    z4_list: list[tuple[str, np.ndarray, np.ndarray]] = []
    for o in outs:
        f = o["feats"]
        z4 = f.pop("_z4_sample")
        b4 = f.pop("_b4_sample")
        if z4_sum is None:
            z4_sum = z4.astype(np.float64)
            b4_sum = b4.astype(np.float64)
        else:
            z4_sum += z4
            b4_sum += b4
        f["case_id"] = o["case_id"]
        rows.append(f)
        z4_list.append((o["case_id"], z4, b4))

    assert z4_sum is not None and b4_sum is not None
    n = float(len(outs))
    atlas_prior_4mm = (b4_sum / n).astype(np.float32)
    atlas_tmpl_4mm = (z4_sum / n).astype(np.float32)

    tmpl_npz = out_path / "atlas_template_4mm.npz"
    np.savez_compressed(tmpl_npz, prior_4mm=atlas_prior_4mm, tmpl_4mm=atlas_tmpl_4mm)

    outside = atlas_prior_4mm < 0.02
    tb = atlas_prior_4mm > 0.5
    a_map: dict[str, dict[str, float]] = {}
    for cid, z4, b4 in z4_list:
        out_frac = float(np.sum(b4 & outside)) / max(float(b4.sum()), 1.0)
        jm = b4 & tb
        corr_mat = np.zeros((4, 4), dtype=np.float64)
        for c in range(4):
            v4 = z4[c, jm]
            vc = (v4 - v4.mean()) / max(float(v4.std()), 1e-6)
            for t in range(4):
                vt = atlas_tmpl_4mm[t, jm]
                vt = (vt - vt.mean()) / max(float(vt.std()), 1e-6)
                corr_mat[c, t] = float(np.mean(vc * vt))
        res: dict[str, float] = {
            "outside_atlas_frac": out_frac,
            "atlas_mean_diag_corr": float(np.mean(np.diag(corr_mat))),
        }
        for c, m in enumerate(MODALITIES):
            bt = int(np.argmax(corr_mat[c]))
            res[f"tmpl_diag_{m}"] = float(corr_mat[c, c])
            res[f"tmpl_margin_{m}"] = float(corr_mat[c, bt] - corr_mat[c, c])
        a_map[cid] = res

    for r in rows:
        r.update(a_map[r["case_id"]])

    df = pd.DataFrame(rows)
    df.to_csv(out_path / "ref_train_features.csv", index=False)

    metrics_stats: dict[str, dict[str, float]] = {}
    num_cols = [c for c in df.columns if c not in ("case_id", "empty_brain")]
    for col in num_cols:
        vals = df[col].to_numpy(dtype=np.float64)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        rob_sd = max(1.4826 * mad, 1e-6)
        metrics_stats[col] = {
            "median": med,
            "mad": mad,
            "robust_sd": rob_sd,
            "p01": float(np.percentile(vals, 1.0)),
            "p05": float(np.percentile(vals, 5.0)),
            "p95": float(np.percentile(vals, 95.0)),
            "p99": float(np.percentile(vals, 99.0)),
            "min": float(vals.min()),
            "max": float(vals.max()),
        }

    audit_stats: dict[str, Any] = {}
    audit_p = Path(audit_csv)
    if audit_p.is_file():
        adf = pd.read_csv(audit_p)
        adf_tr = adf[adf["split"] == "train"]
        for m in MODALITIES:
            col_p995 = f"p995_{m}"
            col_ref = f"ref_{m}"
            if col_p995 in adf_tr.columns and col_ref in adf_tr.columns:
                l_ref = np.log10(np.maximum(adf_tr[col_ref].to_numpy(dtype=np.float64), 1e-3))
                l_hi = np.log10(np.maximum(adf_tr[col_p995].to_numpy(dtype=np.float64), 1e-3))
                med_r = float(np.median(l_ref))
                mad_r = float(np.median(np.abs(l_ref - med_r)))
                med_h = float(np.median(l_hi))
                mad_h = float(np.median(np.abs(l_hi - med_h)))
                audit_stats[m] = {
                    "log10_ref_med": med_r,
                    "log10_ref_rob_sd": max(1.4826 * mad_r, 1e-6),
                    "log10_ref_min": float(l_ref.min()),
                    "log10_ref_max": float(l_ref.max()),
                    "log10_p995_med": med_h,
                    "log10_p995_rob_sd": max(1.4826 * mad_h, 1e-6),
                    "log10_p995_min": float(l_hi.min()),
                    "log10_p995_max": float(l_hi.max()),
                }

    payload = {
        "n_cases": len(case_ids),
        "case_ids": sorted(case_ids),
        "atlas_npz_path": str(tmpl_npz),
        "metrics": metrics_stats,
        "audit_train_scale": audit_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    ref_json = out_path / "ref_stats.json"
    with open(ref_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved reference stats ({len(case_ids)} train cases) in {payload['elapsed_sec']}s -> {ref_json}", flush=True)
    return payload


def load_ref_stats(ref_path: str | Path = "runs/triage/ref_stats.json") -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None]:
    """Load ref_stats.json and its companion 4mm atlas template if present."""
    with open(ref_path, "r", encoding="utf-8") as f:
        ref_stats = json.load(f)
    prior_4mm = None
    tmpl_4mm = None
    npz_p = ref_stats.get("atlas_npz_path")
    if npz_p and Path(npz_p).is_file():
        d = np.load(npz_p, allow_pickle=False)
        prior_4mm = d["prior_4mm"]
        tmpl_4mm = d["tmpl_4mm"]
    return ref_stats, prior_4mm, tmpl_4mm


def _rob_z(val: float, stat: dict[str, float]) -> float:
    return float((val - stat["median"]) / max(stat["robust_sd"], 1e-6))


def triage_case(
    arr: np.ndarray,
    header_info: dict[str, Any] | None = None,
    ref_stats: dict[str, Any] | None = None,
    atlas_prior_4mm: np.ndarray | None = None,
    atlas_tmpl_4mm: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run all 10 MRI quality-control checks and return verdict + medical diagnostics."""
    t0 = time.perf_counter()
    if ref_stats is None:
        ref_stats, atlas_prior_4mm, atlas_tmpl_4mm = load_ref_stats()
    elif atlas_prior_4mm is None or atlas_tmpl_4mm is None:
        npz_p = ref_stats.get("atlas_npz_path")
        if npz_p and Path(npz_p).is_file():
            d = np.load(npz_p, allow_pickle=False)
            atlas_prior_4mm = d["prior_4mm"]
            atlas_tmpl_4mm = d["tmpl_4mm"]

    m_stats = ref_stats["metrics"]
    audit_scale = ref_stats.get("audit_train_scale", {})
    checks: list[dict[str, Any]] = []

    def add_check(
        name: str,
        value: Any,
        status: str,
        threshold: Any,
        msg: str,
        med_key: str,
        sev_score: float = 0.0,
    ) -> None:
        checks.append(
            {
                "name": name,
                "value": value,
                "status": status,
                "threshold": threshold,
                "message_plain_english": msg,
                "medical_meaning": _MEDICAL_MEANINGS[med_key],
                "_sev_score": float(sev_score),
            }
        )

    # (a) Geometry & header
    geom_status = "OK"
    geom_msgs: list[str] = []
    if arr.ndim != 4 or arr.shape != EXPECTED_SHAPE:
        geom_status = "FAIL"
        geom_msgs.append(f"Unexpected array shape {tuple(arr.shape)}, expected {EXPECTED_SHAPE}")
    if not np.all(np.isfinite(arr)):
        geom_status = "FAIL"
        geom_msgs.append("Array contains NaN or Inf voxels")
    if header_info is not None:
        if not header_info.get("all_axcodes_equal", True):
            geom_status = "FAIL"
            geom_msgs.append("Modalities within case have inconsistent orientation codes")
        if header_info.get("axcodes") != ["L", "P", "S"]:
            geom_status = "FAIL"
            geom_msgs.append(f"Orientation is {header_info.get('axcodes')}, expected ['L', 'P', 'S']")
        if not header_info.get("all_affines_equal", True):
            geom_status = "FAIL"
            geom_msgs.append("Modalities within case have mismatched affines")
        for sp in header_info.get("spacings", []):
            if not np.allclose(sp, (1.0, 1.0, 1.0), atol=0.05):
                geom_status = "FAIL"
                geom_msgs.append(f"Voxel spacing {sp} deviates from 1.0 mm isotropic")
                break
        for dt in header_info.get("dtypes", []):
            if dt not in ("int16", "float32"):
                if geom_status == "OK":
                    geom_status = "WARN"
                geom_msgs.append(f"Unexpected NIfTI dtype {dt}")
                break

    add_check(
        name="geometry_header",
        value={"shape": list(arr.shape), "finite": bool(np.all(np.isfinite(arr)))},
        status=geom_status,
        threshold="shape=(4,240,240,155), finite, 1mm LPS",
        msg="; ".join(geom_msgs) if geom_msgs else "Volume shape, finiteness, and header geometry valid.",
        med_key="geometry",
        sev_score=100.0 if geom_status == "FAIL" else (10.0 if geom_status == "WARN" else 0.0),
    )

    if arr.ndim != 4 or arr.shape != EXPECTED_SHAPE or not np.all(np.isfinite(arr)):
        return _finalize_verdict(checks, t0)

    feats = _extract_features(arr, atlas_prior_4mm=atlas_prior_4mm, atlas_tmpl_4mm=atlas_tmpl_4mm)
    if feats.get("empty_brain", False):
        add_check(
            name="brain_mask_empty",
            value=0,
            status="FAIL",
            threshold="brain_voxels >= 1000",
            msg="Brain mask is empty or nearly empty.",
            med_key="brain_mask",
            sev_score=100.0,
        )
        return _finalize_verdict(checks, t0)

    # (b) Dead / flat / missing modality
    for m in MODALITIES:
        nz = feats[f"nz_frac_{m}"]
        sn = feats[f"std_norm_{m}"]
        st = "OK"
        msgs = []
        sev = 0.0
        if nz < 0.50:
            st = "FAIL"
            msgs.append(f"{m} is missing/dead ({nz:.1%} nonzero inside brain)")
            sev = 90.0
        elif nz < 0.70:
            st = "WARN"
            msgs.append(f"{m} has large zero region inside brain ({nz:.1%} nonzero)")
            sev = 20.0
        if sn < 1e-4:
            st = "FAIL"
            msgs.append(f"{m} is constant/flat inside brain (norm_std={sn:.2e})")
            sev = max(sev, 90.0)
        add_check(
            name=f"dead_flat_{m}",
            value={"nz_frac": round(nz, 4), "std_norm": round(sn, 6)},
            status=st,
            threshold="nz_frac>=0.70 (FAIL<0.50), std_norm>=1e-4",
            msg="; ".join(msgs) if msgs else f"{m} signal is active and non-constant.",
            med_key="dead_flat",
            sev_score=sev,
        )

    # (c) Brain-mask sanity & skull residue
    bvf = feats["brain_vol_frac"]
    z_bvf = _rob_z(bvf, m_stats["brain_vol_frac"])
    dy_dx = feats["bbox_dy_minus_dx"]
    z_asp = _rob_z(dy_dx, m_stats["bbox_dy_minus_dx"])
    bm_st = "OK"
    bm_msgs = []
    if abs(z_bvf) > 5.0 or dy_dx < 5.0:
        bm_st = "FAIL"
        if abs(z_bvf) > 5.0:
            bm_msgs.append(f"Brain volume fraction {bvf:.3f} extreme (z={z_bvf:+.1f})")
        if dy_dx < 5.0:
            bm_msgs.append(f"Brain bbox aspect dy-dx={dy_dx:.1f}mm invalid (expected AP>LR)")
    elif abs(z_bvf) > 3.8 or z_asp < -3.8:
        bm_st = "WARN"
        bm_msgs.append(f"Brain volume/bbox atypical (bvf={bvf:.3f}, dy-dx={dy_dx:.1f})")
    add_check(
        name="brain_mask_sanity",
        value={"brain_vol_frac": round(bvf, 4), "dy_minus_dx": dy_dx},
        status=bm_st,
        threshold="|z_bvf|<=3.8 (FAIL>5), dy-dx>=5",
        msg="; ".join(bm_msgs) if bm_msgs else "Brain mask volume and bounding box match anatomical norms.",
        med_key="brain_mask",
        sev_score=max(abs(z_bvf), 10.0 if dy_dx < 5.0 else 0.0) if bm_st != "OK" else 0.0,
    )

    out_frac = feats["outside_atlas_frac"]
    rim_1mm = feats["rim_1mm_max_ratio"]
    z_rim = _rob_z(rim_1mm, m_stats["rim_1mm_max_ratio"])
    # Note outside_atlas_frac has median=0, mad=0, p99=0.011, max=0.019 in clean train:
    # use clean envelope ceiling + brain_vol_frac/rim_1mm cross-check
    out_warn = max(0.042, m_stats["outside_atlas_frac"]["max"] + 0.022)
    out_fail = max(0.065, m_stats["outside_atlas_frac"]["max"] + 0.040)
    sk_st = "OK"
    sk_msgs = []
    sk_sev = 0.0
    if out_frac > out_fail or (z_bvf > 3.0 and z_rim > 3.5) or z_rim > 6.0:
        sk_st = "FAIL"
        sk_sev = max(out_frac * 100.0, z_rim, z_bvf)
        sk_msgs.append(f"Extracranial residue (outside_frac={out_frac:.3f}, z_bvf={z_bvf:+.1f}, rim_z={z_rim:+.1f})")
    elif out_frac > out_warn or (z_bvf > 2.2 and z_rim > 2.0):
        sk_st = "WARN"
        sk_sev = max(out_frac * 100.0, z_bvf + z_rim)
        sk_msgs.append(f"Possible skull/scalp residue (outside_frac={out_frac:.3f}, z_bvf={z_bvf:+.1f}, rim_z={z_rim:+.1f})")
    add_check(
        name="skull_residue",
        value={"outside_atlas_frac": round(out_frac, 4), "rim_1mm_max_ratio": round(rim_1mm, 3)},
        status=sk_st,
        threshold=f"outside<={out_warn:.3f}, z_bvf+z_rim calibrated",
        msg="; ".join(sk_msgs) if sk_msgs else "No extracranial scalp/skull residue detected.",
        med_key="skull_residue",
        sev_score=sk_sev,
    )

    # (d) Intensity scale, negative values, saturation, dynamic range, cross-channel scale
    for m in MODALITIES:
        if feats[f"nz_frac_{m}"] < 0.1 or feats[f"std_norm_{m}"] < 1e-4:
            continue
        lp99 = feats[f"log10_p99_{m}"]
        dr = feats[f"dyn_range_{m}"]
        sr = feats[f"scale_rel_med_{m}"]
        neg_f = feats[f"neg_frac_{m}"]
        sat_f = feats[f"sat_frac_{m}"]
        z_dr = abs(_rob_z(dr, m_stats[f"dyn_range_{m}"]))
        z_sr = _rob_z(sr, m_stats[f"scale_rel_med_{m}"])

        sc_info = audit_scale.get(m)
        if sc_info:
            z_sc = abs((lp99 - sc_info["log10_p995_med"]) / sc_info["log10_p995_rob_sd"])
            out_bounds = (lp99 < sc_info["log10_p995_min"] - 0.35) or (lp99 > sc_info["log10_p995_max"] + 0.35)
        else:
            z_sc = abs(_rob_z(lp99, m_stats[f"log10_p99_{m}"]))
            out_bounds = z_sc > 4.5

        st = "OK"
        msgs = []
        sev = 0.0
        if neg_f > 0.05 or sat_f > 0.10 or (out_bounds and z_sc > 5.5) or z_dr > 7.5 or z_sr > 6.0:
            st = "FAIL"
            sev = max(z_sc, z_dr, z_sr, 10.0 if (neg_f > 0.05 or sat_f > 0.10) else 0.0)
        elif neg_f > 0.005 or sat_f > 0.02 or out_bounds or z_dr > 6.2 or z_sr > 4.5:
            st = "WARN"
            sev = max(z_sc, z_dr, z_sr, 4.0)
        if st != "OK":
            msgs.append(
                f"{m} intensity anomaly (log10_p99={lp99:.2f}, rel_scale_z={z_sr:.1f}, dyn_z={z_dr:.1f}, "
                f"neg={neg_f:.3f}, sat={sat_f:.3f})"
            )
        add_check(
            name=f"intensity_scale_{m}",
            value={"log10_p99": round(lp99, 3), "dyn_range": round(dr, 3), "neg_frac": round(neg_f, 4), "sat_frac": round(sat_f, 4)},
            status=st,
            threshold="within train log10 bounds, z_rel<=4.5, |z_dr|<=5.0, neg<=0.005, sat<=0.02",
            msg="; ".join(msgs) if msgs else f"{m} intensity scale and dynamic range are within train bounds.",
            med_key="intensity_scale",
            sev_score=sev,
        )

    # (e) Blur / sharpness & slice-axis low-resolution
    for m in MODALITIES:
        if feats[f"nz_frac_{m}"] < 0.1 or feats[f"std_norm_{m}"] < 1e-4:
            continue
        sh = feats[f"sharpness_{m}"]
        z_sh = _rob_z(sh, m_stats[f"sharpness_{m}"])
        sh_p01 = m_stats[f"sharpness_{m}"]["p01"]
        st = "OK"
        msgs = []
        if z_sh < -5.0 or sh < 0.70 * sh_p01:
            st = "FAIL"
            msgs.append(f"{m} severely blurred (sharpness={sh:.4f}, z={z_sh:.1f})")
        elif z_sh < -3.5 and sh < sh_p01:
            st = "WARN"
            msgs.append(f"{m} blurred (sharpness={sh:.4f}, z={z_sh:.1f})")
        add_check(
            name=f"blur_{m}",
            value=round(sh, 5),
            status=st,
            threshold="z >= -3.5 and >= p01 (FAIL z < -5.0)",
            msg="; ".join(msgs) if msgs else f"{m} edge sharpness normal (z={z_sh:+.1f}).",
            med_key="blur",
            sev_score=-z_sh if st != "OK" else 0.0,
        )

        # Single-channel slice anisotropy uses empirical p01 tail guard (since ~10-15% of clean scans are thick-slice 2D)
        an = feats[f"slice_aniso_z_{m}"]
        z_an = _rob_z(an, m_stats[f"slice_aniso_z_{m}"])
        an_p01 = m_stats[f"slice_aniso_z_{m}"]["p01"]
        st_lr = "OK"
        msgs_lr = []
        if an < 0.75 * an_p01:
            st_lr = "FAIL"
            msgs_lr.append(f"{m} severe thick-slice low resolution along Z (aniso={an:.3f}, p01={an_p01:.3f})")
        elif an < an_p01 * 0.92:
            st_lr = "WARN"
            msgs_lr.append(f"{m} anisotropic Z-blur / thick slices (aniso={an:.3f}, p01={an_p01:.3f})")
        add_check(
            name=f"low_resolution_{m}",
            value=round(an, 4),
            status=st_lr,
            threshold=f">= {0.92 * an_p01:.3f} (0.92*p01)",
            msg="; ".join(msgs_lr) if msgs_lr else f"{m} Z-axis resolution within train norms (aniso={an:.3f}).",
            med_key="low_resolution",
            sev_score=-z_an if st_lr != "OK" else 0.0,
        )

    # Joint 4-channel slice anisotropy catches whole-volume thick-slice scans cleanly
    msa = feats["mean_slice_aniso_z"]
    mxsa = feats["max_slice_aniso_z"]
    z_msa = _rob_z(msa, m_stats["mean_slice_aniso_z"])
    z_mxsa = _rob_z(mxsa, m_stats["max_slice_aniso_z"])
    msa_p01 = m_stats["mean_slice_aniso_z"]["p01"]
    mxsa_p01 = m_stats["max_slice_aniso_z"]["p01"]
    st_msa = "OK"
    msg_msa = f"All-channel Z-isotropy normal (mean={msa:.3f}, max={mxsa:.3f})."
    if msa < 0.85 * msa_p01 or mxsa < 0.90 * mxsa_p01:
        st_msa = "FAIL"
        msg_msa = f"Whole-volume thick-slice acquisition along Z (mean_aniso={msa:.3f}, max_aniso={mxsa:.3f})"
    elif msa < 0.92 * msa_p01 or mxsa < 0.96 * mxsa_p01:
        st_msa = "WARN"
        msg_msa = f"Reduced 4-channel Z-resolution (mean_aniso={msa:.3f}, max_aniso={mxsa:.3f})"
    add_check(
        name="low_resolution_volume",
        value={"mean_aniso": round(msa, 4), "max_aniso": round(mxsa, 4)},
        status=st_msa,
        threshold=f"mean>=0.92*p01 ({0.92*msa_p01:.3f}), max>=0.96*p01 ({0.96*mxsa_p01:.3f})",
        msg=msg_msa,
        med_key="low_resolution",
        sev_score=max(-z_msa, -z_mxsa) if st_msa != "OK" else 0.0,
    )

    # (f) Motion / ghosting (background ghost energy + ringing ratio; no thick-slice d2_aniso FA)
    for m in MODALITIES:
        if feats[f"nz_frac_{m}"] < 0.1 or feats[f"std_norm_{m}"] < 1e-4:
            continue
        bg = feats[f"bg_ghost_{m}"]
        rr = feats[f"ring_ratio_{m}"]
        z_rr = _rob_z(rr, m_stats[f"ring_ratio_{m}"])
        st = "OK"
        msgs = []
        sev = 0.0
        if bg > 0.04 or z_rr > 5.0:
            st = "FAIL"
            sev = max(z_rr, 15.0 if bg > 0.04 else 0.0)
        elif bg > 0.015 or z_rr > 3.8:
            st = "WARN"
            sev = max(z_rr, 5.0 if bg > 0.015 else 0.0)
        if st != "OK":
            msgs.append(f"{m} motion/ringing artifact (bg={bg:.4f}, ring_z={z_rr:.1f})")
        add_check(
            name=f"motion_ghost_{m}",
            value={"bg_ghost": round(bg, 4), "ring_ratio": round(rr, 3)},
            status=st,
            threshold="bg<=0.015, z_ring<=3.8 (FAIL>5.0)",
            msg="; ".join(msgs) if msgs else f"{m} free of motion ringing/ghosting.",
            med_key="motion_ghost",
            sev_score=sev,
        )

    # (g) Bias field (per channel + relative T1c/T1n field)
    for m in MODALITIES:
        if feats[f"nz_frac_{m}"] < 0.1 or feats[f"std_norm_{m}"] < 1e-4:
            continue
        bcv = feats[f"bias_cv_{m}"]
        z_b = _rob_z(bcv, m_stats[f"bias_cv_{m}"])
        st = "OK"
        msgs = []
        if z_b > 5.5:
            st = "FAIL"
            msgs.append(f"{m} strong low-frequency bias field (cv={bcv:.3f}, z={z_b:.1f})")
        elif z_b > 4.0:
            st = "WARN"
            msgs.append(f"{m} moderate bias field inhomogeneity (cv={bcv:.3f}, z={z_b:.1f})")
        add_check(
            name=f"bias_field_{m}",
            value=round(bcv, 4),
            status=st,
            threshold="z <= 4.0 (FAIL > 5.5)",
            msg="; ".join(msgs) if msgs else f"{m} intensity field uniform (cv={bcv:.3f}).",
            med_key="bias_field",
            sev_score=z_b if st != "OK" else 0.0,
        )

    br = feats["bias_rel_t1c_t1n"]
    z_br = _rob_z(br, m_stats["bias_rel_t1c_t1n"])
    st_br = "OK"
    msg_br = f"Relative T1c/T1n low-frequency bias field uniform (cv={br:.3f})."
    if z_br > 5.5:
        st_br = "FAIL"
        msg_br = f"Strong differential T1c/T1n bias field (rel_cv={br:.3f}, z={z_br:.1f})"
    elif z_br > 3.8:
        st_br = "WARN"
        msg_br = f"Differential T1c/T1n bias inhomogeneity (rel_cv={br:.3f}, z={z_br:.1f})"
    add_check(
        name="bias_field_rel_t1c_t1n",
        value=round(br, 4),
        status=st_br,
        threshold="z <= 3.8 (FAIL > 5.5)",
        msg=msg_br,
        med_key="bias_field",
        sev_score=z_br if st_br != "OK" else 0.0,
    )

    # (h) Noise
    for m in MODALITIES:
        if feats[f"nz_frac_{m}"] < 0.1 or feats[f"std_norm_{m}"] < 1e-4:
            continue
        nr = feats[f"noise_rel_{m}"]
        z_n = _rob_z(nr, m_stats[f"noise_rel_{m}"])
        st = "OK"
        msgs = []
        if z_n > 5.5:
            st = "FAIL"
            msgs.append(f"{m} high Rician noise (noise_rel={nr:.4f}, z={z_n:.1f})")
        elif z_n > 3.8:
            st = "WARN"
            msgs.append(f"{m} elevated noise (noise_rel={nr:.4f}, z={z_n:.1f})")
        add_check(
            name=f"noise_{m}",
            value=round(nr, 5),
            status=st,
            threshold="z <= 3.8 (FAIL > 5.5)",
            msg="; ".join(msgs) if msgs else f"{m} noise level normal (z={z_n:+.1f}).",
            med_key="noise",
            sev_score=z_n if st != "OK" else 0.0,
        )

    # (i) Cross-modality alignment (NMI + 2mm edge gradient correlation)
    for pname in ("t1n_t1c", "t2w_t2f", "t1c_t2f"):
        nmi = feats[f"nmi_{pname}"]
        ec = feats[f"edge_corr_{pname}"]
        z_nmi = _rob_z(nmi, m_stats[f"nmi_{pname}"])
        z_ec = _rob_z(ec, m_stats[f"edge_corr_{pname}"])
        st = "OK"
        msgs = []
        sev = 0.0
        if z_nmi < -5.5 or z_ec < -5.0:
            st = "FAIL"
            sev = max(-z_nmi, -z_ec)
            msgs.append(f"Severe misalignment {pname} (NMI={nmi:.3f} [z={z_nmi:.1f}], edge_corr={ec:.3f} [z={z_ec:.1f}])")
        elif z_nmi < -3.8 or z_ec < -3.8:
            st = "WARN"
            sev = max(-z_nmi, -z_ec)
            msgs.append(f"Possible misalignment {pname} (NMI={nmi:.3f} [z={z_nmi:.1f}], edge_corr={ec:.3f} [z={z_ec:.1f}])")
        add_check(
            name=f"alignment_{pname}",
            value={"nmi": round(nmi, 4), "edge_corr": round(ec, 4)},
            status=st,
            threshold="z_nmi >= -3.8 and z_edge >= -3.8 (FAIL < -5.0)",
            msg="; ".join(msgs) if msgs else f"{pname} spatially aligned (NMI={nmi:.3f}, edge_corr={ec:.3f}).",
            med_key="alignment",
            sev_score=sev,
        )

    # (j) Modality mix-up & atlas orientation
    if "atlas_mean_diag_corr" in feats:
        for c, m in enumerate(MODALITIES):
            if feats[f"nz_frac_{m}"] < 0.1 or feats[f"std_norm_{m}"] < 1e-4:
                continue
            best_t = int(feats.get(f"tmpl_best_{m}", c))
            margin = float(feats.get(f"tmpl_margin_{m}", 0.0))
            margin_thr = max(0.26, m_stats[f"tmpl_margin_{m}"]["p99"] + 0.03)
            st = "OK"
            msgs = []
            sev = 0.0
            if best_t != c and margin > margin_thr:
                st = "FAIL"
                msgs.append(f"Channel {m} correlates best with {MODALITIES[best_t]} template (margin=+{margin:.3f} > {margin_thr:.2f})")
                sev = 30.0 + 50.0 * margin
            add_check(
                name=f"modality_mixup_{m}",
                value={"best_match": MODALITIES[best_t], "margin": round(margin, 4)},
                status=st,
                threshold=f"best_match == channel or margin <= {margin_thr:.2f}",
                msg="; ".join(msgs) if msgs else f"{m} spatial contrast matches expected sequence.",
                med_key="modality_mixup",
                sev_score=sev,
            )

        t_ratio = feats["t1c_t1n_tail_ratio"]
        st_t1 = "OK"
        msg_t1 = f"T1c vs T1n bright-tail contrast valid (ratio={t_ratio:.2f})."
        sev_t1 = 0.0
        if t_ratio < 0.90:
            st_t1 = "FAIL"
            msg_t1 = f"T1n/T1c likely swapped: T1n has stronger bright tail than T1c (ratio={t_ratio:.2f})"
            sev_t1 = 40.0
        elif t_ratio < 0.98:
            st_t1 = "WARN"
            msg_t1 = f"Weak T1c/T1n enhancement contrast ratio ({t_ratio:.2f} < 0.98)"
            sev_t1 = 10.0
        add_check(
            name="modality_mixup_t1n_t1c_contrast",
            value=round(t_ratio, 3),
            status=st_t1,
            threshold=">= 0.98 (FAIL < 0.90)",
            msg=msg_t1,
            med_key="modality_mixup",
            sev_score=sev_t1,
        )

        # T1n-T1c vs T1n-T2f similarity check (calibrated to p01, plus mutual template check for T1c<->T2f)
        c_diff = feats["corr_t1n_t1c_minus_t2f"]
        c_p01 = m_stats["corr_t1n_t1c_minus_t2f"]["p01"]
        mutual_t1c_t2f = (int(feats.get("tmpl_best_t1c", 1)) == 3) and (int(feats.get("tmpl_best_t2f", 3)) in (0, 1))
        st_c01 = "OK"
        msg_c01 = f"T1n correlates normally with T1c vs T2f (diff={c_diff:+.3f})."
        if c_diff < c_p01 - 0.05 or mutual_t1c_t2f:
            st_c01 = "FAIL"
            msg_c01 = f"T1c/T2f likely swapped (c01-c03={c_diff:+.3f}, mutual_swap={mutual_t1c_t2f})"
        elif c_diff < c_p01:
            st_c01 = "WARN"
            msg_c01 = f"T1n-T1c vs T1n-T2f contrast unusually low (diff={c_diff:+.3f} < p01={c_p01:+.3f})"
        add_check(
            name="modality_mixup_t1c_vs_t2f",
            value=round(c_diff, 4),
            status=st_c01,
            threshold=f">= p01 ({c_p01:+.3f}) and not mutual swap",
            msg=msg_c01,
            med_key="modality_mixup",
            sev_score=35.0 if st_c01 == "FAIL" else (10.0 if st_c01 == "WARN" else 0.0),
        )

        diag_c = feats["atlas_mean_diag_corr"]
        z_ori = _rob_z(diag_c, m_stats["atlas_mean_diag_corr"])
        st_ori = "OK"
        msg_ori = f"Spatial anatomy aligns with LPS atlas (corr={diag_c:.3f}, z={z_ori:+.1f})."
        if z_ori < -4.5:
            st_ori = "FAIL"
            msg_ori = f"Severe anatomical orientation mismatch vs LPS atlas (corr={diag_c:.3f}, z={z_ori:.1f})"
        elif z_ori < -3.5:
            st_ori = "WARN"
            msg_ori = f"Low correlation with LPS atlas (corr={diag_c:.3f}, z={z_ori:.1f})"
        add_check(
            name="atlas_orientation",
            value=round(diag_c, 4),
            status=st_ori,
            threshold="z >= -3.5 (FAIL < -4.5)",
            msg=msg_ori,
            med_key="atlas_orientation",
            sev_score=-z_ori if st_ori != "OK" else 0.0,
        )

    return _finalize_verdict(checks, t0)


def _finalize_verdict(checks: list[dict[str, Any]], t0: float) -> dict[str, Any]:
    fails = [c for c in checks if c["status"] == "FAIL"]
    warns = [c for c in checks if c["status"] == "WARN"]
    if fails:
        verdict = "REJECT"
    elif warns:
        verdict = "REVIEW"
    else:
        verdict = "OK"

    flagged = sorted(
        fails + warns,
        key=lambda c: (0 if c["status"] == "FAIL" else 1, -float(c.get("_sev_score", 0.0)), c["name"]),
    )
    reasons = [f"[{c['status']}] {c['name']}: {c['message_plain_english']}" for c in flagged]
    clean_checks = {c["name"]: {k: v for k, v in c.items() if k != "_sev_score"} for c in checks}
    return {
        "verdict": verdict,
        "reasons": reasons,
        "n_fail": len(fails),
        "n_warn": len(warns),
        "checks": clean_checks,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
